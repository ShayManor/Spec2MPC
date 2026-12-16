"""GRPO across Slurm nodes that share only a filesystem (Scholar GB10 nodes: one job, no NCCL, nodes may die).

Every policy node holds the bf16 backbone with the LoRA adapter and runs one round at a time:
  1. load the round's adapter (round 0: the init adapter, e.g. SFT3),
  2. sample G completions for each of its prompts (HF generate, temperature 1, think off as at SFT),
  3. queue the valid programs of each prompt as one group file for the score workers and wait for the rewards,
  4. group-normalize the rewards and accumulate policy-gradient grads (sequence-mean log-prob, no KL: beta 0,
     one update per batch, so the sampling and training policies are the same weights),
  5. write its grad sum to the round dir.
Node 0 also owns the optimizer: it sums the grads of every live node, takes one AdamW step and writes the next
round's adapter and optimizer state, so a requeued job resumes at the newest finished round.
Score workers (scripts/v2/rlnewarm_score.py) claim group files by atomic rename and reply with per-program rewards;
the policy never reads tests. torch, transformers and peft are imported lazily.

Layout under root: rounds/<r>/{plan.json, adapter/, opt.pt, gen/<stem>.json, grad_<k>.pt, stats_<k>.json,
summary.json}, score/{pending,running,done}/, hb/<role>_<k>, train_log.jsonl, final/, DONE, STOP.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

HB_STALE_S = 600.0  # a node or claim without a heartbeat for this long is dead


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float]:
    """(r - mean) / (std + eps) within one prompt's group; all zero when the group has no spread."""
    n = len(rewards)
    if n == 0:
        return []
    m = sum(rewards) / n
    sd = math.sqrt(sum((r - m) ** 2 for r in rewards) / n)
    if sd < 1e-6:
        return [0.0] * n
    return [(r - m) / (sd + eps) for r in rewards]


def plan_round(ids_by_goal: dict[str, list[str]], r: int, n_prompts: int, seed: int = 0) -> list[str]:
    """n_prompts task ids for round r: goals in a seeded order, cycled, one card per goal visit (seeded by r).

    Deterministic in (r, seed), so a restarted node recomputes the same plan."""
    rng = random.Random(seed * 1_000_003 + r)
    goals = sorted(ids_by_goal)
    rng.shuffle(goals)
    out: list[str] = []
    used: set[str] = set()
    while len(out) < n_prompts:
        for g in goals:
            if len(out) == n_prompts:
                break
            free = [t for t in sorted(ids_by_goal[g]) if t not in used] or sorted(ids_by_goal[g])
            t = rng.choice(free)
            used.add(t)
            out.append(t)
    return out


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def claim(pending: Path, running: Path, tag: str) -> Path | None:
    """Atomically move the oldest pending file to running/<name>@<tag>; None when the queue is empty."""
    running.mkdir(parents=True, exist_ok=True)
    for f in sorted(pending.glob("*.json"), key=lambda p: p.name):
        dst = running / f"{f.name}@{tag}"
        try:
            os.rename(f, dst)
            return dst
        except FileNotFoundError:  # another worker took it
            continue
    return None


def recover_stale(pending: Path, running: Path, stale_s: float = HB_STALE_S, now: float | None = None) -> list[str]:
    """Return claims whose worker stopped touching them (dead node or crashed process) to pending."""
    now = time.time() if now is None else now
    back = []
    for f in running.glob("*.json@*"):
        try:
            if now - f.stat().st_mtime > stale_s:
                os.rename(f, pending / f.name.split("@", 1)[0])
                back.append(f.name)
        except FileNotFoundError:
            continue
    return back


def alive(hb: Path, now: float | None = None, stale_s: float = HB_STALE_S) -> bool:
    now = time.time() if now is None else now
    return hb.exists() and now - hb.stat().st_mtime <= stale_s


def stem(task_id: str) -> str:
    return task_id.replace("/", "__")


class Heartbeat:
    """Touches a file every period seconds from a daemon thread."""

    def __init__(self, path: Path, period_s: float = 30.0):
        import threading

        self.path, self.period_s = path, period_s
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                os.utime(self.path)  # never recreates a file its owner has removed
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()


# ---------------- policy node ----------------

class Policy:
    """Backbone + LoRA on this node's GPU; generation and per-sample policy-gradient backward."""

    def __init__(self, cfg: dict, init_adapter: str):
        import torch
        from peft import PeftModel

        from spec2mpc.executor.sft import load_backbone

        base, proc = load_backbone(cfg)
        self.model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
        for m in self.model.modules():  # no dropout: the sampling policy and the trained policy are the same
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.tok = getattr(proc, "tokenizer", proc)
        self.tok.padding_side = "left"
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self.eos = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id]

    def load_adapter(self, adapter_dir: str) -> None:
        import torch
        from safetensors.torch import load_file

        from peft import set_peft_model_state_dict

        sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
        with torch.no_grad():
            set_peft_model_state_dict(self.model, sd)

    def prompt_ids(self, rec: dict, prompt_kwargs: dict) -> list[int]:
        from spec2mpc.core import from_jsonable
        from spec2mpc.executor.prompt import build_prompt, prompt_text

        msgs = build_prompt(rec["command"], from_jsonable(rec["robot"]), from_jsonable(rec["scene"]), None,
                            **prompt_kwargs)
        msgs = [{"role": m["role"], "content": prompt_text([m])} for m in msgs]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def generate(self, prompts: list[list[int]], g: int, max_new: int, temperature: float,
                 seed: int) -> list[list[list[int]]]:
        """-> per prompt, g completions as token ids (cut after the first end-of-turn token, which is kept)."""
        import torch

        torch.manual_seed(seed)
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        flat = [p for p in prompts for _ in range(g)]
        L = max(len(p) for p in flat)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos[0]
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in flat], device="cuda")
        att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in flat], device="cuda")
        with torch.no_grad():
            samp = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature > 0 else \
                dict(do_sample=False)  # temperature 0: greedy (eval)
            out = self.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, eos_token_id=self.eos,
                                      pad_token_id=pad, use_cache=True, **samp)
        torch.cuda.empty_cache()
        comps = []
        for row in out[:, L:].tolist():
            cut = next((i + 1 for i, t in enumerate(row) if t in self.eos), len(row))
            comps.append(row[:cut])
        return [comps[i * g:(i + 1) * g] for i in range(len(prompts))]

    def text(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def accumulate(self, prompt: list[int], comp: list[int], coef: float) -> None:
        """grad += coef * d/dθ (-mean_t log p(comp_t | prompt, comp_<t))."""
        import torch

        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ids = torch.tensor([prompt + comp], device="cuda")
        out = self.model(input_ids=ids, logits_to_keep=len(comp) + 1, use_cache=False)
        logits = out.logits[0, :-1].float()  # predicts comp
        lp = torch.log_softmax(logits, -1).gather(-1, torch.tensor(comp, device="cuda")[:, None])[:, 0]
        loss = -coef * lp.mean()
        loss.backward()

    def grads(self) -> dict:
        return {n: (p.grad.detach().float().cpu() if p.grad is not None else None) for n, p in self.params.items()}

    def zero_grad(self) -> None:
        for p in self.params.values():
            p.grad = None


def policy_node(cfg: dict, k: int, n_nodes: int, post_score: Callable[..., None] | None = None) -> None:
    """Round loop of policy node k (of n_nodes); node 0 also steps the optimizer."""
    import torch

    from spec2mpc.executor.sft import read_jsonl

    gc = cfg["grpo"]
    root = Path(gc["root"])
    recs = {r["task_id"]: r for r in read_jsonl(gc["prompts"])}
    by_goal: dict[str, list[str]] = defaultdict(list)
    for t, r in recs.items():
        by_goal[r["goal"]].append(t)
    hb = Heartbeat(root / "hb" / f"policy_{k}")
    pol = Policy(cfg, gc["init_adapter"])
    opt = None
    if k == 0:
        opt = torch.optim.AdamW(list(pol.params.values()), lr=gc["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    score_dirs = {s: root / "score" / s for s in ("pending", "running", "done")}
    for d in score_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    loaded = None
    while True:
        if (root / "DONE").exists() or (root / "STOP").exists():
            break
        r = latest_round(root)
        if r >= gc["rounds"]:
            if k == 0:
                finish(root, r, pol)
            break
        rd = root / "rounds" / f"{r:04d}"
        adapter = gc["init_adapter"] if r == 0 else str(rd / "adapter")
        if loaded != adapter:
            pol.load_adapter(adapter)
            loaded = adapter
            if k == 0 and r > 0 and (rd / "opt.pt").exists():
                opt.load_state_dict(torch.load(rd / "opt.pt", map_location="cuda", weights_only=True))
        plan = plan_round(by_goal, r, gc["prompts_per_round"], gc.get("seed", 0))
        if k == 0:
            write_json(rd / "plan.json", plan)
        mine = plan[k::n_nodes]
        if not (rd / f"grad_{k}.pt").exists():
            run_round(pol, cfg, rd, r, k, [recs[t] for t in mine], score_dirs)
        if k == 0:
            step_round(pol, opt, cfg, root, r, n_nodes)
        else:
            wait_for(lambda: latest_round(root) > r or (root / "DONE").exists() or (root / "STOP").exists(),
                     poll_s=10)
    hb.stop()


def latest_round(root: Path) -> int:
    # newest r whose adapter is complete (round 0 starts from the init adapter)
    done = [int(p.parent.parent.name) for p in (root / "rounds").glob("*/adapter/READY")]
    return max(done, default=0)


def wait_for(cond: Callable[[], bool], poll_s: float = 5.0, timeout_s: float | None = None) -> bool:
    t0 = time.time()
    while not cond():
        if timeout_s is not None and time.time() - t0 > timeout_s:
            return False
        time.sleep(poll_s)
    return True


def run_round(pol: Policy, cfg: dict, rd: Path, r: int, k: int, mine: list[dict], sd: dict[str, Path]) -> None:
    import torch

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program, split_output
    from spec2mpc.program import validate

    gc = cfg["grpo"]
    G = gc["num_generations"]
    t0 = time.time()
    prompts = [pol.prompt_ids(rec, cfg.get("prompt", {})) for rec in mine]
    todo = [i for i, rec in enumerate(mine) if not (rd / "gen" / f"{stem(rec['task_id'])}.json").exists()]
    for b in range(0, len(todo), gc.get("gen_prompts_per_batch", 2)):
        idx = todo[b:b + gc.get("gen_prompts_per_batch", 2)]
        comps = pol.generate([prompts[i] for i in idx], G, gc["max_new_tokens"], gc["temperature"],
                             seed=gc.get("seed", 0) * 7919 + r * 101 + idx[0])
        for i, cs in zip(idx, comps):
            rec = mine[i]
            robot, scene = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
            items = []
            for c in cs:
                p = parse_program(split_output(pol.text(c)).text)
                ok = p is not None and not validate(p, robot, scene)
                items.append({"ids": c, "program": p.to_json() if ok else None})
            write_json(rd / "gen" / f"{stem(rec['task_id'])}.json", {"task_id": rec["task_id"], "items": items})
    t_gen = time.time() - t0
    # one score group per prompt (valid programs only), seed r % n_seeds for the whole group
    names = {}
    for rec in mine:
        g = json.loads((rd / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        name = f"r{r:04d}__{stem(rec['task_id'])}.json"
        names[rec["task_id"]] = name
        progs = [it["program"] for it in g["items"] if it["program"] is not None]
        if progs and not (sd["done"] / name).exists() and not any(sd["running"].glob(f"{name}@*")):
            write_json(sd["pending"] / name, {"round": r, "task_id": rec["task_id"], "split": gc["split"],
                                              "seed": r % gc.get("n_seeds", 3), "programs": progs})
    t1 = time.time()
    need = [names[t] for t in names if any(it["program"] for it in json.loads(
        (rd / "gen" / f"{stem(t)}.json").read_text())["items"])]
    while not all((sd["done"] / n).exists() for n in need):
        recover_stale(sd["pending"], sd["running"])  # claims of dead score workers go back to the queue
        time.sleep(10)
    t_score = time.time() - t1
    # rewards -> advantages -> grads
    pol.zero_grad()
    t2 = time.time()
    stats, n_samples, n_bwd = [], 0, 0
    for rec, pids in zip(mine, prompts):
        g = json.loads((rd / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        done = sd["done"] / names[rec["task_id"]]
        res = json.loads(done.read_text())["results"] if done.exists() else []
        it_res = iter(res)
        rewards, passes = [], []
        for it in g["items"]:
            if it["program"] is None:
                rewards.append(gc["invalid_reward"])
                passes.append(False)
            else:
                x = next(it_res)
                rewards.append(float(x["reward"]))
                passes.append(bool(x["pass"]))
        adv = group_advantages(rewards)
        n_samples += len(rewards)
        for it, a in zip(g["items"], adv):
            if a != 0.0 and it["ids"]:
                pol.accumulate(pids, it["ids"], a)
                n_bwd += 1
        stats.append({"task_id": rec["task_id"], "rewards": rewards, "pass": passes,
                      "n_valid": sum(it["program"] is not None for it in g["items"]),
                      "comp_tokens": [len(it["ids"]) for it in g["items"]], "prompt_tokens": len(pids)})
    t_train = time.time() - t2
    grads = pol.grads()
    torch.save({"n": n_samples, "grads": grads}, rd / f".grad_{k}.tmp")
    os.replace(rd / f".grad_{k}.tmp", rd / f"grad_{k}.pt")
    write_json(rd / f"stats_{k}.json", {"node": k, "t_gen_s": t_gen, "t_score_s": t_score, "t_train_s": t_train,
                                        "n_backward": n_bwd, "prompts": stats,
                                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30})
    pol.zero_grad()


def step_round(pol: Policy, opt: Any, cfg: dict, root: Path, r: int, n_nodes: int) -> None:
    import torch

    gc = cfg["grpo"]
    rd = root / "rounds" / f"{r:04d}"
    hbd = root / "hb"
    # every node that is alive must deliver; a dead node's prompts are dropped for this round
    wait_for(lambda: all((rd / f"grad_{j}.pt").exists() or not alive(hbd / f"policy_{j}") for j in range(n_nodes)),
             poll_s=10)
    total, n = None, 0
    used = []
    for j in range(n_nodes):
        f = rd / f"grad_{j}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=True)
        n += d["n"]
        used.append(j)
        if total is None:
            total = {k: v for k, v in d["grads"].items()}
        else:
            for k_, v in d["grads"].items():
                if v is not None:
                    total[k_] = v if total[k_] is None else total[k_] + v
    with torch.no_grad():
        for name, p in pol.params.items():
            g = total.get(name) if total else None
            p.grad = None if g is None else (g / max(n, 1)).to(p.device, p.dtype)
    gn = float(torch.nn.utils.clip_grad_norm_(list(pol.params.values()), gc.get("max_grad_norm", 1.0)))
    opt.step()
    opt.zero_grad(set_to_none=True)
    nd = root / "rounds" / f"{r + 1:04d}"
    pol.model.save_pretrained(str(nd / "adapter"))
    torch.save(opt.state_dict(), nd / "opt.pt")
    stats = [json.loads((rd / f"stats_{j}.json").read_text()) for j in used if (rd / f"stats_{j}.json").exists()]
    rew = [x for s in stats for p in s["prompts"] for x in p["rewards"]]
    ps = [x for s in stats for p in s["prompts"] for x in p["pass"]]
    summ = {"round": r, "nodes": used, "n_samples": n, "grad_norm": gn,
            "mean_reward": sum(rew) / max(len(rew), 1), "pass_rate": sum(ps) / max(len(ps), 1),
            "valid_rate": sum(p["n_valid"] for s in stats for p in s["prompts"]) / max(len(rew), 1),
            "t_gen_s": max((s["t_gen_s"] for s in stats), default=0), "t_score_s": max((s["t_score_s"] for s in stats),
                                                                                     default=0),
            "t_train_s": max((s["t_train_s"] for s in stats), default=0), "time": time.time()}
    write_json(rd / "summary.json", summ)
    with open(root / "train_log.jsonl", "a") as f:
        f.write(json.dumps(summ) + "\n")
    (nd / "adapter" / "READY").touch()
    prune(root, r + 1, keep_every=gc.get("keep_every", 10))


def prune(root: Path, cur: int, keep_every: int = 10) -> None:
    # optimizer states and grads of old rounds are large; keep the adapters of every keep_every-th round
    import shutil

    for d in (root / "rounds").glob("*"):
        r = int(d.name)
        if r < cur - 1:
            for f in list(d.glob("grad_*.pt")) + ([d / "opt.pt"] if (d / "opt.pt").exists() else []):
                f.unlink()
            if r % keep_every and (d / "adapter").exists() and r < cur - 2:
                shutil.rmtree(d / "adapter")


def finish(root: Path, r: int, pol: Policy) -> None:
    import shutil

    src = root / "rounds" / f"{r:04d}" / "adapter"
    if not (root / "final").exists():
        shutil.copytree(src, root / "final")
    (root / "DONE").touch()


def gen_node(cfg: dict, adapter: str, prompts_path: str, out_dir: str, k: int, n_nodes: int,
             batch: int = 8, retry_temperature: float = 0.7) -> Path:
    """Eval generation on GB10 (vLLM crashes there): node k of n_nodes decodes prompts k::n_nodes greedily with the
    given adapter, think off, one sampled retry for an invalid program; rows in the sfthr.py gen format. Resumable."""
    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program, split_output
    from spec2mpc.executor.sft import read_jsonl
    from spec2mpc.program import validate

    out = Path(out_dir) / f"part_{k:02d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(l)["task_id"] for f in out.parent.glob("part_*.jsonl") for l in f.open()}  # any node, any N
    recs = [r for r in read_jsonl(prompts_path) if r["task_id"] not in have][k::n_nodes]
    if not recs:
        return out
    pol = Policy(cfg, adapter)
    pol.model.eval()
    max_new = cfg.get("gen", {}).get("max_new_tokens", 1536)
    items = [{"rec": r, "ids": pol.prompt_ids(r, cfg.get("prompt", {})), "robot": from_jsonable(r["robot"]),
              "scene": from_jsonable(r["scene"])} for r in recs]
    items.sort(key=lambda it: len(it["ids"]))  # similar lengths per batch: less padding
    t0 = time.time()
    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        todo, errs = chunk, {id(it): [] for it in chunk}
        for attempt, temp in enumerate((0.0, retry_temperature)):
            comps = pol.generate([it["ids"] for it in todo], 1, max_new, temp, seed=b0 * 31 + attempt)
            nxt = []
            for it, (c,) in zip(todo, comps):
                text = split_output(pol.text(c)).text
                p = parse_program(text)
                e = ["unparseable"] if p is None else validate(p, it["robot"], it["scene"])
                it["out"] = {"text": text, "n_prompt_tokens": len(it["ids"]), "n_program_tokens": len(c),
                             "program": None if e else p.to_json(), "attempts": attempt + 1}
                if e:
                    errs[id(it)] += e
                    nxt.append(it)
            todo = nxt
            if not todo:
                break
        with out.open("a") as f:
            for it in chunk:
                r = it["rec"]
                f.write(json.dumps({"task_id": r["task_id"], "family": r["family"], "sample": 0,
                                    "valid": it["out"]["program"] is not None, "errors": sorted(set(errs[id(it)])),
                                    **it["out"], "adapter": adapter, "decoder": "hf_greedy_gb10"}) + "\n")
        print(f"[gen {k}] {b0 + len(chunk)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    return out

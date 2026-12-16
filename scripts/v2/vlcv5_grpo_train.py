"""Stabilized Multi-Domain Verifiable Physics-GRPO policy node for Scholar GB10s (VLC-v5-GRPO).

Architecture (shared-filesystem multi-node GRPO, zero NCCL required, crash & requeue safe):
  - Loads Qwen/Qwen3.8-27B bf16 with trainable LoRA ("default") + frozen reference SFT5 LoRA ("ref")
    on the SAME backbone (~400 MB extra VRAM) for exact unbiased Schulman K3 KL regularization.
  - Balanced 4-domain round planner: 32 prompts/round = 8 BARN + 8 CommonRoad/Kart (4 CR XML + 4 kart)
    + 8 Meta-World MT40 + 8 RoboLab (2 arm + 2 quadruped + 2 mobile_base + 2 humanoid).
  - Interleaves domains across nodes so every policy node runs a balanced workload.
  - Queues valid programs as atomic group files r<round:04d>__<domain>__<stem>.json to <root>/score/pending.
  - Node 0 sums grads across all live nodes, clips grad norm, steps AdamW, writes next round adapter +
    per-domain metrics to train_log.jsonl, and tracks the best checkpoint.

Usage:
  python scripts/v2/vlcv5_grpo_train.py CONFIG NODE_INDEX N_POLICY_NODES
"""
from __future__ import annotations

import faulthandler
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("SPEC2MPC_ROOT", Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

from spec2mpc.executor.grpo_nodes import (  # noqa: E402
    Heartbeat,
    alive,
    group_advantages,
    latest_round,
    recover_stale,
    stem,
    wait_for,
    write_json,
)

DOMAINS = ("barn", "commonroad", "metaworld", "robolab")


def plan_balanced_round(recs: dict[str, dict], r: int, n_prompts: int = 32, seed: int = 0) -> list[str]:
    """Deterministic, domain-balanced prompt plan for round r.

    For n_prompts=32: 8 BARN + 8 CommonRoad/Kart (4 CR XML + 4 kart_gen) + 8 Meta-World MT40
    + 8 RoboLab (2 arm + 2 quadruped + 2 mobile_base + 2 humanoid), interleaved across domains.
    """
    rng = random.Random(seed * 1_000_003 + r * 7919 + 17)

    def _pick_from_groups(groups: dict[str, list[str]], k: int, avoid_key_fn=None) -> list[str]:
        keys = sorted(g for g, v in groups.items() if v)
        if not keys or k <= 0:
            return []
        rng.shuffle(keys)
        out: list[str] = []
        used: set[str] = set()
        used_avoid: set[Any] = set()
        while len(out) < k:
            progressed = False
            for g in keys:
                if len(out) == k:
                    break
                pool = sorted(groups[g])
                if avoid_key_fn is not None:
                    free = [t for t in pool if t not in used and avoid_key_fn(t) not in used_avoid]
                    if not free:
                        free = [t for t in pool if t not in used]
                else:
                    free = [t for t in pool if t not in used]
                if not free:
                    free = pool
                t = rng.choice(free)
                used.add(t)
                if avoid_key_fn is not None:
                    used_avoid.add(avoid_key_fn(t))
                out.append(t)
                progressed = True
            if not progressed:
                break
        return out

    per_dom = max(1, n_prompts // 4)
    # 1. BARN: cycle cleanly across styles and distinct worlds
    barn_by_style: dict[str, list[str]] = defaultdict(list)
    for t, rec in recs.items():
        if rec["domain"] == "barn":
            barn_by_style[rec.get("barn_style", "default")].append(t)
    barn_picks = _pick_from_groups(barn_by_style, per_dom, avoid_key_fn=lambda t: recs[t].get("barn_world"))

    # 2. CommonRoad/Kart: prioritize disjoint CR dynamic-traffic XMLs (6/8) + fast kart_gen <=75s (2/8)
    # (eliminates 122s drive_lap stragglers that took 28m/round while increasing real CommonRoad traffic weight!)
    cr_xml: dict[str, list[str]] = defaultdict(list)
    kart_gen: dict[str, list[str]] = defaultdict(list)
    for t, rec in recs.items():
        if rec["domain"] == "commonroad":
            if rec.get("subdomain") == "commonroad_xml":
                cr_xml[rec.get("cr_bench") or "cr"].append(t)
            elif float(rec.get("horizon_s", 100.0)) <= 75.0:
                kart_gen[rec.get("goal") or "kart"].append(t)
    n_kart = min(2 if per_dom >= 4 else 0, sum(len(v) for v in kart_gen.values()))
    n_cr_xml = per_dom - n_kart
    cr_picks = _pick_from_groups(cr_xml, n_cr_xml) + _pick_from_groups(kart_gen, n_kart)

    # 3. Meta-World MT40: distinct non-MT10 tasks per round
    mw_by_task: dict[str, list[str]] = defaultdict(list)
    for t, rec in recs.items():
        if rec["domain"] == "metaworld":
            mw_by_task[rec["mw_env_name"]].append(t)
    mw_picks = _pick_from_groups(mw_by_task, per_dom, avoid_key_fn=lambda t: recs[t].get("mw_env_name"))

    # 4. RoboLab: balanced across arm / quadruped / mobile_base / humanoid
    rl_by_fam: dict[str, list[str]] = defaultdict(list)
    for t, rec in recs.items():
        if rec["domain"] == "robolab":
            rl_by_fam[rec["family"]].append(t)
    rl_picks = _pick_from_groups(rl_by_fam, per_dom)

    # Concatenate by domain (BARN, CommonRoad, MetaWorld, RoboLab) rather than stride-4 interleaving
    # so n_nodes divisible by 4 (e.g. 12 or 16) NEVER stacks all 8 long BARN prompts onto nodes 0,4,8!
    # With n_nodes=12, plan[k::12] gives at most ONE BARN prompt per node (3x faster rounds & lower peak RAM).
    return (barn_picks + cr_picks + mw_picks + rl_picks)[:n_prompts]


class KLPolicy:
    """Backbone + trainable LoRA ('default') + optional frozen reference SFT5 LoRA ('ref')."""

    def __init__(self, cfg: dict, init_adapter: str, kl_beta: float = 0.02):
        import torch
        from peft import PeftModel
        from spec2mpc.executor.sft import load_backbone

        self.kl_beta = float(kl_beta)
        base, proc = load_backbone(cfg)
        self.model = PeftModel.from_pretrained(base, init_adapter, adapter_name="default", is_trainable=True)
        if self.kl_beta > 0.0:
            self.model.load_adapter(init_adapter, adapter_name="ref", is_trainable=False)
            self.model.set_adapter("default")
            # Ensure ref adapter params live on CUDA (GB10 gpu_via_ram) and stay strictly frozen
            for n, p in self.model.named_parameters():
                if ".ref." in n:
                    p.requires_grad = False
                if p.device.type != "cuda":
                    p.data = p.data.clone().to("cuda")
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.tok = getattr(proc, "tokenizer", proc)
        self.tok.padding_side = "left"
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        assert self.params, "No trainable LoRA parameters found!"
        self.eos = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id]

    def load_adapter(self, adapter_dir: str) -> None:
        import gc
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        torch.cuda.empty_cache()
        sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
        sd = {k: v.clone() for k, v in sd.items()}
        with torch.no_grad():
            set_peft_model_state_dict(self.model, sd, adapter_name="default")
        del sd
        gc.collect()
        torch.cuda.empty_cache()
        self.model.set_adapter("default")

    def save_default_adapter(self, out_dir: str | Path) -> None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        self.model.set_adapter("default")
        try:
            self.model.save_pretrained(str(out_p), selected_adapters=["default"])
        except TypeError:
            # Older PEFT fallback: temporarily remove ref or save default subdir
            self.model.save_pretrained(str(out_p))
        # Ensure adapter_model.safetensors is at out_p root (not nested in out_p/default/)
        sub = out_p / "default"
        if sub.is_dir() and not (out_p / "adapter_model.safetensors").exists():
            for f in sub.iterdir():
                shutil.move(str(f), str(out_p / f.name))
            sub.rmdir()
        # Never leak ref/ subdir into saved adapter
        ref_sub = out_p / "ref"
        if ref_sub.is_dir():
            shutil.rmtree(ref_sub)

    def prompt_ids(self, rec: dict, prompt_kwargs: dict) -> list[int]:
        from spec2mpc.core import from_jsonable
        from spec2mpc.executor.prompt import build_prompt, prompt_text

        msgs = build_prompt(
            rec["command"], from_jsonable(rec["robot"]), from_jsonable(rec["scene"]), None, **prompt_kwargs
        )
        msgs = [{"role": m["role"], "content": prompt_text([m])} for m in msgs]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def generate(
        self, prompts: list[list[int]], g: int, max_new: int, temperature: float, seed: int
    ) -> list[list[list[int]]]:
        import torch

        torch.manual_seed(seed)
        self.model.set_adapter("default")
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        flat = [p for p in prompts for _ in range(g)]
        L = max(len(p) for p in flat)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos[0]
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in flat], device="cuda")
        att = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in flat], device="cuda")
        with torch.no_grad():
            samp = (
                dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=0)
                if temperature > 0
                else dict(do_sample=False)
            )
            out = self.model.generate(
                input_ids=ids,
                attention_mask=att,
                max_new_tokens=max_new,
                eos_token_id=self.eos,
                pad_token_id=pad,
                use_cache=True,
                **samp,
            )
        torch.cuda.empty_cache()
        comps = []
        for row in out[:, L:].tolist():
            cut = next((i + 1 for i, t in enumerate(row) if t in self.eos), len(row))
            comps.append(row[:cut])
        return [comps[i * g : (i + 1) * g] for i in range(len(prompts))]

    def text(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def accumulate(self, prompt: list[int], comp: list[int], coef: float) -> float:
        """Accumulate grad of: -coef * mean_t log p(comp_t) + kl_beta * mean_t K3_KL(p || p_ref)."""
        import torch

        ids = torch.tensor([prompt + comp], device="cuda")
        comp_t = torch.tensor(comp, device="cuda")[:, None]

        ref_lp = None
        if self.kl_beta > 0.0:
            self.model.set_adapter("ref")
            self.model.eval()
            self.model.gradient_checkpointing_disable()
            with torch.no_grad():
                ref_out = self.model(input_ids=ids, logits_to_keep=len(comp) + 1, use_cache=False)
                ref_logits = ref_out.logits[0, :-1].float()
                ref_lp = torch.log_softmax(ref_logits, -1).gather(-1, comp_t)[:, 0].detach()

        self.model.set_adapter("default")
        self.model.train()
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        out = self.model(input_ids=ids, logits_to_keep=len(comp) + 1, use_cache=False)
        logits = out.logits[0, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(-1, comp_t)[:, 0]

        kl_val = 0.0
        loss = -coef * lp.mean()
        if ref_lp is not None:
            log_ratio = torch.clamp(ref_lp - lp, -20.0, 20.0)
            kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
            loss = loss + self.kl_beta * kl
            kl_val = float(kl.detach().item())
        loss.backward()
        del out, logits, lp, ref_lp, loss, ids, comp_t
        torch.cuda.empty_cache()
        return kl_val

    def grads(self) -> dict:
        import torch

        return {
            n: (p.grad.detach().to(torch.bfloat16).cpu() if p.grad is not None else None)
            for n, p in self.params.items()
        }

    def zero_grad(self) -> None:
        for p in self.params.values():
            p.grad = None


def run_round(pol: KLPolicy, cfg: dict, rd: Path, r: int, k: int, mine: list[dict], sd: dict[str, Path]) -> None:
    import torch
    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program, split_output
    from spec2mpc.program import validate

    gc = cfg["grpo"]
    G = int(gc["num_generations"])
    t0 = time.time()
    prompts = [pol.prompt_ids(rec, cfg.get("prompt", {})) for rec in mine]
    todo = [i for i, rec in enumerate(mine) if not (rd / "gen" / f"{stem(rec['task_id'])}.json").exists()]
    batch_sz = int(gc.get("gen_prompts_per_batch", 2))
    for b in range(0, len(todo), batch_sz):
        idx = todo[b : b + batch_sz]
        comps = pol.generate(
            [prompts[i] for i in idx],
            G,
            int(gc["max_new_tokens"]),
            float(gc["temperature"]),
            seed=int(gc.get("seed", 0)) * 7919 + r * 101 + k * 37 + idx[0],
        )
        for i, cs in zip(idx, comps):
            rec = mine[i]
            robot, scene = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
            items = []
            for c in cs:
                p = parse_program(split_output(pol.text(c)).text)
                ok = p is not None and not validate(p, robot, scene)
                items.append({"ids": c, "program": p.to_json() if ok else None})
            write_json(
                rd / "gen" / f"{stem(rec['task_id'])}.json",
                {"task_id": rec["task_id"], "domain": rec["domain"], "items": items},
            )
    t_gen = time.time() - t0
    print(f"[node {k} r={r}] generated {len(mine)}x{G} in {t_gen:.1f}s", flush=True)

    # Queue valid programs per prompt for the unified score worker pool
    names: dict[str, str] = {}
    for rec in mine:
        g = json.loads((rd / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        name = f"r{r:04d}__{rec['domain']}__{stem(rec['task_id'])}.json"
        names[rec["task_id"]] = name
        progs = [it["program"] for it in g["items"] if it["program"] is not None]
        if progs and not (sd["done"] / name).exists() and not any(sd["running"].glob(f"{name}@*")):
            payload = {
                "round": r,
                "domain": rec["domain"],
                "task_id": rec["task_id"],
                "card_path": rec.get("card_path"),
                "barn_world": rec.get("barn_world"),
                "barn_ot_s": rec.get("barn_ot_s"),
                "floor_m": rec.get("floor_m", 0.04),
                "cr_bench": rec.get("cr_bench"),
                "mw_env_name": rec.get("mw_env_name"),
                "mw_seed": rec.get("mw_seed", r % int(gc.get("n_seeds", 3))),
                "scene": rec["scene"],
                "seed": r % int(gc.get("n_seeds", 3)),
                "programs": progs,
            }
            write_json(sd["pending"] / name, payload)

    t1 = time.time()
    need = [
        names[t]
        for t in names
        if any(it["program"] for it in json.loads((rd / "gen" / f"{stem(t)}.json").read_text())["items"])
    ]
    while not all((sd["done"] / n).exists() for n in need):
        recover_stale(sd["pending"], sd["running"])
        time.sleep(5)
    t_score = time.time() - t1
    print(f"[node {k} r={r}] scored {len(need)} groups in {t_score:.1f}s", flush=True)

    # Rewards -> group-normalized advantages -> KL-regularized policy-gradient backward
    pol.zero_grad()
    t2 = time.time()
    stats, n_samples, n_bwd = [], 0, 0
    kls: list[float] = []
    for rec, pids in zip(mine, prompts):
        g = json.loads((rd / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        done = sd["done"] / names[rec["task_id"]]
        res = json.loads(done.read_text())["results"] if done.exists() else []
        it_res = iter(res)
        rewards, passes = [], []
        for it in g["items"]:
            if it["program"] is None:
                rewards.append(float(gc["invalid_reward"]))
                passes.append(False)
            else:
                x = next(it_res)
                rewards.append(float(x["reward"]))
                passes.append(bool(x["pass"]))
        adv = group_advantages(rewards)
        n_samples += len(rewards)
        for it, a in zip(g["items"], adv):
            if a != 0.0 and it["ids"]:
                kl_v = pol.accumulate(pids, it["ids"], a)
                kls.append(kl_v)
                n_bwd += 1
        stats.append(
            {
                "task_id": rec["task_id"],
                "domain": rec["domain"],
                "subdomain": rec.get("subdomain", rec["domain"]),
                "family": rec["family"],
                "rewards": rewards,
                "pass": passes,
                "n_valid": sum(it["program"] is not None for it in g["items"]),
                "comp_tokens": [len(it["ids"]) for it in g["items"]],
                "prompt_tokens": len(pids),
            }
        )
    t_train = time.time() - t2
    grads = pol.grads()
    pol.zero_grad()
    torch.cuda.empty_cache()
    torch.save({"n": n_samples, "grads": grads}, rd / f".grad_{k}.tmp")
    os.replace(rd / f".grad_{k}.tmp", rd / f"grad_{k}.pt")
    del grads
    write_json(
        rd / f"stats_{k}.json",
        {
            "node": k,
            "t_gen_s": round(t_gen, 2),
            "t_score_s": round(t_score, 2),
            "t_train_s": round(t_train, 2),
            "n_backward": n_bwd,
            "mean_kl": round(sum(kls) / max(len(kls), 1), 6),
            "prompts": stats,
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        },
    )
    print(f"[node {k} r={r}] backward {n_bwd} samples in {t_train:.1f}s (kl={sum(kls)/max(len(kls),1):.4f})", flush=True)


def step_round(pol: KLPolicy, opt: Any, cfg: dict, root: Path, r: int, n_nodes: int) -> None:
    import torch

    gc = cfg["grpo"]
    rd = root / "rounds" / f"{r:04d}"
    hbd = root / "hb"
    wait_for(
        lambda: all((rd / f"grad_{j}.pt").exists() or not alive(hbd / f"policy_{j}") for j in range(n_nodes)),
        poll_s=5,
    )
    total, n = None, 0
    used = []
    grad_files: list[Path] = []
    for j in range(n_nodes):
        f = rd / f"grad_{j}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=True)
        n += d["n"]
        used.append(j)
        grad_files.append(f)
        if total is None:
            total = {k_: (v.float() if v is not None else None) for k_, v in d["grads"].items()}
        else:
            for k_, v in d["grads"].items():
                if v is not None:
                    vf = v.float()
                    total[k_] = vf if total[k_] is None else total[k_] + vf
        del d
    with torch.no_grad():
        for name, p in pol.params.items():
            g = total.get(name) if total else None
            p.grad = None if g is None else (g / max(n, 1)).to(p.device, p.dtype)
    del total
    gn = float(torch.nn.utils.clip_grad_norm_(list(pol.params.values()), float(gc.get("max_grad_norm", 1.0))))
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Free all round-r grad files immediately before writing round-(r+1) adapter & opt.pt (keeps peak disk tiny!)
    for f in grad_files:
        f.unlink(missing_ok=True)
    if (rd / "opt.pt").exists():
        (rd / "opt.pt").unlink(missing_ok=True)

    nd = root / "rounds" / f"{r + 1:04d}"
    pol.save_default_adapter(nd / "adapter")
    torch.save(opt.state_dict(), nd / "opt.pt")

    stats = [json.loads((rd / f"stats_{j}.json").read_text()) for j in used if (rd / f"stats_{j}.json").exists()]
    all_p = [p for s in stats for p in s["prompts"]]
    rew = [x for p in all_p for x in p["rewards"]]
    ps = [x for p in all_p for x in p["pass"]]
    kls = [float(s.get("mean_kl", 0.0)) for s in stats]

    by_domain: dict[str, dict[str, float]] = {}
    for dom in DOMAINS:
        dp = [p for p in all_p if p["domain"] == dom]
        if not dp:
            continue
        drew = [x for p in dp for x in p["rewards"]]
        dps = [x for p in dp for x in p["pass"]]
        by_domain[dom] = {
            "n_prompts": len(dp),
            "n_samples": len(drew),
            "pass_rate": round(sum(dps) / max(len(dps), 1), 4),
            "mean_reward": round(sum(drew) / max(len(drew), 1), 4),
            "valid_rate": round(sum(p["n_valid"] for p in dp) / max(len(drew), 1), 4),
        }

    macro_pass = sum(d["pass_rate"] for d in by_domain.values()) / max(len(by_domain), 1)
    macro_rew = sum(d["mean_reward"] for d in by_domain.values()) / max(len(by_domain), 1)
    summ = {
        "round": r,
        "nodes": used,
        "n_samples": n,
        "grad_norm": round(gn, 5),
        "mean_kl": round(sum(kls) / max(len(kls), 1), 6),
        "mean_reward": round(sum(rew) / max(len(rew), 1), 4),
        "pass_rate": round(sum(ps) / max(len(ps), 1), 4),
        "valid_rate": round(sum(p["n_valid"] for p in all_p) / max(len(rew), 1), 4),
        "macro_pass_rate": round(macro_pass, 4),
        "macro_mean_reward": round(macro_rew, 4),
        "composite_score": round(0.5 * macro_pass + 0.5 * macro_rew, 4),
        "by_domain": by_domain,
        "t_gen_s": round(max((s["t_gen_s"] for s in stats), default=0.0), 1),
        "t_score_s": round(max((s["t_score_s"] for s in stats), default=0.0), 1),
        "t_train_s": round(max((s["t_train_s"] for s in stats), default=0.0), 1),
        "time": time.time(),
    }
    write_json(rd / "summary.json", summ)
    with open(root / "train_log.jsonl", "a") as f:
        f.write(json.dumps(summ) + "\n")

    # Online best tracking BEFORE pruning: round r evaluated rounds/<r>/adapter (or init_adapter for r==0)
    best_sel_p = root / "best_selection.json"
    prev_best = json.loads(best_sel_p.read_text())["metrics"] if best_sel_p.exists() else None
    is_better = prev_best is None or (
        (summ["composite_score"], summ["macro_pass_rate"])
        > (prev_best.get("composite_score", -1e9), prev_best.get("macro_pass_rate", -1e9))
    )
    if is_better:
        eval_adapter = Path(gc["init_adapter"]) if r == 0 else (rd / "adapter")
        if eval_adapter.exists():
            best_tmp = root / ".best_tmp"
            if best_tmp.exists():
                shutil.rmtree(best_tmp)
            shutil.copytree(eval_adapter, best_tmp)
            best_dst = root / "best"
            if best_dst.exists():
                shutil.rmtree(best_dst)
            os.replace(best_tmp, best_dst)
            write_json(best_sel_p, {"best_evaluated_round": r, "metrics": summ, "source": str(eval_adapter)})

    (nd / "adapter" / "READY").touch()
    print(
        f"=== ROUND {r:02d} DONE | pass={summ['pass_rate']:.3f} rew={summ['mean_reward']:.3f} "
        f"valid={summ['valid_rate']:.3f} kl={summ['mean_kl']:.4f} gn={gn:.3f} | "
        + " ".join(f"{d}:{v['pass_rate']:.2f}/{v['mean_reward']:.2f}" for d, v in by_domain.items())
        + f" | gen={summ['t_gen_s']}s score={summ['t_score_s']}s tr={summ['t_train_s']}s ===",
        flush=True,
    )
    # Prune old round adapters/grads/opts to keep constant disk footprint (< 9 GB total across all 20 rounds)
    keep_every = int(gc.get("keep_every", 10))
    for d in (root / "rounds").glob("*"):
        if not d.name.isdigit():
            continue
        ri = int(d.name)
        if ri <= r:
            for f in list(d.glob("grad_*.pt")) + ([d / "opt.pt"] if (d / "opt.pt").exists() else []):
                f.unlink(missing_ok=True)
            if (ri % keep_every != 0) and (d / "adapter").exists() and ri <= r:
                shutil.rmtree(d / "adapter")


def finish(root: Path, r: int, init_adapter: str) -> None:
    src_final = root / "rounds" / f"{r:04d}" / "adapter"
    if src_final.exists() and not (root / "final").exists():
        shutil.copytree(src_final, root / "final")
    # Online best/ is already maintained every round in step_round(); fall back to src_final only if missing.
    best_dst = root / "best"
    if not best_dst.exists() and src_final.exists():
        shutil.copytree(src_final, best_dst)
    (root / "DONE").touch()


def policy_node(cfg: dict, k: int, n_nodes: int) -> None:
    import torch
    from spec2mpc.executor.sft import read_jsonl

    gc = cfg["grpo"]
    root = Path(gc["root"])
    recs = {r["task_id"]: r for r in read_jsonl(gc["prompts"])}
    hb = Heartbeat(root / "hb" / f"policy_{k}")
    pol = KLPolicy(cfg, gc["init_adapter"], kl_beta=float(gc.get("kl_beta", 0.02)))
    opt = None
    if k == 0:
        opt = torch.optim.AdamW(list(pol.params.values()), lr=float(gc["lr"]), betas=(0.9, 0.99), weight_decay=0.0)
    score_dirs = {s: root / "score" / s for s in ("pending", "running", "done")}
    for d in score_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    loaded = None
    while True:
        if (root / "DONE").exists() or (root / "STOP").exists():
            break
        r = latest_round(root)
        if r >= int(gc["rounds"]):
            if k == 0:
                finish(root, r, gc["init_adapter"])
            break
        rd = root / "rounds" / f"{r:04d}"
        adapter = gc["init_adapter"] if r == 0 else str(rd / "adapter")
        if loaded != adapter:
            pol.load_adapter(adapter)
            loaded = adapter
            if k == 0 and r > 0 and (rd / "opt.pt").exists():
                opt.load_state_dict(torch.load(rd / "opt.pt", map_location="cuda", weights_only=True))
        plan_path = rd / "plan.json"
        if k == 0 and not plan_path.exists():
            plan = plan_balanced_round(recs, r, int(gc["prompts_per_round"]), int(gc.get("seed", 0)))
            write_json(plan_path, plan)
        elif plan_path.exists():
            plan = json.loads(plan_path.read_text())
        else:
            plan = plan_balanced_round(recs, r, int(gc["prompts_per_round"]), int(gc.get("seed", 0)))
        mine = plan[k::n_nodes]
        if mine and not (rd / f"grad_{k}.pt").exists():
            run_round(pol, cfg, rd, r, k, [recs[t] for t in mine], score_dirs)
        elif not mine and not (rd / f"grad_{k}.pt").exists():
            # Idle policy node (e.g. n_nodes > prompts_per_round in a tiny smoke test)
            torch.save({"n": 0, "grads": {}}, rd / f".grad_{k}.tmp")
            os.replace(rd / f".grad_{k}.tmp", rd / f"grad_{k}.pt")
            write_json(rd / f"stats_{k}.json", {"node": k, "t_gen_s": 0.0, "t_score_s": 0.0, "t_train_s": 0.0,
                                                "n_backward": 0, "mean_kl": 0.0, "prompts": [], "peak_gib": 0.0})
        if k == 0:
            step_round(pol, opt, cfg, root, r, n_nodes)
        else:
            wait_for(lambda: latest_round(root) > r or (root / "DONE").exists() or (root / "STOP").exists(), poll_s=5)
    hb.stop()


def main() -> None:
    if os.environ.get("VLCV5_TRACE"):
        faulthandler.dump_traceback_later(
            int(os.environ["VLCV5_TRACE"]),
            repeat=True,
            file=open(os.environ.get("VLCV5_TRACE_FILE", "/dev/stderr"), "a"),
        )
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    policy_node(cfg, int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()

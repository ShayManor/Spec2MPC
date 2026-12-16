"""Collapse-proof 8-stratum Multi-Domain Verifiable Physics-GRPO policy node for Scholar GB10s (VLC-v6-GRPO).

Improvements over VLC-v5-GRPO:
  1. 8-stratum balanced round sampler (64 prompts/round = 8/stratum across barn, commonroad_kart,
     metaworld, arm, quadruped, mobile_base_rover, quadrotor, humanoid; G=8 rollouts/prompt), cycling
     all ~10k prompts and 120 robots without repeats within each stratum epoch.
  2. Per-stratum gradient normalization on Node 0 so every active stratum contributes equal L2 gradient
     mass regardless of intra-group zero-variance skip rates or reward scales.
  3. Zero-variance group skip (std < 1e-4) + clipped advantages [-2.5, 2.5].
  4. Stronger KL regularization (kl_beta=0.04 vs frozen sft5_warm ref LoRA), lr=1e-5, max_grad_norm=0.5.
  5. Hard tripwires logging per-stratum active ratio, pass rate, valid rate, mean_kl, and raw grad norm;
     alerts/halts cleanly if mean_kl > 0.15 or any stratum pass rate drops >10pp for 2 consecutive rounds.
  6. Registers all 120 robots and approved types_v6 modules at startup so validate(p, robot, scene) works
     across all procedural task types and robots.

Usage:
  python scripts/v2/vlcv6_grpo_train.py CONFIG NODE_INDEX N_POLICY_NODES
"""
from __future__ import annotations

import faulthandler
import gc as pygc
import importlib.util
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
L_BASE = Path(os.environ.get("LANGUAGESPEC_ROOT", "/scratch/scholar/manors/languagespec"))
_V6_ROBOTS_DIR = L_BASE / "vlc_v6" / "robots"
if "TASKGEN_ROBOTS_OPS" not in os.environ and (_V6_ROBOTS_DIR / "mjcf").is_dir():
    os.environ["TASKGEN_ROBOTS_OPS"] = str(_V6_ROBOTS_DIR)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_gn_spec = importlib.util.spec_from_file_location("grpo_nodes", ROOT / "spec2mpc" / "executor" / "grpo_nodes.py")
_gn = importlib.util.module_from_spec(_gn_spec)
_gn_spec.loader.exec_module(_gn)
Heartbeat = _gn.Heartbeat
alive = _gn.alive
latest_round = _gn.latest_round
recover_stale = _gn.recover_stale
stem = _gn.stem
wait_for = _gn.wait_for
write_json = _gn.write_json
from vlcv6_grpo_score import STRATA  # noqa: E402


def infer_stratum(rec: dict[str, Any]) -> str:
    """Map a prompt record cleanly to one of the 8 balanced training strata."""
    st = rec.get("stratum")
    if st in STRATA:
        return str(st)
    dom = str(rec.get("domain", ""))
    fam = str(rec.get("family", ""))
    if dom == "barn":
        return "barn"
    if dom == "commonroad" or fam == "kart":
        return "commonroad_kart"
    if dom == "metaworld":
        return "metaworld"
    if fam == "arm":
        return "arm"
    if fam == "quadruped":
        return "quadruped"
    if fam in ("mobile_base", "rover2d"):
        return "mobile_base_rover"
    if fam == "quadrotor":
        return "quadrotor"
    if fam == "humanoid":
        return "humanoid"
    raise ValueError(f"Cannot infer stratum for task_id={rec.get('task_id')} domain={dom} family={fam}")


def robot_key(rec: dict[str, Any]) -> str:
    rob = rec.get("robot") or {}
    return str(rob.get("name") or rec.get("robot_name") or "unknown")


def task_type_key(rec: dict[str, Any]) -> str:
    return str(rec.get("goal") or rec.get("mw_env_name") or rec.get("cr_bench") or rec.get("barn_style") or "default")


def group_advantages_clipped(
    rewards: list[float],
    eps: float = 1e-4,
    std_floor: float = 1e-4,
    clip: float = 2.5,
) -> tuple[list[float], bool]:
    """Zero-variance skip (std < 1e-4) + normalized advantages clipped to [-2.5, 2.5]."""
    n = len(rewards)
    if n == 0:
        return [], False
    m = sum(rewards) / n
    sd = math.sqrt(sum((r - m) ** 2 for r in rewards) / n)
    if sd < std_floor:
        return [0.0] * n, False
    adv = [max(-clip, min(clip, (r - m) / (sd + eps))) for r in rewards]
    return adv, True


def _epoch_order(pool_recs: list[dict[str, Any]], stratum: str, epoch: int, seed: int) -> list[str]:
    """Deterministic robot- & task-diversified permutation of all prompts in one stratum for a given epoch.

    Interleaves across robots round-robin (avoiding repeating the same robot or task type consecutively),
    so every consecutive slice of k prompts cycles through all prompts and distinct robots without repeats.
    """
    rng = random.Random(seed * 1_000_003 + epoch * 97_777 + sum(ord(c) for c in stratum))
    by_robot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pool_recs:
        by_robot[robot_key(rec)].append(rec)

    robots = sorted(by_robot.keys())
    rng.shuffle(robots)
    for rb in robots:
        # Within each robot, group by task_type and round-robin so task types also mix
        by_tt: dict[str, list[str]] = defaultdict(list)
        for rec in by_robot[rb]:
            by_tt[task_type_key(rec)].append(rec["task_id"])
        tts = sorted(by_tt.keys())
        rng.shuffle(tts)
        for tt in tts:
            by_tt[tt].sort()
            rng.shuffle(by_tt[tt])
        interleaved: list[dict[str, Any]] = []
        while any(by_tt.values()):
            for tt in tts:
                if by_tt[tt]:
                    interleaved.append({"task_id": by_tt[tt].pop()})
        by_robot[rb] = interleaved

    ordered: list[str] = []
    while any(by_robot.values()):
        rng.shuffle(robots)
        for rb in robots:
            if by_robot[rb]:
                ordered.append(by_robot[rb].pop()["task_id"])
    return ordered


def _take_epoch_slice(
    sub_pool: list[dict],
    tag: str,
    count: int,
    r: int,
    seed: int,
    used_in_round: set[str],
) -> list[str]:
    """Deterministically slice `count` non-repeating prompt IDs from `sub_pool` for round `r`."""
    if count <= 0 or not sub_pool:
        return []
    n_pool = len(sub_pool)
    picks: list[str] = []
    idx = r * count
    while len(picks) < count:
        ep = idx // n_pool
        off = idx % n_pool
        order = _epoch_order(sub_pool, tag, ep, seed)
        tid = order[off]
        if tid not in used_in_round or len(used_in_round) >= n_pool:
            picks.append(tid)
            used_in_round.add(tid)
        idx += 1
    return picks


def plan_balanced_round(recs: dict[str, dict], r: int, n_prompts: int = 64, seed: int = 0) -> list[str]:
    """Deterministic 8-stratum balanced prompt plan for round r (default 64 = 8/stratum).

    Cycles through every prompt and every robot in each stratum without repeats until the entire
    stratum pool is exhausted, then starts the next shuffled epoch.
    """
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for rec in recs.values():
        by_stratum[infer_stratum(rec)].append(rec)

    per_s = max(1, n_prompts // len(STRATA))
    rem = max(0, n_prompts - per_s * len(STRATA))
    plan: list[str] = []

    for si, s in enumerate(STRATA):
        pool = by_stratum.get(s, [])
        if not pool:
            continue
        k = per_s + (1 if si < rem else 0)
        used_in_round: set[str] = set()
        if s in ("quadruped", "humanoid"):
            nr_pool = [rec for rec in pool if rec.get("goal") == "open_field_noisy_route"]
            other_pool = [rec for rec in pool if rec.get("goal") != "open_field_noisy_route"]
            if nr_pool and other_pool:
                k_nr = min(2, k // 2, len(nr_pool))
                picks = _take_epoch_slice(nr_pool, f"{s}_nr", k_nr, r, seed, used_in_round)
                picks.extend(_take_epoch_slice(other_pool, s, k - len(picks), r, seed, used_in_round))
                plan.extend(picks)
                continue
        plan.extend(_take_epoch_slice(pool, s, k, r, seed, used_in_round))

    return plan[:n_prompts]


class KLPolicy:
    """Backbone + trainable LoRA ('default') + frozen reference sft5_warm LoRA ('ref')."""

    def __init__(self, cfg: dict, init_adapter: str, kl_beta: float = 0.04):
        import torch
        from peft import PeftModel
        from spec2mpc.executor.sft import load_backbone

        self.kl_beta = float(kl_beta)
        base, proc = load_backbone(cfg)
        self.model = PeftModel.from_pretrained(base, init_adapter, adapter_name="default", is_trainable=True)
        if self.kl_beta > 0.0:
            self.model.load_adapter(init_adapter, adapter_name="ref", is_trainable=False)
            self.model.set_adapter("default")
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
            self.model.save_pretrained(str(out_p))
        sub = out_p / "default"
        if sub.is_dir() and not (out_p / "adapter_model.safetensors").exists():
            for f in sub.iterdir():
                shutil.move(str(f), str(out_p / f.name))
            sub.rmdir()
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
    adv_clip = float(gc.get("adv_clip", 2.5))
    std_floor = float(gc.get("std_floor", 1e-4))
    n_seeds = int(gc.get("n_seeds", 3))

    t0 = time.time()
    prompts = [pol.prompt_ids(rec, cfg.get("prompt", {})) for rec in mine]
    todo = [i for i, rec in enumerate(mine) if not (rd / "gen" / f"{stem(rec['task_id'])}.json").exists()]
    batch_sz = int(gc.get("gen_prompts_per_batch", 1))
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
            s_tag = infer_stratum(rec)
            robot, scene = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
            items = []
            for c in cs:
                p = parse_program(split_output(pol.text(c)).text)
                ok = p is not None and not validate(p, robot, scene)
                items.append({"ids": c, "program": p.to_json() if ok else None})
            write_json(
                rd / "gen" / f"{stem(rec['task_id'])}.json",
                {"task_id": rec["task_id"], "domain": rec["domain"], "stratum": s_tag, "items": items},
            )
    t_gen = time.time() - t0
    print(f"[node {k} r={r}] generated {len(mine)}x{G} in {t_gen:.1f}s", flush=True)

    # Queue valid programs per prompt for the hybrid score worker pool
    names: dict[str, str] = {}
    for rec in mine:
        s_tag = infer_stratum(rec)
        g = json.loads((rd / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        name = f"r{r:04d}__{s_tag}__{stem(rec['task_id'])}.json"
        names[rec["task_id"]] = name
        progs = [it["program"] for it in g["items"] if it["program"] is not None]
        if progs and not (sd["done"] / name).exists() and not any(sd["running"].glob(f"{name}@*")):
            payload = {
                "round": r,
                "domain": rec["domain"],
                "stratum": s_tag,
                "task_id": rec["task_id"],
                "card_path": rec.get("card_path"),
                "barn_world": rec.get("barn_world"),
                "barn_ot_s": rec.get("barn_ot_s"),
                "floor_m": rec.get("floor_m", 0.04),
                "cr_bench": rec.get("cr_bench"),
                "mw_env_name": rec.get("mw_env_name"),
                "mw_seed": rec.get("mw_seed", r % n_seeds),
                "scene": rec["scene"],
                "seed": r % n_seeds,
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

    # Group prompts by stratum so Node 0 can apply exact per-stratum gradient normalization
    by_stratum: dict[str, list[tuple[dict, list[int]]]] = defaultdict(list)
    for rec, pids in zip(mine, prompts):
        by_stratum[infer_stratum(rec)].append((rec, pids))

    t2 = time.time()
    stats: list[dict[str, Any]] = []
    strata_meta: dict[str, dict[str, int]] = {}
    n_samples_total = 0
    n_bwd_total = 0
    kls_all: list[float] = []

    for s_tag, pair_list in sorted(by_stratum.items()):
        pol.zero_grad()
        n_active_samples = 0
        n_active_groups = 0
        s_kls: list[float] = []

        for rec, pids in pair_list:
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

            adv, active = group_advantages_clipped(rewards, eps=1e-4, std_floor=std_floor, clip=adv_clip)
            n_samples_total += len(rewards)
            p_kls: list[float] = []
            if active:
                n_active_groups += 1
                for it, a in zip(g["items"], adv):
                    if it["ids"]:
                        # Include zero-adv completions inside active groups so K3 KL acts on all G rollouts
                        kl_v = pol.accumulate(pids, it["ids"], a)
                        s_kls.append(kl_v)
                        p_kls.append(kl_v)
                        kls_all.append(kl_v)
                        n_active_samples += 1
                        n_bwd_total += 1

            stats.append(
                {
                    "task_id": rec["task_id"],
                    "domain": rec["domain"],
                    "stratum": s_tag,
                    "family": rec["family"],
                    "robot": robot_key(rec),
                    "rewards": rewards,
                    "pass": passes,
                    "active": active,
                    "mean_kl": round(sum(p_kls) / max(len(p_kls), 1), 6) if p_kls else 0.0,
                    "n_valid": sum(it["program"] is not None for it in g["items"]),
                    "comp_tokens": [len(it["ids"]) for it in g["items"]],
                    "prompt_tokens": len(pids),
                }
            )

        if n_active_samples > 0:
            g_cpu = pol.grads()
            tmp_f = rd / f".grad_{k}__{s_tag}.tmp"
            dst_f = rd / f"grad_{k}__{s_tag}.pt"
            torch.save(g_cpu, tmp_f)
            os.replace(tmp_f, dst_f)
            del g_cpu
            strata_meta[s_tag] = {"n_active_samples": n_active_samples, "n_active_groups": n_active_groups}
        pol.zero_grad()
        pygc.collect()
        torch.cuda.empty_cache()

    t_train = time.time() - t2
    write_json(
        rd / f"stats_{k}.json",
        {
            "node": k,
            "t_gen_s": round(t_gen, 2),
            "t_score_s": round(t_score, 2),
            "t_train_s": round(t_train, 2),
            "n_backward": n_bwd_total,
            "mean_kl": round(sum(kls_all) / max(len(kls_all), 1), 6),
            "prompts": stats,
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        },
    )
    write_json(rd / f"grad_{k}.done.json", {"n": n_samples_total, "strata": strata_meta})
    print(
        f"[node {k} r={r}] backward {n_bwd_total} samples in {t_train:.1f}s "
        f"(kl={sum(kls_all)/max(len(kls_all), 1):.4f})",
        flush=True,
    )


def _tensor_l2_norm(grads: dict[str, Any]) -> float:
    import torch

    sq = 0.0
    for v in grads.values():
        if v is not None:
            sq += float(v.float().pow(2).sum().item())
    return math.sqrt(sq)


def step_round(pol: KLPolicy, opt: Any, cfg: dict, root: Path, r: int, n_nodes: int) -> None:
    import torch

    gc = cfg["grpo"]
    rd = root / "rounds" / f"{r:04d}"
    hbd = root / "hb"
    wait_for(
        lambda: all((rd / f"grad_{j}.done.json").exists() or not alive(hbd / f"policy_{j}") for j in range(n_nodes)),
        poll_s=5,
    )

    # Read per-node metadata first without loading large tensor files
    stratum_counts: dict[str, int] = defaultdict(int)
    stratum_groups: dict[str, int] = defaultdict(int)
    used: list[int] = []
    meta_files: list[Path] = []
    n_total_samples = 0

    for j in range(n_nodes):
        mf = rd / f"grad_{j}.done.json"
        if not mf.exists():
            continue
        meta = json.loads(mf.read_text())
        n_total_samples += int(meta.get("n", 0))
        used.append(j)
        meta_files.append(mf)
        for s_tag, sd_info in meta.get("strata", {}).items():
            cnt = int(sd_info.get("n_active_samples", 0))
            if cnt <= 0:
                continue
            stratum_counts[s_tag] += cnt
            stratum_groups[s_tag] += int(sd_info.get("n_active_groups", 0))

    # Streaming 2-pass per-stratum gradient normalization (keeps Node 0 RAM ~1.35 GB instead of ~15 GB):
    # Pass 1: accumulate ONE stratum at a time across nodes, compute raw L2 norm, write bf16 mean__<s>.pt, free.
    stratum_raw_norms: dict[str, float] = {}
    mean_files: list[Path] = []
    for s_tag in STRATA:
        cnt = stratum_counts.get(s_tag, 0)
        if cnt <= 0:
            continue
        gsum: dict[str, torch.Tensor | None] = {}
        for j in used:
            gf = rd / f"grad_{j}__{s_tag}.pt"
            if not gf.exists():
                continue
            gd = torch.load(gf, map_location="cpu", weights_only=True)
            for k_, v in gd.items():
                if v is not None:
                    vf = v.float()
                    gsum[k_] = vf if gsum.get(k_) is None else gsum[k_] + vf
            del gd
            gf.unlink(missing_ok=True)
        if not gsum:
            continue
        for k_, v in list(gsum.items()):
            if v is not None:
                v.div_(cnt)
        raw_norm = _tensor_l2_norm(gsum)
        stratum_raw_norms[s_tag] = raw_norm
        if raw_norm > 1e-12:
            bf16_mean = {k_: (v.to(torch.bfloat16) if v is not None else None) for k_, v in gsum.items()}
            mf_tmp = rd / f".mean__{s_tag}.tmp"
            mf_dst = rd / f"mean__{s_tag}.pt"
            torch.save(bf16_mean, mf_tmp)
            os.replace(mf_tmp, mf_dst)
            mean_files.append(mf_dst)
            del bf16_mean
        del gsum
        pygc.collect()

    # Pass 2: rescale each active stratum's mean gradient to equal L2 mass and accumulate into total_grad.
    active_strata = [s for s, nrm in stratum_raw_norms.items() if nrm > 1e-12]
    total_grad: dict[str, torch.Tensor] = {}
    if active_strata:
        ref_norm = sum(stratum_raw_norms[s] for s in active_strata) / len(active_strata)
        weight_inv = 1.0 / len(active_strata)
        for s_tag in active_strata:
            scale = weight_inv * (ref_norm / max(stratum_raw_norms[s_tag], 1e-12))
            mf_dst = rd / f"mean__{s_tag}.pt"
            md = torch.load(mf_dst, map_location="cpu", weights_only=True)
            for k_, v in md.items():
                if v is not None:
                    scaled = v.float() * scale
                    total_grad[k_] = scaled if k_ not in total_grad else total_grad[k_] + scaled
            del md
            mf_dst.unlink(missing_ok=True)
        pygc.collect()

    with torch.no_grad():
        for name, p in pol.params.items():
            g = total_grad.get(name)
            p.grad = None if g is None else g.to(p.device, p.dtype)
    del total_grad
    pygc.collect()
    torch.cuda.empty_cache()

    gn = float(torch.nn.utils.clip_grad_norm_(list(pol.params.values()), float(gc.get("max_grad_norm", 0.5))))
    if active_strata:
        opt.step()
    opt.zero_grad(set_to_none=True)

    for f in meta_files + mean_files:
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
    kls_prompt = [float(p.get("mean_kl", 0.0)) for p in all_p if p.get("active")]
    robots_this_round = sorted({p.get("robot", "unknown") for p in all_p})

    by_stratum: dict[str, dict[str, Any]] = {}
    for s_tag in STRATA:
        dp = [p for p in all_p if p.get("stratum") == s_tag]
        if not dp:
            continue
        drew = [x for p in dp for x in p["rewards"]]
        dps = [x for p in dp for x in p["pass"]]
        d_act = [p for p in dp if p.get("active")]
        d_kls = [float(p.get("mean_kl", 0.0)) for p in d_act]
        by_stratum[s_tag] = {
            "n_prompts": len(dp),
            "n_samples": len(drew),
            "n_active_groups": len(d_act),
            "active_ratio": round(len(d_act) / max(len(dp), 1), 4),
            "n_active_samples": stratum_counts.get(s_tag, 0),
            "pass_rate": round(sum(dps) / max(len(dps), 1), 4),
            "mean_reward": round(sum(drew) / max(len(drew), 1), 4),
            "valid_rate": round(sum(p["n_valid"] for p in dp) / max(len(drew), 1), 4),
            "mean_kl": round(sum(d_kls) / max(len(d_kls), 1), 6) if d_kls else 0.0,
            "raw_grad_norm": round(stratum_raw_norms.get(s_tag, 0.0), 5),
        }

    macro_pass = sum(d["pass_rate"] for d in by_stratum.values()) / max(len(by_stratum), 1)
    macro_rew = sum(d["mean_reward"] for d in by_stratum.values()) / max(len(by_stratum), 1)
    mean_kl = sum(kls_prompt) / max(len(kls_prompt), 1) if kls_prompt else 0.0
    active_ratio = sum(1 for p in all_p if p.get("active")) / max(len(all_p), 1)

    # Anti-collapse hard tripwire checks
    prev_logs = []
    if (root / "train_log.jsonl").exists():
        prev_logs = [json.loads(l) for l in (root / "train_log.jsonl").read_text().splitlines() if l.strip()]

    kl_halt_thresh = float(gc.get("kl_halt_thresh", 0.15))
    drop_pp_thresh = float(gc.get("stratum_drop_pp", 0.10))
    drop_consec_n = int(gc.get("stratum_drop_rounds", 2))
    halt_on_tripwire = bool(gc.get("halt_on_tripwire", True))

    alerts: list[str] = []
    should_halt = False
    if mean_kl > kl_halt_thresh:
        alerts.append(f"GLOBAL_KL_DRIFT: mean_kl={mean_kl:.4f} > {kl_halt_thresh:.4f}")
        should_halt = True

    for s_tag, cur_d in by_stratum.items():
        if cur_d["mean_kl"] > kl_halt_thresh:
            alerts.append(f"STRATUM_KL_DRIFT({s_tag}): mean_kl={cur_d['mean_kl']:.4f} > {kl_halt_thresh:.4f}")
        # Reference pass rate: max of round-0 or prior rolling 3-round mean for this stratum
        hist_rates = [
            lg["by_stratum"][s_tag]["pass_rate"]
            for lg in prev_logs
            if s_tag in (lg.get("by_stratum") or {})
        ]
        if len(hist_rates) >= 3:
            # Rolling 3-round average reference after >=3 rounds so single 8-prompt draws cannot false-trigger
            ref_rate = max(
                sum(hist_rates[max(0, i - 2) : i + 1]) / len(hist_rates[max(0, i - 2) : i + 1])
                for i in range(2, len(hist_rates))
            )
            recent_with_cur = hist_rates[-(drop_consec_n - 1) :] + [cur_d["pass_rate"]] if drop_consec_n > 1 else [cur_d["pass_rate"]]
            if len(recent_with_cur) >= drop_consec_n and all(x < ref_rate - drop_pp_thresh for x in recent_with_cur):
                alerts.append(
                    f"STRATUM_DROP({s_tag}): recent={[round(x, 3) for x in recent_with_cur]} vs ref={ref_rate:.3f}"
                )
                should_halt = True

    summ = {
        "round": r,
        "nodes": used,
        "n_samples": n_total_samples,
        "n_robots_round": len(robots_this_round),
        "active_strata": active_strata,
        "active_ratio": round(active_ratio, 4),
        "grad_norm": round(gn, 5),
        "mean_kl": round(mean_kl, 6),
        "mean_reward": round(sum(rew) / max(len(rew), 1), 4),
        "pass_rate": round(sum(ps) / max(len(ps), 1), 4),
        "valid_rate": round(sum(p["n_valid"] for p in all_p) / max(len(rew), 1), 4),
        "macro_pass_rate": round(macro_pass, 4),
        "macro_mean_reward": round(macro_rew, 4),
        "composite_score": round(0.5 * macro_pass + 0.5 * macro_rew, 4),
        "by_stratum": by_stratum,
        "alerts": alerts,
        "t_gen_s": round(max((s["t_gen_s"] for s in stats), default=0.0), 1),
        "t_score_s": round(max((s["t_score_s"] for s in stats), default=0.0), 1),
        "t_train_s": round(max((s["t_train_s"] for s in stats), default=0.0), 1),
        "time": time.time(),
    }
    write_json(rd / "summary.json", summ)
    with open(root / "train_log.jsonl", "a") as f:
        f.write(json.dumps(summ) + "\n")

    if alerts:
        write_json(root / "TRIPWIRE_ALERT.json", {"round": r, "alerts": alerts, "summary": summ})
        print(f"!!! TRIPWIRE ALERT at round {r}: {alerts}", flush=True)
        if should_halt and halt_on_tripwire:
            print(f"!!! HALTING GRPO at round {r} due to anti-collapse tripwire (touching STOP).", flush=True)
            (root / "STOP").touch()

    # Online best tracking BEFORE pruning: round r evaluated rounds/<r>/adapter (or init_adapter for r==0)
    best_sel_p = root / "best_selection.json"
    prev_best = json.loads(best_sel_p.read_text())["metrics"] if best_sel_p.exists() else None
    is_better = (not should_halt) and (
        prev_best is None
        or (
            (summ["composite_score"], summ["macro_pass_rate"])
            > (prev_best.get("composite_score", -1e9), prev_best.get("macro_pass_rate", -1e9))
        )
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
        f"=== ROUND {r:02d} DONE | pass={summ['pass_rate']:.3f} macro_pass={macro_pass:.3f} "
        f"rew={summ['mean_reward']:.3f} valid={summ['valid_rate']:.3f} act={active_ratio:.2f} "
        f"kl={summ['mean_kl']:.4f} gn={gn:.3f} robots={len(robots_this_round)} | "
        + " ".join(
            f"{s}:{v['pass_rate']:.2f}/{v['mean_reward']:.2f}(a={v['active_ratio']:.2f},kl={v['mean_kl']:.3f})"
            for s, v in by_stratum.items()
        )
        + f" | gen={summ['t_gen_s']}s score={summ['t_score_s']}s tr={summ['t_train_s']}s ===",
        flush=True,
    )

    keep_every = int(gc.get("keep_every", 4))
    for d in (root / "rounds").glob("*"):
        if not d.name.isdigit():
            continue
        ri = int(d.name)
        if ri <= r:
            for f in (
                list(d.glob("grad_*.pt"))
                + list(d.glob("grad_*.done.json"))
                + list(d.glob("mean__*.pt"))
                + ([d / "opt.pt"] if (d / "opt.pt").exists() else [])
            ):
                f.unlink(missing_ok=True)
            if (ri % keep_every != 0) and (d / "adapter").exists():
                shutil.rmtree(d / "adapter")


def finish(root: Path, r: int, init_adapter: str) -> None:
    src_final = root / "rounds" / f"{r:04d}" / "adapter"
    if src_final.exists() and not (root / "final").exists():
        shutil.copytree(src_final, root / "final")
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
    pol = KLPolicy(cfg, gc["init_adapter"], kl_beta=float(gc.get("kl_beta", 0.04)))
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
        if mine and not (rd / f"grad_{k}.done.json").exists():
            run_round(pol, cfg, rd, r, k, [recs[t] for t in mine], score_dirs)
        elif not mine and not (rd / f"grad_{k}.done.json").exists():
            write_json(
                rd / f"stats_{k}.json",
                {
                    "node": k,
                    "t_gen_s": 0.0,
                    "t_score_s": 0.0,
                    "t_train_s": 0.0,
                    "n_backward": 0,
                    "mean_kl": 0.0,
                    "prompts": [],
                    "peak_gib": 0.0,
                },
            )
            write_json(rd / f"grad_{k}.done.json", {"n": 0, "strata": {}})
        if k == 0:
            step_round(pol, opt, cfg, root, r, n_nodes)
        else:
            wait_for(lambda: latest_round(root) > r or (root / "DONE").exists() or (root / "STOP").exists(), poll_s=5)
    hb.stop()


def main() -> None:
    if os.environ.get("VLCV6_TRACE"):
        faulthandler.dump_traceback_later(
            int(os.environ["VLCV6_TRACE"]),
            repeat=True,
            file=open(os.environ.get("VLCV6_TRACE_FILE", "/dev/stderr"), "a"),
        )
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    policy_node(cfg, int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()

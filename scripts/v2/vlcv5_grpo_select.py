#!/usr/bin/env python3
"""Fixed-seed apples-to-apples checkpoint comparison for VLC-v5 Multi-Domain GRPO.

Evaluates SFT5 (R0) and candidate GRPO checkpoints (e.g., R6, R12) on the EXACT same
balanced 32-prompt train-only batch (8 BARN + 8 CommonRoad + 8 Meta-World MT40 + 8 RoboLab)
from the audited zero-leakage prompts.jsonl pool using the live 4-domain physics score workers.

For each prompt, generates:
  - 1 deterministic greedy rollout (temperature=0.0)
  - N_SAMPLED stochastic rollouts (temperature=0.85, identical per-prompt seed across checkpoints)
giving both zero-variance greedy pass/reward and pass@K / sampled pass/reward on all 4 domains.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# Import shared utilities from vlcv5_grpo_train.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlcv5_grpo_train import (
    DOMAINS,
    KLPolicy,
    plan_balanced_round,
    recover_stale,
    stem,
    wait_for,
    write_json,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_adapter_integrity(adapter_dir: Path, ref_adapter_dir: Path | None = None) -> dict[str, Any]:
    from safetensors.torch import load_file
    import torch

    cfg_p = adapter_dir / "adapter_config.json"
    wt_p = adapter_dir / "adapter_model.safetensors"
    cfg = json.loads(cfg_p.read_text())
    sd = load_file(str(wt_p))
    n_visual = sum(1 for k in sd if "visual" in k or "vision" in k)
    n_nan = sum(int(torch.isnan(v).sum().item()) for v in sd.values())
    n_inf = sum(int(torch.isinf(v).sum().item()) for v in sd.values())
    total_params = sum(int(v.numel()) for v in sd.values())
    l2_norm = float(sum(float(v.float().pow(2).sum().item()) for v in sd.values()) ** 0.5)
    diff_l2 = None
    if ref_adapter_dir is not None and (ref_adapter_dir / "adapter_model.safetensors").exists():
        ref_sd = load_file(str(ref_adapter_dir / "adapter_model.safetensors"))
        diff_sq = 0.0
        for k, v in sd.items():
            if k in ref_sd:
                diff_sq += float((v.float() - ref_sd[k].float()).pow(2).sum().item())
        diff_l2 = round(diff_sq ** 0.5, 6)
    # Deterministic directory hash over adapter_config.json + adapter_model.safetensors
    dir_h = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        p = adapter_dir / name
        dir_h.update(name.encode("utf-8") + b"\0" + sha256_file(p).encode("utf-8") + b"\n")
    return {
        "adapter_dir": str(adapter_dir),
        "r": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "n_tensors": len(sd),
        "total_params": total_params,
        "n_visual_tensors": n_visual,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "l2_norm": round(l2_norm, 6),
        "l2_diff_vs_sft5": diff_l2,
        "adapter_safetensors_sha256": sha256_file(wt_p),
        "adapter_config_sha256": sha256_file(cfg_p),
        "adapter_dir_sha256": dir_h.hexdigest(),
    }


def eval_checkpoint(
    pol: KLPolicy,
    cfg: dict,
    out_root: Path,
    ci: int,
    label: str,
    adapter_path: str,
    plan: list[str],
    recs: dict[str, dict],
    k: int,
    n_nodes: int,
    n_sampled: int,
    temperature: float,
    seed: int,
    sd: dict[str, Path],
) -> None:
    import torch
    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program, split_output
    from spec2mpc.program import validate

    gc = cfg["grpo"]
    cdir = out_root / "ckpts" / label
    (cdir / "gen").mkdir(parents=True, exist_ok=True)
    node_out = cdir / f"node_{k}.json"
    if node_out.exists():
        print(f"[select node {k} {label}] cached, skipping", flush=True)
        return

    pol.load_adapter(adapter_path)
    mine = [recs[t] for t in plan[k::n_nodes]]
    prompt_kw = cfg.get("prompt", {})
    max_new = int(gc["max_new_tokens"])
    invalid_rew = float(gc["invalid_reward"])
    G_total = 1 + n_sampled

    t0 = time.time()
    for rec in mine:
        gfile = cdir / "gen" / f"{stem(rec['task_id'])}.json"
        if gfile.exists():
            continue
        pids = pol.prompt_ids(rec, prompt_kw)
        p_idx = plan.index(rec["task_id"])
        p_seed = seed * 1009 + p_idx * 37
        # 1 deterministic greedy rollout + n_sampled stochastic rollouts with identical seed across checkpoints
        greedy_c = pol.generate([pids], 1, max_new, 0.0, seed=p_seed)[0]
        samp_c = (
            pol.generate([pids], n_sampled, max_new, temperature, seed=p_seed + 10000)[0]
            if n_sampled > 0
            else []
        )
        all_c = greedy_c + samp_c
        robot, scene = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
        items = []
        for idx_c, c in enumerate(all_c):
            p = parse_program(split_output(pol.text(c)).text)
            ok = p is not None and not validate(p, robot, scene)
            items.append({"is_greedy": idx_c == 0, "tokens": len(c), "program": p.to_json() if ok else None})
        write_json(gfile, {"task_id": rec["task_id"], "domain": rec["domain"], "items": items})
    t_gen = time.time() - t0
    print(f"[select node {k} {label}] generated {len(mine)}x{G_total} in {t_gen:.1f}s", flush=True)

    # Queue valid programs to the unified score workers
    names: dict[str, str] = {}
    for rec in mine:
        g = json.loads((cdir / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        name = f"s{ci:02d}__{rec['domain']}__{stem(rec['task_id'])}.json"
        names[rec["task_id"]] = name
        progs = [it["program"] for it in g["items"] if it["program"] is not None]
        if progs and not (sd["done"] / name).exists() and not any(sd["running"].glob(f"{name}@*")):
            payload = {
                "round": 9000 + ci,
                "domain": rec["domain"],
                "task_id": rec["task_id"],
                "card_path": rec.get("card_path"),
                "barn_world": rec.get("barn_world"),
                "barn_ot_s": rec.get("barn_ot_s"),
                "floor_m": rec.get("floor_m", 0.04),
                "cr_bench": rec.get("cr_bench"),
                "mw_env_name": rec.get("mw_env_name"),
                "mw_seed": rec.get("mw_seed", 0),
                "scene": rec["scene"],
                "seed": 0,  # fixed eval seed across all checkpoints
                "programs": progs,
            }
            write_json(sd["pending"] / name, payload)

    t1 = time.time()
    need = [
        names[t]
        for t in names
        if any(it["program"] for it in json.loads((cdir / "gen" / f"{stem(t)}.json").read_text())["items"])
    ]
    while not all((sd["done"] / n).exists() for n in need):
        recover_stale(sd["pending"], sd["running"])
        time.sleep(5)
    t_score = time.time() - t1
    print(f"[select node {k} {label}] scored {len(need)} groups in {t_score:.1f}s", flush=True)

    rows = []
    for rec in mine:
        g = json.loads((cdir / "gen" / f"{stem(rec['task_id'])}.json").read_text())
        done = sd["done"] / names[rec["task_id"]]
        res = json.loads(done.read_text())["results"] if done.exists() else []
        it_res = iter(res)
        rewards, passes, valids = [], [], []
        for it in g["items"]:
            if it["program"] is None:
                rewards.append(invalid_rew)
                passes.append(False)
                valids.append(False)
            else:
                x = next(it_res)
                rewards.append(float(x["reward"]))
                passes.append(bool(x["pass"]))
                valids.append(True)
        rows.append(
            {
                "task_id": rec["task_id"],
                "domain": rec["domain"],
                "family": rec["family"],
                "greedy_pass": passes[0],
                "greedy_reward": rewards[0],
                "greedy_valid": valids[0],
                "sampled_passes": passes[1:],
                "sampled_rewards": rewards[1:],
                "sampled_valids": valids[1:],
                "pass_at_k": any(passes),
                "rewards": rewards,
                "passes": passes,
                "valids": valids,
            }
        )
    torch.cuda.empty_cache()
    write_json(node_out, {"node": k, "label": label, "t_gen_s": round(t_gen, 1), "t_score_s": round(t_score, 1), "prompts": rows})


def summarize_checkpoint(label: str, adapter_path: str, prompts: list[dict]) -> dict[str, Any]:
    def _agg(ps: list[dict]) -> dict[str, Any]:
        n_p = len(ps)
        all_pass = [x for p in ps for x in p["passes"]]
        all_rew = [x for p in ps for x in p["rewards"]]
        all_val = [x for p in ps for x in p["valids"]]
        g_pass = [p["greedy_pass"] for p in ps]
        g_rew = [p["greedy_reward"] for p in ps]
        s_pass = [x for p in ps for x in p["sampled_passes"]]
        s_rew = [x for p in ps for x in p["sampled_rewards"]]
        pak = [p["pass_at_k"] for p in ps]
        return {
            "n_prompts": n_p,
            "n_rollouts": len(all_pass),
            "all_pass_rate": round(sum(all_pass) / max(len(all_pass), 1), 4),
            "all_mean_reward": round(sum(all_rew) / max(len(all_rew), 1), 4),
            "valid_rate": round(sum(all_val) / max(len(all_val), 1), 4),
            "greedy_pass_rate": round(sum(g_pass) / max(n_p, 1), 4),
            "greedy_mean_reward": round(sum(g_rew) / max(n_p, 1), 4),
            "sampled_pass_rate": round(sum(s_pass) / max(len(s_pass), 1), 4),
            "sampled_mean_reward": round(sum(s_rew) / max(len(s_rew), 1), 4),
            "pass_at_k": round(sum(pak) / max(n_p, 1), 4),
        }

    overall = _agg(prompts)
    by_dom = {}
    for dom in DOMAINS:
        dp = [p for p in prompts if p["domain"] == dom]
        if dp:
            by_dom[dom] = _agg(dp)
    macro_all_pass = sum(d["all_pass_rate"] for d in by_dom.values()) / max(len(by_dom), 1)
    macro_all_rew = sum(d["all_mean_reward"] for d in by_dom.values()) / max(len(by_dom), 1)
    macro_g_pass = sum(d["greedy_pass_rate"] for d in by_dom.values()) / max(len(by_dom), 1)
    macro_g_rew = sum(d["greedy_mean_reward"] for d in by_dom.values()) / max(len(by_dom), 1)
    macro_pak = sum(d["pass_at_k"] for d in by_dom.values()) / max(len(by_dom), 1)
    return {
        "label": label,
        "adapter_path": adapter_path,
        **overall,
        "macro_all_pass_rate": round(macro_all_pass, 4),
        "macro_all_mean_reward": round(macro_all_rew, 4),
        "composite_score": round(0.5 * macro_all_pass + 0.5 * macro_all_rew, 4),
        "macro_greedy_pass_rate": round(macro_g_pass, 4),
        "macro_greedy_mean_reward": round(macro_g_rew, 4),
        "greedy_composite_score": round(0.5 * macro_g_pass + 0.5 * macro_g_rew, 4),
        "macro_pass_at_k": round(macro_pak, 4),
        "by_domain": by_dom,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--node", type=int, required=True)
    ap.add_argument("--n-nodes", type=int, required=True)
    ap.add_argument("--ckpts", nargs="+", required=True, help="label=path pairs (e.g., r0_sft5=/path r06=/path r12=/path)")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--n-sampled", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from spec2mpc.executor.sft import read_jsonl

    cfg = yaml.safe_load(Path(args.cfg).read_text())
    gc = cfg["grpo"]
    out_root = Path(args.out)
    sd = {s: out_root / "score" / s for s in ("pending", "running", "done")}
    for d in sd.values():
        d.mkdir(parents=True, exist_ok=True)

    ckpts: list[tuple[str, str]] = []
    for item in args.ckpts:
        lbl, pth = item.split("=", 1)
        assert Path(pth).exists(), f"Missing adapter path for {lbl}: {pth}"
        ckpts.append((lbl, pth))

    recs = {r["task_id"]: r for r in read_jsonl(gc["prompts"])}
    plan_path = out_root / "plan.json"
    if args.node == 0 and not plan_path.exists():
        plan = plan_balanced_round(recs, r=999, n_prompts=args.n_prompts, seed=args.seed)
        write_json(
            plan_path,
            {
                "seed": args.seed,
                "n_prompts": len(plan),
                "n_sampled": args.n_sampled,
                "temperature": args.temperature,
                "prompts_file": str(gc["prompts"]),
                "prompts_sha256": sha256_file(Path(gc["prompts"])),
                "task_ids": plan,
            },
        )
    wait_for(lambda: plan_path.exists(), poll_s=2)
    plan = json.loads(plan_path.read_text())["task_ids"]

    pol = KLPolicy(cfg, ckpts[0][1], kl_beta=0.0)
    # Ensure all LoRA parameters live on CUDA (GB10 gpu_via_ram)
    for p in pol.model.parameters():
        if p.device.type != "cuda":
            p.data = p.data.clone().to("cuda")

    for ci, (label, adapter_path) in enumerate(ckpts):
        eval_checkpoint(
            pol, cfg, out_root, ci, label, adapter_path, plan, recs,
            args.node, args.n_nodes, args.n_sampled, args.temperature, args.seed, sd,
        )

    if args.node == 0:
        results = {}
        for label, adapter_path in ckpts:
            cdir = out_root / "ckpts" / label
            wait_for(lambda cdir=cdir: all((cdir / f"node_{j}.json").exists() for j in range(args.n_nodes)), poll_s=5)
            prompts = []
            for j in range(args.n_nodes):
                prompts.extend(json.loads((cdir / f"node_{j}.json").read_text())["prompts"])
            results[label] = summarize_checkpoint(label, adapter_path, prompts)

        # Pick strongest GRPO candidate (exclude r0_sft5 unless all GRPO candidates are missing)
        grpo_labels = [lbl for lbl, _ in ckpts if not lbl.startswith("r0")]
        cand_labels = grpo_labels or [lbl for lbl, _ in ckpts]
        best_label = max(
            cand_labels,
            key=lambda l: (
                results[l]["composite_score"],
                results[l]["greedy_composite_score"],
                results[l]["macro_all_pass_rate"],
            ),
        )
        sft5_path = Path(gc["init_adapter"])
        integrity = {
            lbl: verify_adapter_integrity(Path(pth), None if lbl.startswith("r0") else sft5_path)
            for lbl, pth in ckpts
        }
        report = {
            "seed": args.seed,
            "n_prompts": len(plan),
            "n_rollouts_per_prompt": 1 + args.n_sampled,
            "temperature": args.temperature,
            "prompts_sha256": json.loads(plan_path.read_text())["prompts_sha256"],
            "selected_grpo_label": best_label,
            "selected_grpo_path": results[best_label]["adapter_path"],
            "checkpoints": results,
            "integrity": integrity,
            "time": time.time(),
        }
        write_json(out_root / "comparison.json", report)
        print("=== FIXED-BATCH APPLES-TO-APPLES CHECKPOINT COMPARISON ===", flush=True)
        for lbl, _ in ckpts:
            r = results[lbl]
            dom_s = " ".join(f"{d}:{v['all_pass_rate']:.2f}(g:{v['greedy_pass_rate']:.2f})" for d, v in r["by_domain"].items())
            print(
                f"  {lbl:10s} | comp={r['composite_score']:.4f} g_comp={r['greedy_composite_score']:.4f} "
                f"| all_pass={r['all_pass_rate']:.3f} g_pass={r['greedy_pass_rate']:.3f} p@4={r['pass_at_k']:.3f} "
                f"rew={r['all_mean_reward']:.3f} val={r['valid_rate']:.3f} | {dom_s}",
                flush=True,
            )
        print(f"SELECTED GRPO BEST: {best_label} -> {results[best_label]['adapter_path']}", flush=True)
        (out_root / "DONE").touch()
    else:
        wait_for(lambda: (out_root / "DONE").exists() or (out_root / "STOP").exists(), poll_s=5)


if __name__ == "__main__":
    main()

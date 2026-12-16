"""Unified Slot-2 Parallel Guardrail & Full Final Evaluator for VLC-v6 (Scholar `-p spark-interactive -N 2`).

Runs inside ONE Slurm job on `-p spark-interactive -N 2` (Slot 2 while GRPO trains in Slot 1):
  1. `--mode guardrail` (every keep_every=4 rounds, or `--watch` daemon):
       - Spot Panel B (32 tasks under `code_head_spotfix`, greedy N=1 + adaptive N=8 R=0)
       - Fixed 64-prompt held-out stratified val batch (8/stratum across all 7 families & 3 benchmarks)
         including exact K3 KL vs `sft5_warm/final`.
       - Alerts immediately if Spot Panel B adaptive R=0 < 85% or val mean_kl > 0.15!
  2. `--mode final` (best checkpoint across ALL 8 evaluation suites):
       - BARN (50 unseen worlds / 80 episodes, floor_m=0.04)
       - CommonRoad (32 unseen scenarios, cr_physics_upgrade)
       - Meta-World MT10 (10 tasks x 5 eval seeds = 50 episodes, mw_arm_site)
       - Spot Panel B (32 tasks, code_head_spotfix)
       - Spot BARN (30 worlds, code_head_spotfix)
       - Omni BARN (40 worlds, code_head_spotfix)
       - UR5e RoboSuite (30 episodes: generation on GB10; physics via `--suite ur5e_cpu` in venv_rs)
       - Held-out In-Domain Stratified Cards (64-prompt val + optional extra held-out JSONL)

Usage (via srun --ntasks=2 --ntasks-per-node=1):
  python scripts/v2/vlcv6_parallel_eval.py --mode guardrail --watch --grpo-root ... --out ...
  python scripts/v2/vlcv6_parallel_eval.py --mode guardrail --adapter ... --tag r04 --out ...
  python scripts/v2/vlcv6_parallel_eval.py --mode final --adapter ... --out ...
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(os.environ.get("SPEC2MPC_ROOT", Path(__file__).resolve().parent.parent.parent))
L_BASE = Path(os.environ.get("LANGUAGESPEC_ROOT", "/scratch/scholar/manors/languagespec"))
V6_BASE = L_BASE / "vlc_v6"
UNSEEN_U = L_BASE / "benchmarks" / "unseen"
HFIX_DIR = UNSEEN_U / "v5_spot_hierfix"
CODE_SPOTFIX = UNSEEN_U / "code_head_spotfix"
BARN_DIR = L_BASE / "benchmarks" / "barn"
CR_DIR = L_BASE / "benchmarks" / "commonroad"
OV_DIR = L_BASE / "overnight"
MW_DIR = L_BASE / "benchmarks" / "metaworld"

ARM_PY = str(L_BASE / "arm" / "python")
RAW_PY311 = str(L_BASE / "arm" / "py" / "cpython-3.11.15-linux-aarch64-gnu" / "bin" / "python3.11")
MW_ARM_SITE = str(L_BASE / "vlc_v5" / "grpo" / "mw_arm_site")

if "TASKGEN_ROBOTS_OPS" not in os.environ and (V6_BASE / "robots" / "mjcf").is_dir():
    os.environ["TASKGEN_ROBOTS_OPS"] = str(V6_BASE / "robots")

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_gn_spec = importlib.util.spec_from_file_location("grpo_nodes", ROOT / "spec2mpc" / "executor" / "grpo_nodes.py")
_gn = importlib.util.module_from_spec(_gn_spec)
_gn_spec.loader.exec_module(_gn)
wait_for = _gn.wait_for
write_json = _gn.write_json
from vlcv6_grpo_score import STRATA, ensure_v6_registered  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)


def _node_info(args: argparse.Namespace) -> tuple[int, int]:
    k = args.node if args.node is not None else int(os.environ.get("SLURM_NODEID", os.environ.get("SLURM_PROCID", 0)))
    n = args.n_nodes if args.n_nodes is not None else int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
    return k, max(1, n)


def _barrier(barrier_dir: Path, tag: str, k: int, n_nodes: int) -> None:
    barrier_dir.mkdir(parents=True, exist_ok=True)
    (barrier_dir / f"{tag}.node{k}").touch()
    wait_for(lambda: all((barrier_dir / f"{tag}.node{j}").exists() for j in range(n_nodes)), poll_s=2.0)


def _extract_program(txt: str, robot: Any, scene: Any) -> tuple[dict | None, str | None]:
    from spec2mpc.core import Program
    from spec2mpc.executor.decode import parse_program, split_output
    from spec2mpc.program import validate

    s = split_output(txt).text
    prog = None
    err = None
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            d = json.loads(s[i : j + 1])
            if isinstance(d, dict) and d.get("stages"):
                prog = Program.from_json(d)
        except Exception as e:
            err = str(e)
    if prog is None:
        try:
            prog = parse_program(s)
        except Exception as e:
            err = str(e)
    if prog is None:
        return None, err or "parse_failed"
    ve = validate(prog, robot, scene)
    if ve:
        return None, f"validate_failed: {ve}"
    return prog.to_json(), None


def _prompt_ids_from_messages(tok: Any, messages: list[dict]) -> list[int]:
    flat = []
    for m in messages:
        c = m["content"]
        txt = c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        lines = []
        for ln in txt.splitlines():
            if ln.startswith("- obstacles:<i>") and len(ln) > 2400:
                lines.append(ln[:2400] + " ...[remaining obstacle coordinates omitted]...")
            else:
                lines.append(ln)
        flat.append({"role": m["role"], "content": "\n".join(lines)})
    text = tok.apply_chat_template(flat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def _run_subproc(cmd: list[str], env_extra: dict[str, str], cwd: Path | None = None) -> None:
    env = os.environ.copy()
    env.update(env_extra)
    print(f"[eval_subproc] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=str(cwd) if cwd else None, check=True)


# ---------------------------------------------------------------------------
# 1. Spot Panel B / Spot BARN / Omni BARN (under code_head_spotfix)
# ---------------------------------------------------------------------------

def _generate_unseen_suite(
    pol: Any,
    suite_name: str,
    out_dir: Path,
    adapter_path: str,
    adapter_sha: str,
    k: int,
    n_nodes: int,
    max_new: int = 1024,
    n_sampled: int = 8,
    temp: float = 0.6,
) -> None:
    from spec2mpc.core import from_jsonable

    rs_cache = json.loads((HFIX_DIR / "unseen_rs_cache.json").read_text())
    if suite_name == "spot_pivot":
        tasks = json.loads((UNSEEN_U / "spot_pivot_suite.json").read_text())["spot_pivot"]
    else:
        tasks = json.loads((UNSEEN_U / "unseen_barn_suite.json").read_text())[suite_name]

    mine = tasks[k::n_nodes]
    g_path = out_dir / f"gen_{suite_name}_greedy_sh{k}.jsonl"
    n_path = out_dir / f"gen_{suite_name}_n8_sh{k}.jsonl"
    if g_path.exists() and n_path.exists():
        return

    g_rows, n_rows = [], []
    for t in mine:
        key = t["key"]
        rs = rs_cache[key]
        rb, sc = from_jsonable(rs["robot"]), from_jsonable(rs["scene"])
        pids = _prompt_ids_from_messages(pol.tok, t["scene_compact_messages"])
        # Greedy N=1
        gc = pol.generate([pids], 1, max_new, 0.0, seed=0)[0][0]
        g_prog, g_err = _extract_program(pol.text(gc), rb, sc)
        g_rows.append({
            "key": key,
            "suite_tag": suite_name,
            "robot_name": t["robot_name"],
            "adapter_path": adapter_path,
            "adapter_sha256": adapter_sha,
            "valid": g_prog is not None,
            "error": g_err,
            "program": g_prog,
            "ids": gc,
            "prompt_tokens": len(pids),
            "completion_tokens": len(gc),
        })
        # Sampled N=8
        sc_list = pol.generate([pids], n_sampled, max_new, temp, seed=42)[0]
        samples = []
        tot_ct = 0
        for c in sc_list:
            tot_ct += len(c)
            p, err = _extract_program(pol.text(c), rb, sc)
            samples.append({"valid": p is not None, "error": err, "program": p})
        n_rows.append({
            "key": key,
            "suite_tag": suite_name,
            "robot_name": t["robot_name"],
            "adapter_path": adapter_path,
            "adapter_sha256": adapter_sha,
            "temperature": temp,
            "samples": samples,
            "prompt_tokens": len(pids),
            "total_completion_tokens": tot_ct,
        })

    _write_jsonl(g_path, g_rows)
    _write_jsonl(n_path, n_rows)


def _spot_init_worker() -> None:
    """Ensure spawned child workers set unseen env vars and import spec2mpc from code_head_spotfix first."""
    os.environ["UNSEEN_L"] = str(L_BASE)
    os.environ["UNSEEN_U"] = str(UNSEEN_U)
    os.environ["LANGUAGESPEC_ASSETS"] = str(L_BASE / "assets")
    os.environ["MENAGERIE_PATH"] = str(L_BASE / "assets/mujoco_menagerie")
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for p in (str(UNSEEN_U), str(HFIX_DIR), str(CODE_SPOTFIX)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _spot_pivot_worker(job: tuple[Any, ...]) -> dict:
    import eval_spot_pivot as mod

    t, p, sd, is_dr, m = job
    return mod.run_program_spot_pivot(t, p, sd, is_dr, m)


def _spot_barn_worker(job: tuple[Any, ...]) -> dict:
    import eval_barn_unseen as mod

    t, p, sd, is_dr, m = job
    return mod.run_program_one(t, p, sd, is_dr, m, save_traj=False)


def _eval_spot_worker_script(suite_name: str, out_dir: Path, adapter_path: str, adapter_sha: str, workers: int, shard: str) -> None:
    """Runs inside $L/arm/python with PYTHONPATH=code_head_spotfix:v5_spot_hierfix:unseen."""
    sh_i, sh_n = (int(x) for x in shard.split("/"))
    _spot_init_worker()

    import spec2mpc  # noqa: E402
    assert "code_head_spotfix" in spec2mpc.__file__, f"WRONG spec2mpc: {spec2mpc.__file__}"
    from spec2mpc.search.pgov import aggregate_dr_rollouts, is_confident_pass, select_unified_candidate

    if suite_name == "spot_pivot":
        import eval_spot_pivot as mod
        tasks = json.loads((UNSEEN_U / "spot_pivot_suite.json").read_text())["spot_pivot"]
        run_fn = _spot_pivot_worker
        is_clean_fn = mod.is_dryrun_clean
    else:
        import eval_barn_unseen as mod
        tasks = json.loads((UNSEEN_U / "unseen_barn_suite.json").read_text())[suite_name]
        run_fn = _spot_barn_worker
        is_clean_fn = mod.is_dryrun_clean

    g_map = {r["key"]: r["program"] for r in _load_jsonl(out_dir / f"gen_{suite_name}_greedy.jsonl")}
    n8_map = {r["key"]: r["samples"] for r in _load_jsonl(out_dir / f"gen_{suite_name}_n8.jsonl")}
    my_tasks = tasks[sh_i::sh_n]

    # 1. Greedy eval
    g_jobs = [(t, g_map.get(t["key"]), 0, False, "vlcv6_greedy") for t in my_tasks]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, initializer=_spot_init_worker, mp_context=mp_ctx) as ex:
        g_rows = list(ex.map(run_fn, g_jobs))
    for r in g_rows:
        r["program"] = g_map.get(r["key"])
        r["adapter_path"] = adapter_path
        r["adapter_sha256"] = adapter_sha
    g_by_k = {r["key"]: r for r in g_rows}

    # 2. Adaptive N=8 PGoV R=0 (s_plan=[100,101] -> s_eval=0)
    dr_g_jobs = [(t, g_map.get(t["key"]), sd, True, "dr_g") for t in my_tasks for sd in t["s_plan"]]
    with ProcessPoolExecutor(max_workers=workers, initializer=_spot_init_worker, mp_context=mp_ctx) as ex:
        dr_g_rows = list(ex.map(run_fn, dr_g_jobs))
    dr_g_by_k: dict[str, dict[int, dict]] = {}
    for r in dr_g_rows:
        dr_g_by_k.setdefault(r["key"], {})[r["seed"]] = r.get("pgov", {"empty": True})

    ee_keys = {
        t["key"]
        for t in my_tasks
        if len(dr_g_by_k.get(t["key"], {})) == 2
        and all(is_clean_fn(dr_g_by_k[t["key"]][sd]) for sd in t["s_plan"])
    }
    need_pgov = [t for t in my_tasks if t["key"] not in ee_keys]

    dr_n8_jobs, uniq_cands = [], {}
    for t in need_pgov:
        k_ = t["key"]
        counts: dict[str, tuple[dict, int]] = {}
        for s in n8_map.get(k_, []):
            if not s.get("valid") or not s.get("program"):
                continue
            h = hashlib.md5(json.dumps(s["program"], sort_keys=True).encode()).hexdigest()[:12]
            counts[h] = (s["program"], counts[h][1] + 1) if h in counts else (s["program"], 1)
        uniq_cands[k_] = [(h, p, c) for h, (p, c) in counts.items()]
        for h, p, _c in uniq_cands[k_]:
            for sd in t["s_plan"]:
                dr_n8_jobs.append((t, p, sd, True, f"dr_n8:{h}"))

    dr_n8_rows = []
    if dr_n8_jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_spot_init_worker, mp_context=mp_ctx) as ex:
            dr_n8_rows = list(ex.map(run_fn, dr_n8_jobs))
    dr_n8_map: dict[tuple[str, str], list[dict]] = {}
    for job, r in zip(dr_n8_jobs, dr_n8_rows):
        h = job[4].split(":", 1)[1]
        dr_n8_map.setdefault((r["key"], h), []).append(r.get("pgov", {"empty": True}))

    selected, repair_needed = {}, []
    for t in my_tasks:
        k_ = t["key"]
        if k_ in ee_keys:
            selected[k_] = {"stage": "early_exit_n1", "early_exit": True, "program": g_map.get(k_), "clean": True}
            continue
        cands_pgov, prog_by_cid = [], {}
        g_runs = [dr_g_by_k.get(k_, {}).get(sd, {"empty": True}) for sd in t["s_plan"]]
        g_agg = aggregate_dr_rollouts(g_runs, floor_m=t["floor_m"])
        g_agg["cid"], g_agg["sample_count"] = "C0", 1
        cands_pgov.append(g_agg)
        prog_by_cid["C0"] = (g_map.get(k_), g_runs)
        for idx_c, (h, p, cnt) in enumerate(uniq_cands.get(k_, []), 1):
            runs = dr_n8_map.get((k_, h), [{"empty": True}])
            agg = aggregate_dr_rollouts(runs, floor_m=t["floor_m"])
            cid = f"C{idx_c}"
            agg["cid"], agg["sample_count"] = cid, cnt
            cands_pgov.append(agg)
            prog_by_cid[cid] = (p, runs)
        best_c = select_unified_candidate(cands_pgov, command=t["command"], family=t["family"])
        best_cid = best_c["cid"] if best_c else "C0"
        best_p, best_runs = prog_by_cid[best_cid]
        clean = bool(
            best_c is not None
            and is_confident_pass(best_c, command=t["command"], floor_m=t["floor_m"], family=t["family"])
        ) or (len(best_runs) == 2 and all(is_clean_fn(r) for r in best_runs))
        selected[k_] = {"stage": "pgov_n8", "early_exit": False, "program": best_p, "clean": clean}
        if not clean:
            repair_needed.append({
                "key": k_,
                "robot_name": t["robot_name"],
                "style": t["style"],
                "command": t["command"],
                "floor_m": t["floor_m"],
                "best_program": best_p,
                "dryrun_telemetry": best_runs,
                "scene_compact_messages": t["scene_compact_messages"],
            })

    ev_jobs = [
        (t, selected[t["key"]]["program"], 0, False, "vlcv6_adaptive_r0")
        for t in my_tasks
        if not selected[t["key"]]["early_exit"]
    ]
    ev_by_k = {}
    if ev_jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_spot_init_worker, mp_context=mp_ctx) as ex:
            for r in ex.map(run_fn, ev_jobs):
                ev_by_k[r["key"]] = r

    r0_rows = []
    for t in my_tasks:
        k_ = t["key"]
        s = selected[k_]
        r = dict(g_by_k[k_]) if s["early_exit"] else dict(ev_by_k[k_])
        r["method"] = "vlcv6_adaptive_r0"
        r["adapter_path"] = adapter_path
        r["adapter_sha256"] = adapter_sha
        r["early_exit"] = s["early_exit"]
        r["selection_stage"] = s["stage"]
        r["clean_on_plan"] = s["clean"]
        r["program"] = s["program"]
        r0_rows.append(r)

    _write_jsonl(out_dir / f"eval_{suite_name}_greedy_sh{sh_i}.jsonl", g_rows)
    _write_jsonl(out_dir / f"eval_{suite_name}_r0_sh{sh_i}.jsonl", r0_rows)
    _write_jsonl(out_dir / f"repair_{suite_name}_sh{sh_i}.jsonl", repair_needed)


# ---------------------------------------------------------------------------
# 2. Fixed 64-Prompt Held-Out Stratified Val Batch (All 8 Strata & KL Drift)
# ---------------------------------------------------------------------------

def load_or_build_val64(val_path: Path, pool_path: Path, out_path: Path, seed: int = 9999) -> Path:
    if val_path.is_file():
        return val_path
    alt = val_path.parent / "val_64.jsonl"
    if alt.is_file():
        return alt
    if out_path.is_file():
        return out_path
    rows = _load_jsonl(pool_path)
    from vlcv6_grpo_train import infer_stratum

    rng = np.random.default_rng(seed)
    by_s: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_s[infer_stratum(r)].append(r)
    picked = []
    for s in STRATA:
        pool = by_s.get(s, [])
        if not pool:
            continue
        # Take from tail indices deterministically to avoid colliding with early GRPO rounds
        idx = rng.choice(len(pool), min(8, len(pool)), replace=False)
        for i in sorted(idx):
            picked.append(pool[int(i)])
    _write_jsonl(out_path, picked)
    return out_path


def _generate_val64(
    pol: Any,
    val_rows: list[dict],
    prompt_kw: dict,
    out_dir: Path,
    k: int,
    n_nodes: int,
    max_new: int = 1536,
    compute_kl: bool = True,
) -> None:
    import torch
    from spec2mpc.core import from_jsonable
    from vlcv6_grpo_train import infer_stratum

    g_path = out_dir / f"gen_val64_sh{k}.jsonl"
    if g_path.exists():
        return
    mine = val_rows[k::n_nodes]
    out_rows = []
    for rec in mine:
        pids = pol.prompt_ids(rec, prompt_kw)
        comp = pol.generate([pids], 1, max_new, 0.0, seed=0)[0][0]
        rb, sc = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
        prog, err = _extract_program(pol.text(comp), rb, sc)
        kl_val = None
        if compute_kl and getattr(pol, "kl_beta", 0.0) > 0.0 and comp:
            with torch.no_grad():
                ids = torch.tensor([pids + comp], device="cuda")
                comp_t = torch.tensor(comp, device="cuda")[:, None]
                pol.model.set_adapter("ref")
                pol.model.eval()
                ref_logits = pol.model(input_ids=ids, logits_to_keep=len(comp) + 1, use_cache=False).logits[0, :-1].float()
                ref_lp = torch.log_softmax(ref_logits, -1).gather(-1, comp_t)[:, 0]
                pol.model.set_adapter("default")
                cur_logits = pol.model(input_ids=ids, logits_to_keep=len(comp) + 1, use_cache=False).logits[0, :-1].float()
                cur_lp = torch.log_softmax(cur_logits, -1).gather(-1, comp_t)[:, 0]
                lr_ = torch.clamp(ref_lp - cur_lp, -20.0, 20.0)
                kl_val = float((torch.exp(lr_) - lr_ - 1.0).mean().item())
                del ids, comp_t, ref_logits, cur_logits, ref_lp, cur_lp, lr_
                torch.cuda.empty_cache()
        out_rows.append({
            "task_id": rec["task_id"],
            "domain": rec["domain"],
            "stratum": infer_stratum(rec),
            "family": rec["family"],
            "valid": prog is not None,
            "error": err,
            "program": prog,
            "kl": round(kl_val, 6) if kl_val is not None else None,
            "completion_tokens": len(comp),
        })
    _write_jsonl(g_path, out_rows)


def _eval_val64_worker_script(
    val_path: Path,
    gen_path: Path,
    out_path: Path,
    domains: set[str],
    shard: str,
    workers: int,
) -> None:
    """Runs inside $L/arm/python (or mw_arm_site for metaworld) to score val64 generated programs."""
    from vlcv6_grpo_score import PROCEDURAL_STRATA, _cpu_init_worker, _mw_init_worker, ensure_v6_registered, score_group

    sh_i, sh_n = (int(x) for x in shard.split("/"))
    if domains != {"metaworld"}:
        ensure_v6_registered()
    val_map = {r["task_id"]: r for r in _load_jsonl(val_path)}
    gen_rows = [r for r in _load_jsonl(gen_path) if r["stratum"] in domains]
    mine = gen_rows[sh_i::sh_n]

    mw_pool = None
    cpu_pool = None
    mp_ctx = multiprocessing.get_context("spawn")
    if "metaworld" in domains:
        _mw_init_worker()
        mw_pool = ProcessPoolExecutor(max_workers=min(workers, 4), initializer=_mw_init_worker, mp_context=mp_ctx)
    if domains & PROCEDURAL_STRATA:
        cpu_pool = ProcessPoolExecutor(max_workers=min(workers, 8), initializer=_cpu_init_worker, mp_context=mp_ctx)

    scored = []
    try:
        for gr in mine:
            rec = val_map[gr["task_id"]]
            if not gr["valid"] or gr["program"] is None:
                scored.append({
                    "task_id": gr["task_id"],
                    "stratum": gr["stratum"],
                    "family": gr["family"],
                    "valid": False,
                    "pass": False,
                    "reward": -1.0,
                    "kl": gr.get("kl"),
                })
                continue
            g = {
                "round": 9999,
                "domain": rec["domain"],
                "stratum": gr["stratum"],
                "task_id": rec["task_id"],
                "card_path": rec.get("card_path"),
                "barn_world": rec.get("barn_world"),
                "barn_ot_s": rec.get("barn_ot_s"),
                "floor_m": rec.get("floor_m", 0.04),
                "cr_bench": rec.get("cr_bench"),
                "mw_env_name": rec.get("mw_env_name"),
                "mw_seed": rec.get("mw_seed", 0),
                "scene": rec["scene"],
                "seed": 0,
                "programs": [gr["program"]],
            }
            res = score_group(g, mw_pool=mw_pool, cpu_pool=cpu_pool, cpu_workers=min(workers, 8))[0]
            scored.append({
                "task_id": gr["task_id"],
                "stratum": gr["stratum"],
                "family": gr["family"],
                "valid": True,
                "pass": bool(res.get("pass", False)),
                "reward": float(res.get("reward", 0.0)),
                "collision": bool(res.get("collision", False)),
                "fell": bool(res.get("fell", False)),
                "kl": gr.get("kl"),
            })
    finally:
        if mw_pool is not None:
            mw_pool.shutdown(wait=True)
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True)
    _write_jsonl(out_path, scored)


# ---------------------------------------------------------------------------
# 3. Final Benchmark Generators & Evaluators (BARN 80, CR 32, MT10, UR5e 30)
# ---------------------------------------------------------------------------

def _generate_barn80(pol: Any, out_dir: Path, adapter_path: str, adapter_sha: str, k: int, n_nodes: int) -> None:
    g_path = out_dir / f"gen_barn80_greedy_sh{k}.jsonl"
    n_path = out_dir / f"gen_barn80_n8_sh{k}.jsonl"
    if g_path.exists() and n_path.exists():
        return

    prompts_p = out_dir / "barn80_prompts.jsonl"
    if k == 0 and not prompts_p.exists():
        tmp_p = out_dir / f".barn80_prompts.{os.getpid()}.tmp"
        barn_src_jsonl = BARN_DIR / "adaptive_vlc_barn_all80.jsonl"
        cmd = [
            ARM_PY,
            "-c",
            (
                f"import sys, json, os, dataclasses; sys.path.insert(0, '{ROOT}'); "
                "from spec2mpc.core import to_jsonable; "
                "from spec2mpc.tasks.sources import barn as barn_src, _nav as N; "
                f"src = [json.loads(l) for l in open('{barn_src_jsonl}') if l.strip()]; "
                "rows = [];\n"
                "for rec in src:\n"
                "    wi = int(rec['world_idx']); style = rec['style']; floor_m = float(rec.get('floor_m', 0.04));\n"
                "    sseed = 50000 + wi * 10 + {'default': 0, 'fast': 1, 'careful': 2}.get(style, 0);\n"
                "    rb = N.robot(barn_src.FAMILY, barn_src.MEMBER, sseed);\n"
                "    rb = dataclasses.replace(rb, floors={**rb.floors, 'min_clearance_m': floor_m});\n"
                "    preds, graded = barn_src._test(wi, style);\n"
                "    cmd = rec.get('command') or barn_src.STYLES[style][0];\n"
                "    card = N.card('barn', f'world_{wi}', sseed, rb, cmd, 'go_to', preds, graded, barn_src.TIME_LIMIT_S);\n"
                "    _, sc = barn_src.scene(card.public);\n"
                "    rows.append({'task_id': rec['task_id'], 'world_idx': wi, 'style': style, 'ot_s': rec['ot_s'], "
                "'floor_m': floor_m, 'command': cmd, 'robot': to_jsonable(rb), 'scene': to_jsonable(sc)});\n"
                f"open('{tmp_p}', 'w').write('\\n'.join(json.dumps(r) for r in rows) + '\\n'); "
                f"os.replace('{tmp_p}', '{prompts_p}')"
            ),
        ]
        _run_subproc(cmd, {"PYTHONPATH": str(ROOT), "JAX_PLATFORMS": "cpu"})
    wait_for(lambda: prompts_p.exists(), poll_s=2.0)

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.prompt import build_prompt, prompt_text

    mine = _load_jsonl(prompts_p)[k::n_nodes]
    g_rows, n_rows = [], []
    for rec in mine:
        rb, sc = from_jsonable(rec["robot"]), from_jsonable(rec["scene"])
        msgs = build_prompt(rec["command"], rb, sc, None, docs=True, n_examples=0, compact=True)
        msgs_flat = [{"role": m["role"], "content": prompt_text([m])} for m in msgs]
        pids = _prompt_ids_from_messages(pol.tok, msgs_flat)

        gc = pol.generate([pids], 1, 1024, 0.0, seed=0)[0][0]
        g_prog, g_err = _extract_program(pol.text(gc), rb, sc)
        g_rows.append({
            "task_id": rec["task_id"], "world_idx": int(rec["world_idx"]), "style": rec["style"],
            "ot_s": rec["ot_s"], "floor_m": float(rec["floor_m"]),
            "adapter_path": adapter_path, "adapter_sha256": adapter_sha,
            "valid": g_prog is not None, "error": g_err, "program": g_prog,
        })
        sc_list = pol.generate([pids], 8, 1024, 0.6, seed=42)[0]
        samples = []
        for c in sc_list:
            p, err = _extract_program(pol.text(c), rb, sc)
            samples.append({"valid": p is not None, "error": err, "program": p})
        n_rows.append({
            "task_id": rec["task_id"], "world_idx": int(rec["world_idx"]), "style": rec["style"],
            "ot_s": rec["ot_s"], "floor_m": float(rec["floor_m"]),
            "adapter_path": adapter_path, "adapter_sha256": adapter_sha, "samples": samples,
        })
    _write_jsonl(g_path, g_rows)
    _write_jsonl(n_path, n_rows)


def _generate_cr32(pol: Any, out_dir: Path, adapter_path: str, adapter_sha: str, k: int, n_nodes: int) -> None:
    g_path = out_dir / f"gen_cr32_sh{k}.jsonl"
    if g_path.exists():
        return

    prompts_p = out_dir / "cr32_prompts.jsonl"
    if k == 0 and not prompts_p.exists():
        tmp_p = out_dir / f".cr32_prompts.{os.getpid()}.tmp"
        cr_prompts_src = OV_DIR / "prompts_commonroad.jsonl"
        cards_dir = OV_DIR / "cards_commonroad"
        cmd = [
            ARM_PY,
            "-c",
            (
                f"import sys, json, os; from pathlib import Path; sys.path.insert(0, '{ROOT}'); "
                "from spec2mpc.core import load_json, to_jsonable; "
                "from spec2mpc.oracle.search import localize_card; "
                f"cards_dir = Path('{cards_dir}'); "
                f"src = [json.loads(l) for l in open('{cr_prompts_src}') if l.strip()]; "
                "rows = [];\n"
                "for pr in src:\n"
                "    cpath = cards_dir / f\"{pr['stem']}.json\";\n"
                "    if not cpath.exists(): continue\n"
                "    card = localize_card(load_json(cpath));\n"
                "    rows.append({'task_id': pr['task_id'], 'stem': pr['stem'], 'command': pr['command'], "
                "'robot': to_jsonable(card.public.robot), 'scene': pr['scene']});\n"
                f"open('{tmp_p}', 'w').write('\\n'.join(json.dumps(r) for r in rows) + '\\n'); "
                f"os.replace('{tmp_p}', '{prompts_p}')"
            ),
        ]
        _run_subproc(cmd, {"PYTHONPATH": str(ROOT), "JAX_PLATFORMS": "cpu"})
    wait_for(lambda: prompts_p.exists(), poll_s=2.0)

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.prompt import build_prompt, prompt_text

    mine = _load_jsonl(prompts_p)[k::n_nodes]
    rows = []
    for pr in mine:
        rb = from_jsonable(pr["robot"])
        sc = from_jsonable(pr["scene"])
        msgs = build_prompt(pr["command"], rb, sc, None, docs=True, n_examples=0, compact=True)
        msgs_flat = [{"role": m["role"], "content": prompt_text([m])} for m in msgs]
        pids = _prompt_ids_from_messages(pol.tok, msgs_flat)
        gc = pol.generate([pids], 1, 1024, 0.0, seed=0)[0][0]
        g_prog, g_err = _extract_program(pol.text(gc), rb, sc)
        sc_list = pol.generate([pids], 8, 1024, 0.6, seed=42)[0]
        samples = []
        for c in sc_list:
            p, err = _extract_program(pol.text(c), rb, sc)
            samples.append({"valid": p is not None, "error": err, "program": p})
        rows.append({
            "task_id": pr["task_id"], "stem": pr["stem"],
            "adapter_path": adapter_path, "adapter_sha256": adapter_sha,
            "greedy_valid": g_prog is not None, "greedy_program": g_prog, "greedy_error": g_err,
            "samples": samples,
        })
    _write_jsonl(g_path, rows)


def _generate_mt10(pol: Any, out_dir: Path, adapter_path: str, adapter_sha: str, k: int, n_nodes: int) -> None:
    # Use existing MT10 prompts JSONL if cached under benchmarks/metaworld
    g_path = out_dir / f"gen_mt10_sh{k}.jsonl"
    if g_path.exists():
        return
    # Build scenes via subprocess with mw_arm_site on node 0 once
    prompts_p = out_dir / "mt10_prompts.jsonl"
    if k == 0 and not prompts_p.exists():
        tmp_p = out_dir / f".mt10_prompts.{os.getpid()}.tmp"
        cmd = [
            RAW_PY311,
            "-c",
            (
                f"import sys, json, os; sys.path.insert(0, '{MW_DIR}'); sys.path.insert(0, '{ROOT}'); "
                "from metaworld_env import MT10_TASKS, MT10_COMMANDS, MetaWorldMT10Env, sawyer_robot_spec; "
                "from spec2mpc.core import to_jsonable; "
                "rb = to_jsonable(sawyer_robot_spec()); rows = []; "
                "[rows.append({'task': tn, 'seed': sd, 'command': MT10_COMMANDS[tn], 'robot': rb, "
                "'scene': to_jsonable(MetaWorldMT10Env(tn, split='eval', seed_idx=sd).reset()[1])}) "
                "for tn in MT10_TASKS for sd in range(5)]; "
                f"open('{tmp_p}', 'w').write('\\n'.join(json.dumps(r) for r in rows) + '\\n'); "
                f"os.replace('{tmp_p}', '{prompts_p}')"
            ),
        ]
        _run_subproc(cmd, {"PYTHONPATH": f"{MW_ARM_SITE}:{ROOT}:{MW_DIR}", "MUJOCO_GL": "egl"})
    wait_for(lambda: prompts_p.exists(), poll_s=2.0)

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.prompt import build_prompt, prompt_text

    rows = _load_jsonl(prompts_p)[k::n_nodes]
    out_rows = []
    for r in rows:
        rb, sc = from_jsonable(r["robot"]), from_jsonable(r["scene"])
        msgs = build_prompt(r["command"], rb, sc, None, docs=True, n_examples=0, compact=True)
        msgs_flat = [{"role": m["role"], "content": prompt_text([m])} for m in msgs]
        pids = _prompt_ids_from_messages(pol.tok, msgs_flat)
        gc = pol.generate([pids], 1, 1024, 0.0, seed=0)[0][0]
        g_prog, g_err = _extract_program(pol.text(gc), rb, sc)
        out_rows.append({
            "task": r["task"], "seed": r["seed"],
            "adapter_path": adapter_path, "adapter_sha256": adapter_sha,
            "valid": g_prog is not None, "error": g_err, "program": g_prog,
        })
    _write_jsonl(g_path, out_rows)


def _generate_ur5e(pol: Any, out_dir: Path, adapter_path: str, adapter_sha: str, k: int, n_nodes: int) -> None:
    g_path = out_dir / f"gen_ur5e_sh{k}.jsonl"
    if g_path.exists():
        return
    sys.path.insert(0, str(UNSEEN_U))
    from v5_gen_grpo_gb10 import _ur5e_spec_and_scene

    tasks = json.loads((UNSEEN_U / "unseen_ur5e_suite.json").read_text())["ur5e_robosuite"][k::n_nodes]
    out_rows = []
    for t in tasks:
        rb, sc = _ur5e_spec_and_scene(t)
        pids = _prompt_ids_from_messages(pol.tok, t["scene_compact_messages"])
        gc = pol.generate([pids], 1, 1024, 0.0, seed=0)[0][0]
        g_prog, g_err = _extract_program(pol.text(gc), rb, sc)
        sc_list = pol.generate([pids], 8, 1024, 0.6, seed=42)[0]
        samples = []
        for c in sc_list:
            p, err = _extract_program(pol.text(c), rb, sc)
            samples.append({"valid": p is not None, "error": err, "program": p})
        out_rows.append({
            "key": t["key"], "task_name": t["task_name"], "s_eval": t["s_eval"],
            "adapter_path": adapter_path, "adapter_sha256": adapter_sha,
            "greedy_valid": g_prog is not None, "greedy_program": g_prog, "greedy_error": g_err,
            "samples": samples,
        })
    _write_jsonl(g_path, out_rows)


# ---------------------------------------------------------------------------
# Orchestrators for Guardrail and Final Modes
# ---------------------------------------------------------------------------

def run_guardrail_once(
    pol: Any,
    cfg: dict,
    adapter_path: str,
    tag: str,
    val_path: Path,
    out_root: Path,
    k: int,
    n_nodes: int,
    workers: int,
) -> dict[str, Any] | None:
    eval_dir = out_root / f"guardrail_{tag}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    bdir = eval_dir / "barriers"
    done_marker = eval_dir / "GUARDRAIL_DONE"
    if done_marker.exists() and ((eval_dir / "summary.json").exists() or (eval_dir / "guardrail_summary.json").exists()):
        p_sum = eval_dir / "summary.json" if (eval_dir / "summary.json").exists() else eval_dir / "guardrail_summary.json"
        return json.loads(p_sum.read_text())

    adapter_sha = sha256_file(Path(adapter_path) / "adapter_model.safetensors")
    pol.load_adapter(adapter_path)
    val_rows = _load_jsonl(val_path)

    # Phase 1: Parallel generation on both nodes (Spot Panel B + Val 64)
    _generate_unseen_suite(pol, "spot_pivot", eval_dir, adapter_path, adapter_sha, k, n_nodes)
    _generate_val64(pol, val_rows, cfg.get("prompt", {}), eval_dir, k, n_nodes, compute_kl=True)
    _barrier(bdir, "gen", k, n_nodes)

    if k == 0:
        for pref in ("gen_spot_pivot_greedy", "gen_spot_pivot_n8", "gen_val64"):
            merged = []
            for j in range(n_nodes):
                merged.extend(_load_jsonl(eval_dir / f"{pref}_sh{j}.jsonl"))
            _write_jsonl(eval_dir / f"{pref}.jsonl", merged)
    _barrier(bdir, "merge_gen", k, n_nodes)

    # Phase 2: Parallel physics rollouts on both nodes (Spot Panel B under code_head_spotfix + Val 64)
    self_py = str(Path(__file__).resolve())
    _run_subproc(
        [
            ARM_PY, self_py, "--internal-worker", "spot", "--suite", "spot_pivot",
            "--out", str(eval_dir), "--adapter", adapter_path, "--adapter-sha", adapter_sha,
            "--workers", str(workers), "--shard", f"{k}/{n_nodes}",
        ],
        {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    _run_subproc(
        [
            ARM_PY, self_py, "--internal-worker", "val64", "--val-prompts", str(val_path),
            "--gen-file", str(eval_dir / "gen_val64.jsonl"),
            "--out-file", str(eval_dir / f"eval_val64_mjxcpu_sh{k}.jsonl"),
            "--domains", "barn,commonroad_kart,arm,quadruped,mobile_base_rover,quadrotor,humanoid",
            "--workers", str(workers), "--shard", f"{k}/{n_nodes}",
        ],
        {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    _run_subproc(
        [
            RAW_PY311, self_py, "--internal-worker", "val64", "--val-prompts", str(val_path),
            "--gen-file", str(eval_dir / "gen_val64.jsonl"),
            "--out-file", str(eval_dir / f"eval_val64_mw_sh{k}.jsonl"),
            "--domains", "metaworld", "--workers", str(min(workers, 4)), "--shard", f"{k}/{n_nodes}",
        ],
        {"PYTHONPATH": f"{MW_ARM_SITE}:{ROOT}:{MW_DIR}", "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1"},
    )
    _barrier(bdir, "eval", k, n_nodes)

    if k != 0:
        return None

    sp_g, sp_r0, val_all = [], [], []
    for j in range(n_nodes):
        sp_g.extend(_load_jsonl(eval_dir / f"eval_spot_pivot_greedy_sh{j}.jsonl"))
        sp_r0.extend(_load_jsonl(eval_dir / f"eval_spot_pivot_r0_sh{j}.jsonl"))
        val_all.extend(_load_jsonl(eval_dir / f"eval_val64_mjxcpu_sh{j}.jsonl"))
        val_all.extend(_load_jsonl(eval_dir / f"eval_val64_mw_sh{j}.jsonl"))
    _write_jsonl(eval_dir / "eval_spot_pivot_greedy.jsonl", sp_g)
    _write_jsonl(eval_dir / "eval_spot_pivot_r0.jsonl", sp_r0)
    _write_jsonl(eval_dir / "eval_val64.jsonl", val_all)

    sp_g_pass = sum(bool(r.get("success")) for r in sp_g) / max(len(sp_g), 1)
    sp_r0_pass = sum(bool(r.get("success")) for r in sp_r0) / max(len(sp_r0), 1)
    val_pass = sum(bool(r.get("pass")) for r in val_all) / max(len(val_all), 1)
    val_rew = sum(float(r.get("reward", 0.0)) for r in val_all) / max(len(val_all), 1)
    kls = [float(r["kl"]) for r in val_all if r.get("kl") is not None]
    mean_kl = sum(kls) / max(len(kls), 1) if kls else 0.0

    by_stratum = {}
    for s in STRATA:
        sub = [r for r in val_all if r.get("stratum") == s]
        if sub:
            by_stratum[s] = {
                "n": len(sub),
                "pass_rate": round(sum(bool(r.get("pass")) for r in sub) / len(sub), 4),
                "mean_reward": round(sum(float(r.get("reward", 0.0)) for r in sub) / len(sub), 4),
                "valid_rate": round(sum(bool(r.get("valid")) for r in sub) / len(sub), 4),
            }

    alerts = []
    if sp_r0_pass < 0.85:
        alerts.append(f"SPOT_PANEL_B_DROP: adaptive_r0={sp_r0_pass:.3f} < 0.850")
    if mean_kl > 0.15:
        alerts.append(f"VAL_KL_DRIFT: mean_kl={mean_kl:.4f} > 0.1500")

    val64_macro = (
        sum(d["pass_rate"] for d in by_stratum.values()) / max(len(by_stratum), 1)
        if by_stratum
        else val_pass
    )
    spot_pct = round(100.0 * sp_r0_pass, 2)
    summ = {
        "tag": tag,
        "adapter_path": adapter_path,
        "adapter_sha256": adapter_sha,
        "spot_adaptive_r0_pct": spot_pct,
        "val64_macro_pass_rate": round(val64_macro, 4),
        "spot_panel_b": {
            "n": len(sp_r0),
            "greedy_pass": sum(bool(r.get("success")) for r in sp_g),
            "greedy_rate": round(sp_g_pass, 4),
            "adaptive_r0_pass": sum(bool(r.get("success")) for r in sp_r0),
            "adaptive_r0_rate": round(sp_r0_pass, 4),
        },
        "val64": {
            "n": len(val_all),
            "pass_rate": round(val_pass, 4),
            "macro_pass_rate": round(val64_macro, 4),
            "mean_reward": round(val_rew, 4),
            "mean_kl": round(mean_kl, 6),
            "by_stratum": by_stratum,
        },
        "alerts": alerts,
        "time": time.time(),
    }
    write_json(eval_dir / "guardrail_summary.json", summ)
    write_json(eval_dir / "summary.json", summ)
    if alerts:
        write_json(out_root / f"GUARDRAIL_ALERT_{tag}.json", summ)
        print(f"!!! [GUARDRAIL {tag}] ALERT: {alerts}", flush=True)
    else:
        print(
            f"[GUARDRAIL {tag}] PASS | spot_r0={summ['spot_panel_b']['adaptive_r0_pass']}/{len(sp_r0)} "
            f"({100*sp_r0_pass:.1f}%) spot_g={summ['spot_panel_b']['greedy_pass']}/{len(sp_g)} | "
            f"val64_pass={100*val_pass:.1f}% rew={val_rew:.3f} kl={mean_kl:.4f}",
            flush=True,
        )
    done_marker.touch()
    return summ


def select_auto_best_checkpoint(out_root: Path, grpo_root: Path, fallback_adapter: str) -> dict[str, Any]:
    """Select best checkpoint from guardrail_r*/summary.json with Spot R=0 >= 90% (fallback >= 85%)."""
    records: list[dict[str, Any]] = []
    for gd in sorted(out_root.glob("guardrail_r*")):
        if not gd.is_dir():
            continue
        sp = gd / "summary.json"
        if not sp.is_file():
            sp = gd / "guardrail_summary.json"
        if not sp.is_file():
            continue
        try:
            d = json.loads(sp.read_text())
        except Exception:
            continue
        ap = str(d.get("adapter_path") or "")
        if not ap or not Path(ap).exists():
            continue
        sp_pct = d.get("spot_adaptive_r0_pct")
        if sp_pct is None:
            sp_pct = 100.0 * float((d.get("spot_panel_b") or {}).get("adaptive_r0_rate", 0.0))
        sp_pct = float(sp_pct)
        v64_macro = d.get("val64_macro_pass_rate")
        if v64_macro is None:
            v64 = d.get("val64") or {}
            by_s = v64.get("by_stratum") or {}
            v64_macro = (
                sum(float(v.get("pass_rate", 0.0)) for v in by_s.values()) / len(by_s)
                if by_s
                else float(v64.get("pass_rate", 0.0))
            )
        v64_macro = float(v64_macro)
        records.append({
            "tag": str(d.get("tag") or gd.name),
            "adapter_path": ap,
            "spot_adaptive_r0_pct": round(sp_pct, 2),
            "val64_macro_pass_rate": round(v64_macro, 4),
            "mean_kl": float((d.get("val64") or {}).get("mean_kl", 0.0)),
        })

    tier90 = [r for r in records if r["spot_adaptive_r0_pct"] >= 90.0]
    tier85 = [r for r in records if r["spot_adaptive_r0_pct"] >= 85.0]
    if tier90:
        pick = max(tier90, key=lambda r: (r["val64_macro_pass_rate"], r["spot_adaptive_r0_pct"]))
        reason = "spot_adaptive_r0_pct>=90.0"
    elif tier85:
        pick = max(tier85, key=lambda r: (r["val64_macro_pass_rate"], r["spot_adaptive_r0_pct"]))
        reason = "fallback_spot_adaptive_r0_pct>=85.0"
    elif (grpo_root / "best").is_dir():
        pick = {"tag": "grpo_best", "adapter_path": str(grpo_root / "best"), "spot_adaptive_r0_pct": None, "val64_macro_pass_rate": None}
        reason = "fallback_grpo_root_best"
    else:
        pick = {"tag": "init_adapter", "adapter_path": fallback_adapter, "spot_adaptive_r0_pct": None, "val64_macro_pass_rate": None}
        reason = "fallback_init_adapter"

    return {"selected": pick, "reason": reason, "candidates": records}


_FINAL_GEN_PREFS = (
    "gen_spot_pivot_greedy", "gen_spot_pivot_n8",
    "gen_spot_barn_greedy", "gen_spot_barn_n8",
    "gen_omni_barn_greedy", "gen_omni_barn_n8",
    "gen_barn80_greedy", "gen_barn80_n8",
    "gen_cr32", "gen_mt10", "gen_ur5e", "gen_val64",
)


def _all_final_gen_present(final_dir: Path) -> bool:
    return all((final_dir / f"{pref}.jsonl").is_file() for pref in _FINAL_GEN_PREFS)


def run_final_eval(
    pol: Any,
    cfg: dict,
    adapter_path: str,
    val_path: Path,
    out_root: Path,
    k: int,
    n_nodes: int,
    workers: int,
) -> dict[str, Any] | None:
    import torch

    final_dir = out_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    bdir = final_dir / "barriers"
    if (final_dir / "final_eval_summary.json").is_file():
        return json.loads((final_dir / "final_eval_summary.json").read_text())

    adapter_sha = sha256_file(Path(adapter_path) / "adapter_model.safetensors")
    if pol is not None:
        pol.load_adapter(adapter_path)
    val_rows = _load_jsonl(val_path)

    # 1. Generate across ALL 8 benchmarks cleanly in parallel across nodes (skips existing shard or merged files)
    if not _all_final_gen_present(final_dir):
        if not ((final_dir / "gen_spot_pivot_greedy.jsonl").is_file() and (final_dir / "gen_spot_pivot_n8.jsonl").is_file()):
            _generate_unseen_suite(pol, "spot_pivot", final_dir, adapter_path, adapter_sha, k, n_nodes)
        _generate_unseen_suite(pol, "spot_barn", final_dir, adapter_path, adapter_sha, k, n_nodes)
        _generate_unseen_suite(pol, "omni_barn", final_dir, adapter_path, adapter_sha, k, n_nodes)
        _generate_barn80(pol, final_dir, adapter_path, adapter_sha, k, n_nodes)
        _generate_cr32(pol, final_dir, adapter_path, adapter_sha, k, n_nodes)
        _generate_mt10(pol, final_dir, adapter_path, adapter_sha, k, n_nodes)
        _generate_ur5e(pol, final_dir, adapter_path, adapter_sha, k, n_nodes)
        if not (final_dir / "gen_val64.jsonl").is_file():
            _generate_val64(pol, val_rows, cfg.get("prompt", {}), final_dir, k, n_nodes, compute_kl=True)
    _barrier(bdir, "final_gen", k, n_nodes)

    if k == 0:
        for pref in _FINAL_GEN_PREFS:
            out_m = final_dir / f"{pref}.jsonl"
            if out_m.is_file():
                continue
            merged = []
            for j in range(n_nodes):
                merged.extend(_load_jsonl(final_dir / f"{pref}_sh{j}.jsonl"))
            _write_jsonl(out_m, merged)
    _barrier(bdir, "final_merge_gen", k, n_nodes)

    # Free GPU memory before running full 20-core physics rollouts per node
    if pol is not None:
        del pol.model
        gc.collect()
        torch.cuda.empty_cache()

    self_py = str(Path(__file__).resolve())
    for suite in ("spot_pivot", "spot_barn", "omni_barn"):
        if not (final_dir / f"eval_{suite}_r0.jsonl").is_file() and not (
            (final_dir / f"eval_{suite}_r0_sh{k}.jsonl").is_file()
            and (final_dir / f"eval_{suite}_greedy_sh{k}.jsonl").is_file()
        ):
            _run_subproc(
                [
                    ARM_PY, self_py, "--internal-worker", "spot", "--suite", suite,
                    "--out", str(final_dir), "--adapter", adapter_path, "--adapter-sha", adapter_sha,
                    "--workers", str(max(workers, 14)), "--shard", f"{k}/{n_nodes}",
                ],
                {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            )

    if not (final_dir / "eval_val64.jsonl").is_file() and not (final_dir / f"eval_val64_mjxcpu_sh{k}.jsonl").is_file():
        _run_subproc(
            [
                ARM_PY, self_py, "--internal-worker", "val64", "--val-prompts", str(val_path),
                "--gen-file", str(final_dir / "gen_val64.jsonl"),
                "--out-file", str(final_dir / f"eval_val64_mjxcpu_sh{k}.jsonl"),
                "--domains", "barn,commonroad_kart,arm,quadruped,mobile_base_rover,quadrotor,humanoid",
                "--workers", str(max(workers, 12)), "--shard", f"{k}/{n_nodes}",
            ],
            {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    if not (final_dir / "eval_val64.jsonl").is_file() and not (final_dir / f"eval_val64_mw_sh{k}.jsonl").is_file():
        _run_subproc(
            [
                RAW_PY311, self_py, "--internal-worker", "val64", "--val-prompts", str(val_path),
                "--gen-file", str(final_dir / "gen_val64.jsonl"),
                "--out-file", str(final_dir / f"eval_val64_mw_sh{k}.jsonl"),
                "--domains", "metaworld", "--workers", "6", "--shard", f"{k}/{n_nodes}",
            ],
            {"PYTHONPATH": f"{MW_ARM_SITE}:{ROOT}:{MW_DIR}", "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1"},
        )
    if not (final_dir / "eval_mt10.jsonl").is_file() and not (final_dir / f"eval_mt10_sh{k}.jsonl").is_file():
        _run_subproc(
            [
                RAW_PY311, self_py, "--internal-worker", "mt10",
                "--gen-file", str(final_dir / "gen_mt10.jsonl"),
                "--out-file", str(final_dir / f"eval_mt10_sh{k}.jsonl"),
                "--workers", "6", "--shard", f"{k}/{n_nodes}",
            ],
            {"PYTHONPATH": f"{MW_ARM_SITE}:{ROOT}:{MW_DIR}", "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1"},
        )
    if not (final_dir / "eval_barn80.jsonl").is_file() and not (final_dir / f"eval_barn80_sh{k}.jsonl").is_file():
        _run_subproc(
            [
                ARM_PY, self_py, "--internal-worker", "barn80",
                "--gen-file", str(final_dir / "gen_barn80_greedy.jsonl"),
                "--n8-file", str(final_dir / "gen_barn80_n8.jsonl"),
                "--out-file", str(final_dir / f"eval_barn80_sh{k}.jsonl"),
                "--shard", f"{k}/{n_nodes}",
            ],
            {
                "JAX_PLATFORMS": "cuda,cpu",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.25",
                "JAX_COMPILATION_CACHE_DIR": str(L_BASE / "jaxcache_aarch64"),
            },
        )
    if not (final_dir / "eval_cr32.jsonl").is_file() and not (final_dir / f"eval_cr32_sh{k}.jsonl").is_file():
        _run_subproc(
            [
                ARM_PY, self_py, "--internal-worker", "cr32",
                "--gen-file", str(final_dir / "gen_cr32.jsonl"),
                "--out-file", str(final_dir / f"eval_cr32_sh{k}.jsonl"),
                "--shard", f"{k}/{n_nodes}",
            ],
            {
                "JAX_PLATFORMS": "cuda,cpu",
                "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.25",
                "JAX_COMPILATION_CACHE_DIR": str(L_BASE / "jaxcache_aarch64"),
            },
        )
    _barrier(bdir, "final_eval", k, n_nodes)

    if k != 0:
        return None

    summary: dict[str, Any] = {"adapter_path": adapter_path, "adapter_sha256": adapter_sha, "benchmarks": {}}
    for suite in ("spot_pivot", "spot_barn", "omni_barn"):
        g_merged = final_dir / f"eval_{suite}_greedy.jsonl"
        r0_merged = final_dir / f"eval_{suite}_r0.jsonl"
        if g_merged.is_file() and r0_merged.is_file():
            g_rows = _load_jsonl(g_merged)
            r0_rows = _load_jsonl(r0_merged)
        else:
            g_rows, r0_rows = [], []
            for j in range(n_nodes):
                g_rows.extend(_load_jsonl(final_dir / f"eval_{suite}_greedy_sh{j}.jsonl"))
                r0_rows.extend(_load_jsonl(final_dir / f"eval_{suite}_r0_sh{j}.jsonl"))
            _write_jsonl(g_merged, g_rows)
            _write_jsonl(r0_merged, r0_rows)
        summary["benchmarks"][suite] = {
            "n": len(r0_rows),
            "greedy_pass": sum(bool(r.get("success")) for r in g_rows),
            "greedy_rate": round(sum(bool(r.get("success")) for r in g_rows) / max(len(g_rows), 1), 4),
            "adaptive_r0_pass": sum(bool(r.get("success")) for r in r0_rows),
            "adaptive_r0_rate": round(sum(bool(r.get("success")) for r in r0_rows) / max(len(r0_rows), 1), 4),
            "collisions_r0": sum(bool(r.get("collision") or r.get("collisions", 0)) for r in r0_rows),
        }

    mt_rows = []
    for j in range(n_nodes):
        mt_rows.extend(_load_jsonl(final_dir / f"eval_mt10_sh{j}.jsonl"))
    _write_jsonl(final_dir / "eval_mt10.jsonl", mt_rows)
    summary["benchmarks"]["mt10"] = {
        "n": len(mt_rows),
        "final_pass": sum(bool(r.get("success_final_step")) for r in mt_rows),
        "final_rate": round(sum(bool(r.get("success_final_step")) for r in mt_rows) / max(len(mt_rows), 1), 4),
        "any_pass": sum(bool(r.get("success_any")) for r in mt_rows),
        "any_rate": round(sum(bool(r.get("success_any")) for r in mt_rows) / max(len(mt_rows), 1), 4),
    }

    b_rows = []
    for j in range(n_nodes):
        b_rows.extend(_load_jsonl(final_dir / f"eval_barn80_sh{j}.jsonl"))
    _write_jsonl(final_dir / "eval_barn80.jsonl", b_rows)
    summary["benchmarks"]["barn80"] = {
        "n": len(b_rows),
        "greedy_pass": sum(bool(r.get("greedy_pass")) for r in b_rows),
        "greedy_rate": round(sum(bool(r.get("greedy_pass")) for r in b_rows) / max(len(b_rows), 1), 4),
        "adaptive_r0_pass": sum(bool(r.get("r0_pass")) for r in b_rows),
        "adaptive_r0_rate": round(sum(bool(r.get("r0_pass")) for r in b_rows) / max(len(b_rows), 1), 4),
        "adaptive_r0_barn_score": round(sum(float(r.get("r0_barn_score", 0.0)) for r in b_rows) / max(len(b_rows), 1), 4),
        "collisions_r0": sum(bool(r.get("r0_collision")) for r in b_rows),
    }

    cr_rows = []
    for j in range(n_nodes):
        cr_rows.extend(_load_jsonl(final_dir / f"eval_cr32_sh{j}.jsonl"))
    _write_jsonl(final_dir / "eval_cr32.jsonl", cr_rows)
    summary["benchmarks"]["cr32"] = {
        "n": len(cr_rows),
        "greedy_pass": sum(bool(r.get("greedy_pass")) for r in cr_rows),
        "greedy_rate": round(sum(bool(r.get("greedy_pass")) for r in cr_rows) / max(len(cr_rows), 1), 4),
        "adaptive_r0_pass": sum(bool(r.get("r0_pass")) for r in cr_rows),
        "adaptive_r0_rate": round(sum(bool(r.get("r0_pass")) for r in cr_rows) / max(len(cr_rows), 1), 4),
        "collisions_r0": sum(bool(r.get("r0_collision")) for r in cr_rows),
    }

    val_merged = final_dir / "eval_val64.jsonl"
    if val_merged.is_file():
        val_all = _load_jsonl(val_merged)
    else:
        val_all = []
        for j in range(n_nodes):
            val_all.extend(_load_jsonl(final_dir / f"eval_val64_mjxcpu_sh{j}.jsonl"))
            val_all.extend(_load_jsonl(final_dir / f"eval_val64_mw_sh{j}.jsonl"))
        _write_jsonl(val_merged, val_all)
    val_by_s = {}
    for s in STRATA:
        sub = [r for r in val_all if r.get("stratum") == s]
        if sub:
            val_by_s[s] = {
                "n": len(sub),
                "pass": sum(bool(r.get("pass")) for r in sub),
                "rate": round(sum(bool(r.get("pass")) for r in sub) / len(sub), 4),
            }
    summary["benchmarks"]["val64"] = {
        "n": len(val_all),
        "pass": sum(bool(r.get("pass")) for r in val_all),
        "rate": round(sum(bool(r.get("pass")) for r in val_all) / max(len(val_all), 1), 4),
        "by_stratum": val_by_s,
    }
    summary["ur5e_note"] = f"Generated {len(_load_jsonl(final_dir / 'gen_ur5e.jsonl'))} UR5e suites; run venv_rs --internal-worker ur5e_cpu on x86_64 cpu partition to score."
    write_json(final_dir / "final_eval_summary.json", summary)
    write_json(final_dir / "summary.json", summary)
    print(f"[FINAL_EVAL_DONE] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def _build_final_report(cfg_path: Path, out_root: Path) -> None:
    """Aggregate final eval, UR5e CPU results, guardrail trajectory, and GRPO train_log into FINAL_VLCV6_REPORT.json."""
    cfg = yaml.safe_load(cfg_path.read_text())
    grpo_root = Path(cfg["grpo"]["root"])
    final_dir = out_root / "final"
    if not final_dir.is_dir() and (out_root / "final_eval").is_dir():
        final_dir = out_root / "final_eval"

    final_summary = (
        json.loads((final_dir / "final_eval_summary.json").read_text())
        if (final_dir / "final_eval_summary.json").is_file()
        else {}
    )
    selected_ckpt = (
        json.loads((final_dir / "selected_checkpoint.json").read_text())
        if (final_dir / "selected_checkpoint.json").is_file()
        else {}
    )
    ur5e_rows = _load_jsonl(final_dir / "eval_ur5e.jsonl")
    if ur5e_rows:
        n_u = len(ur5e_rows)
        ur5e_sum = {
            "n": n_u,
            "greedy_final": sum(bool(r.get("greedy_final")) for r in ur5e_rows),
            "greedy_final_rate": round(sum(bool(r.get("greedy_final")) for r in ur5e_rows) / n_u, 4),
            "greedy_any": sum(bool(r.get("greedy_any")) for r in ur5e_rows),
            "r0_final": sum(bool(r.get("r0_final")) for r in ur5e_rows),
            "r0_final_rate": round(sum(bool(r.get("r0_final")) for r in ur5e_rows) / n_u, 4),
            "r0_any": sum(bool(r.get("r0_any")) for r in ur5e_rows),
        }
        final_summary.setdefault("benchmarks", {})["ur5e_robosuite"] = ur5e_sum

    guardrails = []
    for gd in sorted(out_root.glob("guardrail_r*")):
        sp = gd / "summary.json"
        if not sp.is_file():
            sp = gd / "guardrail_summary.json"
        if sp.is_file():
            guardrails.append(json.loads(sp.read_text()))

    train_log = _load_jsonl(grpo_root / "train_log.jsonl")
    report = {
        "grpo_root": str(grpo_root),
        "eval_root": str(out_root),
        "selected_checkpoint": selected_ckpt,
        "final_benchmarks": final_summary.get("benchmarks", {}),
        "final_summary": final_summary,
        "guardrails": guardrails,
        "grpo_rounds_completed": len(train_log),
        "train_log": train_log,
        "generated_at": time.time(),
    }
    write_json(out_root / "FINAL_VLCV6_REPORT.json", report)
    print(f"[FINAL_REPORT_WRITTEN] {out_root / 'FINAL_VLCV6_REPORT.json'}", flush=True)


# ---------------------------------------------------------------------------
# Internal Workers (MT10 / BARN80 / CR32 / UR5e CPU)
# ---------------------------------------------------------------------------

def _eval_mt10_worker(gen_file: Path, out_file: Path, workers: int, shard: str) -> None:
    sys.path.insert(0, str(MW_DIR))
    sys.path.insert(0, str(ROOT))
    from metaworld_env import MetaWorldMT10Env
    from sawyer_costscript_mpc import run_program_episode
    from spec2mpc.core import Program

    sh_i, sh_n = (int(x) for x in shard.split("/"))
    rows = _load_jsonl(gen_file)[sh_i::sh_n]
    out = []
    for r in rows:
        if not r["valid"] or r["program"] is None:
            out.append({"task": r["task"], "seed": r["seed"], "success_final_step": False, "success_any": False})
            continue
        env = MetaWorldMT10Env(r["task"], split="eval", seed_idx=int(r["seed"]))
        try:
            tel = run_program_episode(env, Program.from_json(r["program"]), mpc_seed=int(r["seed"]), record_traj=False)
        finally:
            env.close()
        ev = tel["eval"]
        out.append({
            "task": r["task"], "seed": r["seed"],
            "success_final_step": bool(ev["success_final_step"]),
            "success_any": bool(ev["success"]),
            "sim_time_s": tel.get("sim_time_s", 0.0),
        })
    _write_jsonl(out_file, out)


def _run_programs_chunked(
    run_fn: Any,
    pub: Any,
    progs: list[Any],
    seeds: list[int],
    horizon_s: float,
    batcher: Any,
    cb: Any,
    *,
    chunk_size: int = 4,
    **kw: Any,
) -> list[dict]:
    """Run MJX batcher rollouts in bounded chunks (Eb<=4) to avoid 2^31 intermediate tensor / BFC OOM."""
    out: list[dict] = []
    for i in range(0, len(progs), chunk_size):
        out.extend(run_fn(pub, progs[i:i + chunk_size], seeds[i:i + chunk_size], horizon_s, batcher, cb, **kw))
    return out


def _eval_barn80_worker(gen_file: Path, n8_file: Path, out_file: Path, shard: str) -> None:
    sys.path.insert(0, str(BARN_DIR / "grpo_v5"))
    from barn_grpo_vllm_gen import ADAPTIVE_SEEDS, is_m2_clean_fixed, prog_hash, select_pgov_pool
    from spec2mpc.core import Program
    from spec2mpc.oracle.batch import Batcher, eval_plan, run_programs
    from spec2mpc.rubric.v2 import score as score_episode
    from spec2mpc.search.pgov import extract_scene_geometry, summarize_rollout
    from spec2mpc.tasks.sources import barn as barn_src, _nav as N

    sh_i, sh_n = (int(x) for x in shard.split("/"))
    g_rows = _load_jsonl(gen_file)[sh_i::sh_n]
    n8_map = {r["task_id"]: r["samples"] for r in _load_jsonl(n8_file)} if n8_file.is_file() else {}
    out = []
    for r in g_rows:
        wi, style, floor_m = int(r["world_idx"]), r["style"], float(r.get("floor_m", 0.04))
        ot_s = float(r["ot_s"])
        sseed = 50000 + wi * 10 + {"default": 0, "fast": 1, "careful": 2}.get(style, 0)
        rb = N.robot(barn_src.FAMILY, barn_src.MEMBER, sseed)
        rb = dataclasses.replace(rb, floors={**rb.floors, "min_clearance_m": floor_m})
        preds, graded = barn_src._test(wi, style)
        cmd = barn_src.STYLES[style][0]
        card = N.card("barn", f"world_{wi}", sseed, rb, cmd, "go_to", preds, graded, barn_src.TIME_LIMIT_S)
        _, sc_pub = barn_src.scene(card.public)
        from spec2mpc.core import to_jsonable
        reg_map, pts_map, _ = extract_scene_geometry(to_jsonable(sc_pub))
        ep = eval_plan(rb)
        batcher = Batcher(rb, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])

        def _make_trace(tr: dict) -> dict:
            arr = {k_: v for k_, v in tr.items() if isinstance(v, np.ndarray) and v.dtype != object}
            if "contacts" in tr:
                arr["contacts_json"] = json.dumps([[list(c) for c in stp] for stp in tr["contacts"]])
            return arr

        def cb_eval(tr: dict) -> dict:
            sc = score_episode(card.test, tr)
            pp = {k_: bool(v) for k_, v in sc.get("per_predicate", {}).items()}
            coll = any((not v) for k_, v in pp.items() if "no_contact" in k_)
            mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else -1.0
            t_arr = np.asarray(tr.get("t_s", []), dtype=float)
            hit_s = float(t_arr[-1]) if len(t_arr) else 100.0
            eb, eg = tr.get("entity_pose/base"), tr.get("entity_pose/goal")
            if eb is not None and eg is not None:
                hits = np.flatnonzero(np.linalg.norm(np.asarray(eb)[:, :2] - np.asarray(eg)[:, :2], axis=1) <= 1.0)
                if len(hits):
                    hit_s = float(t_arr[hits[0]])
            passed = bool(sc["success"]) and (not coll) and (mc >= floor_m)
            bs = float(ot_s / np.clip(hit_s, 4.0 * ot_s, 8.0 * ot_s)) if passed else 0.0
            return {"pass": passed, "collision": coll, "min_clear_m": round(mc, 4), "barn_score": round(bs, 4)}

        def cb_pgov(tr: dict) -> dict:
            return {"pgov": summarize_rollout(_make_trace(tr), "rover2d", floor_m=floor_m, reg_map=reg_map, pts_map=pts_map)}

        # Greedy eval
        if r["valid"] and r["program"] is not None:
            g_res = run_programs(card.public, [Program.from_json(r["program"])], [0], card.test.horizon_s, batcher, cb_eval, replan_every=ep["replan_every"], stall_s=1.0)[0]
        else:
            g_res = {"pass": False, "collision": False, "min_clear_m": -1.0, "barn_score": 0.0}

        # Adaptive N=8 PGoV R=0 on s_plan=(100, 101)
        cands: dict[str, tuple[dict, int]] = {}
        if r["valid"] and r["program"] is not None:
            gh = prog_hash(r["program"])
            cands[gh] = (r["program"], 1)
        for s in n8_map.get(r["task_id"], []):
            if s.get("valid") and s.get("program"):
                h = prog_hash(s["program"])
                cands[h] = (s["program"], cands[h][1] + 1) if h in cands else (s["program"], 1)

        if not cands:
            r0_res = dict(g_res)
        else:
            hs = list(cands.keys())
            progs_dr = [Program.from_json(cands[h][0]) for h in hs for _ in ADAPTIVE_SEEDS]
            seeds_dr = [sd for _ in hs for sd in ADAPTIVE_SEEDS]
            dr_outs = _run_programs_chunked(run_programs, card.public, progs_dr, seeds_dr, card.test.horizon_s, batcher, cb_pgov, chunk_size=4, replan_every=ep["replan_every"], stall_s=1.0)
            dr_by_h: dict[str, dict] = {}
            for idx_h, h in enumerate(hs):
                dr_by_h[h] = {
                    f"pgov_s{ADAPTIVE_SEEDS[0]}": dr_outs[2 * idx_h].get("pgov", {}),
                    f"pgov_s{ADAPTIVE_SEEDS[1]}": dr_outs[2 * idx_h + 1].get("pgov", {}),
                }
            gh = prog_hash(r["program"]) if (r["valid"] and r["program"] is not None) else None
            if gh and is_m2_clean_fixed(r["program"], cmd, dr_by_h[gh], ADAPTIVE_SEEDS, floor_m):
                r0_res = dict(g_res)
            else:
                entries = [(h, cands[h][0], dr_by_h[h], cands[h][1]) for h in hs]
                win_h = select_pgov_pool(entries, cmd, "rover2d", ADAPTIVE_SEEDS, use_fixed_filter=True)
                win_p = cands[win_h][0] if win_h else None
                if win_h == gh:
                    r0_res = dict(g_res)
                elif win_p is not None:
                    r0_res = run_programs(card.public, [Program.from_json(win_p)], [0], card.test.horizon_s, batcher, cb_eval, replan_every=ep["replan_every"], stall_s=1.0)[0]
                else:
                    r0_res = {"pass": False, "collision": False, "min_clear_m": -1.0, "barn_score": 0.0}

        out.append({
            "task_id": r["task_id"],
            "world_idx": wi,
            "style": style,
            "ot_s": ot_s,
            "greedy_pass": bool(g_res["pass"]),
            "greedy_collision": bool(g_res["collision"]),
            "greedy_barn_score": float(g_res.get("barn_score", 0.0)),
            "r0_pass": bool(r0_res["pass"]),
            "r0_collision": bool(r0_res["collision"]),
            "r0_barn_score": float(r0_res.get("barn_score", 0.0)),
        })
    _write_jsonl(out_file, out)


def _eval_cr32_worker(gen_file: Path, out_file: Path, shard: str) -> None:
    from vlcv6_grpo_score import _ensure_cr_upgrade
    _ensure_cr_upgrade()
    from cr_physics_upgrade import make_commonroad_batcher
    from spec2mpc.core import Program, load_json, to_jsonable
    from spec2mpc.oracle.batch import run_programs
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.rubric.v2 import score as score_episode
    from spec2mpc.search.pgov import aggregate_dr_rollouts, extract_scene_geometry, select_unified_candidate, summarize_rollout

    sh_i, sh_n = (int(x) for x in shard.split("/"))
    rows = _load_jsonl(gen_file)[sh_i::sh_n]
    cards_dir = OV_DIR / "cards_commonroad"
    out = []
    for r in rows:
        card = localize_card(load_json(cards_dir / f"{r['stem']}.json"))
        batcher, ep = make_commonroad_batcher(card.public.robot, stable_kart_plan=True, max_substep_s=0.01)
        sc_gt = ground_truth_scene(card)
        reg_map, pts_map, _ = extract_scene_geometry(to_jsonable(sc_gt))

        def _make_trace(tr: dict) -> dict:
            arr = {k_: v for k_, v in tr.items() if isinstance(v, np.ndarray) and v.dtype != object}
            if "contacts" in tr:
                arr["contacts_json"] = json.dumps([[list(c) for c in stp] for stp in tr["contacts"]])
            return arr

        def cb_eval(tr: dict) -> dict:
            sc = score_episode(card.test, tr)
            pp = {k_: bool(v) for k_, v in sc.get("per_predicate", {}).items()}
            coll = any((not v) for k_, v in pp.items() if "no_contact" in k_)
            return {"pass": bool(sc["success"]) and (not coll), "collision": coll}

        def cb_pgov(tr: dict) -> dict:
            return {"pgov": summarize_rollout(_make_trace(tr), "kart", floor_m=0.20, reg_map=reg_map, pts_map=pts_map)}

        if r["greedy_valid"] and r["greedy_program"] is not None:
            g_res = run_programs(card.public, [Program.from_json(r["greedy_program"])], [0], card.test.horizon_s, batcher, cb_eval, replan_every=ep["replan_every"], stall_s=1.0)[0]
        else:
            g_res = {"pass": False, "collision": False}

        cands: dict[str, tuple[dict, int]] = {}
        if r["greedy_valid"] and r["greedy_program"] is not None:
            gh = hashlib.md5(json.dumps(r["greedy_program"], sort_keys=True).encode()).hexdigest()[:12]
            cands[gh] = (r["greedy_program"], 1)
        else:
            gh = None
        for s in r.get("samples", []):
            if s.get("valid") and s.get("program"):
                h = hashlib.md5(json.dumps(s["program"], sort_keys=True).encode()).hexdigest()[:12]
                cands[h] = (s["program"], cands[h][1] + 1) if h in cands else (s["program"], 1)

        if not cands:
            r0_res = dict(g_res)
        else:
            hs = list(cands.keys())
            plan_seeds = (100, 101)
            dr_progs = [Program.from_json(cands[h][0]) for h in hs for _ in plan_seeds]
            dr_seeds = [sd for _ in hs for sd in plan_seeds]
            dr_outs = _run_programs_chunked(run_programs, card.public, dr_progs, dr_seeds, card.test.horizon_s, batcher, cb_pgov, chunk_size=4, replan_every=ep["replan_every"], stall_s=1.0)
            aggs = []
            for idx_h, h in enumerate(hs):
                per_s = [
                    dro.get("pgov", {"empty": True})
                    for dro in dr_outs[idx_h * len(plan_seeds):(idx_h + 1) * len(plan_seeds)]
                ]
                agg = aggregate_dr_rollouts(per_s, floor_m=0.20)
                agg["cid"], agg["sample_count"] = h, cands[h][1]
                aggs.append(agg)
            best_c = select_unified_candidate(aggs, command=card.public.command, family="kart")
            win_h = best_c["cid"] if best_c else hs[0]
            if win_h == gh:
                r0_res = dict(g_res)
            else:
                r0_res = run_programs(card.public, [Program.from_json(cands[win_h][0])], [0], card.test.horizon_s, batcher, cb_eval, replan_every=ep["replan_every"], stall_s=1.0)[0]

        out.append({
            "task_id": r["task_id"],
            "greedy_pass": bool(g_res["pass"]),
            "greedy_collision": bool(g_res["collision"]),
            "r0_pass": bool(r0_res["pass"]),
            "r0_collision": bool(r0_res["collision"]),
        })
    _write_jsonl(out_file, out)


def _ur5e_init_worker() -> None:
    """Initialize spawned UR5e RoboSuite worker with code_head + unseen paths."""
    os.environ["UNSEEN_L"] = str(L_BASE)
    os.environ["UNSEEN_U"] = str(UNSEEN_U)
    os.environ["LANGUAGESPEC_ASSETS"] = str(L_BASE / "assets")
    os.environ["MENAGERIE_PATH"] = str(L_BASE / "assets/mujoco_menagerie")
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for p in (str(UNSEEN_U), str(UNSEEN_U / "code_head")):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _eval_ur5e_cpu_worker(gen_file: Path, out_file: Path, workers: int) -> None:
    """Runs inside x86_64 venv_rs (-p cpu) to score generated UR5e RoboSuite programs."""
    if out_file.is_file():
        print(f"[UR5E_CPU_SKIP] {out_file} already exists", flush=True)
        return
    _ur5e_init_worker()
    from eval_ur5e_robosuite import _eval_prog_worker, is_ur5e_dryrun_clean, ur5e_pgov_score

    tasks = {t["key"]: t for t in json.loads((UNSEEN_U / "unseen_ur5e_suite.json").read_text())["ur5e_robosuite"]}
    gen_rows = _load_jsonl(gen_file)
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, initializer=_ur5e_init_worker, mp_context=mp_ctx) as ex:
        # 1. Greedy eval on s_eval
        g_jobs = [
            (tasks[r["key"]], r["greedy_program"], "eval", tasks[r["key"]]["s_eval"], "vlcv6_greedy")
            for r in gen_rows
        ]
        g_res = list(ex.map(_eval_prog_worker, g_jobs))
        g_by_k = {res["key"]: res for res in g_res}
        n_g_err = sum(1 for res in g_res if res.get("error"))
        print(f"[UR5E_CPU_GREEDY] n={len(g_res)} final={sum(bool(x.get('success_final')) for x in g_res)} errs={n_g_err}", flush=True)

        # 2. Adaptive R=0 Stage 1: greedy dry-run on s_plan=[100, 101] with early exit
        dr_g_jobs = [
            (tasks[r["key"]], r["greedy_program"], "plan", sd, "dr_g")
            for r in gen_rows
            if r.get("greedy_valid") and r.get("greedy_program") is not None
            for sd in tasks[r["key"]]["s_plan"]
        ]
        dr_g_res = list(ex.map(_eval_prog_worker, dr_g_jobs)) if dr_g_jobs else []
        dr_g_by_k: dict[str, dict[int, dict]] = defaultdict(dict)
        for res in dr_g_res:
            dr_g_by_k[res["key"]][res["seed"]] = res.get("dr", {})

        ee_keys = set()
        need_rows = []
        for r in gen_rows:
            t = tasks[r["key"]]
            sds = dr_g_by_k.get(r["key"], {})
            if len(sds) == len(t["s_plan"]) and all(is_ur5e_dryrun_clean(sds[sd], t["task_name"]) for sd in t["s_plan"]):
                ee_keys.add(r["key"])
            else:
                need_rows.append(r)
        print(f"[UR5E_CPU_EARLY_EXIT] {len(ee_keys)}/{len(gen_rows)} clean; {len(need_rows)} need N=8 PGoV", flush=True)

        # 3. Adaptive R=0 Stage 2: N=8 unique candidate PGoV on s_plan=[100, 101]
        dr_jobs, uniq_map = [], {}
        for r in need_rows:
            t = tasks[r["key"]]
            counts: dict[str, tuple[dict, int]] = {}
            gh = None
            if r.get("greedy_valid") and r.get("greedy_program") is not None:
                gh = hashlib.md5(json.dumps(r["greedy_program"], sort_keys=True).encode()).hexdigest()[:12]
                counts[gh] = (r["greedy_program"], 1)
            for s in r.get("samples", []):
                if s.get("valid") and s.get("program"):
                    h = hashlib.md5(json.dumps(s["program"], sort_keys=True).encode()).hexdigest()[:12]
                    counts[h] = (s["program"], counts[h][1] + 1) if h in counts else (s["program"], 1)
            uniq_map[r["key"]] = (gh, list(counts.items()))
            for h, (p, _) in uniq_map[r["key"]][1]:
                if h == gh and len(dr_g_by_k.get(r["key"], {})) == len(t["s_plan"]):
                    continue
                for sd in t["s_plan"]:
                    dr_jobs.append((t, p, "plan", sd, f"dr:{h}"))

        dr_res = list(ex.map(_eval_prog_worker, dr_jobs)) if dr_jobs else []
        dr_by_kh: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for job, res in zip(dr_jobs, dr_res):
            h = job[4].split(":", 1)[1]
            dr_by_kh[(res["key"], h)].append(res.get("dr", {}))

        ev_jobs = []
        r0_by_k: dict[str, dict] = {}
        for r in gen_rows:
            k_ = r["key"]
            if k_ in ee_keys:
                r0_by_k[k_] = g_by_k[k_]
                continue
            t = tasks[k_]
            gh, cands = uniq_map[k_]
            if not cands:
                r0_by_k[k_] = g_by_k[k_]
                continue
            if gh is not None and (k_, gh) not in dr_by_kh and len(dr_g_by_k.get(k_, {})) == len(t["s_plan"]):
                dr_by_kh[(k_, gh)] = [dr_g_by_k[k_][sd] for sd in t["s_plan"]]
            best_h, (best_p, _) = max(
                cands,
                key=lambda kv: ur5e_pgov_score(dr_by_kh[(k_, kv[0])], t["task_name"]) + 0.05 * kv[1][1],
            )
            if best_h == gh:
                r0_by_k[k_] = g_by_k[k_]
            else:
                ev_jobs.append((t, best_p, "eval", t["s_eval"], "vlcv6_adaptive_r0"))

        if ev_jobs:
            for res in ex.map(_eval_prog_worker, ev_jobs):
                r0_by_k[res["key"]] = res

    merged = []
    for r in gen_rows:
        k_ = r["key"]
        gr = g_by_k[k_]
        rr = r0_by_k.get(k_, gr)
        merged.append({
            "key": k_,
            "task_name": r["task_name"],
            "greedy_final": bool(gr.get("success_final")),
            "greedy_any": bool(gr.get("success_any")),
            "r0_final": bool(rr.get("success_final")),
            "r0_any": bool(rr.get("success_any")),
        })
    _write_jsonl(out_file, merged)
    summary = {
        "n": len(merged),
        "greedy_final": sum(x["greedy_final"] for x in merged),
        "greedy_any": sum(x["greedy_any"] for x in merged),
        "r0_final": sum(x["r0_final"] for x in merged),
        "r0_any": sum(x["r0_any"] for x in merged),
    }
    print(f"[UR5E_CPU_DONE] {summary}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("guardrail", "final"), default="guardrail")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--cfg", default=str(ROOT / "scripts" / "v2" / "vlcv6_grpo.yaml"))
    ap.add_argument("--grpo-root", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--val-prompts", default=str(V6_BASE / "val_64_v6.jsonl"))
    ap.add_argument("--out", default=str(V6_BASE / "eval"))
    ap.add_argument("--node", type=int, default=None)
    ap.add_argument("--n-nodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keep-every", type=int, default=4)
    ap.add_argument("--repair-rounds", type=int, default=1)
    ap.add_argument("--verifier", choices=("unified", "heuristic"), default="unified")
    # Internal worker dispatch flags
    ap.add_argument("--internal-worker", default="")
    ap.add_argument("--suite", default="spot_pivot")
    ap.add_argument("--adapter-sha", default="")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gen-file", default="")
    ap.add_argument("--n8-file", default="")
    ap.add_argument("--out-file", default="")
    ap.add_argument("--domains", default="")
    args = ap.parse_args()

    if args.internal_worker == "spot":
        _eval_spot_worker_script(args.suite, Path(args.out), args.adapter, args.adapter_sha, args.workers, args.shard)
        return
    if args.internal_worker == "val64":
        _eval_val64_worker_script(
            Path(args.val_prompts), Path(args.gen_file), Path(args.out_file),
            {d.strip() for d in args.domains.split(",") if d.strip()}, args.shard, args.workers,
        )
        return
    if args.internal_worker == "mt10":
        _eval_mt10_worker(Path(args.gen_file), Path(args.out_file), args.workers, args.shard)
        return
    if args.internal_worker == "barn80":
        _eval_barn80_worker(Path(args.gen_file), Path(args.n8_file), Path(args.out_file), args.shard)
        return
    if args.internal_worker == "cr32":
        _eval_cr32_worker(Path(args.gen_file), Path(args.out_file), args.shard)
        return
    if args.internal_worker == "ur5e_cpu":
        _eval_ur5e_cpu_worker(Path(args.gen_file), Path(args.out_file), args.workers)
        return
    if args.internal_worker == "report":
        _build_final_report(Path(args.cfg), Path(args.out))
        return

    cfg = yaml.safe_load(Path(args.cfg).read_text())
    gc = cfg["grpo"]
    k, n_nodes = _node_info(args)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    grpo_root = Path(args.grpo_root or gc["root"])
    val_path = load_or_build_val64(Path(args.val_prompts), Path(gc["prompts"]), out_root / "val_64_prompts.jsonl")

    from vlcv6_grpo_train import KLPolicy

    if args.mode == "final" and args.adapter == "auto_best":
        sel = select_auto_best_checkpoint(out_root, grpo_root, gc["init_adapter"])
        init_adapter = sel["selected"]["adapter_path"]
        if k == 0:
            (out_root / "final").mkdir(parents=True, exist_ok=True)
            write_json(out_root / "final" / "selected_checkpoint.json", sel)
            print(f"[FINAL_AUTO_BEST] {json.dumps(sel['selected'])} reason={sel['reason']}", flush=True)
    else:
        init_adapter = args.adapter or gc["init_adapter"]

    if args.mode == "final" and _all_final_gen_present(out_root / "final"):
        pol = None
    else:
        pol = KLPolicy(cfg, gc["init_adapter"], kl_beta=float(gc.get("kl_beta", 0.04)))

    if args.mode == "final":
        run_final_eval(pol, cfg, init_adapter, val_path, out_root, k, n_nodes, args.workers)
        return

    if not args.watch:
        run_guardrail_once(pol, cfg, init_adapter, args.tag, val_path, out_root, k, n_nodes, args.workers)
        return

    # Continuous Slot-2 watch daemon: evaluates round 0 + every keep_every=4 rounds as READY appears
    seen: set[int] = set()
    while True:
        # Check round 0 and all keep_every multiples, skipping any round already finished on disk
        cands: list[tuple[int, str]] = []
        r0_dir = out_root / "guardrail_r0000"
        if (r0_dir / "summary.json").is_file() or ((r0_dir / "guardrail_summary.json").is_file() and (r0_dir / "GUARDRAIL_DONE").is_file()):
            seen.add(0)
        elif 0 not in seen and Path(gc["init_adapter"]).exists():
            cands.append((0, str(gc["init_adapter"])))
        for rd in sorted((grpo_root / "rounds").glob("*")) if (grpo_root / "rounds").is_dir() else []:
            if rd.name.isdigit():
                ri = int(rd.name)
                if ri > 0 and (ri % args.keep_every == 0) and (ri not in seen) and (rd / "adapter" / "READY").exists():
                    r_dir = out_root / f"guardrail_r{ri:04d}"
                    if (r_dir / "summary.json").is_file() or ((r_dir / "guardrail_summary.json").is_file() and (r_dir / "GUARDRAIL_DONE").is_file()):
                        seen.add(ri)
                    else:
                        cands.append((ri, str(rd / "adapter")))
        for ri, apath in cands:
            run_guardrail_once(pol, cfg, apath, f"r{ri:04d}", val_path, out_root, k, n_nodes, args.workers)
            seen.add(ri)
        if ((grpo_root / "DONE").exists() or (grpo_root / "STOP").exists()) and not cands:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()

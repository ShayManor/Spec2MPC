"""Handoff gate verification for VLC-v6 sft5_warm/final before GRPO launch.

Gates:
  1. >= 20% initial pass rate on the 64-prompt stratified val batch (val_64_v6.jsonl, 8/stratum).
  2. >= 85% greedy/adaptive pass on Spot Panel B (32 tasks under code_head_spotfix).

Modes:
  --mode gen       : vLLM FP8 + sft5_warm/final LoRA generation on val_64_v6 + Spot Panel B (A40/A30)
  --mode eval_main : CPU MuJoCo eval of 56 non-MW val_64 rows + Spot Panel B (code_head_spotfix)
  --mode eval_mw   : CPU Meta-World eval of 8 MT40 val_64 rows (venv_mw)
  --mode summarize : verify gates (>= 20% val_64, >= 85% Spot Panel B) -> warm_gate_summary.json
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

L_BASE = Path("/scratch/scholar/manors/languagespec")


def _flatten(c) -> str:
    txt = c if isinstance(c, str) else "".join(
        p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
    )
    lines = []
    for ln in txt.splitlines():
        if ln.startswith("- obstacles:<i>") and len(ln) > 1200:
            lines.append(ln[:1200] + " ...[remaining obstacle coordinates omitted]...")
        else:
            lines.append(ln)
    return "\n".join(lines)


def _render_prompt(tok, messages: list[dict]) -> str:
    from spec2mpc.executor.decode import THINK_CLOSE, THINK_OPEN

    flat = [{"role": m["role"], "content": _flatten(m["content"])} for m in messages]
    try:
        return tok.apply_chat_template(flat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(flat, tokenize=False, add_generation_prompt=True)
        if s.rstrip().endswith(THINK_OPEN):
            return s + "\n" + THINK_CLOSE + "\n\n"
        return s + THINK_OPEN + "\n" + THINK_CLOSE + "\n\n"


def _extract_program(txt: str) -> tuple[dict | None, str | None]:
    from spec2mpc.core import Program
    from spec2mpc.executor.decode import parse_program

    s = txt.split("</think>")[-1].strip()
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            d = json.loads(s[i : j + 1])
            if isinstance(d, dict) and d.get("stages"):
                Program.from_json(d)
                return d, None
        except Exception:
            pass
    try:
        p = parse_program(txt)
        if p is not None:
            return p.to_json(), None
    except Exception as e:
        return None, str(e)
    return None, "no_valid_json"


def mode_gen(a: argparse.Namespace) -> None:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import StructuredOutputsParams

    from spec2mpc.core import Program, from_jsonable
    from spec2mpc.executor.prompt import build_prompt
    from spec2mpc.program import json_schema, validate

    gate_dir = Path(a.gate_dir)
    gate_dir.mkdir(parents=True, exist_ok=True)
    adapter = Path(a.adapter)
    assert (adapter / "adapter_model.safetensors").exists(), f"Missing adapter: {adapter}"
    sha = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()

    fp8_dir = os.environ.get("FP8_DIR")
    if not fp8_dir:
        fp8_dir = str(sorted((L_BASE / "hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots").glob("*"))[0])

    # Load Spot Panel B tasks (using unseen_rs_cache.json)
    u_dir = L_BASE / "benchmarks/unseen"
    v5u_dir = u_dir / "v5_spot_hierfix"
    rs_cache = json.loads((v5u_dir / "unseen_rs_cache.json").read_text())
    spot_tasks = json.loads((u_dir / "spot_pivot_suite.json").read_text())["spot_pivot"]

    # Load val_64_v6.jsonl
    val_rows = [json.loads(l) for l in Path(a.val_64).read_text().splitlines() if l.strip()]

    llm = LLM(
        model=fp8_dir, dtype="auto", max_model_len=8192, gpu_memory_utilization=0.90,
        tensor_parallel_size=2, disable_custom_all_reduce=True,
        enable_lora=True, max_lora_rank=32, max_num_seqs=64, gdn_prefill_backend="triton",
        enforce_eager=True, trust_remote_code=True, seed=0,
    )
    tok = llm.get_tokenizer()
    lora_req = LoRARequest("vlc_v6_sft5_warm", 1, str(adapter))

    # 1. val_64_v6 greedy
    v_prompts, v_schemas, v_rs = [], [], []
    for r in val_rows:
        rb = from_jsonable(r["robot"])
        sc = from_jsonable(r["scene"])
        msgs = build_prompt(r["command"], rb, sc, None, docs=True, n_examples=0, compact=True)
        v_prompts.append(_render_prompt(tok, msgs))
        v_schemas.append(json_schema(rb, sc))
        v_rs.append((rb, sc))

    sp_v = [SamplingParams(n=1, temperature=0.0, max_tokens=1536, structured_outputs=StructuredOutputsParams(json=s))
            for s in v_schemas]
    outs_v = llm.generate(v_prompts, sp_v, lora_request=lora_req)
    val_gen = []
    for r, (rb, sc), o in zip(val_rows, v_rs, outs_v):
        prog, err = _extract_program(o.outputs[0].text)
        if prog is not None:
            ve = validate(Program.from_json(prog), rb, sc)
            if ve:
                prog, err = None, f"validate_failed:{ve[0]}"
        val_gen.append({
            "task_id": r["task_id"],
            "stratum": r["stratum"],
            "domain": r["domain"],
            "family": r["family"],
            "valid": prog is not None,
            "error": err,
            "program": prog,
            "row": r,
        })
    (gate_dir / "gate_val64_gen.jsonl").write_text("".join(json.dumps(x) + "\n" for x in val_gen))
    print(f"[gate gen] val_64 valid={sum(x['valid'] for x in val_gen)}/{len(val_gen)}", flush=True)

    # 2. Spot Panel B greedy + N=8
    sp_rs = [(from_jsonable(rs_cache[t["key"]]["robot"]), from_jsonable(rs_cache[t["key"]]["scene"])) for t in spot_tasks]
    sp_schemas = [json_schema(rb, sc) for rb, sc in sp_rs]
    sp_prompts = [_render_prompt(tok, t["scene_compact_messages"]) for t in spot_tasks]

    outs_sg = llm.generate(
        sp_prompts,
        [SamplingParams(n=1, temperature=0.0, max_tokens=1536, structured_outputs=StructuredOutputsParams(json=s))
         for s in sp_schemas],
        lora_request=lora_req,
    )
    sg_rows = []
    for t, (rb, sc), o in zip(spot_tasks, sp_rs, outs_sg):
        prog, err = _extract_program(o.outputs[0].text)
        if prog is not None:
            ve = validate(Program.from_json(prog), rb, sc)
            if ve:
                prog, err = None, f"validate_failed:{ve[0]}"
        sg_rows.append({"key": t["key"], "adapter_sha256": sha, "valid": prog is not None, "error": err, "program": prog})
    (gate_dir / "gate_spot_greedy.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sg_rows))

    outs_s8 = llm.generate(
        sp_prompts,
        [SamplingParams(n=8, temperature=0.6, max_tokens=1536, seed=42, structured_outputs=StructuredOutputsParams(json=s))
         for s in sp_schemas],
        lora_request=lora_req,
    )
    s8_rows = []
    for t, (rb, sc), o in zip(spot_tasks, sp_rs, outs_s8):
        samples = []
        for c in o.outputs:
            prog, err = _extract_program(c.text)
            if prog is not None:
                ve = validate(Program.from_json(prog), rb, sc)
                if ve:
                    prog, err = None, f"validate_failed:{ve[0]}"
            samples.append({"valid": prog is not None, "error": err, "program": prog})
        s8_rows.append({"key": t["key"], "adapter_sha256": sha, "samples": samples})
    (gate_dir / "gate_spot_n8.jsonl").write_text("".join(json.dumps(x) + "\n" for x in s8_rows))
    print(f"[gate gen] spot greedy valid={sum(x['valid'] for x in sg_rows)}/{len(sg_rows)}", flush=True)


_EV_INIT = False


def _eval_worker_init(manifest_path: str, ledger_path: str, types_dirs: list[str], robots_ops: str):
    global _EV_INIT
    if _EV_INIT:
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TASKGEN_ROBOTS_OPS"] = robots_ops
    from vlcv6_build_pool import load_approved_types, load_manifest_120, register_v6_robots
    register_v6_robots(load_manifest_120(Path(manifest_path), strict=False))
    load_approved_types(Path(ledger_path), [Path(p) for p in types_dirs], min_approved=1)
    _EV_INIT = True


def _eval_one_mujoco(item: dict[str, Any]) -> dict[str, Any]:
    r = item["row"]
    prog_j = item.get("program")
    if prog_j is None:
        return {"task_id": r["task_id"], "stratum": r["stratum"], "family": r["family"],
                "domain": r["domain"], "pass": False, "error": item.get("error", "invalid")}
    from spec2mpc.core import Program, load_family_config, load_json
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import load_cfg, make_solver
    from spec2mpc.oracle.batch import Batcher, OracleMPC, eval_plan
    from spec2mpc.rubric.v2 import score as score_episode
    from vlcv6_build_pool import _remap_robot

    try:
        card = load_json(Path(r["card_path"]))
        if r.get("source") == "commonroad":
            cr_dir = str(L_BASE / "benchmarks" / "commonroad")
            if cr_dir not in sys.path:
                sys.path.insert(0, cr_dir)
            from cr_physics_upgrade import apply_physics_upgrade
            from spec2mpc.oracle.search import localize_card

            apply_physics_upgrade(const_vel_obs=True, wheel_brake_kv=2.0, horizon_s=1.5)
            card = localize_card(card)
        rob = _remap_robot(card.public.robot, ROOT, Path(os.environ["TASKGEN_ROBOTS_OPS"]))
        pub = dataclasses.replace(card.public, robot=rob)
        p = Program.from_json(prog_j)
        env = MjSimEnv(rob, seed=0)
        is_pd = bool(load_cfg(rob.family).get("pd"))
        solver_type = load_family_config(rob.family).get("solver", "sampling")
        if is_pd or solver_type == "kart_mpcc":
            env.mpc = make_solver(rob, seed=0)
        else:
            ep_cfg = eval_plan(rob)
            plan_dt = ep_cfg["plan_dt"]
            plan_coarse = bool(ep_cfg["plan_coarse"]) if plan_dt is not None else False
            b = Batcher(rob, plan_coarse=plan_coarse, plan_dt=plan_dt, backend="cpu", nthread=1)
            env.mpc = OracleMPC(rob, b, replan_every=ep_cfg["replan_every"], seed=0)
        env.reset(pub, 0)
        ep = env.run_program(p, card.test.horizon_s)
        sc = score_episode(card.test, ep.trace)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        coll = any((not v) for k, v in pp.items() if "no_contact" in k)
        fell = (ep.status == "fell") or any(k.endswith(":not_fallen") and not v for k, v in pp.items())
        passed = bool(sc.get("success")) and not coll and not fell
        return {
            "task_id": r["task_id"], "stratum": r["stratum"], "family": r["family"],
            "domain": r["domain"], "pass": passed, "score": round(float(sc.get("score", 0.0)), 4),
            "collision": coll, "status": ep.status,
        }
    except Exception as e:
        return {"task_id": r["task_id"], "stratum": r["stratum"], "family": r["family"],
                "domain": r["domain"], "pass": False, "error": f"{type(e).__name__}: {e}"}


def mode_eval_main(a: argparse.Namespace) -> None:
    gate_dir = Path(a.gate_dir)
    gen_rows = [json.loads(l) for l in (gate_dir / "gate_val64_gen.jsonl").read_text().splitlines() if l.strip()]
    muj_items = [x for x in gen_rows if x["domain"] != "metaworld"]
    t_dirs = [p.strip() for p in a.types_dirs.split(",") if p.strip()]
    with ProcessPoolExecutor(
        max_workers=a.workers,
        initializer=_eval_worker_init,
        initargs=(a.manifest, a.ledger, t_dirs, a.robots_ops),
    ) as ex:
        val_res = list(ex.map(_eval_one_mujoco, muj_items))
    (gate_dir / "gate_val64_eval_main.jsonl").write_text("".join(json.dumps(x) + "\n" for x in val_res))
    print(f"[gate eval_main] val_64(non-mw) pass={sum(x['pass'] for x in val_res)}/{len(val_res)}", flush=True)


def _run_spot(job):
    os.environ.setdefault("UNSEEN_L", str(L_BASE))
    os.environ.setdefault("UNSEEN_U", str(L_BASE / "benchmarks/unseen"))
    u_dir = L_BASE / "benchmarks/unseen"
    for d in (str(u_dir / "code_head_spotfix"), str(u_dir / "v5_spot_hierfix")):
        if d not in sys.path:
            sys.path.insert(0, d)
    import eval_spot_pivot as esp
    t, prog, sd, is_dr, method = job
    return esp.run_program_spot_pivot(t, prog, sd, is_dr, method)


def mode_eval_spot(a: argparse.Namespace) -> None:
    """Evaluate Spot Panel B under code_head_spotfix (must be launched with SPEC2MPC_ROOT=code_head_spotfix)."""
    os.environ.setdefault("UNSEEN_L", str(L_BASE))
    os.environ.setdefault("UNSEEN_U", str(L_BASE / "benchmarks/unseen"))
    u_dir = L_BASE / "benchmarks/unseen"
    code_dir = u_dir / "code_head_spotfix"
    v5u_dir = u_dir / "v5_spot_hierfix"
    sys.path.insert(0, str(code_dir))
    sys.path.insert(0, str(v5u_dir))
    import spec2mpc
    assert "code_head_spotfix" in spec2mpc.__file__, f"Expected code_head_spotfix, got {spec2mpc.__file__}"
    import eval_spot_pivot as esp
    from spec2mpc.search.pgov import aggregate_dr_rollouts, select_unified_candidate

    gate_dir = Path(a.gate_dir)
    tasks = json.loads((u_dir / "spot_pivot_suite.json").read_text())["spot_pivot"]
    g_map = {r["key"]: r["program"] for r in (json.loads(l) for l in (gate_dir / "gate_spot_greedy.jsonl").read_text().splitlines() if l.strip())}
    n8_map = {r["key"]: r["samples"] for r in (json.loads(l) for l in (gate_dir / "gate_spot_n8.jsonl").read_text().splitlines() if l.strip())}

    g_jobs = [(t, g_map.get(t["key"]), 0, False, "warm_greedy") for t in tasks]
    dr_g_jobs = [(t, g_map.get(t["key"]), sd, True, "warm_dr_g") for t in tasks for sd in t["s_plan"]]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        g_rows = list(ex.map(_run_spot, g_jobs))
        dr_g_rows = list(ex.map(_run_spot, dr_g_jobs))
    g_by_k = {r["key"]: r for r in g_rows}
    dr_g_by_k: dict[str, dict[int, dict]] = {}
    for r in dr_g_rows:
        dr_g_by_k.setdefault(r["key"], {})[r["seed"]] = r.get("pgov", {"empty": True})

    ee_keys = {
        t["key"] for t in tasks
        if len(dr_g_by_k.get(t["key"], {})) == 2 and all(esp.is_dryrun_clean(dr_g_by_k[t["key"]][sd]) for sd in t["s_plan"])
    }
    need_pgov = [t for t in tasks if t["key"] not in ee_keys]
    dr_n8_jobs, uniq_cands = [], {}
    for t in need_pgov:
        k = t["key"]
        counts: dict[str, tuple[dict, int]] = {}
        for s in n8_map.get(k, []):
            if not s.get("valid") or not s.get("program"):
                continue
            h = hashlib.md5(json.dumps(s["program"], sort_keys=True).encode()).hexdigest()[:12]
            counts[h] = (s["program"], counts[h][1] + 1) if h in counts else (s["program"], 1)
        uniq_cands[k] = [(h, p, c) for h, (p, c) in counts.items()]
        for h, p, _c in uniq_cands[k]:
            for sd in t["s_plan"]:
                dr_n8_jobs.append((t, p, sd, True, f"dr_n8:{h}"))

    dr_n8_rows = []
    if dr_n8_jobs:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            dr_n8_rows = list(ex.map(_run_spot, dr_n8_jobs))
    dr_n8_map: dict[tuple[str, str], list[dict]] = {}
    for job, r in zip(dr_n8_jobs, dr_n8_rows):
        h = job[4].split(":", 1)[1]
        dr_n8_map.setdefault((r["key"], h), []).append(r.get("pgov", {"empty": True}))

    selected = {}
    for t in tasks:
        k = t["key"]
        if k in ee_keys:
            selected[k] = {"early_exit": True, "program": g_map.get(k)}
            continue
        cands_pgov, prog_by_cid = [], {}
        g_runs = [dr_g_by_k.get(k, {}).get(sd, {"empty": True}) for sd in t["s_plan"]]
        g_agg = aggregate_dr_rollouts(g_runs, floor_m=t["floor_m"])
        g_agg["cid"], g_agg["sample_count"] = "C0", 1
        cands_pgov.append(g_agg)
        prog_by_cid["C0"] = g_map.get(k)
        for idx_c, (h, p, cnt) in enumerate(uniq_cands.get(k, []), 1):
            runs = dr_n8_map.get((k, h), [{"empty": True}])
            agg = aggregate_dr_rollouts(runs, floor_m=t["floor_m"])
            cid = f"C{idx_c}"
            agg["cid"], agg["sample_count"] = cid, cnt
            cands_pgov.append(agg)
            prog_by_cid[cid] = p
        best_c = select_unified_candidate(cands_pgov, command=t["command"], family=t["family"])
        best_cid = best_c["cid"] if best_c else "C0"
        selected[k] = {"early_exit": False, "program": prog_by_cid[best_cid]}

    ev_jobs = [(t, selected[t["key"]]["program"], 0, False, "warm_adaptive_r0")
               for t in tasks if not selected[t["key"]]["early_exit"]]
    ev_by_k = {}
    if ev_jobs:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(_run_spot, ev_jobs):
                ev_by_k[r["key"]] = r
    r0_rows = [g_by_k[t["key"]] if selected[t["key"]]["early_exit"] else ev_by_k[t["key"]] for t in tasks]

    res = {
        "spot_greedy_pass": sum(bool(r["success"]) for r in g_rows),
        "spot_greedy_total": len(g_rows),
        "spot_greedy_pct": round(100.0 * sum(bool(r["success"]) for r in g_rows) / max(len(g_rows), 1), 2),
        "spot_adaptive_r0_pass": sum(bool(r["success"]) for r in r0_rows),
        "spot_adaptive_r0_total": len(r0_rows),
        "spot_adaptive_r0_pct": round(100.0 * sum(bool(r["success"]) for r in r0_rows) / max(len(r0_rows), 1), 2),
    }
    (gate_dir / "gate_spot_eval.json").write_text(json.dumps(res, indent=2))
    print(f"[gate spot] {json.dumps(res)}", flush=True)


def mode_eval_mw(a: argparse.Namespace) -> None:
    from vlcv5_grpo_score import score_metaworld_group

    gate_dir = Path(a.gate_dir)
    gen_rows = [json.loads(l) for l in (gate_dir / "gate_val64_gen.jsonl").read_text().splitlines() if l.strip()]
    mw_items = [x for x in gen_rows if x["domain"] == "metaworld"]
    mw_res = []
    for x in mw_items:
        r = x["row"]
        if x.get("program") is None:
            mw_res.append({"task_id": r["task_id"], "stratum": r["stratum"], "family": r["family"],
                           "domain": r["domain"], "pass": False, "error": x.get("error", "invalid")})
            continue
        grp = {"mw_env_name": r["mw_env_name"], "seed": int(r.get("seed", r.get("mw_seed", 0))),
               "programs": [x["program"]]}
        out = score_metaworld_group(grp)[0]
        mw_res.append({"task_id": r["task_id"], "stratum": r["stratum"], "family": r["family"],
                       "domain": r["domain"], "pass": bool(out.get("final_pass") or out.get("pass")),
                       "any_pass": bool(out.get("any_pass")), "score": out.get("reward", 0.0)})
    (gate_dir / "gate_val64_eval_mw.jsonl").write_text("".join(json.dumps(x) + "\n" for x in mw_res))
    print(f"[gate eval_mw] val_64(mw) pass={sum(x['pass'] for x in mw_res)}/{len(mw_res)}", flush=True)


def mode_summarize(a: argparse.Namespace) -> None:
    gate_dir = Path(a.gate_dir)
    val_rows = []
    for p in (gate_dir / "gate_val64_eval_main.jsonl", gate_dir / "gate_val64_eval_mw.jsonl"):
        assert p.exists(), f"Missing {p}"
        val_rows.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())
    spot = json.loads((gate_dir / "gate_spot_eval.json").read_text())

    by_stratum = collections.defaultdict(lambda: [0, 0])
    for r in val_rows:
        by_stratum[r["stratum"]][0] += int(bool(r["pass"]))
        by_stratum[r["stratum"]][1] += 1
    n_pass = sum(bool(r["pass"]) for r in val_rows)
    n_tot = len(val_rows)
    val_pct = round(100.0 * n_pass / max(n_tot, 1), 2)
    spot_best_pct = max(float(spot["spot_greedy_pct"]), float(spot["spot_adaptive_r0_pct"]))

    summary = {
        "gate1_val64_pass": n_pass,
        "gate1_val64_total": n_tot,
        "gate1_val64_pct": val_pct,
        "gate1_by_stratum": {k: {"pass": v[0], "total": v[1]} for k, v in sorted(by_stratum.items())},
        "gate1_passed": val_pct >= 20.0,
        "gate2_spot": spot,
        "gate2_passed": spot_best_pct >= 85.0,
        "ALL_GATES_PASSED": (val_pct >= 20.0) and (spot_best_pct >= 85.0),
    }
    (gate_dir / "warm_gate_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    assert summary["ALL_GATES_PASSED"], f"Warmup gate FAILED: {summary}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "eval_main", "eval_spot", "eval_mw", "summarize"], required=True)
    ap.add_argument("--gate-dir", default="/scratch/scholar/manors/languagespec/vlc_v6/warm_gate")
    ap.add_argument("--val-64", default="/scratch/scholar/manors/languagespec/vlc_v6/val_64_v6.jsonl")
    ap.add_argument("--adapter", default="/scratch/scholar/manors/languagespec/vlc_v6/sft5_warm/final")
    ap.add_argument("--manifest", default=str(ROOT / "data/taskgen/robots/manifest_v6_120.jsonl"))
    ap.add_argument("--ledger", default=str(ROOT / "data/taskgen/types_v6/review_ledger.jsonl"))
    ap.add_argument("--types-dirs", default=f"{ROOT / 'data/taskgen/types'},{ROOT / 'data/taskgen/types_v6'}")
    ap.add_argument("--robots-ops", default="/scratch/scholar/manors/languagespec/vlc_v6/robots")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    if a.mode == "gen":
        mode_gen(a)
    elif a.mode == "eval_main":
        mode_eval_main(a)
    elif a.mode == "eval_spot":
        mode_eval_spot(a)
    elif a.mode == "eval_mw":
        mode_eval_mw(a)
    else:
        mode_summarize(a)


if __name__ == "__main__":
    main()

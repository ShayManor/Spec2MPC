"""Build the oracle-free SFT warmup dataset (~450-550 rows) for VLC-v6 (`sft_warm_train.jsonl`).

Zero oracle search (NEVER imports or calls spec2mpc.oracle.search) and $0 OpenAI calls.
Sources:
  1. ~150 clean replay rows from vlc_v5/data/train.jsonl (stratified across families/sources)
  2. ~120 MuJoCo-verified passing open-field pose_to rows (quadruped, humanoid, diffdrive mobile_base,
     rover2d, quadrotor) without decoy `route` entities, from reviewed `programs()`
  3. ~200 MuJoCo-verified passing rows across the new procedural robots (including quadrotors and
     non-gripper arms) from reviewed `programs()` (+ optional fast N=4 RFT samples via --rft-samples)

All rows pass:
  - HoldoutGuard (0 Spot/UR5e/Omni, 0 omni mobile_base, 0 heldout/val/C4/eval2/eval3 stems, 0 MT10)
  - Zero overlap with val_64_v6.jsonl and prompts_10k.jsonl (for held-out val)
  - canonicalize_program_2dec + validate() + zero-junk hygiene checks
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import multiprocessing
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from vlcv5_holdout import (  # noqa: E402
    UNSEEN_ROBOTS,
    HoldoutGuard,
    canonicalize_program_2dec,
    card_stem,
    has_bloated_margin,
    has_cmaes_decimals,
    is_timeout_only,
    missing_follow_path,
    norm_tid,
)
from vlcv6_build_pool import (  # noqa: E402
    HELDOUT_GOALS,
    STYLES,
    _has_route,
    _initial_scene,
    _remap_robot,
    check_row_zero_leakage,
    load_approved_types,
    load_manifest_120,
    register_v6_robots,
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _sanitize_and_validate(r: dict[str, Any], guard: HoldoutGuard) -> dict[str, Any] | None:
    from spec2mpc.core import Program, from_jsonable
    from spec2mpc.program import validate

    if check_row_zero_leakage(guard, r) is not None:
        return None
    fam = r.get("family") or r["robot"]["family"]
    if fam == "mobile_base":
        rname = str(r["robot"]["name"]).lower()
        if "omni" in rname or "omni" in str(r["robot"].get("mjcf_path", "")).lower():
            return None
    try:
        prog = canonicalize_program_2dec(r["program"])
    except Exception:
        return None
    if has_cmaes_decimals(prog) or has_bloated_margin(prog, fam):
        return None
    if missing_follow_path(prog, r["scene"], fam):
        return None
    if r.get("source") == "metaworld" and is_timeout_only(prog):
        return None
    try:
        robot = from_jsonable(r["robot"])
        scene = from_jsonable(r["scene"])
        if validate(Program.from_json(prog), robot, scene):
            return None
    except Exception:
        return None
    return {
        "task_id": r["task_id"],
        "family": fam,
        "source": r.get("source", "taskgen_v6"),
        "origin": r.get("origin", "warm_v6"),
        "is_repair": bool(r.get("feedback")),
        "command": r["command"],
        "robot": r["robot"],
        "scene": r["scene"],
        "program": prog,
        "rationale": None,
        "feedback": r.get("feedback"),
    }


def collect_v5_replay(v5_train_path: Path, guard: HoldoutGuard, n_target: int = 150, seed: int = 2026) -> list[dict]:
    """Stratified sample of ~150 clean replay rows from vlc_v5/data/train.jsonl."""
    raw = [json.loads(l) for l in v5_train_path.read_text().splitlines() if l.strip()]
    buckets: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in raw:
        if r.get("feedback"):
            continue  # Keep clean N=1 replay rows
        s = _sanitize_and_validate(r, guard)
        if s is not None:
            s["origin"] = "v5_replay"
            buckets[(s["family"], s["source"])].append(s)

    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    out: list[dict] = []
    while len(out) < n_target and any(buckets.values()):
        for k in keys:
            if len(out) >= n_target:
                break
            if buckets[k]:
                out.append(buckets[k].pop())
    print(f"[warm] v5_replay={len(out)} by_family={dict(collections.Counter(r['family'] for r in out))}", flush=True)
    return out


# Worker globals (initialized per process in ProcessPoolExecutor)
_W_INIT_DONE = False
_W_REPO_ROOT = ROOT
_W_ROBOTS_OPS: Path | None = None


def _init_worker(manifest_path: str, ledger_path: str, types_dirs: list[str], robots_ops: str | None, repo_root: str):
    global _W_INIT_DONE, _W_REPO_ROOT, _W_ROBOTS_OPS
    if _W_INIT_DONE:
        return
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _W_REPO_ROOT = Path(repo_root)
    _W_ROBOTS_OPS = Path(robots_ops) if robots_ops else None
    if _W_ROBOTS_OPS is not None and _W_ROBOTS_OPS.exists():
        os.environ["TASKGEN_ROBOTS_OPS"] = str(_W_ROBOTS_OPS)
    m_rows = load_manifest_120(Path(manifest_path), strict=False)
    register_v6_robots(m_rows)
    load_approved_types(Path(ledger_path), [Path(p) for p in types_dirs], min_approved=1)
    _W_INIT_DONE = True


_W_TASKS_DONE = 0


def _drop_worker_caches() -> None:
    import gc
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass
    try:
        from spec2mpc.oracle import batch
        from spec2mpc.robots.v2 import registry as reg
        from spec2mpc.tasks import scenes
        reg._nominal_model.cache_clear()
        scenes._PROBES.clear()
        batch._ROLL_CACHE.clear()
    except Exception:
        pass
    gc.collect()


def _rollout_verify_task(job: tuple[str, str, str, int, str, bool]) -> dict[str, Any] | None:
    """Build card, obtain reviewed `programs()` (never oracle.search), verify in CPU MuJoCo."""
    global _W_TASKS_DONE
    _W_TASKS_DONE += 1
    if _W_TASKS_DONE % 6 == 0:
        _drop_worker_caches()
    goal_name, rname, family, sseed, style, require_pure_pose = job
    from spec2mpc.core import load_family_config, to_jsonable
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import load_cfg, make_solver
    from spec2mpc.oracle.batch import Batcher, eval_plan, fall_rule, run_programs
    from spec2mpc.program import validate
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.rubric.v2 import score as score_episode
    from spec2mpc.taskgen import registry as treg
    from spec2mpc.tasks.cards import make_card, out_of_view
    from vlcv6_build_pool import cap_quadrotor_runtime

    try:
        rob = cap_quadrotor_runtime(load_robot(family, rname, sseed))
        rob = _remap_robot(rob, _W_REPO_ROOT, _W_ROBOTS_OPS)
        card = make_card(goal_name, rob, sseed, style, "train", source="taskgen_warm")
        pub = dataclasses.replace(card.public, robot=rob)
        card = dataclasses.replace(card, public=pub)
        if family == "arm" and out_of_view(card):
            return None
        env_probe = MjSimEnv(rob, seed=0)
        _, gt_scene = env_probe.world_of(pub)
        scene_init = _initial_scene(pub, 0)
        scene_j = to_jsonable(scene_init)
        if require_pure_pose and _has_route(scene_j):
            return None

        mod = treg.MODULES.get(goal_name)
        if mod is not None:
            progs = list(mod.programs(card, gt_scene, rob))
        else:
            from spec2mpc.oracle import seeds as oseeds
            progs = list(oseeds.library(goal_name, card, gt_scene))
        if not progs:
            return None

        is_pd = bool(load_cfg(family).get("pd"))
        solver_type = load_family_config(family).get("solver", "sampling")
        fall = fall_rule(card.test, family)

        max_tries = 2 if family in ("quadrotor", "arm") else 1
        for p in progs[:max_tries]:
            canon = canonicalize_program_2dec(p.to_json())
            if has_cmaes_decimals(canon) or has_bloated_margin(canon, family):
                continue
            if missing_follow_path(canon, scene_j, family):
                continue
            if require_pure_pose:
                has_fp = any(
                    t.get("type") == "follow_path"
                    for st in canon.get("stages", [])
                    for t in st.get("terms", [])
                )
                if has_fp:
                    continue
            if validate(p, rob, scene_init):
                continue

            if is_pd or solver_type == "kart_mpcc":
                env = MjSimEnv(rob, seed=0)
                env.mpc = make_solver(rob, seed=0)
                env.reset(pub, 0)
                ep = env.run_program(p, card.test.horizon_s)
                sc = score_episode(card.test, ep.trace)
                pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
                coll = any((not v) for k, v in pp.items() if "no_contact" in k)
                fell = (ep.status == "fell") or any(k.endswith(":not_fallen") and not v for k, v in pp.items())
                ok_ep = bool(sc.get("success")) and not coll and not fell
                sim_score = float(sc.get("score", 0.0))
            else:
                ep_cfg = eval_plan(rob)
                plan_dt = ep_cfg["plan_dt"]
                plan_coarse = bool(ep_cfg["plan_coarse"]) if plan_dt is not None else False
                b = Batcher(rob, plan_coarse=plan_coarse, plan_dt=plan_dt, backend="cpu", nthread=1)

                def _cb(tr: dict) -> dict:
                    sc_ = score_episode(card.test, tr)
                    pp_ = {k: bool(v) for k, v in sc_.get("per_predicate", {}).items()}
                    coll_ = any((not v) for k, v in pp_.items() if "no_contact" in k)
                    fell_ = any(k.endswith(":not_fallen") and not v for k, v in pp_.items())
                    return {"success": bool(sc_.get("success")), "coll": coll_, "fell": fell_,
                            "score": float(sc_.get("score", 0.0))}

                res = run_programs(
                    pub, [p], [0], card.test.horizon_s, b, _cb,
                    replan_every=ep_cfg["replan_every"], stall_s=1.0, fall=fall,
                )[0]
                ok_ep = bool(res.get("success")) and not res.get("coll") and not res.get("fell") and res.get("status") != "fell"
                sim_score = float(res.get("score", 0.0))

            if ok_ep:
                return {
                    "task_id": pub.task_id,
                    "family": family,
                    "source": "taskgen_warm",
                    "origin": "pure_pose_to" if require_pure_pose else "proc_programs",
                    "is_repair": False,
                    "command": pub.command,
                    "robot": to_jsonable(rob),
                    "scene": scene_j,
                    "program": canon,
                    "rationale": None,
                    "feedback": None,
                    "sim_score": round(sim_score, 4),
                }
    except Exception:
        return None
    return None


def _run_jobs_parallel(
    jobs_by_bucket: dict[str, list[tuple[str, str, str, int, str, bool]]],
    quotas: dict[str, int],
    key_fn,
    guard: HoldoutGuard,
    forbidden_stems: set[str],
    manifest_path: Path,
    ledger_path: Path,
    types_dirs: list[Path],
    robots_ops: Path | None,
    workers: int,
    max_waves: int = 2,
    ckpt_path: Path | None = None,
) -> list[dict[str, Any]]:
    counts: collections.Counter = collections.Counter()
    out: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    if ckpt_path is not None and ckpt_path.exists():
        for l in ckpt_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                tid = norm_tid(r["task_id"])
                if tid not in seen_tids:
                    seen_tids.add(tid)
                    out.append(r)
                    counts[key_fn(r)] += 1
        print(f"[warm] resumed {len(out)} from {ckpt_path.name} counts={dict(sorted(counts.items()))}", flush=True)
        if all(counts[b] >= qn for b, qn in quotas.items()):
            return out

    cursors = {b: 0 for b in jobs_by_bucket}
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(str(manifest_path), str(ledger_path), [str(d) for d in types_dirs],
                  str(robots_ops) if robots_ops else None, str(ROOT)),
    ) as ex:
        for wave in range(max_waves):
            wave_jobs = []
            for b, qn in sorted(quotas.items()):
                rem = qn - counts[b]
                if rem <= 0:
                    continue
                pool = jobs_by_bucket.get(b, [])
                cur = cursors[b]
                take = min(len(pool) - cur, max(rem + 2, int(round(rem * 1.5))))
                if take > 0:
                    wave_jobs.extend(pool[cur : cur + take])
                    cursors[b] = cur + take
            if not wave_jobs:
                break
            futs = [ex.submit(_rollout_verify_task, j) for j in wave_jobs]
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except Exception:
                    continue
                if res is None:
                    continue
                tid = norm_tid(res["task_id"])
                if tid in seen_tids or card_stem(tid) in forbidden_stems:
                    continue
                if check_row_zero_leakage(guard, res) is not None:
                    continue
                k = key_fn(res)
                if counts[k] >= quotas.get(k, 0):
                    continue
                seen_tids.add(tid)
                counts[k] += 1
                out.append(res)
                if ckpt_path is not None:
                    with ckpt_path.open("a") as fh:
                        fh.write(json.dumps(res) + "\n")
                if len(out) % 15 == 0:
                    print(f"[warm] wave={wave+1} progress={len(out)}/{sum(quotas.values())} counts={dict(sorted(counts.items()))}", flush=True)
            print(f"[warm] wave={wave+1} collected={len(out)}/{sum(quotas.values())} counts={dict(sorted(counts.items()))}", flush=True)
            if all(counts[b] >= qn for b, qn in quotas.items()):
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/scratch/scholar/manors/languagespec/vlc_v6")
    ap.add_argument("--v5-train", default="/scratch/scholar/manors/languagespec/vlc_v5/data/train.jsonl")
    ap.add_argument("--val-64", default="/scratch/scholar/manors/languagespec/vlc_v6/val_64_v6.jsonl")
    ap.add_argument("--manifest", default=str(ROOT / "data/taskgen/robots/manifest_v6_120.jsonl"))
    ap.add_argument("--ledger", default=str(ROOT / "data/taskgen/types_v6/review_ledger.jsonl"))
    ap.add_argument("--types-dirs", default=f"{ROOT / 'data/taskgen/types'},{ROOT / 'data/taskgen/types_v6'}")
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/scratch/scholar/manors/languagespec/benchmarks")
    ap.add_argument("--robots-ops", default="/scratch/scholar/manors/languagespec/vlc_v6/robots")
    ap.add_argument("--rft-samples", default="", help="Optional verified RFT JSONL rows from N=4 rejection sampling")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=202606)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ops_p = Path(a.ops_bench) if a.ops_bench and Path(a.ops_bench).exists() else None
    guard = HoldoutGuard(a.v2_dir, ops_p)

    robots_ops = Path(a.robots_ops) if a.robots_ops else None
    if robots_ops is not None and robots_ops.exists():
        os.environ["TASKGEN_ROBOTS_OPS"] = str(robots_ops)

    manifest_path = Path(a.manifest)
    ledger_path = Path(a.ledger)
    types_dirs = [Path(p.strip()) for p in a.types_dirs.split(",") if p.strip()]
    manifest_rows = load_manifest_120(manifest_path, strict=True)
    by_fam = register_v6_robots(manifest_rows)
    approved = load_approved_types(ledger_path, types_dirs, min_approved=41)

    forbidden_stems: set[str] = set()
    if a.val_64 and Path(a.val_64).exists():
        for l in Path(a.val_64).read_text().splitlines():
            if l.strip():
                forbidden_stems.add(card_stem(json.loads(l)["task_id"]))

    # 1. ~150 clean replay rows from vlc_v5/data/train.jsonl
    replay_rows = collect_v5_replay(Path(a.v5_train), guard, n_target=150, seed=a.seed)
    for r in replay_rows:
        forbidden_stems.add(card_stem(r["task_id"]))

    # 2. ~120 MuJoCo-verified passing open-field pose_to rows (no decoy route)
    pose_quotas = {
        "quadruped": 36,
        "humanoid": 24,
        "mobile_base": 24,
        "rover2d": 18,
        "quadrotor": 18,
    }
    pure_legged = [
        "open_field_heading", "beacon_two_step", "doorway_passage", "cautious_fragile_zone",
        "sprint_and_brake", "lateral_sidestep_bay", "rear_goal_turn", "triangular_patrol",
        "archway_approach_align", "walk_to",
    ]
    pure_ground = ["warehouse_aisle_dock", "cluttered_room_shortcut", "two_stop_courier", "reverse_bay_park", "go_to"]
    pure_air = ["precision_loiter_hold", "aerial_survey_waypoints", "altitude_step_climb", "fly_to", "hover"]
    pose_goal_pool = {
        "quadruped": [g for g in pure_legged if g in approved or g == "walk_to"],
        "humanoid": [g for g in pure_legged if g in approved or g == "walk_to"],
        "mobile_base": [g for g in pure_ground if g in approved or g == "go_to"],
        "rover2d": [g for g in pure_ground if g in approved or g == "go_to"],
        "quadrotor": [g for g in pure_air if g in approved or g in ("fly_to", "hover")],
    }
    pose_jobs: dict[str, list[tuple[str, str, str, int, str, bool]]] = collections.defaultdict(list)
    seed_i = 800000
    for fam, qn in pose_quotas.items():
        cand_goals = pose_goal_pool[fam]
        rnames = [r["name"] for r in by_fam[fam]]
        for k in range(qn * 5):
            g = cand_goals[k % len(cand_goals)]
            rn = rnames[k % len(rnames)]
            st = STYLES[k % len(STYLES)]
            pose_jobs[fam].append((g, rn, fam, seed_i, st, True))
            seed_i += 1

    pose_rows = _run_jobs_parallel(
        pose_jobs, pose_quotas, lambda r: r["family"], guard, forbidden_stems,
        manifest_path, ledger_path, types_dirs, robots_ops, a.workers,
        ckpt_path=out_dir / "sft_warm_pose_ckpt.jsonl",
    )
    for r in pose_rows:
        forbidden_stems.add(card_stem(r["task_id"]))

    # 3. ~200 MuJoCo-verified passing rows across new procedural robots (incl. quadrotors + non-gripper arms)
    proc_quotas = {
        "arm_nongrip": 30,
        "arm_grip": 40,
        "quadrotor": 40,
        "quadruped": 25,
        "humanoid": 20,
        "mobile_base": 25,
        "rover2d": 15,
        "kart": 15,
    }
    from spec2mpc.robots.v2 import load_robot
    nongrip_arms = []
    grip_arms = []
    for r in by_fam["arm"]:
        if "gripper" in (r.get("gen") or {}):
            has_g = bool(r["gen"]["gripper"])
        else:
            acts = load_robot("arm", r["name"], 0).actuators
            has_g = any(w in a.lower() for a in acts for w in ("grip", "finger", "hand", "actuator8"))
        if not has_g:
            nongrip_arms.append(r["name"])
        elif r["name"].startswith("tg_"):
            grip_arms.append(r["name"])
    proc_jobs: dict[str, list[tuple[str, str, str, int, str, bool]]] = collections.defaultdict(list)
    seed_i = 850000
    bucket_specs = [
        ("arm_nongrip", "arm", nongrip_arms, [n for n, inf in sorted(approved.items()) if "arm" in inf["families"] and not inf["needs_gripper"]] + ["reach", "push"]),
        ("arm_grip", "arm", grip_arms, [n for n, inf in sorted(approved.items()) if "arm" in inf["families"]]),
        ("quadrotor", "quadrotor", [r["name"] for r in by_fam["quadrotor"] if r["name"].startswith("tg_")] or [r["name"] for r in by_fam["quadrotor"]],
         [n for n, inf in sorted(approved.items()) if "quadrotor" in inf["families"]] + ["fly_to", "hover", "gate_course"]),
        ("quadruped", "quadruped", [r["name"] for r in by_fam["quadruped"] if r["name"].startswith("tg_")],
         [n for n, inf in sorted(approved.items()) if "quadruped" in inf["families"]] + ["walk_to"]),
        ("humanoid", "humanoid", [r["name"] for r in by_fam["humanoid"] if r["name"].startswith("tg_")],
         [n for n, inf in sorted(approved.items()) if "humanoid" in inf["families"]] + ["walk_to"]),
        ("mobile_base", "mobile_base", [r["name"] for r in by_fam["mobile_base"] if r["name"].startswith("tg_")],
         [n for n, inf in sorted(approved.items()) if "mobile_base" in inf["families"]] + ["go_to", "follow_course"]),
        ("rover2d", "rover2d", [r["name"] for r in by_fam["rover2d"] if r["name"].startswith("tg_")],
         [n for n, inf in sorted(approved.items()) if "rover2d" in inf["families"]] + ["go_to", "follow_course"]),
        ("kart", "kart", [r["name"] for r in by_fam["kart"] if r["name"].startswith("tg_")],
         [n for n, inf in sorted(approved.items()) if "kart" in inf["families"]] + ["follow_course", "lane_follow"]),
    ]
    for bname, fam, rnames, goals in bucket_specs:
        if not rnames or not goals:
            continue
        qn = proc_quotas[bname]
        for k in range(qn * 5):
            g = goals[k % len(goals)]
            rn = rnames[k % len(rnames)]
            st = STYLES[k % len(STYLES)]
            proc_jobs[bname].append((g, rn, fam, seed_i, st, False))
            seed_i += 1

    nongrip_set = set(nongrip_arms)

    def _proc_key(r: dict[str, Any]) -> str:
        if r["family"] == "arm":
            return "arm_nongrip" if r["robot"]["name"] in nongrip_set else "arm_grip"
        return r["family"]

    proc_rows = _run_jobs_parallel(
        proc_jobs, proc_quotas, _proc_key, guard, forbidden_stems,
        manifest_path, ledger_path, types_dirs, robots_ops, a.workers,
        ckpt_path=out_dir / "sft_warm_proc_ckpt.jsonl",
    )

    # Optional ingestion of fast N=4 RFT passing rows if any morphology had fewer rows
    rft_rows: list[dict[str, Any]] = []
    if a.rft_samples and Path(a.rft_samples).exists():
        for l in Path(a.rft_samples).read_text().splitlines():
            if not l.strip():
                continue
            cand = json.loads(l)
            s = _sanitize_and_validate(cand, guard)
            if s is not None and card_stem(s["task_id"]) not in forbidden_stems:
                s["origin"] = "warm_rft_n4"
                rft_rows.append(s)
                forbidden_stems.add(card_stem(s["task_id"]))

    all_rows = replay_rows + pose_rows + proc_rows + rft_rows
    rng = random.Random(a.seed)
    rng.shuffle(all_rows)

    # Split tiny stem-disjoint val_warm (~32 rows) for SFT loss monitoring, keep ~450-550 train rows
    by_fam_stems: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in all_rows:
        by_fam_stems[r["family"]][card_stem(r["task_id"])].append(r)
    train_rows, val_rows = [], []
    for fam in sorted(by_fam_stems):
        stems = sorted(by_fam_stems[fam])
        rng.shuffle(stems)
        n_val = min(4, max(1, int(round(len(stems) * 0.06)))) if len(stems) > 8 else 0
        for st in stems[:n_val]:
            val_rows.extend(by_fam_stems[fam][st])
        for st in stems[n_val:]:
            train_rows.extend(by_fam_stems[fam][st])

    # Final hard assertions
    for r in train_rows + val_rows:
        assert check_row_zero_leakage(guard, r) is None
        assert r["robot"]["name"].lower() not in UNSEEN_ROBOTS
        if r["family"] == "mobile_base":
            assert "omni" not in r["robot"]["name"].lower()

    train_p = out_dir / "sft_warm_train.jsonl"
    val_p = out_dir / "sft_warm_val.jsonl"
    train_p.write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    val_p.write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    summary = {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "train_sha256": _sha256_file(train_p),
        "by_origin": dict(sorted(collections.Counter(r["origin"] for r in train_rows).items())),
        "by_family": dict(sorted(collections.Counter(r["family"] for r in train_rows).items())),
        "n_unique_robots": len({r["robot"]["name"] for r in train_rows}),
        "n_nongrip_arm": sum(1 for r in train_rows if r["robot"]["name"] in nongrip_set),
    }
    (out_dir / "sft_warm_manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"[warm DONE] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

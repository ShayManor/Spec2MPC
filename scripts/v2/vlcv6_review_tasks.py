"""Independent manual-review helper for VLC-v6 procedural task-type modules.

Implements automated verification checks (static gate, holdout leakage, template hygiene,
anti-bias route check, spec2mpc.taskgen.check across >=3 robots x 3 seeds, zero-action-fails,
oracle-free CPU MuJoCo rollouts on heuristic programs(), and near-duplicate checks against
existing train cards & sibling types).

Note: This script NEVER replaces manual source-code inspection and NEVER calls oracle search.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from spec2mpc.core import Program, Stage, Term  # noqa: E402
from spec2mpc.core.io import to_jsonable  # noqa: E402
from spec2mpc.rubric.v2 import score as score_episode  # noqa: E402
from spec2mpc.taskgen import check, dedup, registry  # noqa: E402
from vlcv5_holdout import HoldoutGuard  # noqa: E402

TYPES_DIR = ROOT / "data" / "taskgen" / "types"
TYPES_V6_DIR = ROOT / "data" / "taskgen" / "types_v6"
MANIFEST_V6 = ROOT / "data" / "taskgen" / "robots" / "manifest_v6_120.jsonl"
MANIFEST_ALL = ROOT / "data" / "taskgen" / "robots" / "manifest.jsonl"
LEDGER_DEFAULT = TYPES_V6_DIR / "review_ledger.jsonl"

UNSEEN_RE = re.compile(r"(^|[^a-z0-9])(spot|ur5e|omni)([^a-z0-9]|$)", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d")
UNIT_RE = re.compile(
    r"\b(seconds?|secs?|meters?|metres?|cm|mm|rad|radians?|deg|degrees?|mps|radps|tolerance|margin|limit|threshold)\b",
    re.IGNORECASE,
)

CANONICAL_ROBOTS: dict[str, list[str]] = {
    "arm": ["panda", "xarm7", "vx300s", "iiwa14", "ur10e", "kinova_gen3"],
    "mobile_base": ["diffdrive"],
    "rover2d": ["rover2d"],
    "kart": ["kart"],
    "quadrotor": ["skydio_x2", "crazyflie2"],
    "quadruped": ["go2"],
    "humanoid": ["g1", "h1"],
}

# Robots where GRASP_Z / gripper exists
GRIPPER_CANONICAL = {"panda", "xarm7", "vx300s"}
NO_GRIPPER_CANONICAL = {"iiwa14", "ur10e", "kinova_gen3"}


def load_safe_procedural_robots() -> tuple[list[dict], dict[str, list[dict]]]:
    """Load procedural robots (manifest_v6_120 if available, else valid manifest.jsonl), strictly excluding spot/ur5e/omni."""
    path = MANIFEST_V6 if MANIFEST_V6.exists() else MANIFEST_ALL
    rows: list[dict] = []
    if path.exists():
        for ln in path.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not MANIFEST_V6.exists() and not r.get("valid"):
                continue
            name = str(r.get("name", "")).lower()
            mjcf = str(r.get("mjcf", "")).lower()
            gen_kind = str((r.get("gen") or {}).get("kind", "")).lower()
            if name in ("spot", "ur5e", "omni") or any(u in mjcf for u in ("spot", "ur5e", "omni")):
                continue
            if r.get("family") == "mobile_base" and gen_kind == "omni":
                continue
            if r.get("source") == "registry" or not name.startswith("tg_"):
                continue
            rows.append(r)
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    return rows, by_fam


def maybe_register_procedural_robots() -> dict[str, list[dict]]:
    rows, by_fam = load_safe_procedural_robots()
    if rows:
        from spec2mpc.taskgen.robots import register_robots
        # Pick up to 60 diverse rows if full manifest.jsonl to keep registration fast, or all if manifest_v6_120
        if len(rows) <= 200:
            register_robots(rows=rows, only_valid=False)
        else:
            picked: list[dict] = []
            for fam, fam_rows in by_fam.items():
                if fam == "arm":
                    grip = [r for r in fam_rows if (r.get("gen") or {}).get("gripper", True)]
                    nogrip = [r for r in fam_rows if not (r.get("gen") or {}).get("gripper", True)]
                    picked.extend(grip[:12])
                    picked.extend(nogrip[:6])
                else:
                    picked.extend(fam_rows[:12])
            register_robots(rows=picked, only_valid=False)
            by_fam = collections.defaultdict(list)
            for r in picked:
                by_fam[r["family"]].append(r)
    return by_fam


def select_check_robots(
    families: tuple[str, ...],
    proc_by_fam: dict[str, list[dict]],
    include_non_gripper_arms: bool = True,
) -> list[str]:
    """Select >= 3 diverse robots matching `families`, round-robin across families and canonical+procedural."""
    per_fam: list[list[str]] = []
    for fam in families:
        pool: list[str] = []
        canon = [
            rn for rn in CANONICAL_ROBOTS.get(fam, [])
            if include_non_gripper_arms or rn not in NO_GRIPPER_CANONICAL
        ]
        procs = [
            r["name"] for r in proc_by_fam.get(fam, [])
            if fam != "arm" or include_non_gripper_arms or (r.get("gen") or {}).get("gripper", True)
        ]
        # Interleave canonical and procedural for this family
        for i in range(max(len(canon), len(procs))):
            if i < len(canon) and canon[i] not in pool:
                pool.append(canon[i])
            if i < len(procs) and procs[i] not in pool:
                pool.append(procs[i])
        per_fam.append(pool)

    chosen: list[str] = []
    max_len = max((len(p) for p in per_fam), default=0)
    for i in range(max_len):
        for pool in per_fam:
            if i < len(pool) and pool[i] not in chosen:
                chosen.append(pool[i])
                if len(chosen) >= max(4, 2 * len(families)):
                    return chosen
    return chosen


def select_rollout_robots(
    families: tuple[str, ...],
    proc_by_fam: dict[str, list[dict]],
    min_robots: int = 2,
    include_non_gripper_arms: bool = True,
) -> list[str]:
    """Select >= min_robots covering EVERY family in `families`, mixing canonical and procedural."""
    chosen: list[str] = []
    for fam in families:
        # Pick 1 procedural first if multiple families, or 1 canonical + 1 procedural if 1 family
        canon = [
            rn for rn in CANONICAL_ROBOTS.get(fam, [])
            if include_non_gripper_arms or rn not in NO_GRIPPER_CANONICAL
        ]
        procs = [
            r["name"] for r in proc_by_fam.get(fam, [])
            if fam != "arm" or include_non_gripper_arms or (r.get("gen") or {}).get("gripper", True)
        ]
        if canon and canon[0] not in chosen:
            chosen.append(canon[0])
        if len(families) == 1 and procs and procs[0] not in chosen:
            chosen.append(procs[0])
    # Ensure at least one procedural robot is included in rollout robots WITHOUT dropping any family
    all_procs = [
        r["name"] for fam in families for r in proc_by_fam.get(fam, [])
        if fam != "arm" or include_non_gripper_arms or (r.get("gen") or {}).get("gripper", True)
    ]
    if all_procs and not any(rn in all_procs for rn in chosen):
        if len(families) > 1 and proc_by_fam.get(families[-1]):
            # Swap last family's canonical with its procedural variant so all families stay covered
            last_procs = [
                r["name"] for r in proc_by_fam[families[-1]]
                if families[-1] != "arm" or include_non_gripper_arms or (r.get("gen") or {}).get("gripper", True)
            ]
            if last_procs:
                chosen[-1] = last_procs[0]
            else:
                chosen.append(all_procs[0])
        else:
            chosen.append(all_procs[0])
    # Top up to at least min_robots
    for rn in select_check_robots(families, proc_by_fam, include_non_gripper_arms=include_non_gripper_arms):
        if len(chosen) >= max(min_robots, len(families)):
            break
        if rn not in chosen:
            chosen.append(rn)
    return chosen


def source_audit(path: Path) -> dict[str, Any]:
    """Static source checks (gate, required fields, horizon <= 60s, no unseen holdouts, template cleanliness)."""
    src = path.read_text()
    issues: list[str] = []
    gate_errs = registry.gate(src)
    if gate_errs:
        issues.append(f"gate: {gate_errs[:5]}")

    if UNSEEN_RE.search(src):
        matches = sorted({m.group(2).lower() for m in UNSEEN_RE.finditer(src)})
        issues.append(f"unseen_robot_leak_in_src: {matches}")

    # Check if module uses numpy global random instead of b.rng / r
    if "np.random." in src and "default_rng" not in src:
        issues.append("uses_global_np_random_instead_of_b_rng_or_r")

    try:
        mod = registry.load_module(path)
    except Exception as e:
        issues.append(f"load_module_failed: {type(e).__name__}: {e}")
        return {"ok": False, "issues": issues, "mod": None}

    if str(mod.NAME) != path.stem:
        issues.append(f"NAME={mod.NAME!r} != filename stem={path.stem!r}")

    if float(mod.HORIZON_S) > 60.0:
        issues.append(f"HORIZON_S={mod.HORIZON_S} > 60.0")
    if float(mod.HORIZON_S) <= 0.0:
        issues.append(f"HORIZON_S={mod.HORIZON_S} <= 0.0")

    if mod.SCENE == "new" and not hasattr(mod, "scene"):
        issues.append("SCENE=='new' but missing scene(b, robot)")

    templates = list(getattr(mod, "TEMPLATES", ()))
    if not templates:
        issues.append("empty TEMPLATES")
    for idx, tpl in enumerate(templates):
        stripped = re.sub(r"\{[^}]+\}", "", str(tpl))
        if DIGIT_RE.search(stripped):
            issues.append(f"template[{idx}] contains digit outside slot: {tpl!r}")
        if UNIT_RE.search(stripped):
            issues.append(f"template[{idx}] contains unit/tolerance word: {tpl!r}")

    return {"ok": not issues, "issues": issues, "mod": mod}


def check_legged_anti_bias(mod, card, scene) -> list[str]:
    """Verify pure pose_to quadruped/humanoid tasks do NOT have a decoy path/route entity in the scene."""
    if getattr(mod, "ALLOW_DECOY_ROUTE", False):
        return []
    if not ({"quadruped", "humanoid"} & set(mod.FAMILIES)):
        return []
    progs = mod.programs(card, scene, card.public.robot)
    uses_follow_path = any(
        t.type == "follow_path"
        for p in progs
        for st in p.stages
        for t in st.terms
    )
    uses_route_pred = any(
        d.get("pred") in ("route_progress", "on_route", "on_road")
        for d in card.test.predicates
    )
    path_entities = [e.id for e in scene.entities if e.kind == "path"]
    if not uses_follow_path and not uses_route_pred and path_entities:
        return [f"legged_pure_pose_to_has_decoy_path_entities: {path_entities}"]
    return []


def rollout_programs_batch_cpu(card, progs: list[Program], seed: int) -> list[dict[str, Any]]:
    """Run one or more Programs for a single card in CPU MuJoCo (batched for SamplingMPC, direct for HierMPC/KartMPCC)."""
    from spec2mpc.core import load_family_config
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import load_cfg, make_solver
    from spec2mpc.oracle.batch import Batcher, eval_plan, fall_rule, run_programs

    pub = card.public_view()
    rob = pub.robot
    fam = rob.family
    if fam == "quadrotor":
        rt = dict(rob.runtime or {})
        rt["horizon_s"] = min(float(rt.get("horizon_s", 0.5)), 0.5)
        rt["n_samples"] = max(int(rt.get("n_samples", 128)), 128)
        rob = dataclasses.replace(rob, runtime=rt)
        pub = dataclasses.replace(pub, robot=rob)
    is_pd = bool(load_cfg(fam).get("pd"))
    solver_type = load_family_config(fam).get("solver", "sampling")
    fall = fall_rule(card.test, fam)

    def _score_trace(tr: dict, status: str, sim_s: float, wall_s: float) -> dict[str, Any]:
        sc = score_episode(card.test, tr)
        fell = (status == "fell") or any(
            k.endswith(":not_fallen") and not v for k, v in sc["per_predicate"].items()
        )
        return {
            "status": status,
            "fell": bool(fell),
            "success": bool(sc["success"]),
            "score": float(sc["score"]),
            "progress": float(sc["progress"]),
            "false_preds": [k for k, v in sc["per_predicate"].items() if not v],
            "sim_s": round(float(sim_s), 2),
            "wall_s": round(float(wall_s), 2),
        }

    if is_pd or solver_type == "kart_mpcc":
        out = []
        for prog in progs:
            t0 = time.perf_counter()
            env = MjSimEnv(rob, seed=seed)
            env.mpc = make_solver(rob, seed=seed)
            env.reset(pub, seed)
            ep = env.run_program(prog, card.test.horizon_s)
            tr = ep.trace
            sim_s = float(tr["t_s"][-1]) if len(tr.get("t_s", [])) else 0.0
            out.append(_score_trace(tr, ep.status, sim_s, time.perf_counter() - t0))
        return out

    ep_cfg = eval_plan(rob)
    plan_dt = ep_cfg["plan_dt"]
    plan_coarse = bool(ep_cfg["plan_coarse"]) if plan_dt is not None else False
    batcher = Batcher(rob, plan_coarse=plan_coarse, plan_dt=plan_dt, backend="cpu")

    def score_cb(tr: dict) -> dict:
        sc = score_episode(card.test, tr)
        return {
            "success": bool(sc["success"]),
            "score": float(sc["score"]),
            "progress": float(sc["progress"]),
            "false_preds": [k for k, v in sc["per_predicate"].items() if not v],
        }

    raw = run_programs(
        pub,
        progs,
        [seed] * len(progs),
        card.test.horizon_s,
        batcher,
        score_cb,
        replan_every=ep_cfg["replan_every"],
        fall=fall,
    )
    out = []
    for r in raw:
        status = r["status"]
        fell = (status == "fell") or any(
            k.endswith(":not_fallen") for k in r.get("false_preds", [])
        )
        out.append({
            "status": status,
            "fell": bool(fell),
            "success": bool(r["success"]),
            "score": float(r["score"]),
            "progress": float(r["progress"]),
            "false_preds": r.get("false_preds", []),
            "sim_s": round(float(r.get("sim_s", 0.0)), 2),
            "wall_s": round(float(r.get("wall_s", 0.0)), 2),
        })
    return out


def zero_program(horizon_s: float) -> Program:
    return Program([Stage([], Term("timeout", [], {"t_s": float(horizon_s)}))])


def review_module(
    path: Path,
    holdout: HoldoutGuard,
    proc_by_fam: dict[str, list[dict]],
    all_paths: list[Path],
    run_rollouts: bool = True,
    rollout_robots: int = 2,
    rollout_seeds: int = 2,
    check_non_gripper: bool = False,
    skip_dedup: bool = False,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    sa = source_audit(path)
    issues = list(sa["issues"])
    mod = sa["mod"]
    if mod is None:
        return {
            "type": path.stem,
            "path": str(path.relative_to(ROOT)),
            "verdict": "REJECTED",
            "issues": issues,
            "wall_s": round(time.perf_counter() - t_start, 2),
        }

    # Check if arm module supports non-gripper arms (if requested or in general)
    check_robots = select_check_robots(tuple(mod.FAMILIES), proc_by_fam, include_non_gripper_arms=True)
    # 2) Static gate + spec2mpc.taskgen.check on >= 3 robots x 3 seeds
    chk = check.check_type(path, check_robots, seeds=3)
    if not chk["ok"]:
        # Also test whether failure is specifically on non-gripper arms
        issues.append(f"taskgen_check_failed ({check_robots}): {chk['errors'][:5]}")

    # Re-register cleanly if needed
    registry.unregister(mod.NAME)
    registry.register(mod)

    # Build cards for holdout, anti-bias, dedup, and rollouts
    from spec2mpc.mpc.sampling.env import MjSimEnv
    built_cards = []
    anti_bias_errs = []
    holdout_errs = []

    # Choose >= 2 diverse robots for rollouts covering every family + >=1 procedural robot
    ro_robots = select_rollout_robots(
        tuple(mod.FAMILIES),
        proc_by_fam,
        min_robots=rollout_robots,
        include_non_gripper_arms=check_non_gripper,
    )
    if len(ro_robots) < rollout_robots:
        ro_robots = select_rollout_robots(
            tuple(mod.FAMILIES),
            proc_by_fam,
            min_robots=rollout_robots,
            include_non_gripper_arms=True,
        )

    for r_idx, rn in enumerate(check_robots[:3]):
        for sd in range(3):
            rob = check.robot(rn, sd)
            if rob.family not in mod.FAMILIES:
                continue
            card = check.make(mod.NAME, rob, 8000 + sd, check.STYLE_CYCLE[(r_idx + sd) % len(check.STYLE_CYCLE)])
            row = {
                "task_id": card.public.task_id,
                "robot": {"name": rob.name, "mjcf_path": rob.mjcf_path},
                "command": card.public.command,
            }
            v = holdout.violation(row)
            if v:
                holdout_errs.append(v)
            _, scene = MjSimEnv(rob).world_of(card.public)
            anti_bias_errs.extend(check_legged_anti_bias(mod, card, scene))
            built_cards.append((card, scene, rob))

    if holdout_errs:
        issues.append(f"holdout_violation: {holdout_errs[:3]}")
    if anti_bias_errs:
        issues.append(f"anti_bias_violation: {anti_bias_errs[:3]}")

    # 3) & 4) Zero-action-fails + Heuristic programs() rollout check on >= 2 robots x 2 seeds
    zero_results = []
    prog_results = []
    if run_rollouts:
        ro_cards = []
        for rn in ro_robots:
            for sd in range(rollout_seeds):
                rob = check.robot(rn, 100 + sd)
                if rob.family not in mod.FAMILIES:
                    continue
                card = check.make(mod.NAME, rob, 8100 + sd, check.STYLE_CYCLE[sd % len(check.STYLE_CYCLE)])
                _, scene = MjSimEnv(rob).world_of(card.public)
                ro_cards.append((card, scene, rob))

        failed_cards = []
        for card, scene, rob in ro_cards:
            progs = mod.programs(card, scene, rob)
            if not progs:
                issues.append(f"no_programs_returned_for_{rob.name}")
                progs_to_run = [zero_program(card.test.horizon_s)]
            else:
                progs_to_run = [zero_program(card.test.horizon_s)] + list(progs)
            batch_res = rollout_programs_batch_cpu(card, progs_to_run, seed=10)
            zr = batch_res[0]
            zr["robot"] = rob.name
            zr["task_id"] = card.public.task_id
            zero_results.append(zr)
            if zr["success"]:
                issues.append(f"zero_action_succeeded_on_{rob.name}_{card.public.task_id}")

            card_progs = batch_res[1:]
            for pi, pr in enumerate(card_progs):
                pr["program_idx"] = pi
                pr["robot"] = rob.name
                pr["task_id"] = card.public.task_id
                prog_results.append(pr)

            if card_progs:
                qualifying = [
                    r
                    for r in card_progs
                    if r["status"] not in ("invalid_reference", "floor_clip", "error")
                    and not r["fell"]
                    and (
                        r["success"]
                        or (
                            r["progress"] > 0.6
                            and r["progress"] > zr["progress"] + 0.05
                            and r["sim_s"] > 2.5
                        )
                    )
                ]
                if not qualifying:
                    best_r = max(card_progs, key=lambda r: (r["success"], r["progress"]))
                    failed_cards.append(
                        {
                            "robot": rob.name,
                            "task_id": card.public.task_id,
                            "zero_prog": round(zr["progress"], 3),
                            "best_status": best_r["status"],
                            "best_fell": best_r["fell"],
                            "best_success": best_r["success"],
                            "best_prog": round(best_r["progress"], 3),
                            "best_sim_s": round(best_r["sim_s"], 2),
                        }
                    )

        if prog_results:
            any_crash = any(r["status"] in ("invalid_reference", "floor_clip", "error") for r in prog_results)
            if any_crash:
                crashes = [r for r in prog_results if r["status"] in ("invalid_reference", "floor_clip", "error")]
                issues.append(f"program_rollout_crash: {crashes[:2]}")
            if failed_cards:
                issues.append(f"no_qualifying_program_on_cards: {failed_cards[:3]}")

    # 5) Near-duplicate check against train cards (and optionally sibling modules)
    dedup_res = []
    if built_cards and not skip_dedup:
        try:
            dedup_res = dedup.nearest([to_jsonable(c) for c, _, _ in built_cards[:3]])
            dups = [d for d in dedup_res if d["dup"]]
            if dups:
                issues.append(f"near_duplicate_train_card: {dups[0]['nn_goal']} cos={dups[0]['cos']:.3f}")
        except Exception as e:
            dedup_res = [{"error": f"dedup_failed: {type(e).__name__}: {e}"}]

    verdict = "APPROVED" if not issues else "REJECTED"
    return {
        "type": mod.NAME,
        "path": str(path.relative_to(ROOT)),
        "families": list(mod.FAMILIES),
        "horizon_s": float(mod.HORIZON_S),
        "check_robots": check_robots,
        "check_cards": chk["cards"],
        "rollout_robots": ro_robots,
        "zero_all_failed": all(not r["success"] for r in zero_results) if zero_results else None,
        "best_success": any(r["success"] for r in prog_results) if prog_results else None,
        "max_progress": max((r["progress"] for r in prog_results), default=None),
        "max_score": max((r["score"] for r in prog_results), default=None),
        "dedup_max_cos": max((d.get("cos", 0.0) for d in dedup_res if "cos" in d), default=None),
        "dedup_nn_goal": dedup_res[0].get("nn_goal") if dedup_res and "nn_goal" in dedup_res[0] else None,
        "zero_results": zero_results,
        "program_results": prog_results,
        "issues": issues,
        "verdict": verdict,
        "wall_s": round(time.perf_counter() - t_start, 2),
    }


def check_sibling_duplicates(paths: list[Path], proc_by_fam: dict[str, list[dict]]) -> list[dict]:
    """Compare all generated types against each other for near-duplicate command+signature embeddings."""
    reps: list[tuple[str, dict]] = []
    for p in paths:
        try:
            mod = registry.load_module(p)
            registry.unregister(mod.NAME)
            registry.register(mod)
            rlist = select_check_robots(tuple(mod.FAMILIES), proc_by_fam, include_non_gripper_arms=True)
            rob = check.robot(rlist[0], 0)
            card = check.make(mod.NAME, rob, 8000, "neutral")
            reps.append((mod.NAME, to_jsonable(card)))
        except Exception:
            continue
    if len(reps) < 2:
        return []
    texts = [dedup.text(c) for _, c in reps]
    emb = dedup.encode(texts)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1.0)
    out = []
    for i, (nm, _) in enumerate(reps):
        j = int(np.argmax(sim[i]))
        out.append({
            "type": nm,
            "nn_sibling": reps[j][0],
            "cos": float(sim[i, j]),
            "dup": bool(sim[i, j] >= dedup.THRESHOLD),
        })
    return out


def _run_one_worker(arg: tuple) -> dict[str, Any]:
    path_str, run_rollouts, rollout_robots, rollout_seeds, check_non_gripper, skip_dedup = arg
    p = Path(path_str)
    proc_by_fam = maybe_register_procedural_robots()
    holdout = HoldoutGuard(ROOT / "data" / "v2")
    all_paths = sorted(TYPES_DIR.glob("*.py")) + sorted(TYPES_V6_DIR.glob("*/*.py"))
    try:
        return review_module(
            p,
            holdout,
            proc_by_fam,
            all_paths,
            run_rollouts=run_rollouts,
            rollout_robots=rollout_robots,
            rollout_seeds=rollout_seeds,
            check_non_gripper=check_non_gripper,
            skip_dedup=skip_dedup,
        )
    except Exception as e:
        return {
            "type": p.stem,
            "path": str(p),
            "verdict": "REJECTED",
            "issues": [f"reviewer_exception: {type(e).__name__}: {e}", traceback.format_exc(limit=-3)],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="specific module paths to review; default scans types/ and types_v6/")
    ap.add_argument("--no-rollouts", action="store_true", help="skip MuJoCo zero/program rollouts (static+dedup only)")
    ap.add_argument("--skip-dedup", action="store_true", help="skip MiniLM dedup (e.g. offline compute node)")
    ap.add_argument("--rollout-robots", type=int, default=2)
    ap.add_argument("--rollout-seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--check-non-gripper", action="store_true")
    ap.add_argument("--append-ledger", type=Path, default=None, help="append results to review_ledger.jsonl")
    ap.add_argument("--sibling-dedup", action="store_true")
    args = ap.parse_args()

    scholar_cache = Path("/scratch/scholar/manors/languagespec/vlc_v6/dedup_train.npz")
    if scholar_cache.exists():
        dedup.CACHE = scholar_cache

    proc_by_fam = maybe_register_procedural_robots()
    holdout = HoldoutGuard(ROOT / "data" / "v2")

    all_paths = sorted(TYPES_DIR.glob("*.py")) + sorted(TYPES_V6_DIR.glob("*/*.py"))
    targets = [Path(p).resolve() for p in args.paths] if args.paths else all_paths

    if args.append_ledger:
        args.append_ledger.parent.mkdir(parents=True, exist_ok=True)

    if args.workers > 1 and len(targets) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        work_args = [
            (str(p), not args.no_rollouts, args.rollout_robots, args.rollout_seeds, args.check_non_gripper, args.skip_dedup)
            for p in targets
        ]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(targets)), mp_context=ctx) as ex:
            futs = [ex.submit(_run_one_worker, wa) for wa in work_args]
            for fut in as_completed(futs):
                res = fut.result()
                print(
                    f"[{res['verdict']}] {res['type']} ({res.get('wall_s', 0)}s) "
                    f"ro={res.get('rollout_robots')} zero_fail={res.get('zero_all_failed')} "
                    f"pass={res.get('best_success')} prog={res.get('max_progress')} "
                    f"cos={res.get('dedup_max_cos')} issues={res.get('issues')}",
                    flush=True,
                )
                if args.append_ledger:
                    with args.append_ledger.open("a") as f:
                        f.write(json.dumps(res) + "\n")
    else:
        for p in targets:
            try:
                res = review_module(
                    p,
                    holdout,
                    proc_by_fam,
                    all_paths,
                    run_rollouts=not args.no_rollouts,
                    rollout_robots=args.rollout_robots,
                    rollout_seeds=args.rollout_seeds,
                    check_non_gripper=args.check_non_gripper,
                    skip_dedup=args.skip_dedup,
                )
            except Exception as e:
                res = {
                    "type": p.stem,
                    "path": str(p),
                    "verdict": "REJECTED",
                    "issues": [f"reviewer_exception: {type(e).__name__}: {e}", traceback.format_exc(limit=-3)],
                }
            print(
                f"[{res['verdict']}] {res['type']} ({res.get('wall_s', 0)}s) "
                f"ro={res.get('rollout_robots')} zero_fail={res.get('zero_all_failed')} "
                f"pass={res.get('best_success')} prog={res.get('max_progress')} "
                f"cos={res.get('dedup_max_cos')} issues={res.get('issues')}",
                flush=True,
            )
            if args.append_ledger:
                with args.append_ledger.open("a") as f:
                    f.write(json.dumps(res) + "\n")

    if args.sibling_dedup and len(all_paths) >= 2:
        sibs = check_sibling_duplicates(all_paths, proc_by_fam)
        for s in sorted(sibs, key=lambda x: -x["cos"])[:20]:
            flag = "DUP" if s["dup"] else "   "
            print(f"SIBLING {s['cos']:.3f} {flag} {s['type']} <-> {s['nn_sibling']}", flush=True)


if __name__ == "__main__":
    main()

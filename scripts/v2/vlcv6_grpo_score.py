"""Unified 8-stratum verifiable physics score worker for VLC-v6 Multi-Domain Physics-GRPO.

Claims atomic group files from <root>/score/pending -> running -> done:
  Filename convention: r<round:04d>__<stratum>__<stem>.json
  - Uniform GPU MJX worker (`--domains barn,commonroad_kart`): runs under Scholar's GB10 MJX env ($L/arm/python)
    for uniform BARN (`rover2d`) & CommonRoad (`kart`), automatically using CPU Batcher for `tg_*` procedural
    variants so MJX never compiles 120 heterogeneous XMLs.
  - Meta-World MT40 CPU worker (`--domains metaworld`): runs under isolated `mw_arm_site` (`mujoco==3.3.7`).
  - Procedural / Legged / Air / Arm CPU worker (`--domains arm,quadruped,mobile_base_rover,quadrotor,humanoid`):
    runs under `$L/arm/python` with `JAX_PLATFORMS=cpu` and `ProcessPoolExecutor`:
      * Legged (`quadruped`, `humanoid`) with `HierMPC` policies run `MjSimEnv` + `make_solver` (`HierMPC`)
        directly on CPU with `fall_rule` early exit (matches eval 100%, zero MJX recompiles!).
      * Procedural `arm`, `mobile_base_rover`, `quadrotor` run `Batcher(..., backend="cpu")` (`_SensorRollout`).

Dense smooth physics reward for procedural / robolab / legged / air / arm cards:
  R = 1.0*pass + 0.35*clip(progress, 0, 1) + 0.15*clip(score, 0, 1) - 0.35*collision - 0.15*fell
Never penalizes `missing_follow_path` on non-road `pose_to` tasks!

Usage:
  python scripts/v2/vlcv6_grpo_score.py --root R --domains barn,commonroad_kart
  python scripts/v2/vlcv6_grpo_score.py --root R --domains metaworld --mw-workers 8
  python scripts/v2/vlcv6_grpo_score.py --root R --domains arm,quadruped,mobile_base_rover,quadrotor,humanoid --cpu-workers 8
  python scripts/v2/vlcv6_grpo_score.py --smoke-test PROMPTS.jsonl --domains ...
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import gc
import importlib.util
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(os.environ.get("SPEC2MPC_ROOT", Path(__file__).resolve().parent.parent.parent))
L_BASE = Path(os.environ.get("LANGUAGESPEC_ROOT", "/scratch/scholar/manors/languagespec"))

# Point taskgen robots to Scholar vlc_v6/robots if present before importing spec2mpc.taskgen.robots
_V6_ROBOTS_DIR = L_BASE / "vlc_v6" / "robots"
if "TASKGEN_ROBOTS_OPS" not in os.environ and (_V6_ROBOTS_DIR / "mjcf").is_dir():
    os.environ["TASKGEN_ROBOTS_OPS"] = str(_V6_ROBOTS_DIR)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Load grpo_nodes by file path to avoid importing spec2mpc.executor (which imports flask)
_gn_spec = importlib.util.spec_from_file_location("grpo_nodes", ROOT / "spec2mpc" / "executor" / "grpo_nodes.py")
_gn = importlib.util.module_from_spec(_gn_spec)
_gn_spec.loader.exec_module(_gn)
Heartbeat, write_json = _gn.Heartbeat, _gn.write_json

from vlcv5_holdout import (  # noqa: E402
    BARN_FORBIDDEN_WORLDS,
    CR_FORBIDDEN_BENCHES,
    MT10_TASKS,
    UNSEEN_ROBOTS,
    is_timeout_only,
    missing_follow_path,
)

STRATA = (
    "barn",
    "commonroad_kart",
    "metaworld",
    "arm",
    "quadruped",
    "mobile_base_rover",
    "quadrotor",
    "humanoid",
)
PROCEDURAL_STRATA = frozenset({"arm", "quadruped", "mobile_base_rover", "quadrotor", "humanoid", "robolab"})
TARGET_PREDS = ("in_region", "at", "at_pose", "kept_on", "held", "on", "inside", "set_down", "open_frac")
SUPPORTS = ("table_0", "counter_0", "floor", "world")
CR_ALL_FORBIDDEN_BENCHES = frozenset(
    CR_FORBIDDEN_BENCHES
    | {
        "OSC_PedestrianCollision-1_1_T-1",
        "USA_Lanker-1_3_T-1",
        "USA_US101-5_1_T-1",
        "ZAM-Ramp-1_1-T-1",
        "ZAM_Tjunction-1_97_T-1",
        "ZAM_Urban-3_3_Repair",
    }
)

_V6_REGISTERED = False
_REGISTERED_MANIFEST: str | None = None
_REGISTERED_TYPES_DIR: str | None = None


def _default_manifest_path() -> Path | None:
    for cand in (
        os.environ.get("VLCV6_MANIFEST"),
        str(_V6_ROBOTS_DIR / "manifest_v6_120.jsonl"),
        str(ROOT / "data" / "taskgen" / "robots" / "manifest_v6_120.jsonl"),
    ):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _default_types_dir() -> Path | None:
    for cand in (
        os.environ.get("VLCV6_TYPES_DIR"),
        str(ROOT / "data" / "taskgen" / "types_v6"),
        str(L_BASE / "vlc_v6" / "types_v6"),
    ):
        if cand and Path(cand).is_dir():
            return Path(cand)
    return None


def _ledger_statuses(types_dir: Path) -> tuple[set[str], set[str]] | None:
    """Parse review_ledger.jsonl if present and return (approved_names, rejected_names)."""
    ledger = types_dir / "review_ledger.jsonl"
    if not ledger.is_file():
        return None
    approved: set[str] = set()
    rejected: set[str] = set()
    for line in ledger.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        verdict = str(rec.get("verdict") or rec.get("status") or "").upper()
        is_ok = verdict == "APPROVED" or rec.get("approved") is True
        target = approved if is_ok else rejected
        for k in ("name", "stem", "module", "type", "task_type"):
            if rec.get(k):
                target.add(Path(str(rec[k])).stem)
        if rec.get("path"):
            target.add(Path(str(rec["path"])).stem)
    return approved, rejected


def ensure_v6_registered(
    manifest_path: str | Path | None = None,
    types_dir: str | Path | None = None,
    *,
    force: bool = False,
) -> dict[str, int]:
    """Register all 120 leak-free robots and all approved types_v6 + pilot taskgen modules in this process."""
    global _V6_REGISTERED, _REGISTERED_MANIFEST, _REGISTERED_TYPES_DIR
    m_path = Path(manifest_path) if manifest_path else _default_manifest_path()
    t_dir = Path(types_dir) if types_dir else _default_types_dir()
    m_str = str(m_path) if m_path else None
    t_str = str(t_dir) if t_dir else None
    if _V6_REGISTERED and not force and m_str == _REGISTERED_MANIFEST and t_str == _REGISTERED_TYPES_DIR:
        return {"robots": 0, "types": 0}

    n_robots = 0
    if m_path and m_path.is_file():
        from spec2mpc.taskgen.robots import read_jsonl, register_robots

        rows = read_jsonl(m_path)
        for r in rows:
            rname = str(r.get("name", "")).lower()
            assert rname not in UNSEEN_ROBOTS, f"Unseen robot in manifest: {rname}"
            assert not (r.get("family") == "mobile_base" and (r.get("gen") or {}).get("kind") == "omni"), (
                f"Omni mobile_base leaked into manifest: {rname}"
            )
        registered = register_robots(rows)
        n_robots = len(registered)

    from spec2mpc.taskgen import registry as treg

    ledger_res = _ledger_statuses(t_dir) if (t_dir and t_dir.is_dir()) else None
    approved = ledger_res[0] if ledger_res is not None else None
    rejected = ledger_res[1] if ledger_res is not None else set()

    n_types = 0
    if treg.TYPES_DIR.is_dir():
        for p in sorted(treg.TYPES_DIR.glob("*.py")):
            if p.name.startswith((".", "_")) or p.stem.startswith("test_") or p.stem in rejected:
                continue
            mod = treg.load_module(p)
            if mod.NAME not in treg.MODULES and mod.NAME not in rejected:
                treg.register(mod)
                n_types += 1

    if t_dir and t_dir.is_dir():
        for p in sorted(t_dir.rglob("*.py")):
            if p.name.startswith((".", "_")) or p.stem.startswith("test_") or "__pycache__" in p.parts:
                continue
            if approved is not None and p.stem not in approved:
                continue
            try:
                mod = treg.load_module(p)
            except Exception as e:
                print(f"[v6_reg] warning: failed loading {p}: {e}", flush=True)
                continue
            if approved is not None and p.stem not in approved and mod.NAME not in approved:
                continue
            if mod.NAME not in treg.MODULES:
                treg.register(mod)
                n_types += 1

    _V6_REGISTERED = True
    _REGISTERED_MANIFEST = m_str
    _REGISTERED_TYPES_DIR = t_str
    return {"robots": n_robots, "types": n_types}


def claim_for_domains(pending: Path, running: Path, tag: str, domains: set[str]) -> Path | None:
    """Atomically claim the oldest pending group file matching one of `domains` / strata."""
    running.mkdir(parents=True, exist_ok=True)
    # Match both new 8-stratum tags and legacy v5 tags
    alias_map = {
        "commonroad": "commonroad_kart",
        "robolab": "arm",
    }
    for f in sorted(pending.glob("*.json"), key=lambda p: p.name):
        parts = f.name.split("__", 2)
        if len(parts) < 3:
            continue
        dom = parts[1]
        if dom not in domains and alias_map.get(dom) not in domains:
            continue
        dst = running / f"{f.name}@{tag}"
        try:
            os.rename(f, dst)
            return dst
        except FileNotFoundError:
            continue
    return None


def _remap_robot(robot):
    p = robot.mjcf_path
    men = os.environ.get("MENAGERIE_PATH")
    if men and "/mujoco_menagerie/" in p:
        p = str(Path(men) / p.split("/mujoco_menagerie/", 1)[1])
    elif "/spec2mpc/robots/v2/models/" in p:
        p = str(ROOT / "spec2mpc" / "robots" / "v2" / "models" / p.split("/spec2mpc/robots/v2/models/", 1)[1])
    elif "taskgen/robots/mjcf/" in p:
        from spec2mpc.taskgen import robots as trobots

        p = str(trobots.MJCF_DIR / p.split("taskgen/robots/mjcf/", 1)[1])
    elif "/robots/mjcf/" in p:
        from spec2mpc.taskgen import robots as trobots

        p = str(trobots.MJCF_DIR / p.split("/robots/mjcf/", 1)[1])
    return dataclasses.replace(robot, mjcf_path=p)


def _resolve_card_path(card_path: str | Path) -> Path:
    p = Path(card_path)
    if p.exists():
        return p
    s = str(card_path)
    if "/vlc_v6/" in s:
        cand = L_BASE / "vlc_v6" / s.split("/vlc_v6/", 1)[1]
        if cand.exists():
            return cand
    if "/data/" in s:
        cand = ROOT / "data" / s.split("/data/", 1)[1]
        if cand.exists():
            return cand
    return p


def _dedup_programs(progs: list[dict]) -> tuple[list[dict], list[int]]:
    uniq: list[dict] = []
    idx_map: dict[str, int] = {}
    refs: list[int] = []
    for p in progs:
        key = json.dumps(p, sort_keys=True)
        if key not in idx_map:
            idx_map[key] = len(uniq)
            uniq.append(p)
        refs.append(idx_map[key])
    return uniq, refs


def _drop_caches() -> None:
    from spec2mpc.oracle import batch
    from spec2mpc.robots.v2 import registry as reg
    from spec2mpc.tasks import scenes

    reg._nominal_model.cache_clear()
    scenes._PROBES.clear()
    batch._ROLL_CACHE.clear()
    try:
        import jax

        jax.clear_caches()
    except Exception:
        pass
    gc.collect()


# ---------------------------------------------------------------------------
# BARN & CommonRoad / Kart
# ---------------------------------------------------------------------------

_CR_UPGRADE_APPLIED = False


def _ensure_cr_upgrade() -> None:
    global _CR_UPGRADE_APPLIED
    if _CR_UPGRADE_APPLIED:
        return
    cr_dir = str(L_BASE / "benchmarks" / "commonroad")
    if cr_dir not in sys.path:
        sys.path.insert(0, cr_dir)
    from cr_physics_upgrade import apply_physics_upgrade

    apply_physics_upgrade(const_vel_obs=True, wheel_brake_kv=2.0, horizon_s=1.5)
    _CR_UPGRADE_APPLIED = True


def _barn_sim_time(tr: dict) -> float:
    t_arr = np.asarray(tr.get("t_s", []), dtype=float)
    sim_s = float(t_arr[-1]) if len(t_arr) else 100.0
    ep_base = tr.get("entity_pose/base")
    ep_goal = tr.get("entity_pose/goal")
    if ep_base is None and isinstance(tr.get("entity_pose"), dict):
        ep_base = tr["entity_pose"].get("base")
        ep_goal = tr["entity_pose"].get("goal")
    if ep_base is not None and ep_goal is not None:
        d_g = np.linalg.norm(np.asarray(ep_base)[:, :2] - np.asarray(ep_goal)[:, :2], axis=1)
        hits = np.flatnonzero(d_g <= 1.0)
        if len(hits):
            sim_s = float(t_arr[hits[0]])
    return sim_s


def _release_terms(trace: dict, exempt: set[str], targets: set[str]) -> tuple[float, dict[str, int]]:
    per = {e: np.asarray(v) for e, v in (trace.get("clearance_m") or {}).items() if e not in exempt}
    if per:
        mc = min(float(np.min(v)) for v in per.values())
    elif len(trace.get("min_clearance_m", [])):
        mc = float(np.min(trace["min_clearance_m"]))
    else:
        mc = 0.0
    ev: collections.Counter = collections.Counter()
    prev: set[str] = set()
    skip = set(targets) | set(exempt) | set(SUPPORTS)
    for stp in trace.get("contacts", []):
        cur = {
            o
            for c in stp
            for r_, o in ((c[0], c[1]), (c[1], c[0]))
            if r_.startswith("robot") and not o.startswith("robot") and o not in skip
        }
        for o in cur - prev:
            ev[o] += 1
        prev = cur
    return mc, dict(ev)


def _continuous_progress(test: Any, tr: dict, sc_progress: float, family: str) -> float:
    """Smooth progress in [0, 1] combining predicate completion fraction + distance proximity."""
    if sc_progress >= 1.0 - 1e-9:
        return 1.0
    mover_id = "ee" if family == "arm" else "base"
    mp = tr.get(f"entity_pose/{mover_id}")
    if mp is None or len(mp) < 2:
        return float(np.clip(sc_progress, 0.0, 1.0))
    mover_xyz = np.asarray(mp, dtype=float)[:, :3]
    # Find target pose / entity from predicates
    best_prox = 0.0
    found = False
    for d in test.predicates:
        args = d.get("args") or []
        tgt_xyz = None
        if "pose" in d and d["pose"] is not None:
            tgt_xyz = np.asarray(d["pose"][:3], dtype=float)
        else:
            for a in args:
                if a in (mover_id, "robot", "floor", "world", "table_0", "counter_0", "scene"):
                    continue
                ep = tr.get(f"entity_pose/{a}")
                if ep is not None and len(ep):
                    tgt_xyz = np.asarray(ep[-1, :3], dtype=float)
                    break
        if tgt_xyz is not None:
            dims = 2 if family in ("mobile_base", "rover2d", "kart", "quadruped", "humanoid") else 3
            d0 = float(np.linalg.norm(mover_xyz[0, :dims] - tgt_xyz[:dims]))
            d1 = float(np.linalg.norm(mover_xyz[-1, :dims] - tgt_xyz[:dims]))
            denom = max(d0, 0.35 if family == "arm" else 0.75)
            prox = float(np.clip(1.0 - d1 / denom, 0.0, 1.0))
            best_prox = max(best_prox, prox)
            found = True
            break
    if not found:
        return float(np.clip(sc_progress, 0.0, 1.0))
    return float(np.clip(0.65 * sc_progress + 0.35 * best_prox, 0.0, 1.0))


def score_barn_group(g: dict) -> list[dict]:
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher, eval_plan, run_programs
    from spec2mpc.rubric.v2 import score as score_episode

    ensure_v6_registered()
    if g.get("barn_world") is not None:
        bw = int(g["barn_world"])
        assert bw not in BARN_FORBIDDEN_WORLDS, f"Forbidden BARN world {bw}"
    floor_m = float(g.get("floor_m", 0.04))
    ot_s = float(g.get("barn_ot_s", 5.0))
    seed = int(g["seed"])
    scene_j = g["scene"]

    card = load_json(_resolve_card_path(g["card_path"]))
    pub, test = card.public, card.test
    assert pub.robot.name.lower() not in UNSEEN_ROBOTS, f"Unseen robot leaked: {pub.robot.name}"
    robot_use = _remap_robot(pub.robot)
    robot_use = dataclasses.replace(robot_use, floors={**robot_use.floors, "min_clearance_m": floor_m})
    pub_use = dataclasses.replace(pub, robot=robot_use)

    uniq_d, refs = _dedup_programs(g["programs"])
    uniq_p = [Program.from_json(p) for p in uniq_d]
    ep = eval_plan(robot_use)
    # Use CPU Batcher for tg_* procedural rovers so MJX doesn't compile 16 different rover XMLs on GPU
    use_cpu = robot_use.name.startswith("tg_")
    backend = "cpu" if use_cpu else ep["backend"]
    batcher = Batcher(
        robot_use,
        plan_coarse=ep["plan_coarse"],
        plan_dt=0.02 if backend == "cpu" else ep["plan_dt"],
        backend=backend,
        nthread=4 if backend == "cpu" else None,
    )

    def cb(tr: dict) -> dict:
        sc = score_episode(test, tr)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        coll = any((not v) for k, v in pp.items() if "no_contact" in k)
        mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else -1.0
        hit_s = _barn_sim_time(tr)
        passed = bool(sc["success"]) and (not coll) and (mc >= floor_m)
        speed_norm = float(np.clip((8.0 * ot_s - hit_s) / max(6.0 * ot_s, 1e-6), 0.0, 1.0)) if passed else 0.0
        clear_norm = float(np.clip(mc / 0.30, 0.0, 1.0)) if (not coll and mc > 0.0) else 0.0
        prog_val = _continuous_progress(test, tr, float(sc.get("progress", 0.0)), pub_use.family)
        return {
            "success": bool(sc["success"]),
            "pass": bool(passed),
            "collision": bool(coll),
            "min_clear_m": round(mc, 4),
            "speed_norm": round(speed_norm, 4),
            "clearance_norm": round(clear_norm, 4),
            "progress": round(prog_val, 4),
            "hit_s": round(hit_s, 3),
            "sim_s": round(float(tr["t_s"][-1]) if len(tr.get("t_s", [])) else 0.0, 3),
        }

    raw_u = run_programs(
        pub_use,
        uniq_p,
        [seed] * len(uniq_p),
        test.horizon_s,
        batcher,
        cb,
        replan_every=ep["replan_every"],
        stall_s=1.0,
        fall=None,
    )
    out = []
    for p_json, ui in zip(g["programs"], refs):
        r = dict(raw_u[ui])
        if "pass" not in r or r.get("status") == "invalid_reference":
            r = {
                "pass": False,
                "collision": False,
                "speed_norm": 0.0,
                "clearance_norm": 0.0,
                "progress": 0.0,
                "min_clear_m": -1.0,
                "status": r.get("status", "error"),
                "struct_pen": 0.0,
                "reward": -0.5,
            }
            out.append(r)
            continue
        bad_struct = is_timeout_only(p_json) or missing_follow_path(p_json, scene_j, "rover2d")
        pen = 0.10 if bad_struct else 0.0
        rew = (
            1.0 * float(r["pass"])
            + 0.35 * float(r["speed_norm"])
            + 0.20 * float(r["clearance_norm"])
            - 0.50 * float(r["collision"])
            - pen
            + (0.15 * float(r["progress"]) if not r["pass"] else 0.0)
        )
        r["struct_pen"] = pen
        r["reward"] = round(float(rew), 5)
        out.append(r)
    if use_cpu:
        _drop_caches()
    return out


def score_commonroad_group(g: dict) -> list[dict]:
    _ensure_cr_upgrade()
    ensure_v6_registered()
    from cr_physics_upgrade import make_commonroad_batcher
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher, eval_plan, run_programs
    from spec2mpc.oracle.search import localize_card
    from spec2mpc.rubric.v2 import score as score_episode

    if g.get("cr_bench"):
        assert g["cr_bench"] not in CR_ALL_FORBIDDEN_BENCHES, f"Forbidden CR bench {g['cr_bench']}"
    seed = int(g["seed"])
    scene_j = g["scene"]

    card = localize_card(load_json(_resolve_card_path(g["card_path"])))
    pub, test = card.public, card.test
    assert pub.robot.name.lower() not in UNSEEN_ROBOTS, f"Unseen robot leaked: {pub.robot.name}"
    robot_use = _remap_robot(pub.robot)
    if pub.family in ("mobile_base", "quadruped", "humanoid") and isinstance(robot_use.runtime, dict):
        rt = dict(robot_use.runtime)
        if float(rt.get("horizon_s", 1.0)) > 1.5:
            rt["horizon_s"] = 1.5
        if float(rt.get("control_rate_hz", 25.0)) > 25.0:
            rt["control_rate_hz"] = 25.0
        robot_use = dataclasses.replace(robot_use, runtime=rt)
    elif pub.family == "quadrotor" and isinstance(robot_use.runtime, dict):
        rt = dict(robot_use.runtime)
        rt["horizon_s"] = min(float(rt.get("horizon_s", 0.5)), 0.5)
        rt["n_samples"] = max(int(rt.get("n_samples", 128)), 128)
        robot_use = dataclasses.replace(robot_use, runtime=rt)
    pub_use = dataclasses.replace(pub, robot=robot_use)

    uniq_d, refs = _dedup_programs(g["programs"])
    uniq_p = [Program.from_json(p) for p in uniq_d]
    is_cr_xml = bool(g.get("cr_bench"))
    use_cpu = robot_use.name.startswith("tg_") and not is_cr_xml
    if use_cpu:
        ep = eval_plan(robot_use)
        batcher = Batcher(robot_use, plan_coarse=True, plan_dt=0.02, backend="cpu", nthread=4)
    else:
        batcher, ep = make_commonroad_batcher(
            robot_use, stable_kart_plan=True, max_substep_s=0.01 if is_cr_xml else 0.02
        )

    def cb(tr: dict) -> dict:
        sc = score_episode(test, tr)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        coll = any((not v) for k, v in pp.items() if "no_contact" in k)
        mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else 0.0
        passed = bool(sc["success"]) and (not coll)
        prog_val = _continuous_progress(test, tr, float(sc.get("progress", 0.0)), pub_use.family)
        clear_norm = float(np.clip(mc / 1.0, 0.0, 1.0)) if (not coll and mc > 0.0) else 0.0
        return {
            "success": bool(sc["success"]),
            "pass": bool(passed),
            "collision": bool(coll),
            "min_clear_m": round(mc, 4),
            "clearance_norm": round(clear_norm, 4),
            "progress": round(prog_val, 4),
            "score": round(float(sc.get("score", 0.0)), 4),
            "sim_s": round(float(tr["t_s"][-1]) if len(tr.get("t_s", [])) else 0.0, 3),
        }

    cr_horizon_s = min(float(test.horizon_s), 35.0 if is_cr_xml else 65.0)
    raw_u = run_programs(
        pub_use,
        uniq_p,
        [seed] * len(uniq_p),
        cr_horizon_s,
        batcher,
        cb,
        replan_every=ep["replan_every"],
        stall_s=1.0,
        fall=None,
    )
    has_path = any(e.get("kind") == "path" for e in scene_j.get("entities", []))
    out = []
    for p_json, ui in zip(g["programs"], refs):
        r = dict(raw_u[ui])
        if "pass" not in r or r.get("status") == "invalid_reference":
            r = {
                "pass": False,
                "collision": False,
                "clearance_norm": 0.0,
                "progress": 0.0,
                "min_clear_m": -1.0,
                "status": r.get("status", "error"),
                "struct_pen": 0.0,
                "reward": -0.5,
            }
            out.append(r)
            continue
        pen = 0.10 if (has_path and missing_follow_path(p_json, scene_j, "kart")) else 0.0
        rew = (
            1.0 * float(r["pass"])
            + 0.25 * float(r["progress"])
            + 0.20 * float(r["clearance_norm"])
            - 0.60 * float(r["collision"])
            - pen
        )
        r["struct_pen"] = pen
        r["reward"] = round(float(rew), 5)
        out.append(r)
    if use_cpu:
        _drop_caches()
    return out


# ---------------------------------------------------------------------------
# Procedural / Legged / Air / Arm CPU Score Workers
# ---------------------------------------------------------------------------

_CPU_MANIFEST: str | None = None
_CPU_TYPES_DIR: str | None = None


def _cpu_init_worker(manifest_path: str | None = None, types_dir: str | None = None) -> None:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ensure_v6_registered(manifest_path, types_dir)


def _dense_procedural_reward(passed: bool, progress: float, score_val: float, coll: bool, fell: bool) -> float:
    if fell:
        return -0.50 - 0.25 * float(coll)
    return (
        1.0 * float(passed)
        + 0.35 * float(np.clip(progress, 0.0, 1.0))
        + 0.15 * float(np.clip(score_val, 0.0, 1.0))
        - 0.35 * float(coll)
    )


def _eval_hier_one(args: tuple[str, dict, int]) -> dict:
    """Run one quadruped/humanoid rollout using MjSimEnv + HierMPC on CPU with fall early-exit."""
    import yaml
    from spec2mpc.core import Program, load_json
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import TERMINAL
    from spec2mpc.oracle.batch import _fallen, _stalled_for_good, fall_rule, min_clearance
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.rubric.v2 import score as score_episode
    from spec2mpc.rubric.v2.graded import release_clearance_exempt

    card_path, prog_json, seed = args
    card = localize_card(load_json(_resolve_card_path(card_path)))
    pub, test = card.public, card.test
    assert pub.robot.name.lower() not in UNSEEN_ROBOTS, f"Unseen robot leaked: {pub.robot.name}"
    robot_use = _remap_robot(pub.robot)
    pub_use = dataclasses.replace(pub, robot=robot_use)

    cfg_p = ROOT / "configs/v2/robots" / f"{pub.family}.yaml"
    floor = (
        float(yaml.safe_load(cfg_p.read_text())["floors"]["min_clearance_m"])
        if cfg_p.exists()
        else float(robot_use.floors.get("min_clearance_m", 0.02))
    )
    target = next((p["args"][0] for p in test.predicates if p["pred"] in TARGET_PREDS and p.get("args")), None)
    targets = ground_truth_scene(card).attached(target) if target else set()
    exempt = release_clearance_exempt(test.predicates)
    fall = fall_rule(test, pub.family)

    prog = Program.from_json(prog_json)
    env = MjSimEnv(robot_use, seed=seed)
    env.reset(pub_use, seed)
    scene = env.observe()
    env.mpc.set_program(prog, scene)
    log, k, still = env._log_init(), 0, 0.0
    hier_horizon_s = min(float(test.horizon_s), 85.0)
    t_end = env.d.time + hier_horizon_s
    status, t_stop = "running", None
    stall_s, stall_v = 2.0, 0.02
    while True:
        if k % env.perc_every == 0:
            scene = env.observe()
        u = env.mpc.step(env.qpos(), env.qvel(), scene)
        if env.mpc.status in TERMINAL:
            if t_stop is None:
                status, t_stop = env.mpc.status, float(env.d.time)
            if status == "invalid_reference":
                env._apply(u)
                env._log(log)
                break
            if env.d.time >= t_stop + float(env.ecfg["settle_s"]) - 1e-9:
                break
        env._apply(u)
        env._log(log)
        k += 1
        if fall and _fallen(log, fall):
            status = "fell"
            break
        if env.d.time >= t_end - 1e-9:
            status = "timeout" if t_stop is None else status
            break
        still = still + env.mpc.dt if float(np.max(np.abs(env.d.qvel), initial=0.0)) < stall_v else 0.0
        if (
            t_stop is None
            and stall_s
            and still >= stall_s
            and env.d.time - (t_end - hier_horizon_s) >= 2.0
            and _stalled_for_good(env.mpc, t_end, float(env.d.time))
        ):
            status = "stalled"
            break

    if not log["t_s"]:
        env._log(log)
    tr = env._log_done(log, getattr(env.mpc, "info", {}))
    if t_stop is not None and status != "invalid_reference":
        tr["settle_from_s"] = np.asarray(t_stop, np.float64)
    if "min_clearance_m" not in tr:
        tr["min_clearance_m"] = min_clearance(tr, robot_use, env.gt0)

    if status == "invalid_reference":
        return {
            "pass": False,
            "collision": False,
            "fell": False,
            "score": 0.0,
            "progress": 0.0,
            "min_clear_m": -1.0,
            "reward": -0.5,
            "status": "invalid_reference",
            "sim_s": round(float(env.d.time), 3),
        }

    sc = score_episode(test, tr)
    pp = {k_: bool(v) for k_, v in sc.get("per_predicate", {}).items()}
    mc, bad = _release_terms(tr, exempt, targets)
    coll = bool(bad) or any((not v) for k_, v in pp.items() if "no_contact" in k_) or (mc < 0.0)
    fell = (status == "fell") or any((not v) for k_, v in pp.items() if "not_fallen" in k_)
    passed = bool(sc["success"]) and (mc >= floor) and (not coll) and (not fell)
    score_val = float(sc.get("score", 0.0))
    prog_val = _continuous_progress(test, tr, float(sc.get("progress", 0.0)), pub.family)
    rew = _dense_procedural_reward(passed, prog_val, score_val, coll, fell)
    return {
        "success": bool(sc["success"]),
        "pass": bool(passed),
        "collision": bool(coll),
        "fell": bool(fell),
        "min_clear_m": round(mc, 4),
        "score": round(score_val, 4),
        "progress": round(prog_val, 4),
        "reward": round(float(rew), 5),
        "status": status,
        "sim_s": round(float(tr["t_s"][-1]) if len(tr.get("t_s", [])) else 0.0, 3),
    }


def _eval_cpu_batch_group(g: dict, nthread: int = 4) -> list[dict]:
    """Score one procedural/robolab group with CPU Batcher (_SensorRollout, 0 MJX compile)."""
    import yaml
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher, eval_plan, fall_rule, run_programs
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.rubric.v2 import score as score_episode
    from spec2mpc.rubric.v2.graded import release_clearance_exempt

    ensure_v6_registered()
    seed = int(g["seed"])
    card = localize_card(load_json(_resolve_card_path(g["card_path"])))
    pub, test = card.public, card.test
    assert pub.robot.name.lower() not in UNSEEN_ROBOTS, f"Unseen robot leaked: {pub.robot.name}"
    robot_use = _remap_robot(pub.robot)
    if pub.family in ("mobile_base", "quadruped", "humanoid") and isinstance(robot_use.runtime, dict):
        rt = dict(robot_use.runtime)
        if float(rt.get("horizon_s", 1.0)) > 1.5:
            rt["horizon_s"] = 1.5
        if float(rt.get("control_rate_hz", 25.0)) > 25.0:
            rt["control_rate_hz"] = 25.0
        robot_use = dataclasses.replace(robot_use, runtime=rt)
    elif pub.family == "quadrotor" and isinstance(robot_use.runtime, dict):
        rt = dict(robot_use.runtime)
        rt["horizon_s"] = min(float(rt.get("horizon_s", 0.5)), 0.5)
        rt["n_samples"] = max(int(rt.get("n_samples", 128)), 128)
        robot_use = dataclasses.replace(robot_use, runtime=rt)
    pub_use = dataclasses.replace(pub, robot=robot_use)

    cfg_p = ROOT / "configs/v2/robots" / f"{pub.family}.yaml"
    floor = (
        float(yaml.safe_load(cfg_p.read_text())["floors"]["min_clearance_m"])
        if cfg_p.exists()
        else float(robot_use.floors.get("min_clearance_m", 0.02))
    )
    target = next((p["args"][0] for p in test.predicates if p["pred"] in TARGET_PREDS and p.get("args")), None)
    targets = ground_truth_scene(card).attached(target) if target else set()
    exempt = release_clearance_exempt(test.predicates)

    uniq_d, refs = _dedup_programs(g["programs"])
    uniq_p = [Program.from_json(p) for p in uniq_d]
    ep = eval_plan(robot_use)
    batcher = Batcher(
        robot_use,
        plan_coarse=ep["plan_coarse"],
        plan_dt=0.02,
        backend="cpu",
        nthread=nthread,
    )

    def cb(tr: dict) -> dict:
        sc = score_episode(test, tr)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        mc, bad = _release_terms(tr, exempt, targets)
        coll = bool(bad) or any((not v) for k, v in pp.items() if "no_contact" in k) or (mc < 0.0)
        fell = any((not v) for k, v in pp.items() if k.endswith(":not_fallen") or k.endswith(":kept_upright"))
        passed = bool(sc["success"]) and (mc >= floor) and (not coll) and (not fell)
        score_val = float(sc.get("score", 0.0))
        prog_val = _continuous_progress(test, tr, float(sc.get("progress", 0.0)), pub.family)
        rew = _dense_procedural_reward(passed, prog_val, score_val, coll, fell)
        return {
            "success": bool(sc["success"]),
            "pass": bool(passed),
            "collision": bool(coll),
            "fell": bool(fell),
            "min_clear_m": round(mc, 4),
            "score": round(score_val, 4),
            "progress": round(prog_val, 4),
            "reward": round(float(rew), 5),
            "sim_s": round(float(tr["t_s"][-1]) if len(tr.get("t_s", [])) else 0.0, 3),
        }

    stall_val = 2.0 if pub.family in ("mobile_base", "quadruped", "humanoid", "rover2d", "quadrotor") else 0.0
    proc_horizon_s = min(float(test.horizon_s), 85.0)
    raw_u = run_programs(
        pub_use,
        uniq_p,
        [seed] * len(uniq_p),
        proc_horizon_s,
        batcher,
        cb,
        replan_every=ep["replan_every"],
        stall_s=stall_val,
        fall=fall_rule(test, pub.family),
    )
    out = []
    for ui in refs:
        r = dict(raw_u[ui])
        if "reward" not in r or r.get("status") == "invalid_reference":
            r = {
                "pass": False,
                "collision": False,
                "fell": False,
                "score": 0.0,
                "progress": 0.0,
                "reward": -0.5,
                "status": r.get("status", "error"),
            }
        elif r.get("status") == "fell":
            r["fell"] = True
            r["pass"] = False
            r["reward"] = round(
                _dense_procedural_reward(False, float(r.get("progress", 0.0)), float(r.get("score", 0.0)), bool(r.get("collision", False)), True),
                5,
            )
        out.append(r)
    _drop_caches()
    return out


def score_procedural_group(g: dict, cpu_pool: ProcessPoolExecutor | None = None, cpu_workers: int = 8) -> list[dict]:
    """Score arm / quadruped / mobile_base_rover / quadrotor / humanoid groups cleanly on CPU."""
    ensure_v6_registered()
    from spec2mpc.core import load_json
    from spec2mpc.mpc.sampling.hier import has_policy
    from spec2mpc.oracle.search import localize_card

    card_p = _resolve_card_path(g["card_path"])
    card = localize_card(load_json(card_p))
    pub = card.public
    robot_use = _remap_robot(pub.robot)

    if pub.family in ("quadruped", "humanoid") and has_policy(robot_use):
        seed = int(g["seed"])
        uniq_d, refs = _dedup_programs(g["programs"])
        jobs = [(str(card_p), p, seed) for p in uniq_d]
        if cpu_pool is not None and len(jobs) > 1:
            uniq_res = list(cpu_pool.map(_eval_hier_one, jobs))
        else:
            uniq_res = [_eval_hier_one(j) for j in jobs]
        return [dict(uniq_res[ui]) for ui in refs]

    if cpu_pool is not None:
        fut = cpu_pool.submit(_eval_cpu_batch_group, g, max(2, min(4, cpu_workers)))
        return fut.result()
    return _eval_cpu_batch_group(g, nthread=max(2, min(4, cpu_workers)))


# ---------------------------------------------------------------------------
# Meta-World MT40 Domain (CPU, metaworld==3.0.0 + mujoco==3.3.7)
# ---------------------------------------------------------------------------

_MW_MT50 = None
_MW_TASKS_BY_ENV: dict[str, list[Any]] = {}


def _mw_init_worker() -> None:
    global _MW_MT50, _MW_TASKS_BY_ENV
    if _MW_MT50 is not None:
        return
    import metaworld

    _MW_MT50 = metaworld.MT50(seed=0)
    by_env: dict[str, list[Any]] = collections.defaultdict(list)
    for t in _MW_MT50.train_tasks:
        by_env[t.env_name].append(t)
    _MW_TASKS_BY_ENV = dict(by_env)


class _MT40TrainEnv:
    """Duck-typed MetaWorldMT10Env wrapper for strictly non-MT10 MT40 GRPO training."""

    def __init__(self, task_name: str, seed_idx: int = 0, max_steps: int = 500):
        assert task_name not in MT10_TASKS, f"MT10 task forbidden in GRPO: {task_name}"
        _mw_init_worker()
        self.task_name = task_name
        self.split = "eval"
        self.seed_idx = int(seed_idx)
        self.max_steps = int(max_steps)
        tlist = _MW_TASKS_BY_ENV[task_name]
        self._task = tlist[self.seed_idx % len(tlist)]
        self._reset_seed = self.seed_idx
        self.env = _MW_MT50.train_classes[task_name]()
        self.env.set_task(self._task)
        self.dt = float(self.env.dt)
        self.action_scale = float(self.env.action_scale)
        self.obs: np.ndarray | None = None
        self.steps = 0
        self.t_s = 0.0
        self._ever_success = False
        self._last_success = False
        self._first_success_step: int | None = None

    @property
    def tcp_pos(self) -> np.ndarray:
        return np.asarray(self.env.tcp_center, dtype=np.float64).copy()

    @property
    def hand_pos(self) -> np.ndarray:
        return np.asarray(self.obs[0:3], dtype=np.float64).copy()

    @property
    def mocap_pos(self) -> np.ndarray:
        return np.asarray(self.env.data.mocap_pos[0], dtype=np.float64).copy()

    @property
    def gripper_open(self) -> float:
        return float(self.obs[3])

    @property
    def obj_pos(self) -> np.ndarray:
        return np.asarray(self.obs[4:7], dtype=np.float64).copy()

    @property
    def goal_pos(self) -> np.ndarray:
        return np.asarray(self.obs[36:39], dtype=np.float64).copy()

    def reset(self):
        from vlcv5_grpo_prompts import mw_scene_from_env

        obs, _ = self.env.reset(seed=self._reset_seed)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps = 0
        self.t_s = 0.0
        self._ever_success = False
        self._last_success = False
        self._first_success_step = None
        return self.obs.copy(), mw_scene_from_env(self.env, self.obs, self.task_name, t_s=0.0)

    def step_xyz_gripper(self, action: np.ndarray):
        from vlcv5_grpo_prompts import mw_scene_from_env

        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        obs, _rew, _term, _trunc, info = self.env.step(a)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps += 1
        self.t_s = self.steps * self.dt
        s_now = bool(info.get("success", 0.0) > 0.5)
        self._last_success = s_now
        if s_now and not self._ever_success:
            self._ever_success = True
            self._first_success_step = self.steps
        done = self.steps >= self.max_steps
        return self.obs.copy(), mw_scene_from_env(self.env, self.obs, self.task_name, t_s=self.t_s), done

    def eval_result(self) -> dict[str, Any]:
        return {
            "task": self.task_name,
            "seed": self.seed_idx,
            "success": bool(self._ever_success),
            "success_final_step": bool(self._last_success),
            "first_success_step": self._first_success_step,
            "total_steps": self.steps,
            "sim_time_s": round(self.t_s, 4),
        }

    def close(self) -> None:
        self.env.close()


def _mw_eval_one(args: tuple[str, int, dict]) -> dict:
    task_name, seed_idx, prog_json = args
    mw_dir = str(L_BASE / "benchmarks" / "metaworld")
    if mw_dir not in sys.path:
        sys.path.insert(0, mw_dir)
    from sawyer_costscript_mpc import run_program_episode
    from spec2mpc.core import Program

    prog = Program.from_json(prog_json)
    env = _MT40TrainEnv(task_name, seed_idx=seed_idx, max_steps=500)
    try:
        tel = run_program_episode(env, prog, mpc_seed=seed_idx, record_traj=False)
    finally:
        env.close()
    ev = tel["eval"]
    final_pass = bool(ev["success_final_step"])
    any_pass = bool(ev["success"])
    first_step = ev.get("first_success_step")
    speed_norm = float(np.clip(1.0 - float(first_step) / 500.0, 0.0, 1.0)) if (any_pass and first_step) else 0.0
    stages = prog_json.get("stages", [])
    n_timeout = sum(1 for st in stages if (st.get("until") or {}).get("type") == "timeout")
    open_loop = is_timeout_only(prog_json) or (len(stages) >= 2 and n_timeout / max(len(stages), 1) > 0.6)
    pen = 0.15 if open_loop else 0.0
    d0 = max(float(tel.get("obj_dist_to_goal_start", 0.2)), 0.10)
    d1 = float(tel.get("obj_dist_to_goal_end", d0))
    prox = float(np.clip(1.0 - d1 / d0, 0.0, 1.0))
    rew = (
        1.0 * float(final_pass)
        + 0.30 * float(any_pass)
        + 0.20 * speed_norm
        - pen
        + (0.10 * prox if not any_pass else 0.0)
    )
    return {
        "pass": bool(final_pass),
        "final_pass": bool(final_pass),
        "any_pass": bool(any_pass),
        "speed_norm": round(speed_norm, 4),
        "prox": round(prox, 4),
        "struct_pen": pen,
        "reward": round(float(rew), 5),
        "sim_s": tel.get("sim_time_s", 0.0),
    }


def score_metaworld_group(g: dict, pool: ProcessPoolExecutor | None = None) -> list[dict]:
    task_name = str(g["mw_env_name"])
    assert task_name not in MT10_TASKS, f"MT10 task leaked into score worker: {task_name}"
    seed_idx = int(g.get("mw_seed", g.get("seed", 0)))
    uniq_d, refs = _dedup_programs(g["programs"])
    jobs = [(task_name, seed_idx, p) for p in uniq_d]
    if pool is not None and len(jobs) > 1:
        uniq_res = list(pool.map(_mw_eval_one, jobs))
    else:
        uniq_res = [_mw_eval_one(j) for j in jobs]
    return [dict(uniq_res[ui]) for ui in refs]


def score_group(
    g: dict,
    mw_pool: ProcessPoolExecutor | None = None,
    cpu_pool: ProcessPoolExecutor | None = None,
    cpu_workers: int = 8,
) -> list[dict]:
    stratum = g.get("stratum") or g.get("domain")
    dom = g["domain"]
    if stratum == "barn" or dom == "barn":
        return score_barn_group(g)
    if stratum == "commonroad_kart" or dom == "commonroad":
        return score_commonroad_group(g)
    if stratum == "metaworld" or dom == "metaworld":
        return score_metaworld_group(g, pool=mw_pool)
    if stratum in PROCEDURAL_STRATA or dom == "robolab":
        return score_procedural_group(g, cpu_pool=cpu_pool, cpu_workers=cpu_workers)
    raise ValueError(f"Unknown stratum/domain: {stratum} / {dom}")


def run_smoke_test(
    prompts_path: Path,
    domains: set[str],
    mw_workers: int,
    cpu_workers: int,
    manifest_path: str | None,
    types_dir: str | None,
) -> None:
    """Score 1 synthetic valid program per requested stratum/domain to verify registration, throughput, and rewards."""
    if domains != {"metaworld"}:
        reg_info = ensure_v6_registered(manifest_path, types_dir)
        print(f"[SMOKE] registered {reg_info}", flush=True)
    rows = [json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip()]
    by_key: dict[str, dict] = {}
    for r in rows:
        key = r.get("stratum") or r["domain"]
        if key in domains and key not in by_key:
            by_key[key] = r

    mw_pool = None
    cpu_pool = None
    mp_ctx = multiprocessing.get_context("spawn")
    if "metaworld" in domains:
        _mw_init_worker()
        mw_pool = ProcessPoolExecutor(
            max_workers=min(mw_workers, 4), initializer=_mw_init_worker, mp_context=mp_ctx
        )
    if domains & PROCEDURAL_STRATA:
        cpu_pool = ProcessPoolExecutor(
            max_workers=min(cpu_workers, 4),
            initializer=_cpu_init_worker,
            initargs=(manifest_path, types_dir),
            mp_context=mp_ctx,
        )

    try:
        for key in sorted(by_key):
            r = by_key[key]
            t0 = time.time()
            fam = r["family"]
            if key == "barn":
                progs = [
                    {
                        "stages": [{
                            "terms": [
                                {"type": "follow_path", "args": ["base", "route"], "params": {"w_progress": 8.0, "w_contour": 5.0, "v_ref_frac": 0.7}},
                                {"type": "pose_to", "args": ["base", "goal"], "params": {"w": 4.0}},
                                {"type": "clearance", "args": ["robot", "scene"], "params": {"margin_m": 0.12, "w": 15.0}},
                                {"type": "limit", "args": ["speed"], "params": {"value": 0.7}},
                            ],
                            "until": {"type": "dist_below", "args": ["base", "goal"], "params": {"d": 0.8}},
                        }]
                    }
                ] * 2
            elif key == "commonroad_kart":
                has_route = any(e["id"] == "route" for e in r["scene"]["entities"])
                terms = [{"type": "pose_to", "args": ["base", "goal"], "params": {"w": 5.0}}]
                if has_route:
                    terms.insert(0, {"type": "follow_path", "args": ["base", "route"], "params": {"w_progress": 8.0, "w_contour": 5.0, "v_ref_frac": 0.5}})
                terms.append({"type": "clearance", "args": ["robot", "scene"], "params": {"margin_m": 0.4, "w": 20.0}})
                progs = [{"stages": [{"terms": terms, "until": {"type": "timeout", "args": [], "params": {"t_s": 5.0}}}]}] * 2
            elif key == "metaworld":
                progs = [
                    {
                        "stages": [
                            {
                                "terms": [
                                    {"type": "pose_to", "args": ["ee", "obj"], "params": {"z_offset_m": 0.05, "w": 25.0}},
                                    {"type": "gripper", "args": ["open"], "params": {}},
                                ],
                                "until": {"type": "dist_below", "args": ["ee", "obj"], "params": {"d": 0.04}},
                            },
                            {
                                "terms": [
                                    {"type": "pose_to", "args": ["ee", "goal"], "params": {"w": 30.0}},
                                    {"type": "gripper", "args": ["close"], "params": {}},
                                ],
                                "until": {"type": "dist_below", "args": ["ee", "goal"], "params": {"d": 0.04}},
                            },
                        ]
                    }
                ] * 2
            else:
                f0 = "ee" if fam == "arm" else "base"
                tgt = next(
                    (e["id"] for e in r["scene"]["entities"] if e["kind"] in ("object", "region")),
                    r["scene"]["entities"][0]["id"],
                )
                progs = [
                    {
                        "stages": [{
                            "terms": [{"type": "pose_to", "args": [f0, tgt], "params": {"w": 10.0}}],
                            "until": {"type": "timeout", "args": [], "params": {"t_s": 2.0}},
                        }]
                    }
                ] * 2

            g = {
                "round": 0,
                "domain": r["domain"],
                "stratum": key,
                "task_id": r["task_id"],
                "card_path": r.get("card_path"),
                "barn_world": r.get("barn_world"),
                "barn_ot_s": r.get("barn_ot_s"),
                "floor_m": r.get("floor_m", 0.04),
                "cr_bench": r.get("cr_bench"),
                "mw_env_name": r.get("mw_env_name"),
                "mw_seed": r.get("mw_seed", 0),
                "scene": r["scene"],
                "seed": 0,
                "programs": progs,
            }
            res = score_group(g, mw_pool=mw_pool, cpu_pool=cpu_pool, cpu_workers=cpu_workers)
            print(f"[SMOKE {key}] tid={r['task_id']} wall={time.time()-t0:.1f}s res[0]={res[0]}", flush=True)
    finally:
        if mw_pool is not None:
            mw_pool.shutdown(wait=True)
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="")
    ap.add_argument("--domains", default="barn,commonroad_kart")
    ap.add_argument("--mw-workers", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=8)
    ap.add_argument("--idle-exit-min", type=float, default=240.0)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--types-dir", default="")
    ap.add_argument("--smoke-test", default="")
    a = ap.parse_args()

    domains = {d.strip() for d in a.domains.split(",") if d.strip()}
    manifest_p = a.manifest or None
    types_p = a.types_dir or None

    if a.smoke_test:
        run_smoke_test(Path(a.smoke_test), domains, a.mw_workers, a.cpu_workers, manifest_p, types_p)
        return

    assert a.root, "--root is required"
    if domains != {"metaworld"}:
        reg_info = ensure_v6_registered(manifest_p, types_p)
        print(f"[score] registered v6 robots={reg_info['robots']} types={reg_info['types']} domains={sorted(domains)}", flush=True)
    else:
        print(f"[score] metaworld-only worker starting (skipping v6 jax/taskgen registration)", flush=True)

    root = Path(a.root)
    pend, run, done = (root / "score" / s for s in ("pending", "running", "done"))
    for d in (pend, run, done):
        d.mkdir(parents=True, exist_ok=True)

    mw_pool = None
    cpu_pool = None
    mp_ctx = multiprocessing.get_context("spawn")
    if "metaworld" in domains:
        _mw_init_worker()
        mw_pool = ProcessPoolExecutor(max_workers=a.mw_workers, initializer=_mw_init_worker, mp_context=mp_ctx)
        print(f"[score] metaworld pool ready ({a.mw_workers} workers)", flush=True)
    if domains & PROCEDURAL_STRATA:
        cpu_pool = ProcessPoolExecutor(
            max_workers=a.cpu_workers,
            initializer=_cpu_init_worker,
            initargs=(manifest_p, types_p),
            mp_context=mp_ctx,
        )
        print(f"[score] procedural CPU pool ready ({a.cpu_workers} workers)", flush=True)
    if "commonroad_kart" in domains or "commonroad" in domains:
        _ensure_cr_upgrade()
        print("[score] commonroad T51c physics upgrade active", flush=True)

    tag = f"{os.uname().nodename}.{os.getpid()}"
    idle0 = time.time()
    try:
        while not (root / "DONE").exists() and not (root / "STOP").exists():
            f = claim_for_domains(pend, run, tag, domains)
            if f is None:
                if time.time() - idle0 > a.idle_exit_min * 60:
                    break
                time.sleep(3)
                continue
            hb = Heartbeat(f, 30.0)
            t0 = time.time()
            try:
                g = json.loads(f.read_text())
                res = score_group(g, mw_pool=mw_pool, cpu_pool=cpu_pool, cpu_workers=a.cpu_workers)
                write_json(
                    done / f.name.split("@", 1)[0],
                    {
                        "round": g["round"],
                        "domain": g["domain"],
                        "stratum": g.get("stratum", g["domain"]),
                        "task_id": g["task_id"],
                        "seed": g["seed"],
                        "results": res,
                        "wall_s": round(time.time() - t0, 2),
                        "worker": tag,
                    },
                )
                print(
                    f"{time.strftime('%H:%M:%S')} [{g.get('stratum', g['domain'])}] {f.name} "
                    f"rew={[round(x['reward'], 2) for x in res]} pass={sum(bool(x['pass']) for x in res)}/{len(res)} "
                    f"{time.time()-t0:.1f}s",
                    flush=True,
                )
                hb.stop()
                f.unlink(missing_ok=True)
            except Exception as e:  # noqa: BLE001
                hb.stop()
                g = json.loads(f.read_text())
                write_json(
                    done / f.name.split("@", 1)[0],
                    {
                        "round": g["round"],
                        "domain": g["domain"],
                        "stratum": g.get("stratum", g["domain"]),
                        "task_id": g["task_id"],
                        "seed": g["seed"],
                        "results": [
                            {"pass": False, "reward": -0.5, "collision": False, "fell": False, "error": repr(e)[:300]}
                            for _ in g["programs"]
                        ],
                        "wall_s": round(time.time() - t0, 2),
                        "worker": tag,
                    },
                )
                print(f"{time.strftime('%H:%M:%S')} {f.name} FAILED {e!r}", flush=True)
                f.unlink(missing_ok=True)
            idle0 = time.time()
    finally:
        if mw_pool is not None:
            mw_pool.shutdown(wait=True)
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True)


if __name__ == "__main__":
    main()

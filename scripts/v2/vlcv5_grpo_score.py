"""Unified 4-domain verifiable physics score worker for VLC-v5 Multi-Domain Physics-GRPO.

Claims atomic group files from <root>/score/pending -> running -> done:
  Filename convention: r<round:04d>__<domain>__<stem>.json
  - `--domains barn,commonroad,robolab` runs under Scholar's GB10 MJX env ($L/arm/python).
  - `--domains metaworld` runs under Scholar's GB10 Meta-World env (mw_arm_site, metaworld==3.0.0, mujoco==3.3.7).

Domain rewards (per #106):
  1. BARN train (disjoint clean worlds, default/fast/careful, floor_m=0.04):
       R = 1.0*pass + 0.35*speed_norm + 0.20*clearance_norm - 0.5*collision - 0.10*bad_struct
           (+ 0.15*progress tie-breaker when !pass)
  2. CommonRoad / Kart train (disjoint non-eval XMLs + clean generated kart, T51c + cr_physics_upgrade):
       R = 1.0*pass + 0.25*progress + 0.20*clearance_norm - 0.6*collision - 0.10*missing_fp
  3. Meta-World MT40 train (strictly non-MT10 tasks, metaworld==3.0.0, Sawyer 4-DOF OSC):
       R = 1.0*final_pass + 0.30*any_pass + 0.20*speed_norm - 0.15*open_loop_pen
           (+ 0.10*prox tie-breaker when !any_pass)
  4. RoboLab train cards (balanced arm/quadruped/mobile_base/humanoid, 0 Spot/UR5e/Omni, 0 heldout):
       R = 1.0*pass + 0.25*max(score, 0) - 0.5*collision (+ 0.15*progress tie-breaker when !pass)

Usage:
  python scripts/v2/vlcv5_grpo_score.py --root R --domains barn,commonroad,robolab [--idle-exit-min 240]
  python scripts/v2/vlcv5_grpo_score.py --root R --domains metaworld [--mw-workers 8] [--idle-exit-min 240]
  python scripts/v2/vlcv5_grpo_score.py --smoke-test PROMPTS.jsonl --domains ...
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(os.environ.get("SPEC2MPC_ROOT", Path(__file__).resolve().parent.parent.parent))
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

TARGET_PREDS = ("in_region", "at", "kept_on", "held", "on", "open_frac")
ARM_SUPPORTS = ("table_0", "floor")
L_BASE = Path("/scratch/scholar/manors/languagespec")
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


def claim_for_domains(pending: Path, running: Path, tag: str, domains: set[str]) -> Path | None:
    """Atomically claim the oldest pending group file matching one of `domains`."""
    running.mkdir(parents=True, exist_ok=True)
    for f in sorted(pending.glob("*.json"), key=lambda p: p.name):
        parts = f.name.split("__", 2)
        if len(parts) < 3:
            continue
        dom = parts[1]
        if dom not in domains:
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
    return dataclasses.replace(robot, mjcf_path=p)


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


# ---------------------------------------------------------------------------
# MJX Domains: BARN, CommonRoad/Kart, RoboLab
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
    for stp in trace.get("contacts", []):
        cur = {
            o
            for c in stp
            for r_, o in ((c[0], c[1]), (c[1], c[0]))
            if r_.startswith("robot") and not o.startswith("robot") and o not in targets
        }
        for o in cur - prev:
            ev[o] += 1
        prev = cur
    return mc, {o: n for o, n in ev.items() if o not in ARM_SUPPORTS}


def score_barn_group(g: dict) -> list[dict]:
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher, eval_plan, run_programs
    from spec2mpc.rubric.v2 import score as score_episode

    bw = int(g["barn_world"])
    assert bw not in BARN_FORBIDDEN_WORLDS, f"Forbidden BARN world {bw}"
    floor_m = float(g.get("floor_m", 0.04))
    ot_s = float(g.get("barn_ot_s", 5.0))
    seed = int(g["seed"])
    scene_j = g["scene"]

    card = load_json(Path(g["card_path"]))
    pub, test = card.public, card.test
    robot_use = _remap_robot(pub.robot)
    robot_use = dataclasses.replace(robot_use, floors={**robot_use.floors, "min_clearance_m": floor_m})
    pub_use = dataclasses.replace(pub, robot=robot_use)

    uniq_d, refs = _dedup_programs(g["programs"])
    uniq_p = [Program.from_json(p) for p in uniq_d]
    ep = eval_plan(robot_use)
    batcher = Batcher(robot_use, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])

    def cb(tr: dict) -> dict:
        sc = score_episode(test, tr)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        coll = any((not v) for k, v in pp.items() if "no_contact" in k)
        mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else -1.0
        hit_s = _barn_sim_time(tr)
        passed = bool(sc["success"]) and (not coll) and (mc >= floor_m)
        speed_norm = float(np.clip((8.0 * ot_s - hit_s) / max(6.0 * ot_s, 1e-6), 0.0, 1.0)) if passed else 0.0
        clear_norm = float(np.clip(mc / 0.30, 0.0, 1.0)) if (not coll and mc > 0.0) else 0.0
        prog_val = float(sc.get("progress", 0.0))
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
        pub_use, uniq_p, [seed] * len(uniq_p), test.horizon_s, batcher, cb,
        replan_every=ep["replan_every"], stall_s=1.0, fall=None,
    )
    out = []
    for p_json, ui in zip(g["programs"], refs):
        r = dict(raw_u[ui])
        if "pass" not in r or r.get("status") == "invalid_reference":
            r = {"pass": False, "collision": False, "speed_norm": 0.0, "clearance_norm": 0.0,
                 "progress": 0.0, "min_clear_m": -1.0, "status": r.get("status", "error"),
                 "struct_pen": 0.0, "reward": -0.5}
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
    return out


def score_commonroad_group(g: dict) -> list[dict]:
    _ensure_cr_upgrade()
    from cr_physics_upgrade import make_commonroad_batcher
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import run_programs
    from spec2mpc.oracle.search import localize_card
    from spec2mpc.rubric.v2 import score as score_episode

    if g.get("cr_bench"):
        assert g["cr_bench"] not in CR_ALL_FORBIDDEN_BENCHES, f"Forbidden CR bench {g['cr_bench']}"
    seed = int(g["seed"])
    scene_j = g["scene"]

    card = localize_card(load_json(Path(g["card_path"])))
    pub, test = card.public, card.test
    robot_use = _remap_robot(pub.robot)
    if pub.family in ("mobile_base", "quadruped", "humanoid") and isinstance(robot_use.runtime, dict):
        rt = dict(robot_use.runtime)
        if float(rt.get("horizon_s", 1.0)) > 1.5:
            rt["horizon_s"] = 1.5
        if float(rt.get("control_rate_hz", 25.0)) > 25.0:
            rt["control_rate_hz"] = 25.0
        robot_use = dataclasses.replace(robot_use, runtime=rt)
    pub_use = dataclasses.replace(pub, robot=robot_use)

    uniq_d, refs = _dedup_programs(g["programs"])
    uniq_p = [Program.from_json(p) for p in uniq_d]
    is_cr_xml = bool(g.get("cr_bench"))
    batcher, ep = make_commonroad_batcher(
        robot_use, stable_kart_plan=True, max_substep_s=0.01 if is_cr_xml else 0.02
    )

    def cb(tr: dict) -> dict:
        sc = score_episode(test, tr)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        coll = any((not v) for k, v in pp.items() if "no_contact" in k)
        mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else 0.0
        passed = bool(sc["success"]) and (not coll)
        prog_val = float(sc.get("progress", 0.0))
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

    raw_u = run_programs(
        pub_use, uniq_p, [seed] * len(uniq_p), test.horizon_s, batcher, cb,
        replan_every=ep["replan_every"], stall_s=1.0, fall=None,
    )
    out = []
    for p_json, ui in zip(g["programs"], refs):
        r = dict(raw_u[ui])
        if "pass" not in r or r.get("status") == "invalid_reference":
            r = {"pass": False, "collision": False, "clearance_norm": 0.0, "progress": 0.0,
                 "min_clear_m": -1.0, "status": r.get("status", "error"),
                 "struct_pen": 0.0, "reward": -0.5}
            out.append(r)
            continue
        pen = 0.10 if missing_follow_path(p_json, scene_j, "kart") else 0.0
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
    return out


def score_robolab_group(g: dict) -> list[dict]:
    import yaml
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher, eval_plan, fall_rule, run_programs
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.rubric.v2 import score as score_episode
    from spec2mpc.rubric.v2.graded import release_clearance_exempt

    seed = int(g["seed"])
    card = localize_card(load_json(Path(g["card_path"])))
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
    pub_use = dataclasses.replace(pub, robot=robot_use)

    cfg_p = ROOT / "configs/v2/robots" / f"{pub.family}.yaml"
    floor = float(yaml.safe_load(cfg_p.read_text())["floors"]["min_clearance_m"]) if cfg_p.exists() else float(
        robot_use.floors.get("min_clearance_m", 0.02)
    )
    target = next((p["args"][0] for p in test.predicates if p["pred"] in TARGET_PREDS), None)
    targets = ground_truth_scene(card).attached(target) if target else set()
    exempt = release_clearance_exempt(test.predicates)

    uniq_d, refs = _dedup_programs(g["programs"])
    uniq_p = [Program.from_json(p) for p in uniq_d]
    ep = eval_plan(robot_use)
    batcher = Batcher(robot_use, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])

    def cb(tr: dict) -> dict:
        sc = score_episode(test, tr)
        pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
        mc, bad = _release_terms(tr, exempt, targets)
        coll = bool(bad) or any((not v) for k, v in pp.items() if "no_contact" in k) or (mc < 0.0)
        passed = bool(sc["success"]) and (mc >= floor) and (not coll)
        score_val = float(sc.get("score", 0.0))
        prog_val = float(sc.get("progress", 0.0))
        rew = (
            1.0 * float(passed)
            + 0.25 * max(score_val, 0.0)
            - 0.50 * float(coll)
            + (0.15 * prog_val if not passed else 0.0)
        )
        return {
            "success": bool(sc["success"]),
            "pass": bool(passed),
            "collision": bool(coll),
            "min_clear_m": round(mc, 4),
            "score": round(score_val, 4),
            "progress": round(prog_val, 4),
            "reward": round(float(rew), 5),
            "sim_s": round(float(tr["t_s"][-1]) if len(tr.get("t_s", [])) else 0.0, 3),
        }

    stall_val = 2.0 if pub.family in ("mobile_base", "quadruped", "humanoid") else 0.0
    raw_u = run_programs(
        pub_use, uniq_p, [seed] * len(uniq_p), test.horizon_s, batcher, cb,
        replan_every=ep["replan_every"], stall_s=stall_val, fall=fall_rule(test, pub.family),
    )
    out = []
    for ui in refs:
        r = dict(raw_u[ui])
        if "reward" not in r or r.get("status") == "invalid_reference":
            r = {"pass": False, "collision": False, "score": 0.0, "progress": 0.0,
                 "reward": -0.5, "status": r.get("status", "error")}
        out.append(r)
    return out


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
        self.split = "eval"  # enables official info["success"] recording on MT40 train tasks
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
    # Open-loop timeout-only penalty (-0.15) to reinforce closed-loop dist_below + final hold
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


def score_group(g: dict, mw_pool: ProcessPoolExecutor | None = None) -> list[dict]:
    dom = g["domain"]
    if dom == "barn":
        return score_barn_group(g)
    if dom == "commonroad":
        return score_commonroad_group(g)
    if dom == "robolab":
        return score_robolab_group(g)
    if dom == "metaworld":
        return score_metaworld_group(g, pool=mw_pool)
    raise ValueError(f"Unknown domain: {dom}")


def run_smoke_test(prompts_path: Path, domains: set[str], mw_workers: int) -> None:
    """Score 1 synthetic valid program per requested domain to verify throughput and rewards."""
    rows = [json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip()]
    by_dom: dict[str, dict] = {}
    for r in rows:
        if r["domain"] in domains and r["domain"] not in by_dom:
            by_dom[r["domain"]] = r

    mw_pool = None
    if "metaworld" in domains:
        _mw_init_worker()
        mw_pool = ProcessPoolExecutor(max_workers=min(mw_workers, 4), initializer=_mw_init_worker)

    try:
        for dom in sorted(by_dom):
            r = by_dom[dom]
            t0 = time.time()
            # Build a simple valid probe program for this domain
            if dom == "barn":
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
            elif dom == "commonroad":
                has_route = any(e["id"] == "route" for e in r["scene"]["entities"])
                terms = [{"type": "pose_to", "args": ["base", "goal"], "params": {"w": 5.0}}]
                if has_route:
                    terms.insert(0, {"type": "follow_path", "args": ["base", "route"], "params": {"w_progress": 8.0, "w_contour": 5.0, "v_ref_frac": 0.5}})
                terms.append({"type": "clearance", "args": ["robot", "scene"], "params": {"margin_m": 0.4, "w": 20.0}})
                progs = [{"stages": [{"terms": terms, "until": {"type": "timeout", "args": [], "params": {"t_s": 5.0}}}]}] * 2
            elif dom == "metaworld":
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
            else:  # robolab
                f0 = "ee" if r["family"] == "arm" else "base"
                tgt = next((e["id"] for e in r["scene"]["entities"] if e["kind"] in ("object", "region")), r["scene"]["entities"][0]["id"])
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
                "domain": dom,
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
            res = score_group(g, mw_pool=mw_pool)
            print(f"[SMOKE {dom}] tid={r['task_id']} wall={time.time()-t0:.1f}s res[0]={res[0]}", flush=True)
    finally:
        if mw_pool is not None:
            mw_pool.shutdown(wait=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="")
    ap.add_argument("--domains", default="barn,commonroad,robolab")
    ap.add_argument("--mw-workers", type=int, default=8)
    ap.add_argument("--idle-exit-min", type=float, default=240.0)
    ap.add_argument("--smoke-test", default="")
    a = ap.parse_args()

    domains = {d.strip() for d in a.domains.split(",") if d.strip()}
    if a.smoke_test:
        run_smoke_test(Path(a.smoke_test), domains, a.mw_workers)
        return

    assert a.root, "--root is required"
    root = Path(a.root)
    pend, run, done = (root / "score" / s for s in ("pending", "running", "done"))
    for d in (pend, run, done):
        d.mkdir(parents=True, exist_ok=True)

    mw_pool = None
    if "metaworld" in domains:
        _mw_init_worker()
        mw_pool = ProcessPoolExecutor(max_workers=a.mw_workers, initializer=_mw_init_worker)
        print(f"[score] metaworld pool ready ({a.mw_workers} workers)", flush=True)
    if "commonroad" in domains:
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
                res = score_group(g, mw_pool=mw_pool)
                write_json(
                    done / f.name.split("@", 1)[0],
                    {
                        "round": g["round"],
                        "domain": g["domain"],
                        "task_id": g["task_id"],
                        "seed": g["seed"],
                        "results": res,
                        "wall_s": round(time.time() - t0, 2),
                        "worker": tag,
                    },
                )
                print(
                    f"{time.strftime('%H:%M:%S')} [{g['domain']}] {f.name} "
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
                        "task_id": g["task_id"],
                        "seed": g["seed"],
                        "results": [
                            {"pass": False, "reward": 0.0, "collision": False, "error": repr(e)[:300]}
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


if __name__ == "__main__":
    main()

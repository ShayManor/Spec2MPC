"""Multiprocessed Meta-World MT40 (STRICTLY non-MT10) live rollout verifier & R=1 repair harvester.

Runs on a Scholar x86 CPU node via /scratch/scholar/manors/languagespec/venv_mw/bin/python (metaworld==3.0.0).
Keeps ONLY final-step holding passing programs with ZERO open-loop timeout-only manipulation stages!
Also harvests native R=1 rubric-free physics repair rows using SawyerCostScriptMPC stage logs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

L = Path("/scratch/scholar/manors/languagespec")
V5 = L / "vlc_v5"
sys.path.insert(0, str(V5 / "scripts"))
sys.path.insert(0, str(L / "code_repo_head"))
sys.path.insert(0, str(L / "benchmarks/metaworld"))

import metaworld  # noqa: E402
import numpy as np  # noqa: E402
from metaworld_env import sawyer_robot_spec  # noqa: E402
from sawyer_costscript_mpc import SawyerCostScriptMPC  # noqa: E402
from spec2mpc.core import Entity, Program, Scene  # noqa: E402
from vlcv5_holdout import MT10_TASKS, is_timeout_only  # noqa: E402
from vlcv5_stage_mw40_scholar import build_mw40_scene  # noqa: E402


class _MT40EnvAdapter:
    """Thin adapter exposing the exact interface SawyerCostScriptMPC expects for any non-MT10 MT40 task."""

    def __init__(self, task_name: str, seed_idx: int, max_steps: int = 500):
        assert task_name not in MT10_TASKS, f"FORBIDDEN MT10 task: {task_name}"
        self.task_name = task_name
        self.seed_idx = int(seed_idx)
        self.max_steps = int(max_steps)
        mt50 = metaworld.MT50(seed=42)
        tlist = [t for t in mt50.train_tasks if t.env_name == task_name]
        self._task = tlist[self.seed_idx]
        self.env = mt50.train_classes[task_name]()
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
    def mocap_low(self) -> np.ndarray:
        return np.asarray(getattr(self.env, "mocap_low", [-0.5, 0.35, 0.01]), dtype=np.float64)

    @property
    def mocap_high(self) -> np.ndarray:
        return np.asarray(getattr(self.env, "mocap_high", [0.5, 1.0, 0.55]), dtype=np.float64)

    @property
    def gripper_open(self) -> float:
        return float(self.obs[3])

    @property
    def obj_pos(self) -> np.ndarray:
        return np.asarray(self.obs[4:7], dtype=np.float64).copy()

    @property
    def goal_pos(self) -> np.ndarray:
        return np.asarray(self.obs[36:39], dtype=np.float64).copy()

    def reset(self) -> tuple[np.ndarray, Scene]:
        obs, _ = self.env.reset(seed=self.seed_idx)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps = 0
        self.t_s = 0.0
        self._ever_success = False
        self._last_success = False
        self._first_success_step = None
        return self.obs.copy(), self.get_scene()

    def get_scene(self) -> Scene:
        return build_mw40_scene(self.env, self.obs, self.task_name)

    def step_xyz_gripper(self, action: np.ndarray) -> tuple[np.ndarray, Scene, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        obs, rew, term, trunc, info = self.env.step(act)
        self.obs = np.asarray(obs, dtype=np.float64)
        self.steps += 1
        self.t_s = self.steps * self.dt
        s = bool(info.get("success", 0.0) > 0.5)
        self._last_success = s
        if s:
            self._ever_success = True
            if self._first_success_step is None:
                self._first_success_step = self.steps
        done = bool(term or trunc or self.steps >= self.max_steps)
        return self.obs.copy(), self.get_scene(), done, info

    def close(self) -> None:
        self.env.close()


def rollout_one(env: _MT40EnvAdapter, prog_d: dict, mpc_seed: int = 0) -> dict[str, Any]:
    """Run one CostScript program in Meta-World MT40 and return final-step success + rubric-free physics logs."""
    _, scene = env.reset()
    init_obj = env.obj_pos.copy()
    init_goal = env.goal_pos.copy()
    mpc = SawyerCostScriptMPC(dt_s=env.dt, action_scale=env.action_scale, seed=mpc_seed)
    mpc.set_program(Program.from_json(prog_d), seed=mpc_seed)

    done = False
    while not done and env.steps < env.max_steps:
        act = mpc.step(
            env.tcp_pos,
            env.mocap_pos,
            env.hand_pos,
            env.gripper_open,
            scene,
            env.mocap_low,
            env.mocap_high,
        )
        _, scene, done, _ = env.step_xyz_gripper(act)
        if mpc.status == "done":
            # Hold final position for remaining steps up to 40 hold steps so final-step holding is strictly verified!
            hold_end = min(env.max_steps, env.steps + 40)
            while not done and env.steps < hold_end:
                hold_act = np.array([0.0, 0.0, 0.0, mpc._grip_act], dtype=np.float32)
                _, scene, done, _ = env.step_xyz_gripper(hold_act)
            break

    final_obj = env.obj_pos.copy()
    final_tcp = env.tcp_pos.copy()
    obj_disp = float(np.linalg.norm(final_obj - init_obj))
    obj_to_goal = float(np.linalg.norm(final_obj - init_goal))
    ee_to_goal = float(np.linalg.norm(final_tcp - init_goal))
    return {
        "final_success": bool(env._last_success),
        "ever_success": bool(env._ever_success),
        "steps": int(env.steps),
        "time_s": round(float(env.t_s), 3),
        "status": mpc.status,
        # Strictly rubric-free physical measurements for R=1 repair feedback:
        "phys_diag": {
            "time_s": round(float(env.t_s), 2),
            "status": mpc.status,
            "ee_end": [round(float(x), 3) for x in final_tcp],
            "obj_end": [round(float(x), 3) for x in final_obj],
            "goal_pos": [round(float(x), 3) for x in init_goal],
            "obj_disp_m": round(obj_disp, 3),
            "obj_to_goal_m": round(obj_to_goal, 3),
            "ee_to_goal_m": round(ee_to_goal, 3),
            "grip_open": round(float(env.gripper_open), 2),
            "stage_logs": mpc._stage_logs[-6:],
        },
    }


def format_mw_repair_feedback(failed_prog: dict, phys_diag: dict) -> str:
    return (
        "Previous attempt program:\n"
        f"{json.dumps(failed_prog, separators=(',', ':'))}\n"
        "Observed Sawyer dry-run physics measurements:\n"
        f"{json.dumps(phys_diag, separators=(',', ':'))}\n"
        "Revise the multi-stage closed-loop program (using relative offsets on obj/goal, dist_below, and explicit gripper actions) "
        "so the object physically reaches and holds at the goal."
    )


def eval_task_group(args: tuple[str, list[tuple[dict, list[dict]]]]) -> list[dict]:
    task_name, items = args
    assert task_name not in MT10_TASKS
    out_rows = []
    for pr, progs in items:
        seed_idx = int(pr["seed_idx"])
        clean_progs = [p for p in progs if not is_timeout_only(p)]
        if not clean_progs:
            continue
        env = _MT40EnvAdapter(task_name, seed_idx)
        passing = []
        failing = []
        try:
            for p in clean_progs:
                r = rollout_one(env, p, mpc_seed=0)
                if r["final_success"]:
                    passing.append((p, r))
                else:
                    failing.append((p, r))
        finally:
            env.close()

        if passing:
            best_p, best_r = min(passing, key=lambda pr_: (pr_[1]["time_s"], pr_[1]["phys_diag"]["obj_to_goal_m"]))
            out_rows.append({
                "task_id": pr["task_id"],
                "stem": pr["stem"],
                "family": "arm",
                "source": "metaworld",
                "mw_env_name": task_name,
                "origin": "rft_mw40",
                "is_repair": False,
                "metrics": {k: v for k, v in best_r.items() if k != "phys_diag"},
                "command": pr["command"],
                "robot": pr["robot"],
                "scene": pr["scene"],
                "program": best_p,
                "rationale": None,
                "feedback": None,
            })
            if failing:
                # Pick informative failure (prefer one that tried to move or reached near obj)
                fail_p, fail_r = sorted(
                    failing,
                    key=lambda fr: fr[1]["phys_diag"]["obj_to_goal_m"],
                )[0]
                out_rows.append({
                    "task_id": pr["task_id"],
                    "stem": pr["stem"],
                    "family": "arm",
                    "source": "metaworld",
                    "mw_env_name": task_name,
                    "origin": "rft_mw40_repair",
                    "is_repair": True,
                    "metrics": {k: v for k, v in best_r.items() if k != "phys_diag"},
                    "command": pr["command"],
                    "robot": pr["robot"],
                    "scene": pr["scene"],
                    "program": best_p,
                    "rationale": None,
                    "feedback": format_mw_repair_feedback(fail_p, fail_r["phys_diag"]),
                })
    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    ddir = V5 / "rft_mw"
    prompts = {json.loads(l)["stem"]: json.loads(l) for l in (ddir / "prompts.jsonl").read_text().splitlines() if l.strip()}
    samples = [json.loads(l) for l in (ddir / "samples_all.jsonl").read_text().splitlines() if l.strip()]

    by_task: dict[str, list[tuple[dict, list[dict]]]] = {}
    for s in samples:
        stem = s["stem"]
        if stem not in prompts:
            continue
        pr = prompts[stem]
        tname = pr["mw_env_name"]
        assert tname not in MT10_TASKS
        by_task.setdefault(tname, []).append((pr, s.get("programs") or []))

    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(eval_task_group, (tn, its)): tn for tn, its in sorted(by_task.items())}
        done_n = 0
        for fut in as_completed(futs):
            tn = futs[fut]
            rows = fut.result()
            all_rows.extend(rows)
            done_n += 1
            n_p = sum(1 for r in rows if not r["is_repair"])
            n_r = sum(1 for r in rows if r["is_repair"])
            print(f"  [mw40 {done_n}/{len(futs)}] {tn}: pass={n_p}, repair={n_r} ({time.time()-t0:.1f}s)", flush=True)

    out_p = ddir / "verified_all.jsonl"
    out_p.write_text("".join(json.dumps(x) + "\n" for x in all_rows))
    tot_p = sum(1 for r in all_rows if not r["is_repair"])
    tot_r = sum(1 for r in all_rows if r["is_repair"])
    print(f"[mw40 DONE] {len(all_rows)} rows (pass={tot_p}, repair={tot_r}) -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

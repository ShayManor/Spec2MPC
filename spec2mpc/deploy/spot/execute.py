"""Runs a program on a SpotBody (the twin or the robot) and stops it when something is wrong."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import mujoco
import numpy as np

from spec2mpc.core import Entity, Program, Scene
from spec2mpc.deploy.spot.interface import SpotBody, SpotCommand, SpotState, rot_z
from spec2mpc.deploy.spot.planner import SpotArmMPC


MOVED_M, TIPPED_M = 0.06, 0.02  # an object that moves this far, or drops this much, before the grasp was knocked

MIN_BODY_Z_M = 0.30  # body centre height below which Spot is no longer standing


@dataclass
class RunResult:
    status: str  # done, timeout, invalid_reference, stopped
    reason: str
    log: list[dict] = field(default_factory=list)


def _pose(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).reshape(-1))
    return np.r_[p, q]


def with_frames(scene: Scene, st: SpotState) -> Scene:
    """The perceived scene plus the robot frames; an object in a closed, holding gripper rides on ee."""
    ents = []
    for e in scene.entities:
        held = st.holding and e.kind == "object" and np.linalg.norm(e.pose[:3] - st.hand_pos) < 0.12
        ents.append(dataclasses.replace(e, parent="ee") if held else e)
    ents.append(Entity("base", "base", "robot_frame", _pose(st.base[:3], rot_z(st.base[3])), None, None, None))
    ents.append(Entity("ee", "ee", "robot_frame", _pose(st.hand_pos, st.hand_mat), None, None, None))
    return Scene(ents, None, st.t_s)


def run(body: SpotBody, mpc: SpotArmMPC, program: Program, max_s: float = 180.0) -> RunResult:
    st = body.state()
    mpc.set_program(program, with_frames(body.scene(), st))
    log, t0, grasped = [], st.t_s, False
    at = {e.id: e.pose[:3].copy() for e in body.scene().entities if e.kind == "object"}
    while True:
        st = body.state()
        sc = with_frames(body.scene(), st)
        before = mpc.stage_index
        cmd = mpc.step(st, sc)
        log.append({"t_s": st.t_s, "stage": mpc.stage_index, "base": st.base.tolist(), "hand": st.hand_pos.tolist(),
                    "base_vel": st.base_vel.tolist(), "cmd_base": np.asarray(cmd.base_vel).tolist(),
                    "cmd_hand": np.asarray(cmd.hand_vel).tolist(), "gripper": cmd.gripper, "holding": st.holding,
                    "objects": {e.id: e.pose[:3].tolist() for e in sc.entities if e.kind == "object"}})
        if st.base[2] < MIN_BODY_Z_M:
            body.command(SpotCommand(), mpc.dt)
            return RunResult("stopped", "body dropped", log)
        closed = program.stages[before].until.type == "gripper_closed" and (
            mpc.stage_index > before or mpc.status == "done")
        if closed and not st.holding:
            body.command(SpotCommand(), mpc.dt)
            return RunResult("stopped", "missed grasp", log)
        grasped |= closed
        if grasped and not st.holding and cmd.gripper != "open" and not _opened(program, mpc.stage_index):
            body.command(SpotCommand(), mpc.dt)
            return RunResult("stopped", "dropped object", log)
        for e in sc.entities:
            if e.id in at and not grasped and not st.holding and (
                    np.linalg.norm(e.pose[:3] - at[e.id]) > MOVED_M or at[e.id][2] - e.pose[2] > TIPPED_M):
                body.command(SpotCommand(), mpc.dt)
                return RunResult("stopped", f"{e.id} moved before the grasp", log)
        body.command(cmd, mpc.dt)
        if mpc.status in ("done", "timeout", "invalid_reference"):
            return RunResult(mpc.status, "; ".join(mpc.info["errors"]), log)
        if st.t_s - t0 > max_s:
            return RunResult("stopped", "time limit", log)


def _opened(program: Program, stage: int) -> bool:
    # whether the last gripper command up to this stage is open
    g = [t.args[0] for s in program.stages[:stage + 1] for t in s.terms if t.type == "gripper"]
    return bool(g) and g[-1] == "open"

"""What the planner sees of Spot and what it commands; the MuJoCo twin and the real robot share it.

World frame: z up, floor at z = 0. The body yaw frame is at the body centre, x forward, without roll and pitch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from spec2mpc.core import RobotSpec, Scene, load_family_config

# the hand points forward and 60 degrees down, rolled so the jaw opens sideways. Pitched this far, the wrist and forearm
# stay 0.11 m above the pinch point, so they keep the 0.1 m floor over a table. Columns: hand axes, body yaw frame
_P = np.radians(60.0)
HAND_MAT = (np.array([[np.cos(_P), 0.0, np.sin(_P)], [0.0, 1.0, 0.0], [-np.sin(_P), 0.0, np.cos(_P)]])
            @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]))
# pinch point positions the arm reaches with HAND_MAT, measured by IK on the Menagerie spot_arm model (body at 0.46 m)
REACH_LO, REACH_HI = np.array([0.62, -0.20, 0.50]), np.array([0.95, 0.20, 0.95])  # x, y body yaw frame, z above floor
HAND_HOME = np.array([0.70, 0.0, 0.88])
# the wrist sits WRIST back from the pinch point; past ARM_MAX_M from the shoulder the elbow is nearly straight
SHOULDER, WRIST, ARM_MAX_M = np.array([0.292, 0.0, 0.648]), np.array([-0.10, 0.0, 0.173]), 0.68
BODY_HALF = np.array([0.55, 0.25])  # footprint half length and width, m


@dataclass
class SpotState:
    t_s: float
    base: np.ndarray  # [4] x, y, z, yaw
    base_vel: np.ndarray  # [3] vx, vy (body yaw frame), wz
    hand_pos: np.ndarray  # [3] pinch point, world
    hand_mat: np.ndarray  # [3, 3] world
    grip_open: float  # 0 closed, 1 open
    grip_vel: float  # fraction per second
    holding: bool


@dataclass
class SpotCommand:
    base_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))  # vx, vy (body yaw frame), wz
    hand_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))  # in the body yaw frame, m/s
    gripper: Literal["open", "close", "hold"] = "hold"


class SpotBody(Protocol):
    def state(self) -> SpotState: ...

    def scene(self) -> Scene: ...  # perceived entities, without robot frames

    def command(self, cmd: SpotCommand, dt_s: float) -> None: ...  # applies cmd for dt_s


def clamp_reach(h: np.ndarray) -> np.ndarray:
    """Nearest usable pinch point [x, y, z] in the body yaw frame."""
    r = np.clip(h, REACH_LO, REACH_HI) + WRIST - SHOULDER
    return SHOULDER - WRIST + r * min(1.0, ARM_MAX_M / float(np.linalg.norm(r)))


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def spot_arm_spec() -> RobotSpec:
    return RobotSpec(
        family="mobile_manipulator", name="spot_arm", mjcf_path="mujoco_menagerie/boston_dynamics_spot/spot_arm.xml",
        params={}, frames=["base", "ee"], actuators=["base_vx", "base_vy", "base_wz", "hand_vx", "hand_vy", "hand_vz",
                                                     "gripper"],
        limits={"base_speed_mps": 1.0}, floors=dict(load_family_config("mobile_manipulator")["floors"]),
        runtime={"control_rate_hz": 10.0}, perception={"range_m": 4.0})

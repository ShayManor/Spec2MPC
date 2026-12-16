"""T48: the gravity-compensated stop hold (hold_ctrl servo_gravity) keeps an arm's end effector still; the default
latched hold sags under gravity, which moves a settled end effector off at_pose."""
from __future__ import annotations

import mujoco
import numpy as np


def _ee_drift(name: str, servo_gravity: bool) -> float:
    from spec2mpc.robots.v2 import frame_pose, frame_ref, load_robot
    from spec2mpc.robots.v2.registry import build_model
    from spec2mpc.mpc.sampling.stages import hold_ctrl
    rb = load_robot("arm", name, 0)
    m = build_model(rb)
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    kind, ref = frame_ref(rb, "ee")
    p0 = frame_pose(m, d, kind, ref)[:3].copy()
    d.ctrl[:] = hold_ctrl(m, d, servo_gravity)
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return float(np.linalg.norm(frame_pose(m, d, kind, ref)[:3] - p0))


def test_gravity_hold_keeps_the_ee_still():
    assert _ee_drift("iiwa14", False) > 0.01  # the latched hold sags (about 2 cm in 1 s)
    for name in ("iiwa14", "xarm7", "ur5e"):
        assert _ee_drift(name, True) < 1e-3


def test_servo_gravity_hold_is_on_for_arms_only():
    from spec2mpc.mpc.sampling.solver import load_cfg
    assert load_cfg("arm").get("servo_gravity_hold") is True
    assert load_cfg("mobile_manipulator").get("servo_gravity_hold") is False

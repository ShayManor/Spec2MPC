"""T41: rover2d drives as a unicycle. Before T41 nothing resisted body-frame lateral motion, so a yaw command left the
velocity pointing the old way and the rover slid sideways; a passive lateral damper now holds it, and stays out of the
declared action interface."""
from __future__ import annotations

import mujoco
import numpy as np

from spec2mpc.mpc.sampling.stages import hold_ctrl
from spec2mpc.robots.v2 import build_model, load_robot


def _body_speeds(m: mujoco.MjModel, d: mujoco.MjData) -> tuple[float, float]:
    # (forward, lateral) speed in the body frame, m/s
    th, vx, vy = d.qpos[2], d.qvel[0], d.qvel[1]
    return np.cos(th) * vx + np.sin(th) * vy, -np.sin(th) * vx + np.cos(th) * vy


def test_yaw_while_moving_keeps_lateral_speed_near_zero():
    r = load_robot("rover2d", "rover2d", None)
    m = build_model(r)
    d = mujoco.MjData(m)
    fwd, lat = [], []
    for k in range(int(6.0 / m.opt.timestep)):  # 1 m/s forward; from 1 s on also 1 rad/s yaw
        d.ctrl[:2] = 1.0, (1.0 if k * m.opt.timestep >= 1.0 else 0.0)
        mujoco.mj_step(m, d)
        f, s = _body_speeds(m, d)
        fwd.append(f), lat.append(s)
    fwd, lat = np.array(fwd), np.array(lat)
    # steady turn: lateral slip = mass * v * yaw rate / damping = 15 * 1 * 1 / 150 = 0.1 m/s
    assert np.abs(lat).max() < 0.15
    assert fwd[-200:].min() > 0.95
    assert abs(d.qvel[2] - 1.0) < 0.05  # it turns at the commanded rate


def test_lateral_grip_is_not_a_command():
    r = load_robot("rover2d", "rover2d", None)
    m = build_model(r)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "lateral_grip")
    assert g >= 0 and r.actuators == ["forward", "yaw"]
    assert not any(k.startswith("lateral_grip") for k in r.limits)
    d = mujoco.MjData(m)
    d.qvel[:] = 0.3, -0.4, 0.2
    mujoco.mj_forward(m, d)
    assert hold_ctrl(m, d)[g] == 0.0
    f0 = d.actuator_force[g]
    d.ctrl[g] = m.actuator_ctrlrange[g, 1]
    mujoco.mj_forward(m, d)
    assert f0 != 0.0 and d.actuator_force[g] == f0  # the force ignores ctrl
    assert np.ptp(m.actuator_ctrlrange[g]) < 1e-5  # the sampling planner's noise on it is ~0

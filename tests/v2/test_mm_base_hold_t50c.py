"""T50c: the mobile manipulator stop command servos the wheel motors to zero velocity, so a stretch base that is still
rolling when its program ends comes to rest in the settle; without it the base keeps rolling."""
from __future__ import annotations

import mujoco
import numpy as np


def _base_speed_after_stop(kv: float) -> float:
    from spec2mpc.oracle.batch import eval_solver
    from spec2mpc.robots.v2 import load_robot
    mpc = eval_solver(load_robot("mobile_manipulator", "stretch", 0))
    mpc.cfg = dict(mpc.cfg, base_hold_kv=kv)
    m, d = mpc.m, mujoco.MjData(mpc.m)
    mujoco.mj_forward(m, d)
    fwd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "forward")
    d.ctrl[fwd] = 0.3
    for _ in range(int(1.0 / m.opt.timestep)):  # roll the base forward for 1 s
        mujoco.mj_step(m, d)
    for _ in range(int(1.0 / mpc.dt)):  # 1 s settle under the stop command
        mpc.d.qpos[:], mpc.d.qvel[:] = d.qpos, d.qvel
        d.ctrl[:] = mpc.stop_control()
        for _ in range(mpc.n_sub):
            mujoco.mj_step(m, d)
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, mpc.root, v, 0)
    return float(np.linalg.norm(v[3:]))


def test_base_hold_stops_a_rolling_stretch():
    assert _base_speed_after_stop(0.0) > 0.01
    assert _base_speed_after_stop(0.05) < 1e-3


def test_base_hold_is_on_for_mobile_manipulators_only():
    from spec2mpc.mpc.sampling.solver import load_cfg
    assert load_cfg("mobile_manipulator").get("base_hold_kv", 0.0) > 0.0
    for fam in ("arm", "mobile_base", "rover2d", "kart", "quadruped", "humanoid", "quadrotor"):
        assert load_cfg(fam).get("base_hold_kv", 0.0) == 0.0, fam

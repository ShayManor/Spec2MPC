"""Perception latency (CLAUDE.md 5.9): MjSimEnv's scene and base pose estimate lag the world by the profile's latency_s."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Scene
from spec2mpc.mpc.sampling.env import MjSimEnv

WORLD = ('<mujoco model="lat"><worldbody><body name="floor"><geom name="floor_g0" type="plane" size="100 100 0.1"/>'
         '</body><body name="obstacle_0" mocap="true" pos="50 0 0.1"><geom type="box" size="0.1 0.1 0.1"/></body>'
         '</worldbody></mujoco>')
DT = 0.02


def _first_seen(latency: float) -> tuple[float, float, float]:
    # the obstacle jumps from 50 m away (past range_m) to 1 m ahead of the robot at t_app; -> (t_app, t_seen, h)
    from spec2mpc.robots.v2 import load_robot
    try:
        rb = load_robot("rover2d", "rover2d", 0)
    except Exception as e:  # menagerie missing on this machine
        pytest.skip(f"rover2d unavailable: {e}")
    prof = {**rb.perception, "latency_s": latency, "p_miss": 0.0, "range_m": 5.0, "fov_rad": 2 * np.pi}
    env = MjSimEnv(dataclasses.replace(rb, perception=prof))
    env.mpc = SimpleNamespace(dt=DT)  # only the control period is needed, not a planner
    env.reset_world(WORLD, Scene([], None, 0.0), 0)
    u = np.zeros(len(env.map.act))
    while env.d.time < 0.3 - 1e-9:
        env._apply(u)
    assert "obstacle_0" not in {e.id for e in env.observe().entities}
    base = env.observe().get("base").pose[:3]
    env.d.mocap_pos[0] = base + [1.0, 0.0, 0.0]
    t_app = float(env.d.time)
    while env.d.time < t_app + 1.0:
        env._apply(u)
        if "obstacle_0" in {e.id for e in env.observe().entities}:
            return t_app, float(env.d.time), float(env.m.opt.timestep)
    raise AssertionError("obstacle never seen")


def test_obstacle_appearing_at_t_is_seen_at_t_plus_latency():
    lat = 0.1
    t_app, t_seen, h = _first_seen(lat)
    assert lat - 1e-9 <= t_seen - t_app <= lat + h + DT + 1e-9
    t_app0, t_seen0, _ = _first_seen(0.0)  # no latency: seen on the first control step after it appears
    assert t_seen0 - t_app0 == pytest.approx(DT)


def test_latency_delays_base_pose_only():
    # joint positions and all velocities (encoders, odometry, IMU) are current; the base pose is latency_s old
    from spec2mpc.robots.v2 import load_robot
    try:
        rb = load_robot("mobile_base", "diffdrive", 0)
    except Exception as e:  # menagerie missing on this machine
        pytest.skip(f"diffdrive unavailable: {e}")
    env = MjSimEnv(dataclasses.replace(rb, perception={**rb.perception, "latency_s": 0.1}))
    env.mpc = SimpleNamespace(dt=DT)
    env.ecfg["latency_compensation"] = False  # the raw delayed base pose
    env.reset_world(WORLD, Scene([], None, 0.0), 0)
    u = env.m.actuator_ctrlrange[env.map.act, 1] * 0.5
    while env.d.time < 0.5 - 1e-9:
        env._apply(u)
    q, v, mp = env.qpos(), env.qvel(), env.map
    base = np.isin(mp.q_r, [0, 1, 2, 3, 4, 5, 6])  # the free root joint
    assert np.array_equal(v[mp.v_r], env.d.qvel[mp.v_c]) and np.abs(v).max() > 0.1
    assert np.array_equal(q[mp.q_r[~base]], env.d.qpos[mp.q_c[~base]]) and (~base).any()
    assert np.array_equal(q[mp.q_r[base]], env._delayed().qpos[mp.q_c[base]])
    assert not np.allclose(q[mp.q_r[base][:2]], env.d.qpos[mp.q_c[base][:2]], atol=1e-3)  # the base moved meanwhile


@pytest.mark.parametrize("family,name,vel", [
    ("rover2d", "rover2d", [0.8, 0.3, 0.0]),  # planar base driving straight
    ("mobile_base", "diffdrive", [0.5, -0.2, 0.0, 0.3, -0.4, 1.5]),  # free base spinning at a constant local rate
])
@pytest.mark.parametrize("latency", [0.0, 0.1])
def test_compensated_base_pose_is_current_at_constant_velocity(family, name, vel, latency):
    # the base moves kinematically at a constant velocity: forward prediction recovers the current pose exactly;
    # at latency 0 qpos() is the current state, compensation or not
    from spec2mpc.robots.v2 import load_robot
    try:
        rb = load_robot(family, name, 0)
    except Exception as e:  # menagerie missing on this machine
        pytest.skip(f"{name} unavailable: {e}")
    env = MjSimEnv(dataclasses.replace(rb, perception={**rb.perception, "latency_s": latency}))
    env.mpc = SimpleNamespace(dt=DT)
    env.reset_world(WORLD, Scene([], None, 0.0), 0)
    assert env._comp
    vb = env.map.v_c[:len(vel)]  # the base dofs come first
    env.d.qvel[vb] = vel
    h = float(env.m.opt.timestep)
    for _ in range(int(round(0.5 / h))):
        mujoco.mj_integratePos(env.m, env.d.qpos, env.d.qvel, h)
        env.d.time += h
        env._snap()
    q, mp = env.qpos(), env.map
    assert np.allclose(q[mp.q_r], env.d.qpos[mp.q_c], atol=1e-6)
    if latency == 0:
        assert np.array_equal(q[mp.q_r], env.d.qpos[mp.q_c])
    else:  # the raw delayed pose is well off
        assert not np.allclose(env._delayed().qpos[mp.q_c[:2]], env.d.qpos[mp.q_c[:2]], atol=1e-2)

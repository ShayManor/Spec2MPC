"""Task 15b: the sim places the robot base at the card's `start` pose (at rest) on every reset path, and the
tiago keyframe's invalid base pose is not used."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spec2mpc.core import Entity, Scene
from spec2mpc.core.io import from_jsonable
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.tasks.sources import _nav as N

BARN = Path("data/v2/cards/train/barn__world_100__1366408740.json")
FLAT = ('<mujoco><worldbody><geom name="floor" type="plane" size="50 50 0.1"/></worldbody></mujoco>')


def _yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _env(robot) -> MjSimEnv:
    env = MjSimEnv(robot)
    env.mpc = SimpleNamespace(dt=0.02)  # no JAX compile; the t = 0 state does not depend on the MPC
    return env


def _base(env: MjSimEnv) -> np.ndarray:
    return next(e.pose for e in env.robot_frames() if e.id == "base")


def _robot(family: str, name: str):
    from spec2mpc.robots.v2 import load_robot
    return load_robot(family, name, 0)


def _barn_public():
    if not BARN.exists():
        pytest.skip("BARN card not generated")
    return from_jsonable(json.loads(BARN.read_text())["public"])  # public part only


def test_barn_rover2d_spawns_at_start():
    pub = _barn_public()
    env = _env(pub.robot)
    sc = env.reset(pub, 0)
    st = next(e for e in sc.entities if e.id == "start").pose
    b = _base(env)
    assert np.allclose(b[:2], st[:2], atol=1e-6), (b, st)
    assert abs(_yaw(b[3:]) - _yaw(st[3:])) < 1e-6
    assert np.allclose(env.d.qvel, 0.0)


@pytest.mark.parametrize("family,name", [("rover2d", "rover2d"), ("kart", "kart"), ("quadruped", "go2"),
                                         ("mobile_manipulator", "tiago")])
def test_synthetic_start_with_yaw(family, name):
    rb = _robot(family, name)
    env = _env(rb)
    env.reset_world(FLAT, Scene([], None, 0.0), 0)
    b0 = _base(env).copy()
    xy, yaw = np.array([1.5, -2.0]), 2.0
    env.reset_world(FLAT, Scene([N.start([*xy, 0.0], yaw)], None, 0.0), 0)
    b = _base(env)
    # the whole nominal placement moves rigidly: rotated by yaw about z, then translated by the start xy
    c, s = np.cos(yaw), np.sin(yaw)
    want = np.array([[c, -s], [s, c]]) @ b0[:2] + xy
    assert np.allclose(b[:2], want, atol=1e-6), (b, want)
    assert abs(b[2] - b0[2]) < 1e-6  # ground start (z = 0): nominal standing height
    dyaw = (_yaw(b[3:]) - _yaw(b0[3:]) - yaw + np.pi) % (2 * np.pi) - np.pi
    assert abs(dyaw) < 1e-6
    assert np.allclose(env.d.qvel, 0.0)


def test_quadrotor_start_height():
    rb = _robot("quadrotor", "crazyflie2")
    env = _env(rb)
    env.reset_world(FLAT, Scene([N.start([1.0, 2.0, 1.0], 0.5)], None, 0.0), 0)
    b = _base(env)
    assert np.allclose(b[:3], [1.0, 2.0, 1.0], atol=1e-6) and abs(_yaw(b[3:]) - 0.5) < 1e-6
    env.reset_world(FLAT, Scene([N.start([1.0, 2.0, 0.0], 0.0)], None, 0.0), 0)  # a ground start: never in the floor
    assert _base(env)[2] > 0.05


def test_tiago_base_not_in_floor():
    rb = _robot("mobile_manipulator", "tiago")
    env = _env(rb)
    env.reset_world(FLAT, Scene([], None, 0.0), 0)
    b = _base(env)
    assert b[2] > -0.05 and abs(np.linalg.norm(b[3:]) - 1.0) < 1e-6
    import mujoco
    for _ in range(500):  # 1 s with no command: the base stays on the floor
        mujoco.mj_step(env.m, env.d)
    assert abs(_base(env)[2] - b[2]) < 0.05


class _StubMPC:
    # stands in for OracleMPC: ends the program (status end) at step end_at, then holds a zero control
    dt, status, info, end, end_at = 0.02, "running", {}, "done", 0

    def __init__(self, *a, **k):
        self.k = 0

    def set_program(self, program, scene):
        pass

    def step(self, qpos, qvel, scene):
        self.status = self.end if self.k >= self.end_at else "running"
        self.k += 1
        return 0.0


class _StubBatcher:
    def register(self):
        pass

    def unregister(self):
        pass


def test_oracle_batch_episode_starts_at_start(monkeypatch):
    import spec2mpc.oracle.batch as B
    pub = _barn_public()
    monkeypatch.setattr(B, "OracleMPC", _StubMPC)
    tr, status, _ = B.run_episode(pub, None, 0, 1.0, _StubBatcher())
    assert status == "done"
    b = tr["robot_base_pose"][0]
    assert np.allclose(b[:2], N.pose7([-2.25, 3.0, 0.0])[:2], atol=1e-6)
    assert abs(_yaw(b[3:]) - np.pi / 2) < 1e-6


@pytest.mark.parametrize("end", ["done", "timeout", "invalid_reference"])
def test_oracle_batch_episode_settles_after_the_program(monkeypatch, end):
    # done or timeout: the episode runs settle_s more under the stop control; invalid_reference ends at once (T29)
    import spec2mpc.oracle.batch as B
    pub = _barn_public()
    monkeypatch.setattr(B, "OracleMPC", type("_End", (_StubMPC,), {"end": end, "end_at": 10}))
    tr, status, sim_s = B.run_episode(pub, None, 0, 5.0, _StubBatcher())
    t, settle = tr["t_s"], MjSimEnv(pub.robot, seed=0).ecfg["settle_s"]
    assert status == end and t[-1] == pytest.approx(sim_s)
    if end == "invalid_reference":
        assert len(t) == 11  # the 10 running steps and the terminal one
        assert "settle_from_s" not in tr
    else:
        assert t[9] + settle - 1e-9 <= sim_s < t[9] + settle + (t[1] - t[0])
        assert tr["settle_from_s"] == pytest.approx(t[9])


def test_ground_lap_check_measured_from_start():
    # a goal next to a far start is a lap (follow the path away from the start for a time, then until near the
    # goal); a goal at the origin, far from the start, is a go-to (follow until near the goal)
    from spec2mpc.oracle.seeds import Binding, Goal, _ground
    rb = _robot("rover2d", "rover2d")
    pts = np.array([[20.0, 5.0, 0.0], [30.0, 5.0, 0.0], [30.0, 15.0, 0.0], [20.0, 5.0, 0.0]])
    path = Entity("route", "route", "path", np.r_[pts[0], 1.0, 0, 0, 0], None, pts, None)

    def until(goal_xy):
        g = N.box_region("goal", np.r_[goal_xy, 0.0], np.array([0.5, 0.5, 0.5]))
        sc = Scene([N.start([20.0, 5.0, 0.0], 0.0), g, path], None, 0.0)
        progs = _ground(Binding(path="route", family="rover2d"), Goal("base", "goal", np.zeros(3), "frame"), rb,
                        30.0, sc)
        return [st.until.type for st in progs[3].stages]
    assert until([20.5, 5.0]) == ["timeout", "dist_below", "dist_below", "timeout"]
    assert until([0.0, 0.0]) == ["dist_below", "dist_below", "timeout"]


def test_out_of_view_measured_from_start(monkeypatch):
    # the sensor sits at the card's start: a start far from the layout sees none of it
    import dataclasses
    import spec2mpc.tasks.cards as C
    from spec2mpc.tasks import make_card
    c = make_card("open_door", _robot("arm", "panda"), 0, "neutral", "train")
    assert C.out_of_view(c) == []
    build = C.build_scene

    def with_start(xy):
        def f(pub):
            xml, sc = build(pub)
            return xml, dataclasses.replace(sc, entities=[*sc.entities, N.start([*xy, 0.0], 0.0)])
        return f
    monkeypatch.setattr(C, "build_scene", with_start([0.0, 0.0]))
    assert C.out_of_view(c) == []  # a start at the origin: unchanged
    monkeypatch.setattr(C, "build_scene", with_start([50.0, 0.0]))
    assert "door_0" in C.out_of_view(c)


def test_barn_cylinder_contact_logged_as_obstacles():
    # rover2d collides (base geom has contacts on) and a world geom "obstacles:k" logs as entity "obstacles:k"
    # (T34: one entity per cylinder), so no_contact(robot, obstacles) can fail through the prefix rule; at the start
    # the base touches nothing (no floor drag)
    import mujoco
    pub = _barn_public()
    env = _env(pub.robot)
    env.reset(pub, 0)
    m, d = env.m, env.d
    assert d.ncon == 0
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obstacles:0")
    b = _base(env)
    d.qpos[0] += d.geom_xpos[g][0] - b[0]
    d.qpos[1] += d.geom_xpos[g][1] - b[1]
    mujoco.mj_forward(m, d)
    log = env._log_init()
    env._log(log)
    assert ("obstacles:0", "robot:base") in {(a, c) for a, c, _ in log["contacts"][-1]} | \
        {(c, a) for a, c, _ in log["contacts"][-1]}

"""T19: arm and mobile_manipulator clearance is measured from every collidable robot geom to each non-robot entity
(mj_geomDistance), not from the robot frame points; supports and the floor do not count, and the graded "clearance"
term drops the card's manipulated subjects. Other families keep the frame-point metric."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.robots.v2 import load_robot
from spec2mpc.rubric.v2.graded import clearance
from spec2mpc.tasks.scenes import _B

P = {"good": 0.12, "bad": 0.02}


def _env(r):
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    env = MjSimEnv(r, seed=0)
    env.mpc = OracleMPC(r, Batcher(r, plan_coarse=True, backend="cpu", nthread=1))  # no MJX compile needed
    return env


def _hold(env, s: float) -> dict:
    return env.run_actions(lambda sc: env.d.ctrl[env.map.act].copy(), s).trace


def test_graded_clearance_drops_subjects_and_keeps_destinations():
    T = 5
    tr = {"t_s": np.arange(T) * 0.1, "min_clearance_m": np.full(T, -0.02),
          "clearance_m/mug_0": np.full(T, -0.02),   # the held subject
          "clearance_m/plate_0": np.full(T, 0.07),  # the destination
          "clearance_m/can_0": np.full(T, 0.30)}
    preds = [{"pred": "on", "args": ["mug_0", "plate_0"]}, {"pred": "set_down", "args": ["mug_0", "plate_0"]}]
    assert clearance(tr, [], P, preds) == pytest.approx(0.5)
    # the nested predicate form names subjects too; a bystander is never dropped
    assert clearance(tr, [], P, [{"type": "held", "args": ["can_0"], "params": {}}]) == 0.0
    # stow names its block only through inside(block_0, drawer_1); the drawer stays an obstacle
    stow = {"t_s": tr["t_s"], "min_clearance_m": np.full(T, -0.02), "clearance_m/block_0": np.full(T, -0.02),
            "clearance_m/drawer_1": np.full(T, 0.07)}
    assert clearance(stow, [], P, [{"pred": "inside", "args": ["block_0", "drawer_1"]}]) == pytest.approx(0.5)
    # close_drawer names only the handle; the drawer it is welded to is dropped with it, unless only the drawer is named
    drw = {"t_s": tr["t_s"], "min_clearance_m": np.full(T, -0.02), "clearance_m/drawer_1_handle": np.full(T, -0.02),
           "clearance_m/drawer_1": np.full(T, 0.04), "clearance_m/can_0": np.full(T, 0.07)}
    close = [{"pred": "at_pose", "args": ["drawer_1_handle"]}, {"pred": "speed_below", "args": ["drawer_1_handle"]}]
    assert clearance(drw, [], P, close) == pytest.approx(0.5)
    assert clearance(drw, [], P, [{"pred": "inside", "args": ["block_0", "drawer_1"]}]) == 0.0  # handle still an obstacle
    # stow that also names the drawer's handle as a subject: the drawer is dropped too
    stow["clearance_m/drawer_1_handle"] = np.full(T, 0.30)
    assert clearance(stow, [], P, [{"pred": "inside", "args": ["block_0", "drawer_1"]},
                                   {"pred": "held", "args": ["drawer_1_handle"]}]) == 1.0
    # without per-entity arrays (every non-arm family) the term reads min_clearance_m as before
    old = {"t_s": tr["t_s"], "min_clearance_m": np.full(T, 0.07)}
    assert clearance(old, [], P, preds) == clearance(old, [], P, []) == pytest.approx(0.5)


def test_link_on_a_bystander_fails_clearance_while_the_ee_point_is_clear():
    # kinova-like case: a wrist link touches a bystander box 3+ cm from the ee point; the frame-point metric
    # reads that as clear, the geom metric must not
    from spec2mpc.oracle.batch import min_clearance
    r = load_robot("arm", "kinova_gen3", 0)
    env = _env(r)
    b = _B(np.random.default_rng(0))
    env.reset_world(*b.done("t19", 0), 0)
    m, d = env.m, env.d
    ee = env.robot_frames()[[f.id for f in env.robot_frames()].index("ee")].pose[:3]
    rb = set(int(x) for x in env.map.bodies)
    g = next(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in rb and (m.geom_contype[g] or m.geom_conaffinity[g])
             and 0.10 < np.linalg.norm(d.geom_xpos[g] - ee) < 0.30 and d.geom_xpos[g][2] > 0.2)
    b = _B(np.random.default_rng(0))
    b.fixture("post_0", "post", d.geom_xpos[g].copy(), (0.02, 0.02, 0.02))
    xml, gt = b.done("t19", 0)
    env.reset_world(xml, gt, 0)
    tr = _hold(env, 0.1)
    assert np.all(min_clearance(tr, r, gt) >= 0.03)  # the old metric misses it
    assert "clearance_m/post_0" in tr and tr["clearance_m/post_0"].shape == tr["t_s"].shape
    assert np.min(tr["min_clearance_m"]) < 0.0 and np.allclose(tr["min_clearance_m"], tr["clearance_m/post_0"])
    assert clearance(tr, [], P, [{"pred": "undisturbed", "args": ["post_0"]}]) == 0.0
    assert clearance(tr, [], P, [{"pred": "held", "args": ["post_0"]}]) == 1.0  # nothing else in the scene


def test_supports_and_floor_are_not_obstacles():
    from spec2mpc.tasks import make_card
    r = load_robot("arm", "panda", 0)
    c = make_card("reach", r, 0, "careful", "train")
    env = _env(r)
    env.reset(c.public, 0)
    tr = _hold(env, 0.1)
    per = {k.split("/", 1)[1]: v for k, v in tr.items() if k.startswith("clearance_m/")}
    assert per and not {"floor", "world", "table_0", "counter_0"} & set(per)
    assert not any(e.startswith("robot") for e in per)
    assert np.allclose(tr["min_clearance_m"], np.min(np.stack(list(per.values())), 0))
    assert all(np.all(v <= 0.5 + 1e-9) for v in per.values())


def test_other_families_keep_the_frame_point_metric():
    from spec2mpc.oracle.batch import min_clearance
    from spec2mpc.robots.v2 import list_robots
    name = list_robots("kart")[0]
    r = load_robot("kart", name, 0)
    env = _env(r)
    b = _B(np.random.default_rng(0))
    b.fixture("rock_0", "rock", (1.0, 0.0, 0.1), (0.1, 0.1, 0.1))
    xml, gt = b.done("t19", 0)
    env.reset_world(xml, gt, 0)
    tr = _hold(env, 0.1)
    assert not any(k.startswith("clearance_m/") for k in tr)
    assert np.array_equal(tr["min_clearance_m"], min_clearance(tr, r, gt))

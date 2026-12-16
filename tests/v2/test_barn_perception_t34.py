"""T34: BARN cylinders are one entity each and reach the planner as static map geometry; contacts are logged over
every substep; the trace logs the true plant pose of the robot frames, not the latency-delayed perceived one."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Entity, Program, Scene, Stage, Term
from spec2mpc.core.io import from_jsonable
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.rubric.v2.predicates import match, no_contact
from spec2mpc.tasks.sources import _nav as N
from spec2mpc.tasks.sources import barn

BARN = Path("data/v2/cards/train/barn__world_100__1366408740.json")
requires_barn = pytest.mark.skipif(not barn.available(), reason="BARN assets absent")


def _barn_env(dt: float = 0.02, latency_s: float | None = None) -> tuple[MjSimEnv, object]:
    if not BARN.exists():
        pytest.skip("BARN card not generated")
    pub = from_jsonable(json.loads(BARN.read_text())["public"])
    if latency_s is not None:
        rb = dataclasses.replace(pub.robot, perception={**pub.robot.perception, "latency_s": latency_s})
        pub = dataclasses.replace(pub, robot=rb)
    env = MjSimEnv(pub.robot)
    env.mpc = SimpleNamespace(dt=dt)  # no JAX compile; holding the controls does not use the MPC
    env.reset(pub, 0)
    return env, pub


def _base_geom(env: MjSimEnv) -> int:
    rb = set(int(b) for b in env.map.bodies)
    return next(g for g in range(env.m.ngeom) if int(env.m.geom_bodyid[g]) in rb
                and (env.m.geom_contype[g] or env.m.geom_conaffinity[g]))


@requires_barn
def test_barn_one_entity_per_cylinder():
    i = 100
    _, sc = barn._build(SimpleNamespace(task_id=f"barn/world_{i}/0"))
    cyl = barn.cylinders(i)
    obs = [e for e in sc.entities if e.id.startswith("obstacles")]
    assert [e.id for e in obs] == [f"obstacles:{k}" for k in range(len(cyl))]
    assert all(e.kind == "fixture" for e in obs)
    assert np.allclose([e.pose[:2] for e in obs], cyl)
    assert np.allclose([e.extent for e in obs], [barn.CYL_R_M, barn.CYL_R_M, barn.CYL_HALF_H_M])


def test_prefix_rule_matches_cylinders():
    assert match("obstacles:12", "obstacles") and match("obstacles", "obstacles")
    assert not match("obstacles_x", "obstacles") and not match("obstacles:12", "obstacles:1")
    tr = {"t_s": np.arange(3.0), "contacts": [[], [("robot:base", "obstacles:7", 3.0)], []]}
    assert no_contact(tr, ["robot", "obstacles"], {}).tolist() == [True, False, False]


def test_card_errors_accepts_entity_groups():
    from spec2mpc.tasks.sources import card_errors
    card = barn.cards(1, 0)[0] if barn.available() else pytest.skip("BARN assets absent")
    _, sc = barn.scene(card)
    ids = [e.id for e in sc.entities]
    assert "obstacles" not in ids and card_errors(card, ids) == []
    assert any(e.startswith("unknown_entity:obstacles") for e in card_errors(card, [i for i in ids if ":" not in i]))


@requires_barn
def test_planner_scene_holds_every_cylinder():
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx
    from spec2mpc.mpc.sampling.solver import load_cfg
    env, pub = _barn_env()
    scene = env.observe()
    cyl = {e.id: e for e in env.gt0.entities if e.id.startswith("obstacles:")}
    seen = {e.id: e for e in scene.entities if e.id.startswith("obstacles:")}
    assert seen.keys() == cyl.keys() and len(seen) == len(barn.cylinders(100))
    assert all(np.allclose(seen[k].pose, cyl[k].pose) for k in cyl)
    # the clearance(robot, scene) cost gets one box per cylinder
    base = next(e for e in scene.entities if e.id == "base").pose
    ctx = Ctx(["base"], scene, base[None, :3], np.eye(3)[None], load_cfg("rover2d"), 0.02, [], True, 0.0)
    fn, (boxes,) = BUILDERS["clearance"](Term("clearance", ["robot", "scene"], {"margin_m": 0.2}), ctx)
    d = boxes.dyn(scene)
    on = d["on"] > 0
    assert on.sum() == len(cyl)
    assert np.allclose(np.sort(d["pos"][on][:, :2], 0), np.sort(barn.cylinders(100), 0))
    c0 = barn.cylinders(100)[0]
    near = {"t": np.zeros(2), "fpos": np.array([[[0.0, 0.0, 0.0]], [[c0[0] + 0.15, c0[1], 0.1]]])}
    far = {"t": np.zeros(2), "fpos": np.array([[[0.0, 0.0, 0.0]], [[-20.0, -20.0, 0.1]]])}
    assert float(fn(near, [d])[0]) > 0.0 and float(fn(far, [d])[0]) == 0.0


def test_static_rule_admits_single_geom_entities_only():
    # a body-less entity that is one world geom of its own name (a parked car) is admitted; a multi-geom wall
    # entity with an extent (the old tracks.py walls, geoms "wall_left:k") is not, as its box would sit at the centroid;
    # nor is a support (the playground terrain is an extent fixture named "floor")
    from spec2mpc.robots.v2 import load_robot
    w = N.World("t34")
    w.geom("car_0", "box", [0.4, 0.2, 0.3], [3.0, 0.0, 0.3])
    w.wall("wall_left", np.array([[0.0, 2.0], [5.0, 2.0], [10.0, 2.0]]))
    w.mocap_box("car_1", [0.4, 0.2, 0.3], [6.0, 0.0, 0.3], 0.0)
    ents = [N.start([0.0, 0.0, 0.0], 0.0),
            Entity("floor", "terrain", "fixture", N.pose7([0.0, 0.0, 0.0]), np.array([20.0, 20.0, 0.1]), None, None),
            Entity("car_0", "parked car", "object", N.pose7([3.0, 0.0, 0.3]), np.array([0.4, 0.2, 0.3]), None, None),
            Entity("wall_left", "wall left", "fixture", N.pose7([5.0, 2.0, 0.5]), np.array([0.1, 0.1, 0.5]),
                   np.array([[0.0, 2.0, 0.5], [5.0, 2.0, 0.5], [10.0, 2.0, 0.5]]), None),
            Entity("car_1", "moving car", "object", N.pose7([6.0, 0.0, 0.3]), np.array([0.4, 0.2, 0.3]), None, None)]
    env = MjSimEnv(load_robot("rover2d", "rover2d", 0))
    env.mpc = SimpleNamespace(dt=0.02)
    env.reset_world(w.xml(), Scene(ents, None, 0.0), 0)
    assert {e.id for e in env._static if e.kind in ("object", "fixture")} == {"car_0"}
    assert "car_0" in {e.id for e in env.observe().entities}


@requires_barn
def test_contacts_union_over_substeps():
    # the base touches a cylinder and moves off it within one control period: the last substep has no contact,
    # but the logged step does
    env, _ = _barn_env(dt=0.1)
    m, d = env.m, env.d
    assert env.n_sub >= 10
    cyl = barn.cylinders(100)
    nn = np.sort(np.linalg.norm(cyl[:, None] - cyl[None], axis=-1), 1)[:, 1]
    k = int(np.argmax(nn))  # the most isolated cylinder, so the base touches no other one
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"obstacles:{k}")
    bg = _base_geom(env)
    ax = np.stack([d.xaxis[j][:2] for j in (0, 1)], 1)  # world directions of the base_x, base_y slides
    away = np.array([-1.0, 0.0])
    half_x = float(np.abs(d.geom_xmat[bg].reshape(3, 3)[0]) @ m.geom_size[bg])  # base box half extent along world x
    target = d.geom_xpos[g][:2] + away * (barn.CYL_R_M + half_x - 0.002)  # 2 mm overlap on the -x side
    d.qpos[:2] += np.linalg.solve(ax, target - d.geom_xpos[bg][:2])
    d.qvel[:] = 0.0
    d.qvel[:2] = np.linalg.solve(ax, 1.0 * away)  # 1 m/s away from the cylinder
    mujoco.mj_forward(m, d)
    log = env._log_init()
    env._apply(d.ctrl[env.map.act].copy())
    assert not any("obstacles" in a + b for a, b, _ in env._contacts())  # the old rule: last substep only
    env._log(log)
    assert any({a, b} == {f"obstacles:{k}", "robot:base"} for a, b, _ in log["contacts"][-1])


@requires_barn
def test_trace_logs_true_pose_under_latency():
    env, pub = _barn_env(latency_s=0.1)
    u = np.zeros(len(env.map.act))
    u[0] = 1.0  # forward velocity servo, 1 m/s
    tr = env.run_actions(lambda sc: u, 0.5).trace
    true = next(e.pose for e in env.robot_frames(env.d) if e.id == "base")
    seen = next(e.pose for e in env.robot_frames() if e.id == "base")
    assert np.allclose(tr["entity_pose/base"][-1], true, atol=1e-9)
    assert np.allclose(tr["robot_base_pose"][-1], true, atol=1e-9)
    assert np.linalg.norm(seen[:2] - true[:2]) > 0.02  # the perceived pose lags behind


@requires_barn
def test_vectorized_scene_boxes_and_clearance_match_the_per_entity_rule():
    # T34: _Boxes.dyn (cached boxes, one numpy sort) and env._clearance (one [G, E] filter) give exactly what the
    # per-entity rules give, at base positions across the cylinder field
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx, _box_dist_np, _entity_boxes
    from spec2mpc.mpc.sampling.env import CLEARANCE_CAP_M
    from spec2mpc.mpc.sampling.solver import load_cfg
    env, pub = _barn_env()
    m, d = env.m, env.d
    scene = env.observe()
    base = next(e for e in scene.entities if e.id == "base").pose
    ctx = Ctx(["base"], scene, base[None, :3], np.eye(3)[None], load_cfg("rover2d"), 0.02, [], True, 0.0)
    _, (boxes,) = BUILDERS["clearance"](Term("clearance", ["robot", "scene"], {"margin_m": 0.2}), ctx)
    cyl, rng = barn.cylinders(100), np.random.default_rng(0)
    ax = np.stack([d.xaxis[j][:2] for j in (0, 1)], 1)
    bg, q0 = _base_geom(env), d.qpos.copy()
    for _ in range(20):
        xy = cyl[rng.integers(len(cyl))] + rng.normal(0.0, 0.25, 2)
        ents = [dataclasses.replace(e, pose=np.r_[xy, e.pose[2:]]) if e.id == "base" else e for e in scene.entities]
        got = boxes.dyn(Scene(ents, None, 0.0))
        near = sorted([_entity_boxes(e) for e in ents if e.id.startswith("obstacles:")],
                      key=lambda b: _box_dist_np(np.r_[xy, base[2]], b[0][0], b[1][0], b[2][0]))
        on = got["on"] > 0
        assert np.array_equal(got["pos"][on], np.concatenate([b[0] for b in near]))
        assert np.array_equal(got["ext"][on], np.concatenate([b[2] for b in near]))
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        d.qpos[:2] += np.linalg.solve(ax, xy - d.geom_xpos[bg][:2])
        mujoco.mj_forward(m, d)
        want = {e: min((mujoco.mj_geomDistance(m, d, int(r), int(g), CLEARANCE_CAP_M, None)
                        for r in env._cl_rg for g in eg), default=CLEARANCE_CAP_M) for e, eg in env._cl_eg.items()}
        assert env._clearance() == want

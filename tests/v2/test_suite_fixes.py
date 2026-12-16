"""Task 5c: manipulation suite fixes (grippers, objects in view, graspable sizes, handles, min_clearance, scene
clearance cloud, registry cache, relative MJCF paths, CPU fallback for robots MJX cannot run)."""
from __future__ import annotations

import dataclasses
import os
import time

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Entity, Program, Scene, Stage, Term
from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks import GOALS, goals_for, make_card, make_scene, save_cards

MANIP = ("arm", "mobile_manipulator")
GRIPPERLESS = {"ur5e", "ur10e", "kinova_gen3", "iiwa14", "sawyer"}
_R: dict = {}


def robot(fam: str, name: str):
    if (fam, name) not in _R:
        _R[fam, name] = load_robot(fam, name, 0)  # draw 0, as gen_suite
    return _R[fam, name]


def _perceived(card) -> set[str]:
    # ids perceive_gt reports at reset on the composed world (no random misses)
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.perception.v2.ground_truth import perceive_gt
    from spec2mpc.tasks.cards import build_scene
    r = card.public.robot
    xml, _ = build_scene(card.public)
    m, rm, mp = compose(xml, r)
    d = mujoco.MjData(m)
    if rm.nkey:
        d.qpos[mp.q_c] = rm.key_qpos[0][mp.q_r]
    mujoco.mj_forward(m, d)
    prof = dict(r.perception, p_miss=0.0, loc_noise_std_m=0.0, loc_bias_m=0.0)
    return {e.id for e in perceive_gt(m, d, r, prof, np.random.default_rng(0)).entities}


def test_gripper_goals_only_for_robots_with_a_gripper():
    from spec2mpc.tasks.goals import GRIPPER_GOALS, has_gripper
    for fam in MANIP:
        for name in list_robots(fam):
            r = robot(fam, name)
            names = {g.name for g in goals_for(fam, r)}
            assert has_gripper(r) == (name not in GRIPPERLESS), name
            if name in GRIPPERLESS:
                assert not names & GRIPPER_GOALS and {"reach", "push", "slide"} <= names, name
            else:
                assert GRIPPER_GOALS <= names, name
    assert has_gripper(robot("mobile_manipulator", "stretch"))  # its actuator is named "grip"
    assert {g.name for g in goals_for("arm")} == {g.name for g in GOALS.values() if "arm" in g.families}


@pytest.mark.parametrize("fam,name", [("arm", "panda"), ("arm", "xarm7"), ("arm", "ur5e"), ("arm", "iiwa14"),
                                      ("mobile_manipulator", "stretch")])
def test_named_entities_perceived_at_reset(fam, name):
    # every entity a manipulation test names (and the handle of what it opens) is in the perceived start scene
    from spec2mpc.tasks.cards import out_of_view
    r = robot(fam, name)
    for g in goals_for(fam, r):
        if g.name in ("go_to", "dock"):
            continue
        for seed in (0, 1):
            c = make_card(g, r, seed, "neutral", "train")
            assert out_of_view(c) == [], (g.name, seed)
            seen = _perceived(c)
            need = {a for d in c.test.predicates for a in d.get("args", [])
                    if a not in ("robot", "floor") and a not in r.frames and not a.startswith(("zone_", "spill_",
                                                                                            "handoff_"))}
            need |= {f"{d['args'][0]}_handle" for d in c.test.predicates if d["pred"] == "open_frac"}
            assert need <= seen, (g.name, seed, need - seen)


def test_out_of_view_rejects_unseen_targets():
    from spec2mpc.tasks.cards import out_of_view
    r = robot("arm", "panda")
    narrow = dataclasses.replace(r, perception=dict(r.perception, fov_rad=1.0))  # door centre at 27 deg
    c = make_card("open_door", r, 0, "neutral", "train")
    assert out_of_view(c) == []
    c2 = dataclasses.replace(c, public=dataclasses.replace(c.public, robot=narrow))
    assert out_of_view(c2) == ["door_0"]


def test_ur5e_scene_faces_its_base():
    # ur5e's base frame faces -x: the layout is turned with it, close_drawer's target stays on the drawer axis
    from spec2mpc.tasks.scenes import base_yaw
    r = robot("arm", "ur5e")
    assert abs(abs(base_yaw(r)) - np.pi) < 1e-6
    _, sc = make_scene("tabletop", r, 0)
    assert sc.get("table_0").pose[0] < 0
    c = make_card("close_drawer", r, 0, "neutral", "train")
    _, sc = make_scene("drawer_cabinet_raised", r, 0)  # close_drawer's kind (C1 debug)
    tgt = np.asarray(c.test.predicates[0]["pose"])
    h = sc.get("drawer_0_handle").pose[:3]
    assert np.allclose(tgt - h, [-0.2, 0.0, 0.0], atol=1e-9)  # closing pushes the drawer away from the robot


def test_stretch_senses_toward_its_arm_tiago_unchanged():
    # T29 P5: stretch's arm reaches to the base's -y side, so its sensor looks there and the layout turns with it;
    # tiago has no member perception override and keeps its sampled profile and +x layout
    from spec2mpc.robots.v2.registry import load_family_config, sample_ranges
    from spec2mpc.tasks.scenes import in_view
    s, t = robot("mobile_manipulator", "stretch"), robot("mobile_manipulator", "tiago")
    cfg = load_family_config("mobile_manipulator")
    assert t.perception == sample_ranges(cfg["ranges"], 0, "mobile_manipulator/tiago")[1]
    assert s.perception == {**sample_ranges(cfg["ranges"], 0, "mobile_manipulator/stretch")[1],
                            "sensor_yaw_rad": -1.5708}
    _, st = make_scene("tabletop", s, 0)
    _, tt = make_scene("tabletop", t, 0)
    assert np.allclose(tt.get("table_0").pose[:2], [0.85, 0.0], atol=1e-9)
    assert np.allclose(st.get("table_0").pose[:2], [0.0, -0.7], atol=1e-4)  # T49: stretch table nearer
    assert in_view(s, [0.0, -1.0]) and not in_view(s, [1.0, 0.0])
    assert in_view(t, [1.0, 0.0])


def test_graspable_objects_fit_the_smallest_gripper():
    from spec2mpc.tasks.goals import GRASPABLE
    from spec2mpc.tasks.scenes import OBJECTS
    m = mujoco.MjModel.from_xml_path(robot("arm", "panda").mjcf_path)
    j = m.joint("finger_joint1")
    opening = 2 * float(j.range[1])  # 0.08 m
    for t in GRASPABLE:
        shape, half, _ = OBJECTS[t]
        assert 2 * min(half[0], half[1]) <= opening - 0.01, t


@pytest.mark.parametrize("kind,art", [("kitchen", "door_0"), ("drawer_cabinet", "drawer_0")])
def test_handles_stay_welded_and_open_their_part(kind, art):
    from spec2mpc.mpc.sampling.env import compose
    r = robot("arm", "panda")
    xml, gt = make_scene(kind, r, 0)
    m, _, _ = compose(xml, r)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    h, j = m.body(f"{art}_handle").id, m.joint(f"{art}_joint")
    p0 = d.xpos[h].copy()
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert np.linalg.norm(d.xpos[h] - p0) < 2e-3  # the handle does not sag off its door or drawer
    q0 = float(d.qpos[j.qposadr[0]])
    for _ in range(int(1.0 / m.opt.timestep)):
        d.xfrc_applied[h, :2] = [-20.0, 0.0]  # pull toward the robot
        mujoco.mj_step(m, d)
    lo, hi = j.range
    assert (d.qpos[j.qposadr[0]] - q0) / (hi - lo) > 0.3


def test_env_logs_min_clearance_and_careful_cards_score():
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    from spec2mpc.rubric.v2 import score
    r = robot("arm", "panda")
    c = make_card("reach", r, 0, "careful", "train")
    env = MjSimEnv(r, seed=0)
    env.mpc = OracleMPC(r, Batcher(r, plan_coarse=True, backend="cpu", nthread=1))  # no MJX compile needed
    env.reset(c.public, 0)
    ep = env.run_actions(lambda s: env.d.ctrl[env.map.act].copy(), 0.1)
    tr = ep.trace
    assert tr["min_clearance_m"].shape == tr["t_s"].shape and np.all(np.isfinite(tr["min_clearance_m"]))
    assert any(g["term"] == "clearance" for g in c.test.graded)
    assert "score" in score(c.test, tr)


def test_scene_clearance_drops_missing_entities():
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx, entity_ids
    from spec2mpc.mpc.sampling.solver import load_cfg

    def box(i, x):
        return Entity(i, i, "fixture", np.array([x, 0, 0.5, 1, 0, 0, 0.0]), np.array([0.1, 0.1, 0.5]), None, None)
    frames = ["base"]
    full = Scene([box("a", 0.3), box("b", -0.3)], None, 0.0)
    ctx = Ctx(frames, full, np.zeros((1, 3)), np.eye(3)[None], load_cfg("rover2d"), 0.1, [], True, 0.1)
    fn, srcs = BUILDERS["clearance"](Term("clearance", ["robot", "scene"], {"margin_m": 0.5}), ctx)
    assert entity_ids(srcs[0]) == []  # a dropped obstacle does not invalidate the program
    feat = {"fpos": np.zeros((3, 1, 3)), "t": np.zeros(3)}
    only_a = Scene([box("a", 0.3)], None, 0.0)
    d_full, d_a = srcs[0].dyn(full), srcs[0].dyn(only_a)
    assert d_a["pos"].shape == d_full["pos"].shape and d_a["on"].sum() == 1.0 == d_full["on"].sum() - 1.0  # same shapes: no recompile
    ctx_a = Ctx(frames, only_a, np.zeros((1, 3)), np.eye(3)[None], load_cfg("rover2d"), 0.1, [], True, 0.1)
    fa, sa = BUILDERS["clearance"](Term("clearance", ["robot", "scene"], {"margin_m": 0.5}), ctx_a)
    assert np.allclose(fn(feat, [d_a]), fa(feat, [sa[0].dyn(only_a)]))
    assert float(np.sum(fn(feat, [d_full]))) > float(np.sum(fn(feat, [d_a]))) > 0
    # a named entity is still required
    _, s1 = BUILDERS["clearance"](Term("clearance", ["robot", "a"], {"margin_m": 0.5}), ctx)
    assert entity_ids(s1[0]) == ["a"]
    with pytest.raises(KeyError):
        s1[0].dyn(Scene([box("b", -0.3)], None, 0.0))


def test_member_lookup_cached(monkeypatch):
    from spec2mpc.robots.v2 import frame_ref, registry
    r = robot("arm", "panda")
    frame_ref(r, "ee")
    calls = []
    monkeypatch.setattr(registry, "load_family_config", lambda f: calls.append(f) or {"members": []})
    for _ in range(100):
        assert frame_ref(r, "ee") == ("site", "tcp")
    assert calls == []


def test_cards_store_relative_mjcf_path(tmp_path):
    from spec2mpc.core import load_json
    from spec2mpc.eval.v2.suite import load_split_cards
    from spec2mpc.oracle.search import localize
    from spec2mpc.robots.v2.registry import relative_mjcf_path, resolve_mjcf_path
    c = make_card("reach", robot("arm", "panda"), 0, "neutral", "train")
    (p,) = save_cards([c], tmp_path)
    stored = load_json(p).public.robot.mjcf_path
    assert stored == "mujoco_menagerie/franka_emika_panda/panda.xml"
    assert load_split_cards("train", tmp_path)[0].public.robot.mjcf_path == c.public.robot.mjcf_path
    old = "/home/someone/assets/mujoco_menagerie/franka_emika_panda/panda.xml"  # cards written before Task 5c
    for path in (stored, old):
        assert localize(dataclasses.replace(c.public.robot, mjcf_path=path)).mjcf_path == c.public.robot.mjcf_path
    gen = load_robot("rover2d", "rover2d", 0).mjcf_path
    assert relative_mjcf_path(gen) == "spec2mpc/robots/v2/models/rover2d.xml"
    assert resolve_mjcf_path(relative_mjcf_path(gen)) == gen and os.path.exists(gen)


def test_cpu_rollout_holds_controls_for_substeps():
    # the CPU backend steps each control n_sub times, as MJX does, and matches a plain mj_step loop
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    r = robot("arm", "panda")
    b = Batcher(r, plan_coarse=False, backend="cpu", nthread=1)
    mpc = OracleMPC(r, b, horizon_steps=8)
    assert mpc._psub > 1
    rng = np.random.default_rng(0)
    q = mpc.m.key_qpos[0] if mpc.m.nkey else mpc.m.qpos0
    U = np.clip(mpc.m.key_ctrl[0] + 0.2 * rng.standard_normal((1, 2, 8, mpc.m.nu)), mpc.lo, mpc.hi)
    _, f = b.cpu.features(q[None], np.zeros((1, mpc.m.nv)), np.zeros(1), U, n_sub=mpc._psub)
    m = b.cpu.m
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    for h in range(8):
        d.ctrl[:] = U[0, 1, h]
        for _ in range(mpc._psub):
            mujoco.mj_step(m, d)
        assert np.allclose(f["qpos"][0, 1, h], d.qpos, atol=1e-5)
    assert np.isclose(f["t"][0, 1, -1], 8 * mpc.dt)


@pytest.mark.parametrize("fam,name,ok", [("arm", "panda", True), ("arm", "sawyer", False), ("arm", "vx300s", False),
                                         ("mobile_manipulator", "stretch", False)])
def test_mjx_probe(fam, name, ok):
    from spec2mpc.mpc.sampling.solver import mjx_supported
    assert mjx_supported(robot(fam, name)) == ok


def test_make_solver_falls_back_to_cpu_rollouts():
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import make_solver
    from spec2mpc.oracle.batch import OracleMPC
    r = robot("arm", "sawyer")
    mpc = make_solver(r, horizon_steps=10, n_samples=8)
    assert isinstance(mpc, OracleMPC) and mpc.batcher.backend == "cpu" and mpc.H == 10
    c = make_card("reach", r, 0, "neutral", "train")
    env = MjSimEnv(r, mpc_kw={"horizon_steps": 10, "n_samples": 8}, seed=0)
    env.reset(c.public, 0)
    prog = Program([Stage([Term("pose_to", ["ee", "base"], {"z_offset_m": 0.6})], Term("timeout", [], {"t_s": 0.1}))])
    t0 = time.time()
    ep = env.run_program(prog, 0.2)
    assert ep.status in ("timeout", "done"), ep.status
    assert len(ep.trace["t_s"]) > 0 and "min_clearance_m" in ep.trace and time.time() - t0 < 300

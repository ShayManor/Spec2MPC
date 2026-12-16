"""Task 8b: grasp fixes (gripper open/close direction per robot)."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.core import Program, Scene, Stage, Term
from spec2mpc.robots.v2 import load_robot


@pytest.mark.parametrize("fam,name,high_opens", [("arm", "panda", True), ("arm", "xarm7", False),
                                                 ("arm", "vx300s", True), ("mobile_manipulator", "stretch", True)])
def test_gripper_open_direction(fam, name, high_opens):
    # xarm7's tendon drives its knuckles closed as the control rises; the others open at the high end
    from spec2mpc.mpc.sampling.solver import gripper_opens_high
    from spec2mpc.mpc.sampling.stages import gripper_actuators
    from spec2mpc.robots.v2 import build_model
    r = load_robot(fam, name, 0)
    m = build_model(r)
    (i,) = gripper_actuators(m, r.actuators)
    assert gripper_opens_high(m, i) == high_opens


def test_gripper_terms_pin_open_and_closed_per_robot():
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    from spec2mpc.robots.v2 import robot_frames_as_entities
    for name, open_ctrl in (("panda", 255.0), ("xarm7", 0.0)):
        r = load_robot("arm", name, 0)
        mpc = SamplingMPC(r, n_samples=4)
        scene = Scene(robot_frames_as_entities(r, mpc.m.qpos0), None, 0.0)
        for state, want in (("open", open_ctrl), ("close", 255.0 - open_ctrl)):
            mpc.set_program(Program([Stage([Term("gripper", [state], {})], Term("timeout", [], {"t_s": 1.0}))]), scene)
            mpc._enter_stage(scene)
            assert np.allclose(mpc._fixed_val[mpc.gripper], want), (name, state)


@pytest.mark.parametrize("name", ["panda", "xarm7"])
def test_grasp_seeds_keep_the_hand_level_and_validate(name):
    # every grasp and carry stage holds the hand orientation (pose_to weighs position only, so the planner tilted
    # the hand and the fingertips landed beside the object); xarm7's negative grasp offset still validates
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.program import validate
    from spec2mpc.tasks import GOALS, make_card
    r = load_robot("arm", name, 0)
    for goal in ("pick", "place"):
        c = localize_card(make_card(GOALS[goal], r, 0, "neutral", "train"))
        scene = ground_truth_scene(c)
        p, soft = seeds.library(goal, c, scene)[:2]  # the second: the same with holds capped at w_rot 10
        assert soft.stages == seeds._soft(p).stages
        assert max(t.params["w_rot"] for st in soft.stages for t in st.terms if t.type == "relative_pose") == 10.0
        assert not validate(p, r, scene), validate(p, r, scene)
        for st in p.stages:
            lv = [t for t in st.terms if t.type == "relative_pose"]
            assert len(lv) == 1 and lv[0].args == ["ee", "base"], st
            assert lv[0].params["w_pos"] == 0.0 and lv[0].params["w_rot"] > 0.0
    assert seeds.GRASP_Z["xarm7"] < 0.0  # link_tcp sits below the pad centres


def test_relative_pose_holds_the_stage_entry_relation():
    # a hand that has already tilted is pulled back to its orientation at stage entry (the old reference was the
    # plan's current state, so a tilt that crept in became the new target and kept growing)
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx
    from spec2mpc.mpc.sampling.solver import load_cfg
    frames = ["base", "ee"]
    fpos, fmat = np.array([[0.0, 0, 0], [0.5, 0, 0.5]]), np.stack([np.eye(3), np.diag([1.0, -1, -1])])  # hand down
    ctx = Ctx(frames, Scene([], None, 0.0), fpos, fmat, load_cfg("arm"), 0.02, [], False, 0.0)
    fn, srcs = BUILDERS["relative_pose"](Term("relative_pose", ["ee", "base"], {"w_pos": 0.0, "w_rot": 10.0}), ctx)
    c, s = np.cos(0.3), np.sin(0.3)
    tilt = np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]]) @ fmat[1]
    H = 5
    feat = {"fpos": np.broadcast_to(fpos, (H + 1, 2, 3)),
            "fmat": np.broadcast_to(np.stack([np.eye(3), tilt]), (H + 1, 2, 3, 3))}
    still = {"fpos": feat["fpos"], "fmat": np.broadcast_to(fmat, (H + 1, 2, 3, 3))}
    dyn = [s.dyn(ctx.scene) for s in srcs]
    assert np.allclose(fn(still, dyn), 0.0, atol=1e-6)
    assert np.allclose(fn(feat, dyn), 10.0 * (1.0 - c), atol=1e-5)  # held tilt costs every step


def test_relative_pose_builds_inside_jit():
    # the oracle's batched cost builds every term inside its jitted cost function
    import jax
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx
    from spec2mpc.mpc.sampling.solver import load_cfg
    fpos, fmat = np.array([[0.0, 0, 0], [0.5, 0, 0.5]]), np.stack([np.eye(3), np.diag([1.0, -1, -1])])
    ctx = Ctx(["base", "ee"], Scene([], None, 0.0), fpos, fmat, load_cfg("arm"), 0.02, [], False, 0.0)

    @jax.jit
    def cost(w):
        fn, srcs = BUILDERS["relative_pose"](Term("relative_pose", ["ee", "base"], {"w_pos": 0.0, "w_rot": w}), ctx)
        feat = {"fpos": np.broadcast_to(fpos, (4, 2, 3)), "fmat": np.broadcast_to(fmat, (4, 2, 3, 3))}
        return fn(feat, [s.dyn(ctx.scene) for s in srcs]).sum()
    assert float(cost(10.0)) == pytest.approx(0.0, abs=1e-6)


def test_pose_to_self_offsets_from_the_stage_entry_pose():
    # pose_to(ee, ee, z+0.1) ("lift the hand"): the target is the hand at stage entry plus the offset; before, both
    # pointers followed the rolled-out hand, so every plan cost |offset| and the hand never moved
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx
    from spec2mpc.mpc.sampling.solver import load_cfg
    fpos, fmat = np.array([[0.0, 0, 0], [0.5, 0, 0.5]]), np.stack([np.eye(3), np.diag([1.0, -1, -1])])
    ctx = Ctx(["base", "ee"], Scene([], None, 0.0), fpos, fmat, load_cfg("arm"), 0.02, [], False, 0.0)
    fn, srcs = BUILDERS["pose_to"](Term("pose_to", ["ee", "ee"], {"z_offset_m": 0.1, "w_rot": 0.0}), ctx)
    dyn = [s.dyn(ctx.scene) for s in srcs]
    H = 5

    def plan(dz):
        p = fpos + np.array([[0, 0, 0], [0, 0, dz]])
        return {"fpos": np.broadcast_to(p, (H + 1, 2, 3)), "fmat": np.broadcast_to(fmat, (H + 1, 2, 3, 3))}
    assert float(fn(plan(0.1), dyn).sum()) == pytest.approx(0.0, abs=1e-5)
    assert float(fn(plan(0.0), dyn).sum()) > float(fn(plan(0.05), dyn).sum()) > 0.0


def test_graspables_fit_and_hold_in_the_panda_at_any_yaw():
    # programs cannot turn the hand to an object's yaw, so every graspable must fit across its widest footprint
    # (the old 0.06 x 0.12 box only fit when its narrow side faced the fingers) with over 1.2 cm a side for the
    # 0.7 cm perception noise; the panda's tendon squeezes with 100 N/m x half the width (0.5 to each finger), so
    # friction (mu 1, two sides) must hold 3 x the weight at the narrowest side
    import mujoco
    from spec2mpc.tasks.goals import GRASPABLE
    from spec2mpc.tasks.scenes import OBJECTS
    m = mujoco.MjModel.from_xml_path(load_robot("arm", "panda", 0).mjcf_path)
    opening = 2 * float(m.joint("finger_joint1").range[1])  # 0.08 m
    for t in GRASPABLE:
        shape, half, mass = OBJECTS[t]
        widest = 2 * float(np.hypot(half[0], half[1])) if shape == "box" else 2 * half[0]
        assert widest <= opening - 0.024, t
        grip_N = 2 * 1.0 * 0.5 * 100.0 * min(half[0], half[1])
        assert grip_N >= 3.0 * mass * 9.81, t  # carry jerks of 10 to 25 m/s^2 slid 0.1 kg objects out


def test_grasp_height_clears_the_palm():
    # the panda grasps 3.5 cm below a tall object's top: its fingers are 4.5 cm long, so a centre grasp rests the
    # palm on it
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.tasks import GOALS, make_card
    r = load_robot("arm", "panda", 0)
    c = localize_card(make_card(GOALS["place"], r, 0, "neutral", "train"))
    scene = ground_truth_scene(c)
    p = seeds.library("place", c, scene)[0]
    descend = p.stages[2].terms[1]  # pose_to(ee, object) at the grasp height
    half_h = float(scene.get(descend.args[1]).extent[2])
    assert descend.params["z_offset_m"] == pytest.approx(seeds.GRASP_Z["panda"] + max(half_h - 0.035, 0.0))


def test_objects_have_torsional_friction():
    # without condim 4 a held object pivots freely about the line between the two finger contacts
    import mujoco
    from spec2mpc.tasks import make_scene
    xml, gt = make_scene("tabletop", load_robot("arm", "panda", 0), 0)
    m = mujoco.MjModel.from_xml_string(xml)
    objs = [e.id for e in gt.entities if e.kind == "object"]
    assert objs
    for i in objs:
        assert int(m.geom_condim[m.geom(f"{i}_g0").id]) == 4, i


def test_arm_plant_has_a_hard_friction_cone():
    # with MuJoCo's default soft cone (impratio 1, pyramidal) a box held by the panda crept 2.6 cm down the pads
    # while being lifted and fell out during the carry
    import mujoco
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.tasks import make_scene
    r = load_robot("arm", "panda", 0)
    xml, _ = make_scene("tabletop", r, 0)
    m, _, _ = compose(xml, r)
    assert m.opt.impratio >= 10.0 and m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC


def test_gripperless_arms_keep_the_push_physics():
    # iiwa14, ur5e, sawyer and kinova only push and slide: earlier object sizes and masses, condim 3, default cone
    import mujoco
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.tasks import make_scene
    from spec2mpc.tasks.scenes import OBJECTS_NO_GRIPPER
    r = load_robot("arm", "iiwa14", 0)
    xml, gt = make_scene("tabletop", r, 0)
    m, _, _ = compose(xml, r)
    assert m.opt.impratio == 1.0 and m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    box = m.geom("box_0_g0")
    assert np.allclose(box.size, OBJECTS_NO_GRIPPER["box"][1]) and int(m.geom_condim[box.id]) == 3
    assert m.body_mass[m.body("box_0").id] == pytest.approx(OBJECTS_NO_GRIPPER["box"][2])

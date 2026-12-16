"""C1 debug: close_drawer builds drawer_cabinet_raised. A fixed arm's bottom drawer sat at z 0 in drawer_cabinet (top 0.3,
drawers 1/6 of it) and could not close; the raised kind keeps it off the floor, opens the top drawer (2026-11-30: the
open bottom drawer's closed handle sat under the top drawer's handle, where a hand pushing it hit the latter), which
closes under a modest push, while open_drawer and stow keep their drawer_cabinet scenes byte for byte."""
from __future__ import annotations

import hashlib

import mujoco
import numpy as np
import pytest

from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks import make_card, make_scene
from spec2mpc.tasks.goals import GOALS


def test_close_drawer_uses_the_raised_kind_and_the_others_keep_theirs():
    assert list(GOALS["close_drawer"].scene_kinds) == ["drawer_cabinet_raised"]
    for g in ("open_drawer", "stow"):
        assert list(GOALS[g].scene_kinds) == ["drawer_cabinet"]


@pytest.mark.parametrize("fam,name", [("arm", n) for n in list_robots("arm")] +
                         [("mobile_manipulator", n) for n in list_robots("mobile_manipulator")])
def test_bottom_drawer_clears_the_floor(fam, name):
    _, sc = make_scene("drawer_cabinet_raised", load_robot(fam, name, 0), 90001)
    d = next(e for e in sc.entities if e.id == "drawer_1")
    assert float(d.pose[2] - d.extent[2]) > 0.02, (name, d.pose[2], d.extent[2])


@pytest.mark.parametrize("name", list_robots("arm"))
def test_open_drawer_closes_under_a_modest_push(name):
    from spec2mpc.mpc.sampling.env import compose, start_qpos
    from spec2mpc.robots.v2 import build_model
    r = load_robot("arm", name, 0)
    card = make_card("close_drawer", r, 90001, "neutral", "debug")
    xml, _ = make_scene(GOALS["close_drawer"].scene_kind(90001), r, 90001)
    m, _, _ = compose(xml, r)
    d = mujoco.MjData(m)
    rm = build_model(r)
    q0 = start_qpos(rm, "arm", None)
    # the arm is held at its env start pose (no controller), as reset places it
    hold = [(m.joint(rm.joint(i).name).qposadr[0], m.joint(rm.joint(i).name).dofadr[0], float(q0[rm.jnt_qposadr[i]]))
            for i in range(rm.njnt)]
    for qa, _, q in hold:
        d.qpos[qa] = q
    mujoco.mj_forward(m, d)
    h = m.body(next(p for p in card.test.predicates if p["pred"] == "at_pose")["args"][0]).id
    tgt = np.asarray(next(p for p in card.test.predicates if p["pred"] == "at_pose")["pose"][:3], float)
    push = tgt - d.xpos[h]
    push /= np.linalg.norm(push)
    for _ in range(int(2.0 / m.opt.timestep)):
        d.xfrc_applied[h, :3] = 15.0 * push  # 15 N along the closing direction
        for qa, va, q in hold:
            d.qpos[qa], d.qvel[va] = q, 0.0
        mujoco.mj_step(m, d)
    assert np.linalg.norm(d.xpos[h] - tgt) < 0.01, (name, d.xpos[h], tgt)


@pytest.mark.parametrize("fam,name", [("arm", n) for n in list_robots("arm")] +
                         [("mobile_manipulator", n) for n in list_robots("mobile_manipulator")])
def test_close_drawer_targets_the_open_drawer_the_top_one_where_the_arm_allows(fam, name):
    r = load_robot(fam, name, 0)
    card = make_card("close_drawer", r, 90001, "neutral", "debug")
    at = next(p for p in card.test.predicates if p["pred"] == "at_pose")
    _, sc = make_scene("drawer_cabinet_raised", r, 90001)
    pos = {e.id: np.asarray(e.pose[:3], float) for e in sc.entities if e.id.startswith(("drawer", "cabinet"))}
    out = {i: float(np.linalg.norm((pos[i] - pos["cabinet_0"])[:2])) for i in ("drawer_0", "drawer_1")}
    d = "drawer_1" if name == "iiwa14" else "drawer_0"  # iiwa14's start pose blocks every open top drawer
    assert out[d] > out[{"drawer_0": "drawer_1", "drawer_1": "drawer_0"}[d]] + 0.1  # the target is the open one
    assert at["args"][0] == f"{d}_handle"
    # the closed target lies DRAWER_TRAVEL_M into the cabinet from the handle
    assert float(np.linalg.norm(np.asarray(at["pose"][:3]) - pos[f"{d}_handle"])) == pytest.approx(0.2, abs=1e-6)


# sha256[:16] of make_scene(...)[0] before drawer_cabinet_raised was added
UNCHANGED = {("arm", "panda", 0, 7): "febb9eeee0922230", ("arm", "vx300s", 73, 1_000_007): "02ae3c0691abfe6b",
             ("mobile_manipulator", "tiago", 0, 1_000_007): "0d65275e9bd6d73b"}


@pytest.mark.parametrize("key", list(UNCHANGED))
def test_drawer_cabinet_scenes_are_unchanged(key):
    fam, name, rseed, seed = key
    xml, _ = make_scene("drawer_cabinet", load_robot(fam, name, rseed), seed)
    assert hashlib.sha256(xml.encode()).hexdigest()[:16] == UNCHANGED[key]


@pytest.mark.parametrize("name", list_robots("arm"))
def test_open_handle_is_out_of_the_arms_lap(name):
    # the hand pushing a handle 0.18 to 0.25 m from the base rests on the drawer (panda, kinova_gen3, iiwa14)
    for seed in (0, 90001):
        _, sc = make_scene("drawer_cabinet_raised", load_robot("arm", name, 0), seed)
        cab = np.asarray(sc.get("cabinet_0").pose[:2])
        d = max(("drawer_0", "drawer_1"), key=lambda i: float(np.linalg.norm(np.asarray(sc.get(i).pose[:2]) - cab)))
        assert float(np.linalg.norm(sc.get(f"{d}_handle").pose[:2])) >= 0.35, (name, seed)

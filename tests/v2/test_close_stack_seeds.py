"""C1 oracle seeds on debug cards (seeds 90001+): the push-to-close seeds for at_pose on a drawer handle and the
gentle-release stack seeds parse, validate and do what they say."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.core import Program
from spec2mpc.robots.v2 import load_robot


def _lib(goal: str, name: str, seed: int = 90001):
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.tasks import make_card
    c = localize_card(make_card(goal, load_robot("arm", name, 0), seed, "neutral", "debug"))
    scene = ground_truth_scene(c)
    lib = seeds.library(goal, c, scene)
    seeds._RELEVANT = seeds.relevant(c, scene)  # bind the goals as library() does (anchors among relevant entities)
    return seeds, lib, c, scene


@pytest.fixture(autouse=True)
def _reset():
    yield
    from spec2mpc.oracle import seeds
    seeds._RELEVANT = None


def _valid(p: Program, c, scene) -> None:
    from spec2mpc.program import validate
    assert not validate(p, c.public.robot, scene), validate(p, c.public.robot, scene)
    assert Program.from_json(p.to_json()).to_text() == p.to_text()


@pytest.mark.parametrize("name", ["panda", "xarm7"])
def test_close_seeds_lead_and_push_the_handle_along_the_slide(name):
    seeds, lib, c, scene = _lib("close_drawer", name)
    g = next(x for x in seeds.bind(c, scene).goals if x.subject.endswith("_handle"))
    new = seeds._close(g, scene, seeds.GRASP_Z[name])
    assert [p.to_text() for p in lib[:len(new)]] == [p.to_text() for p in new]
    anc, h = seeds._pos(scene, g.anchor), g.subject
    shift = anc + g.offset - seeds._pos(scene, h)
    u = shift / np.linalg.norm(shift)
    # every drawer and handle front, this drawer's at its closed pose
    fronts = [float((seeds._pos(scene, e.id) + (shift if e.id in (h, h.removesuffix("_handle")) else 0.0)) @ u
                    - np.abs(u) @ seeds._ext(scene, e.id)) for e in scene.entities if e.id.startswith("drawer")]
    assert len(new) == 10
    for p in new:
        _valid(p, c, scene)
        pose = [np.array([t.params.get(k, 0.0) for k in ("x_offset_m", "y_offset_m", "z_offset_m")]) + anc
                for st in p.stages for t in st.terms if t.type == "pose_to"]
        # back out level along the slide to in front of every front, then straight up
        back = pose[-2] - pose[-3]
        assert np.linalg.norm(np.cross(back, u)) < 1e-9 and float(pose[-2] @ u) <= min(fronts) - 0.08 + 1e-9
        assert float(pose[-3] @ u) > float(pose[-2] @ u)
        assert np.allclose(pose[-1][:2], pose[-2][:2]) and pose[-1][2] - pose[-2][2] == pytest.approx(0.15)
    for p in new[:4] + new[7:]:  # handle and face pushes: gripper shut throughout, pushed toward closed
        assert {t.args[0] for st in p.stages for t in st.terms if t.type == "gripper"} == {"close"}
        pose = [np.array([t.params[k] for k in ("x_offset_m", "y_offset_m")]) for st in p.stages for t in st.terms
                if t.type == "pose_to"]
        assert float(pose[2] @ u[:2]) > float(pose[1] @ u[:2])
    for p in new[:4]:  # the handle pushes aim at the handle's height
        z = next(t for t in p.stages[2].terms if t.type == "pose_to").params["z_offset_m"] + anc[2]
        assert z == pytest.approx(seeds._pos(scene, h)[2], abs=0.005)
    for p in new[4:7]:  # grasp and slide: no lift between the grasp and the release
        pose = [next(t for t in st.terms if t.type == "pose_to") for st in p.stages]
        grip = [next(t.args[0] for t in st.terms if t.type == "gripper") for st in p.stages]
        assert grip == ["open", "open", "open", "close", "close", "close", "open", "open", "open"]
        z = [q.params["z_offset_m"] for q in pose[-5:-1]]
        assert z[0] == z[1] == z[2] == pytest.approx(z[3], abs=0.002)


@pytest.mark.parametrize("name", ["panda", "xarm7"])
def test_stack_soft_release_opens_still_and_retracts_up(name):
    seeds, lib, c, scene = _lib("stack", name)
    g = next(x for x in seeds.bind(c, scene).goals if x.kind == "place")
    go = seeds.GRASP_Z[name] + max(seeds._ext(scene, g.subject)[2] - 0.035, 0.0)
    new = seeds._soft_release(g, scene, go)
    texts = [p.to_text() for p in lib]
    assert len(new) == 2 and all(p.to_text() in texts for p in new)
    for p in new:
        _valid(p, c, scene)
        tail = p.stages[-5:]
        assert [next(t.args[0] for t in st.terms if t.type == "gripper") for st in tail] == \
            ["close", "close", "open", "open", "open"]
        pose = [next(t for t in st.terms if t.type == "pose_to").params for st in tail]
        assert all(q["x_offset_m"] == pose[0]["x_offset_m"] and q["y_offset_m"] == pose[0]["y_offset_m"] for q in pose)
        assert pose[3]["z_offset_m"] - pose[2]["z_offset_m"] == pytest.approx(0.03)


def test_arm_release_counts_only_non_target_contacts():
    # the oracle's release_check mirrors check.py: the handle (target) and table_0 are allowed, the drawer is not
    from spec2mpc.oracle.search import arm_release
    seeds, _, c, scene = _lib("close_drawer", "panda")
    h = next(x for x in seeds.bind(c, scene).goals if x.subject.endswith("_handle")).subject
    tr = {"contacts": [[["robot:hand", h]], [["robot:hand", h], ["table_0", "robot:link0"]],
                       [["robot:finger", h.removesuffix("_handle")]], [], [["robot:finger", h.removesuffix("_handle")]]],
          "clearance_m/" + h.removesuffix("_handle"): np.array([0.05, -0.01]), "min_clearance_m": np.array([0.05, -0.01])}
    bad, clr = arm_release(tr, c.test.predicates, scene)
    # the only logged entity (the drawer) is exempt, so nothing is left to keep clear of
    assert bad == {h.removesuffix("_handle"): 2} and clr == float("inf")
    tr = {"contacts": [[["robot:hand", h]]], "clearance_m/cabinet_0": np.array([0.1]), "min_clearance_m": np.array([0.1])}
    assert arm_release(tr, c.test.predicates, scene) == ({}, pytest.approx(0.1))


def test_held_stack_steers_the_block_and_stops_on_reached():
    # panda (HELD_ROBOTS): the held block is steered onto the anchor, each place stage ending on reached with the
    # same offsets as its pose_to; arms without held-object labels get no such seed
    seeds, lib, c, scene = _lib("stack", "panda")
    held = [p for p in lib if any(st.until.type == "reached" for st in p.stages)]
    assert held
    g = next(x for x in seeds.bind(c, scene).goals if x.kind == "place")
    for p in held:
        _valid(p, c, scene)
        reached = [st for st in p.stages if st.until.type == "reached"]
        assert len(reached) == 2
        for st in reached:
            pose = next(t for t in st.terms if t.type == "pose_to")
            assert pose.args == st.until.args == [g.subject, g.anchor]
            assert all(st.until.params[k] == pose.params[k] for k in ("x_offset_m", "y_offset_m", "z_offset_m"))
        assert reached[1].until.params["tol_m"] < reached[0].until.params["tol_m"]
    _, lib7, _, _ = _lib("stack", "xarm7")
    assert not any(st.until.type == "reached" for p in lib7 for st in p.stages)

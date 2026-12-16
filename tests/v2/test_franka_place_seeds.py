"""Franka labels: the pick and place-family seeds appended for the panda."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.robots.v2 import load_robot


def _lib(goal: str, name: str = "panda"):
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.tasks import GOALS, make_card
    c = localize_card(make_card(GOALS[goal], load_robot("arm", name, 0), 0, "neutral", "train"))
    scene = ground_truth_scene(c)
    return seeds.library(goal, c, scene), c, scene


def _new(goal: str):
    from spec2mpc.oracle import seeds
    lib, c, scene = _lib(goal)
    b = seeds.bind(c, scene)
    objs = [g for g in b.goals if g.kind in ("place", "hold")]
    new = seeds._franka(goal, objs, scene, seeds.GRASP_Z["panda"], c.public.robot)
    return lib, new, c, scene, len({g.subject for g in objs})


@pytest.mark.parametrize("goal", ["pick", "place", "precise_place", "stow", "rearrange", "shelf_place"])
def test_franka_seeds_append_validate_and_hold_the_grip(goal):
    from spec2mpc.program import validate
    lib, new, c, scene, n = _new(goal)
    assert new and [p.stages for p in lib[-len(new):]] == [p.stages for p in new]
    for p in new:
        assert not validate(p, c.public.robot, scene), validate(p, c.public.robot, scene)
        assert "table_0" not in [a for st in p.stages for t in st.terms if t.type == "pose_to" for a in t.args]
        grip = [t.args[0] for st in p.stages for t in st.terms if t.type == "gripper"]
        assert len(grip) == len(p.stages) and len(p.stages) % n == 0
        one = grip[:len(grip) // n]
        # open on the way down, closed from the grasp until the release stage, open on the retreat (pick: still closed;
        # the held shelf program raises the hand before it backs out)
        k = 0 if goal == "pick" else 3 if goal == "shelf_place" and p is new[-1] else 2
        assert grip == one * n and one == ["open"] * 3 + ["close"] * (len(one) - 3 - k) + ["open"] * k


def test_grasp_height_is_the_object_centre_unless_the_palm_would_touch():
    from spec2mpc.oracle import seeds
    _, new, c, scene, _ = _new("pick")
    o = seeds.bind(c, scene).goals[0].subject
    ez = float(seeds._ext(scene, o)[2])
    for p in new:  # the stage that comes down onto the object
        z = [t.params["z_offset_m"] for t in p.stages[2].terms if t.type == "pose_to"][0]
        assert np.isclose(z, max(ez - 0.035, 0.0))


def test_high_place_rests_on_the_support_and_clears_the_tops_on_the_way():
    from spec2mpc.oracle import seeds
    _, _, c, scene, _ = _new("rearrange")
    g = seeds.bind(c, scene).goals[0]
    st = seeds._high_place(g, scene, seeds.GRASP_Z["panda"])
    # a region's offset is from its centre; the release stage puts the object's centre one half height (+5 mm)
    # above the support's top
    pt = [t for t in st[-2].terms if t.type == "pose_to"][0]  # the release: open in place, before the retreat
    a = seeds._pos(scene, g.anchor)
    ez = seeds._ext(scene, g.subject)[2]
    sup = seeds._support(scene, a + g.offset)
    go = seeds.GRASP_Z["panda"] + max(ez - 0.035, 0.0)
    assert np.isclose(a[2] + pt.params["z_offset_m"], seeds._top(scene, sup) + ez + 0.005 + go)
    # the travel stage keeps the object's bottom at least 5 cm above that support
    trav = [t for t in st[-5].terms if t.type == "pose_to"][0]  # level travel over the target
    assert a[2] + trav.params["z_offset_m"] - go - ez >= seeds._top(scene, sup) + 0.05 - 1e-9


@pytest.mark.parametrize("name", ["xarm7", "ur5e"])
def test_franka_seeds_are_panda_only(name):
    for goal in ("pick", "place"):
        lib, _, _ = _lib(goal, name)
        assert len(lib) == 2


@pytest.mark.parametrize("goal", ["place", "precise_place", "shelf_place", "rearrange"])
def test_held_seed_is_last_and_steers_each_held_object_to_its_target(goal):
    from spec2mpc.oracle import seeds
    _, new, c, scene, n = _new(goal)
    subj = {g.subject: g.anchor for g in seeds.bind(c, scene).goals if g.kind == "place"}
    held = [{t.args[0]: t.args[1] for st in p.stages for t in st.terms
             if t.type == "pose_to" and st.terms[0].args[0] == "close" and t.args[0] != "ee"} for p in new]
    assert held[-1] == subj and not any(held[:-1])


def _shelf_seen(half: float):
    # the held shelf program, object waypoints in the world, and robot with this half field of view
    import dataclasses

    from spec2mpc.oracle import seeds
    _, _, c, scene, _ = _new("shelf_place")
    g = [x for x in seeds.bind(c, scene).goals if x.kind == "place"][0]
    robot = dataclasses.replace(c.public.robot, perception={**c.public.robot.perception, "fov_rad": 2 * half})
    st = seeds._held_place(g, scene, seeds.GRASP_Z["panda"], 5.0, front=robot)
    a = seeds._pos(scene, g.anchor)
    way = [a + [t.params[f"{k}_offset_m"] for k in "xyz"] for s in st for t in s.terms
           if t.type == "pose_to" and t.args == [g.subject, g.anchor]]
    return st, way, robot, a, seeds._ext(scene, g.anchor), seeds._pos(scene, g.subject)


def test_held_shelf_waypoints_stay_in_view():
    from spec2mpc.oracle import seeds
    st, way, robot, a, A, p = _shelf_seen(0.62)
    assert seeds._in_view_m(robot, a + [-A[0] - 0.16, 0.0, 0.0]) < 0.0  # the way from the front leaves the view
    assert np.allclose(way[0][:2], p[:2])  # straight up from where the object stands
    assert np.hypot(*way[1][:2]) <= 0.45 + 1e-9  # then up and, on the same bearing, close enough to leave the elbow bent
    assert np.isclose(np.arctan2(*way[1][1::-1]), np.arctan2(*p[1::-1]))
    assert seeds._in_view_m(robot, way[1]) >= 0.0
    assert all(seeds._in_view_m(robot, w) >= seeds.VIEW_M for w in way[2:])
    assert np.all(np.abs(way[-1] - a)[:2] <= A[:2] - 0.025 + 1e-9)  # on the board


def test_held_shelf_goes_in_from_the_front_when_that_is_in_view():
    from spec2mpc.oracle import seeds
    _, way, robot, a, A, _ = _shelf_seen(np.pi)
    assert np.isclose(way[0][0] - a[0], -A[0] - 0.16) and np.isclose(way[-1][0] - a[0], -A[0] + 0.025)


def test_in_view_m_is_the_distance_inside_the_edge_of_view():
    from spec2mpc.oracle import seeds
    _, _, robot, _, _, _ = _shelf_seen(np.pi / 4)
    assert np.isclose(seeds._in_view_m(robot, np.array([1.0, 0.0, 0.0])), min(np.sqrt(0.5), robot.perception["range_m"] - 1))
    assert np.isclose(seeds._in_view_m(robot, np.array([0.5, 0.5, 0.0])), 0.0)
    assert seeds._in_view_m(robot, np.array([0.0, 0.5, 0.0])) < 0.0

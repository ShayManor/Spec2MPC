"""moveit_stack v2 baseline (spec2mpc/baselines/moveit_v2.py): goals from the public scene and command, frame
helpers, the joint trajectory controller, robot-description export. The MoveIt lane itself needs ROS 2 and is
exercised by the smoke runs."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from spec2mpc.baselines import moveit_v2


def _ent(id, label, kind="object", pose=(0.0, 0.0, 0.0), extent=None, points=None, quat=(1.0, 0.0, 0.0, 0.0)):
    return NS(id=id, label=label, kind=kind, pose=np.array([*pose, *quat]),
              extent=None if extent is None else np.asarray(extent, float),
              points=None if points is None else np.asarray(points, float))


def test_resolve_target_longest_label_then_colour():
    sc = NS(entities=[_ent("mug_0", "mug"), _ent("mug_1", "mug"), _ent("table_0", "table", "fixture"),
                      _ent("goal_0", "", "region")])
    rgb = {"mug_0": [1.0, 0.0, 0.0], "mug_1": [0.0, 0.0, 1.0]}
    e, why = moveit_v2.resolve_target("Reach above the blue mug on the table", sc, rgb.get)
    assert e.id == "mug_1" and why == ""
    e, why = moveit_v2.resolve_target("Reach above the mug", sc, rgb.get)
    assert e is None and "no colour word" in why
    sc2 = NS(entities=[_ent("can_0", "can"), _ent("box_0", "box")])
    e, _ = moveit_v2.resolve_target("put your hand over the purple box as fast as you can", sc2, rgb.get)
    assert e.id == "box_0"  # "can" here is a verb: no article or colour word before it
    e, why = moveit_v2.resolve_target("Reach above the bowl", sc, rgb.get)
    assert e is None and "no scene entity" in why


def test_reach_goal_hovers_above_top_face():
    t = _ent("mug_0", "mug", pose=(0.4, -0.1, 0.30), extent=(0.04, 0.04, 0.05))
    g = moveit_v2.reach_goal(t, [1.0, 0.0, 0.0, 0.0], 0.1)
    assert g == pytest.approx([0.4, -0.1, 0.45, 0.0, 0.0, 0.0, 1.0])


def test_pick_drawer_top_bottom_and_handle():
    sc = NS(entities=[_ent("drawer_0", "drawer", "fixture", (0.5, 0, 0.2)), _ent("drawer_1", "drawer", "fixture",
            (0.5, 0, 0.5)), _ent("drawer_0_handle", "handle", "fixture"), _ent("drawer_1_handle", "handle", "fixture")])
    d, h = moveit_v2.pick_drawer("Open the bottom drawer", sc)
    assert d.id == "drawer_0" and h.id == "drawer_0_handle"
    d, h = moveit_v2.pick_drawer("open the top drawer", sc)
    assert d.id == "drawer_1" and h.id == "drawer_1_handle"
    assert moveit_v2.pick_drawer("open it", NS(entities=[])) == (None, None)


def test_drawer_goals_pull_along_drawer_minus_x_by_travel():
    yaw90 = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))  # drawer x axis = world +y
    dr = _ent("drawer_0", "drawer", "fixture", (0.6, 0.0, 0.3), extent=(0.2, 0.15, 0.05), quat=yaw90)
    hd = _ent("drawer_0_handle", "handle", "fixture", (0.6, -0.2, 0.3))
    g = moveit_v2.drawer_goals(dr, hd, np.eye(3), {"pregrasp_m": 0.1, "drawer_travel_m": 0.2})
    assert g["pull_dir"] == pytest.approx([0.0, -1.0, 0.0])
    assert g["pregrasp"][:3] == pytest.approx([0.6, -0.3, 0.3])
    assert g["travel_m"] == pytest.approx(0.2)
    assert g["pulled"][:3] == pytest.approx([0.6, -0.4, 0.3])
    assert g["grasp"][3:] == pytest.approx([0.0, 0.0, 0.0, 1.0])


def test_align_maps_axes_and_rpy_round_trip():
    R = moveit_v2.align([0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, 1])
    assert R @ np.array([0, 0, 1.0]) == pytest.approx([1, 0, 0])
    assert R @ np.array([0, 1, 0.0]) == pytest.approx([0, 0, 1])
    assert np.linalg.det(R) == pytest.approx(1.0)
    r, p, y = moveit_v2.rpy(R)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    assert Rz @ Ry @ Rx == pytest.approx(R)
    q = moveit_v2.mat_to_quat_wxyz(R)
    assert moveit_v2.quat_to_mat(q) == pytest.approx(R)


def test_jtc_quintic_endpoints_hold_and_unwrap():
    traj = {"names": ["b", "a"], "t": [0.0, 1.0, 2.0], "q": [[0.0, 3.0], [1.0, -3.1], [2.0, -3.0]],
            "qd": [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], "qdd": []}
    j = moveit_v2.JTC(traj, ["a", "b"], q_now=np.array([3.0 + 2 * np.pi, 0.0]), wrap=np.array([True, False]))
    assert j(0.0) == pytest.approx([3.0 + 2 * np.pi, 0.0])
    assert j(1.0) == pytest.approx([-3.1 + 4 * np.pi, 1.0])  # unwrapped: no jump through -pi
    assert j(5.0) == pytest.approx([-3.0 + 4 * np.pi, 2.0])  # last point held
    mid = j(0.5)
    assert 0.0 < mid[1] < 1.0 and 3.0 + 2 * np.pi < mid[0] < -3.1 + 4 * np.pi


def test_tight_box_bounds_points_not_pose():
    pts = [[0.0, 0.0, 0.3], [1.0, 0.5, 0.35], [0.5, 0.2, 0.32]]
    e = _ent("table_0", "table", "fixture", (0.5, 0.25, 0.0), points=pts)
    c, h = moveit_v2.tight_box(e, np.eye(3))
    assert c[0] == pytest.approx([0.5, 0.25, 0.325])
    assert h[0] == pytest.approx([0.5, 0.25, 0.025])


def test_stl_binary_layout():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    b = moveit_v2.stl(v, f)
    assert len(b) == 84 + 50 * 4
    assert int(np.frombuffer(b[80:84], np.uint32)[0]) == 4

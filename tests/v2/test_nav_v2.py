"""nav_stack v2 baseline (spec2mpc/baselines/nav_v2.py): goals from the public scene, map/scan rasterization,
robot-description Nav2 overrides. The Nav2 lane itself needs ROS 2 and is exercised by the smoke runs."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from spec2mpc.baselines import nav_v2


def _ent(id, kind, pose=(0.0, 0.0, 0.0), points=None, extent=None):
    return NS(id=id, kind=kind, pose=np.array([*pose, 1.0, 0.0, 0.0, 0.0]), points=None if points is None else
              np.asarray(points, float), extent=None if extent is None else np.asarray(extent, float))


def test_to_goal_heads_along_the_approach():
    sc = NS(entities=[_ent("goal_0", "region", (3.0, 4.0, 0.0)), _ent("goal_0_slot", "region", (9.0, 9.0, 0.0))])
    legs = nav_v2.goal_legs("go_to", sc, np.zeros(2), 1.0)
    assert legs == [[[3.0, 4.0, pytest.approx(math.atan2(4, 3))]]]


def test_course_waypoints_end_at_finish():
    path = _ent("course_0", "path", points=[[0, 0, 0], [10, 0, 0]])
    sc = NS(entities=[path, _ent("finish_0", "region", (10.0, 0.0, 0.0))])
    (leg,) = nav_v2.goal_legs("follow_course", sc, np.array([0.0, 0.0]), 2.0)
    xs = [g[0] for g in leg]
    assert xs == pytest.approx([2, 4, 6, 8, 10])
    assert all(g[2] == pytest.approx(0.0) for g in leg)


def test_lap_is_one_lap_in_half_lap_legs():
    sq = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]]  # closed square, 40 m
    sc = NS(entities=[_ent("track_0", "path", points=sq), _ent("finish_0", "region", (-0.5, 0.0, 0.0))])
    legs = nav_v2.goal_legs("drive_lap", sc, np.array([1.0, 0.0]), 5.0)
    assert len(legs) == 2
    last = legs[-1][-1]
    assert last[:2] == pytest.approx([-0.5, 0.0])  # finish behind the start: a whole lap first
    n = sum(len(g) for g in legs)
    assert n == 8  # waypoints every 5 m from s=1 to s=39.5 plus the finish


def test_unknown_goal_type_raises():
    with pytest.raises(ValueError):
        nav_v2.goal_legs("pick", NS(entities=[]), np.zeros(2), 1.0)


def test_rasterize_marks_rotated_box():
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    box = (np.array([[1.0, 1.0, 0.0]]), np.array([[[c, -s, 0], [s, c, 0], [0, 0, 1]]]), np.array([[0.5, 0.1, 1.0]]))
    occ = nav_v2.rasterize([box], 0.0, 0.0, 0.05, 40, 40)
    assert occ[20, 20] == 1  # centre
    assert occ[int((1 + 0.3) / 0.05), int((1 + 0.3) / 0.05)] == 1  # along the rotated long axis
    assert occ[int((1 - 0.3) / 0.05), int((1 + 0.3) / 0.05)] == 0  # across it


def test_scan_hits_wall_ahead():
    wall = (np.array([[3.0, 0.0, 0.0]]), np.eye(3)[None], np.array([[0.05, 2.0, 1.0]]))
    r = nav_v2.scan([wall], np.array([0.0, 0.0, 0.0]), 361, 10.0, 0.05)
    assert r[180] == pytest.approx(2.95, abs=0.06)  # beam 180 points along yaw 0
    assert math.isinf(r[0])  # straight back: nothing in range


def test_static_map_covers_goals_and_margin():
    m = nav_v2.static_map([], np.array([[0.0, 0.0], [4.0, 2.0]]), 0.1, 1.0)
    assert (m["x0"], m["y0"]) == pytest.approx((-1.0, -1.0))
    assert (m["w"], m["h"]) == (60, 40)


def test_inverse_response_skips_flat_stretch():
    ys, xs = nav_v2._inv([0.0, 0.2, 0.5, 1.0], [0.0, 0.0, 0.3, 0.8])
    assert np.interp(0.3, ys, xs) == pytest.approx(0.5)
    assert np.interp(0.55, ys, xs) == pytest.approx(0.75)


def test_nav2_params_set_description_only():
    lim = {"vx_max": 5.0, "vx_min": 0.0, "vy_max": 0.0, "wz_max": 2.0, "min_turning_r": 2.3}
    fp = [[1.0, 0.5], [-1.0, 0.5], [-1.0, -0.5], [1.0, -0.5]]
    p = nav_v2.nav2_params(lim, "Ackermann", fp, 2.8)
    f = p["controller_server"]["ros__parameters"]["FollowPath"]
    assert set(f) == {"vx_max", "vx_min", "vy_max", "wz_max", "motion_model", "AckermannConstraints", "ax_max",
                      "ax_min", "CostCritic"}
    assert f["CostCritic"] == {"consider_footprint": True}
    cm = p["local_costmap"]["local_costmap"]["ros__parameters"]
    assert cm["robot_radius"] == pytest.approx(math.hypot(1.0, 0.5))
    assert p["velocity_smoother"]["ros__parameters"]["max_velocity"] == [5.0, 0.0, 2.0]
    p2 = nav_v2.nav2_params({**lim, "vy_max": 0.4}, "Omni", fp)
    assert "ax_max" not in p2["controller_server"]["ros__parameters"]["FollowPath"]

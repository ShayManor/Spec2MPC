"""Airspace corridor clearance: the corridor body sits at its entity centre, and min_clearance scores a
RAIL_FIXTURES fixture by its wall rails (scenes.walls() slabs), not as a solid box."""
from __future__ import annotations

import mujoco
import numpy as np

from spec2mpc.core import Entity, Scene
from spec2mpc.oracle.batch import min_clearance
from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks.scenes import RAIL_FIXTURES, WALL_THICK_M, make_scene


def _quad():
    return load_robot("quadrotor", list_robots("quadrotor")[0], 0)


def test_corridor_body_pose_is_its_entity_centre_and_walls_stay_put():
    for seed in (0, 1, 2):
        xml, sc = make_scene("airspace", _quad(), seed)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        e = sc.get("corridor_0")
        assert np.allclose(d.xpos[m.body("corridor_0").id], e.pose[:3])
        rail = np.asarray(e.points)[:, :2]
        x0, xe, W = rail[0, 0], rail[1, 0], rail[0, 1]
        H = 2.0 * e.pose[2]
        g = [d.geom_xpos[m.geom(f"corridor_0_g{k}").id] for k in range(4)]
        assert np.allclose(g[0], [0.5 * (x0 + xe), W, H / 2]) and np.allclose(g[1], [0.5 * (x0 + xe), -W, H / 2])
        assert np.allclose(g[2], [xe, 0.0, H / 2]) and np.allclose(g[3], [0.5 * (x0 + xe), 0.0, H + 0.05])


def _trace(p: np.ndarray, ents: list[Entity]) -> dict:
    tr = {"t_s": np.arange(len(p), dtype=np.float64), "entity_pose/base": np.c_[p, np.tile([1.0, 0, 0, 0], (len(p), 1))]}
    for e in ents:
        tr[f"entity_pose/{e.id}"] = np.tile(e.pose, (len(p), 1))
    return tr


def test_rail_fixture_is_scored_by_its_walls_and_other_point_fixtures_stay_boxes():
    assert RAIL_FIXTURES == ("corridor_0",)
    x0, xe, W, H = 3.0, 13.0, 2.5, 4.0
    rail = np.array([[x0, W, 0], [xe, W, 0], [xe, -W, 0], [x0, -W, 0]], np.float64)
    cor = Entity("corridor_0", "corridor", "fixture", np.r_[0.5 * (x0 + xe), 0, H / 2, 1, 0, 0, 0],
                 np.array([0.5 * (xe - x0), W, H / 2]), rail, None)
    robot = _quad()
    # start outside the corridor, then inside it on the axis: clear of every wall, never inside the box score
    p = np.array([[0.0, 0.0, 0.3], [8.0, 0.0, 2.0]])
    c = min_clearance(_trace(p, [cor]), robot, Scene([cor], None, 0.0))
    assert np.isclose(c[0], np.hypot(x0, W) - WALL_THICK_M / 2)  # nearest rail end, (x0, +-W)
    assert np.isclose(c[1], W - WALL_THICK_M / 2)
    # the same entity under another id (an obstacle-centre fixture, e.g. highway walls) is still a solid box
    box = Entity("walls", "walls", "fixture", cor.pose, cor.extent, rail, None)
    c = min_clearance(_trace(p, [box]), robot, Scene([box], None, 0.0))
    assert c[1] < 0.0 and np.isclose(c[0], x0)

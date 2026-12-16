"""ARM5: fixed-arm drawer_cabinet scenes with scene_seed >= DRAWER_CLEAR_SEED0 keep every start-pose robot geom
DRAWER_CLEAR_M (0.17 m: careful good 0.12 plus a 0.05 margin) clear of the open bottom drawer and its handle over
their whole travel; ARM4's careful vx300s cards had the handle 0.02 m from base_link. Lower seeds keep their layout."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.robots.v2 import load_robot
from spec2mpc.tasks import scenes
from spec2mpc.tasks.scenes import DRAWER_CLEAR_M, DRAWER_CLEAR_SEED0, DRAWER_TRAVEL_M, make_scene


def _layout(robot, scene, id):
    # entity centre in the layout frame _robot_clear reads (make_scene turns the layout by base and sensor yaw)
    e = next(e for e in scene.entities if e.id == id)
    yaw = scenes.base_yaw(robot) + scenes.sensor_yaw(robot)
    c, s = np.cos(-yaw), np.sin(-yaw)
    p = np.asarray(e.pose[:3], float)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]), np.asarray(e.extent, float)


@pytest.mark.parametrize("name", ["vx300s", "xarm7", "ur5e", "kinova_gen3", "iiwa14"])
def test_new_seeds_clear_the_open_drawer(name):
    rb = load_robot("arm", name, 73)
    _, sc = make_scene("drawer_cabinet", rb, DRAWER_CLEAR_SEED0 + 73000)
    for id in ("drawer_1", "drawer_1_handle"):
        p, h = _layout(rb, sc, id)
        for dx in np.linspace(0.0, DRAWER_TRAVEL_M, 5):  # open (as built) to closed
            assert scenes._robot_clear(rb, p + [dx, 0, 0], h, clear_m=DRAWER_CLEAR_M - 1e-6), (name, id, dx)


def test_old_seeds_keep_their_layout():
    rb = load_robot("arm", "vx300s", 73)
    _, sc = make_scene("drawer_cabinet", rb, 73000)
    p, _ = _layout(rb, sc, "drawer_1_handle")
    assert abs(p[0] - 0.132) < 1e-9  # tx 0.55 + 0.1 - 0.14 - 0.2 - 0.178: 0.02 m from base_link, as ARM4 found
    assert not scenes._robot_clear(rb, p, _layout(rb, sc, "drawer_1_handle")[1], clear_m=DRAWER_CLEAR_M)

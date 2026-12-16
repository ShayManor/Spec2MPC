"""C1 debug: dock builds floor_obstacles_dock. In floor_obstacles the slot left the parked footprint under the clearance
floor against the dock, so no dock could pass; the dock kind keeps a robot anywhere in the slot over the floor from every
fixture, while the floor_obstacles scenes of other goals stay byte for byte."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from spec2mpc.mpc.sampling.stages import footprint_radius
from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks import make_scene
from spec2mpc.tasks.goals import GOALS


def _box_dist(p, e) -> float:
    yaw = 2 * np.arctan2(float(e.pose[6]), float(e.pose[3]))
    c, s = np.cos(-yaw), np.sin(-yaw)
    d = np.asarray(p[:2], float) - np.asarray(e.pose[:2], float)
    q = np.abs([c * d[0] - s * d[1], s * d[0] + c * d[1]]) - np.asarray(e.extent[:2], float)
    return float(np.linalg.norm(np.maximum(q, 0.0)))


def test_dock_uses_the_dock_kind():
    assert list(GOALS["dock"].scene_kinds) == ["floor_obstacles_dock"]


@pytest.mark.parametrize("fam,name", [(f, n) for f in ("mobile_base", "rover2d", "mobile_manipulator")
                                      for n in list_robots(f)])
def test_the_whole_slot_keeps_the_footprint_over_the_floor(fam, name):
    r = load_robot(fam, name, 0)
    floor = float(r.floors.get("min_clearance_m", 0.0))
    for seed in range(90001, 90013):
        _, sc = make_scene("floor_obstacles_dock", r, seed)
        slot = next(e for e in sc.entities if e.id == "dock_0_slot")
        pts = [slot.pose[:2]] + [p[:2] for p in slot.points]
        solid = [e for e in sc.entities if e.kind == "fixture" and e.id != "floor"]
        c = min(_box_dist(p, e) for p in pts for e in solid) - footprint_radius(r)
        assert c >= floor, (name, seed, c, floor)


# sha256[:16] of make_scene(...)[0] before floor_obstacles_dock was added
UNCHANGED = {("mobile_base", "diffdrive", 7): "f4c31f2911e4c576", ("mobile_base", "diffdrive", 90001): "a9985a5f4ccf84a0",
             ("rover2d", "rover2d", 7): "d85cfb1a8047a9b1"}


@pytest.mark.parametrize("key", list(UNCHANGED))
def test_floor_obstacles_scenes_are_unchanged(key):
    fam, name, seed = key
    xml, _ = make_scene("floor_obstacles", load_robot(fam, name, 0), seed)
    assert hashlib.sha256(xml.encode()).hexdigest()[:16] == UNCHANGED[key]

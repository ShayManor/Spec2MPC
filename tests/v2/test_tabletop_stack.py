"""C1 debug: stack builds tabletop_stack, where objects keep 0.16 m from the hole block (whose walls reach 0.038 m from
its centre), so a finger at a block beside it stays over the arm clearance floor; tabletop is unchanged byte for byte."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks import make_scene
from spec2mpc.tasks.goals import GOALS

HOLE_SEP_M = 0.16


def test_stack_uses_tabletop_stack_and_the_others_keep_tabletop():
    assert list(GOALS["stack"].scene_kinds) == ["tabletop_stack"]
    for g in ("pick", "place", "push", "insert"):
        assert "tabletop" in GOALS[g].scene_kinds and "tabletop_stack" not in GOALS[g].scene_kinds


@pytest.mark.parametrize("fam,name", [("arm", n) for n in list_robots("arm")] +
                         [("mobile_manipulator", n) for n in list_robots("mobile_manipulator")])
def test_objects_keep_clear_of_the_hole_walls(fam, name):
    # every robot gets a scene; only iiwa14 (wrist over the table) may fall back to the tabletop separation
    r = load_robot(fam, name, 0)
    for seed in (0, 1, 3, 90001, 90002, 90003):
        _, sc = make_scene("tabletop_stack", r, seed)
        h = np.asarray(sc.get("hole_0").pose[:2])
        d = min(float(np.linalg.norm(np.asarray(e.pose[:2]) - h)) for e in sc.entities if e.kind == "object")
        assert name == "iiwa14" or d >= HOLE_SEP_M, (name, seed, d)


# sha256[:16] of make_scene("tabletop", ...)[0] before tabletop_stack was added
UNCHANGED = {("arm", "panda", 0, 7): "c1bce8be971fe001", ("arm", "iiwa14", 0, 11): "678606471df57ee9",
             ("mobile_manipulator", "stretch", 0, 5): "28f91307c7a00a7f"}


@pytest.mark.parametrize("key", list(UNCHANGED))
def test_tabletop_scenes_are_unchanged(key):
    fam, name, rseed, seed = key
    xml, _ = make_scene("tabletop", load_robot(fam, name, rseed), seed)
    assert hashlib.sha256(xml.encode()).hexdigest()[:16] == UNCHANGED[key]

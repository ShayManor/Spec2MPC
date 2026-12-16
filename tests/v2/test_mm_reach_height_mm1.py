"""MM1: a stretch reach target puts the fingertips (ee + MM_TIP_M) MM_REACH_ABOVE_M over the object's top (0.1 m
over it with the ee frame left the fingertips under the 0.1 m mobile_manipulator release floor); arm reach cards keep
the ee 0.1 m over the object."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.oracle.search import ground_truth_scene, localize_card
from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks import make_card
from spec2mpc.tasks.goals import MM_REACH_ABOVE_M, MM_REACH_TOL_M, MM_TIP_M


def _over_object(card, point) -> float:
    # height of point over the top of the one object directly under it
    sc = ground_truth_scene(localize_card(card))
    over = [point[2] - (e.pose[2] + e.extent[2]) for e in sc.entities if e.kind == "object"
            and abs(e.pose[0] - point[0]) < 1e-9 and abs(e.pose[1] - point[1]) < 1e-9]
    assert len(over) == 1
    return over[0]


def _target(card) -> np.ndarray:
    return np.asarray(next(p for p in card.test.predicates if p["pred"] == "at_pose")["pose"][:3])


@pytest.mark.parametrize("seed", [1000, 2001])
def test_mm_reach_fingertips_clear_floor(seed):
    c = make_card("reach", load_robot("mobile_manipulator", "stretch", 1), seed, "neutral", "train")
    assert _over_object(c, _target(c) + MM_TIP_M["stretch"]) == pytest.approx(MM_REACH_ABOVE_M)
    assert next(p for p in c.test.predicates if p["pred"] == "at_pose")["tol_m"] == MM_REACH_TOL_M


def test_arm_reach_target_unchanged():
    c = make_card("reach", load_robot("arm", list_robots("arm")[0], 0), 0, "neutral", "train")
    assert _over_object(c, _target(c)) == pytest.approx(0.1)
    assert next(p for p in c.test.predicates if p["pred"] == "at_pose")["tol_m"] == 0.03

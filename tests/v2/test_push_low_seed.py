"""The low push seed: the clear level push driven 0.4 half heights below the object's centre, with a softer hold on
the high travel and 4 s to come down (the tall box tipped when pushed at its centre, and panda and xarm7 missed the
start within 2.5 s under the hard hold)."""
from __future__ import annotations

from pathlib import Path

import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


@pytest.mark.parametrize("name", ["push-neutral-panda-5ada3a-s0.json", "push-neutral-ur5e-97962d-s0.json"])
def test_low_push_follows_the_clear_level_push_lower(name):
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    scene = ground_truth_scene(card)
    lib = seeds.library(card.public.goal, card, scene)
    clear_level, low = lib[1], lib[4]  # after the pick-and-place chain, before the soft-hold copies
    dz = -0.4 * float(seeds._ext(scene, "box_0")[2])
    pose = lambda st: next(t for t in st.terms if t.type == "pose_to").params  # noqa: E731
    hold = lambda st: next(t for t in st.terms if t.type == "relative_pose").params["w_rot"]  # noqa: E731
    assert [hold(st) for st in low.stages] == [10.0, 30.0, 30.0, 30.0]
    assert low.stages[1].until.params["t_s"] == 4.0
    for k in range(4):
        a, b = pose(clear_level.stages[k]), pose(low.stages[k])
        assert (a["x_offset_m"], a["y_offset_m"]) == (b["x_offset_m"], b["y_offset_m"])
        assert b["z_offset_m"] - a["z_offset_m"] == pytest.approx(dz if k in (1, 2) else 0.0)
        assert {t.args[1] for t in low.stages[k].terms if t.type == "clearance"} == \
            {t.args[1] for t in clear_level.stages[k].terms if t.type == "clearance"}

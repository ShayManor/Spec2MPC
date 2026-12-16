"""T48: arm reach cards get a seed that holds the ee a little above the target."""
from __future__ import annotations

from pathlib import Path

import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


def _lib(name: str):
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    scene = ground_truth_scene(card)
    return seeds.library(card.public.goal, card, scene), card, scene


def test_reach_cards_get_a_lifted_reach():
    lib, _, _ = _lib("reach-neutral-panda-5ada3a-s0.json")
    go, lifted = lib[0].stages[0].terms[0], lib[-1].stages[0].terms[0]
    assert lifted.type == "pose_to" and lifted.args == go.args
    assert lifted.params["z_offset_m"] == pytest.approx(go.params["z_offset_m"] + seeds.REACH_LIFT_M)
    assert lifted.params["x_offset_m"] == go.params["x_offset_m"] and lifted.params["y_offset_m"] == go.params["y_offset_m"]

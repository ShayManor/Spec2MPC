"""T39: gentle cards get seeds capped in every stage. The other ground seeds arrive and stop without a speed limit, so a
rover2d gentle lap capped at 0.8 m/s surged to the floor speed into the finish box."""
from __future__ import annotations

from pathlib import Path

import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


def _lib(name: str) -> list[seeds.Program]:
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    return seeds.library(card.public.goal, card, ground_truth_scene(card))


def _caps(p: seeds.Program) -> list[float] | None:
    # the speed limit of every stage, or None when a stage lacks a limit(speed) or smooth
    out = []
    for st in p.stages:
        lim = [t.params["value"] for t in st.terms if t.type == "limit" and t.args == ["speed"]]
        if len(lim) != 1 or not any(t.type == "smooth" for t in st.terms):
            return None
        out.append(lim[0])
    return out


@pytest.mark.parametrize("name, n", [("drive_lap-gentle-rover2d-a938df-s0.json", 2),  # pose_to and follow_path
                                     ("go_to-gentle-rover2d-a938df-s0.json", 1)])  # pose_to only
def test_gentle_cards_get_seeds_capped_through_the_finish(name: str, n: int):
    capped = [c for c in map(_caps, _lib(name)) if c is not None]
    assert len(capped) == n * len(seeds.GENTLE_V)
    for c in capped:
        cruise = max(c[:-2]) if len(c) > 2 else c[0] / seeds.GENTLE_FINISH
        assert c[-2:] == pytest.approx([seeds.GENTLE_FINISH * cruise] * 2)


def test_non_gentle_cards_get_no_gentle_seeds():
    assert not [c for c in map(_caps, _lib("drive_lap-neutral-rover2d-a938df-s0.json")) if c is not None]

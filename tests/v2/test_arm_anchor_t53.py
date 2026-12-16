"""T53: an arm at_pose target held above an object (reach above the box, pour over the bowl) is anchored on that
object at a cm-rounded offset, not on the table or counter it stands on."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


def _bind(name: str):
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    scene = ground_truth_scene(card)
    return seeds.bind(card, scene), card, scene


@pytest.mark.parametrize("name,subj,anchor", [("reach-careful-iiwa14-00260f-s0.json", "ee", "box_0"),
                                              ("pour-careful-xarm7-8883ff-s0.json", "mug_0", "bowl_0")])
def test_target_above_object_anchors_on_it(name, subj, anchor):
    b, card, scene = _bind(name)
    g = next(g for g in b.goals if g.subject == subj)
    assert g.anchor == anchor
    assert np.allclose(g.offset, np.round(g.offset, 2))
    p = next(np.asarray(d["pose"][:3]) for d in card.test.predicates if d.get("pred") == "at_pose")
    assert np.allclose(np.asarray(scene.get(anchor).pose[:3]) + g.offset, p, atol=0.006)

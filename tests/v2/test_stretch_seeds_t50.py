"""T50: stretch's hand starts below the table top a few cm from its edge, so seeds that extend and lift at once jam
the fingertips on the support's side face. The reach seed and the side pick seeds raise the retracted hand first."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


def _load(name: str):
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    return card, ground_truth_scene(card)


def _world(scene, t) -> np.ndarray:
    return np.asarray(scene.get(t.args[1]).pose[:3]) + [t.params.get(k, 0.0) for k in ("x_offset_m", "y_offset_m",
                                                                                       "z_offset_m")]


def _targets(scene, st) -> dict[str, np.ndarray]:
    return {t.args[0]: _world(scene, t) for t in st.terms if t.type == "pose_to"}


def test_stretch_reach_seed_raises_then_extends_then_lowers():
    card, scene = _load("reach-energy_saving-stretch-0dac50-s1.json")
    lib = seeds.library(card.public.goal, card, scene)
    (at,) = [p for p in card.test.predicates if p["pred"] == "at_pose"]
    tgt = np.asarray(at["pose"][:3])
    new = [p for p in lib if any(t.type == "pose_to" and t.args[0] == "base" for st in p.stages for t in st.terms)][2:]
    assert len(new) == 2 and len(lib) == len(new) + 6  # MM2's two _raise_reach seeds, then T48's four _reach seeds
    for p in new:
        raise_, over, down = (_targets(scene, st) for st in p.stages)
        for s in (raise_, over, down):  # base held on its own line, the arm reaching -y
            assert abs(s["base"][1]) < 1e-6
        assert raise_["ee"][1] == pytest.approx(-seeds.STRETCH_EE0[1]) and raise_["ee"][2] > tgt[2]
        assert over["ee"][:2] == pytest.approx(tgt[:2]) and over["ee"][2] == pytest.approx(raise_["ee"][2])
        assert down["ee"] == pytest.approx(tgt)


def test_stretch_side_seed_raises_the_retracted_hand_before_extending():
    card, scene = _load("pick-neutral-stretch-0dac50-s1.json")
    lib = seeds.library(card.public.goal, card, scene)
    side = [p for p in lib if any(t.type == "pose_to" and t.args[0] == "base" for st in p.stages for t in st.terms)]
    assert side
    for p in side:
        sts = [_targets(scene, st) for st in p.stages]
        j = next(k for k, s in enumerate(sts) if "ee" in s)  # the first hand stage (after any corner stage)
        first, park = sts[j], sts[j + 1]
        u = park["ee"][:2] - first["ee"][:2]
        u /= np.linalg.norm(u)  # the arm direction
        assert (first["ee"][:2] - first["base"][:2]) @ u == pytest.approx(seeds.STRETCH_EE0[1])
        assert first["ee"][2] == pytest.approx(park["ee"][2]) and first["base"] == pytest.approx(park["base"])


@pytest.mark.parametrize("name", ["open_drawer-neutral-stretch-0dac50-s1.json", "open_door-neutral-stretch-0dac50-s1.json"])
def test_stretch_open_seed_pulls_toward_the_robot(name):
    card, scene = _load(name)
    lib = seeds.library(card.public.goal, card, scene)
    h = np.asarray(scene.get(seeds.bind(card, scene).goals[0].subject).pose[:3])
    assert len(lib) == 3
    for p in lib:
        grasp, pull = _targets(scene, p.stages[2])["ee"], _targets(scene, p.stages[3])["ee"]
        i = int(np.argmax(np.abs(h[:2])))
        assert abs(h[i]) - abs(grasp[i]) == pytest.approx(seeds.STRETCH_TIP[0])  # fingertips, not the wrist, on the handle
        assert grasp[2] == pytest.approx(h[2] + seeds.STRETCH_TIP[1])
        assert abs(pull[i]) < abs(h[i]) - 0.2  # the pull retracts the arm toward the origin

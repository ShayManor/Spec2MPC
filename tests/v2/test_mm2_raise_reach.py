"""MM2: searched stretch reach programs and _side_reach sweep the hand past objects near the table edge below the
0.1 m release floor. The _raise_reach seeds come first in the stretch reach library: they lift the retracted hand
where it stays MM2_LIFT_GAP_M clear of every obstacle, at a height that keeps the fingertips MM2_TIP_PAD_M over
the objects the hand then crosses, and end on the target."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")
# a sponge 0.19 m off the table edge put the retracted fingertips 0.08 m from it during a lift in place
NAME = "reach-energy_saving-stretch-77454d-s10000.json"
ARM = "reach-careful-kinova_gen3-1ecc2e-s0.json"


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


def test_raise_reach_lifts_clear_then_drives_extends_lowers():
    card, scene = _load(NAME)
    (at,) = [p for p in card.test.predicates if p["pred"] == "at_pose"]
    tgt = np.asarray(at["pose"][:3])
    lib = seeds.library(card.public.goal, card, scene)
    new = lib[:2]
    assert new[0].to_text() != new[1].to_text()
    y0 = -seeds.STRETCH_EE0[1]
    for p in new:
        sts = [_targets(scene, st) for st in p.stages]
        assert all(abs(s["base"][1]) < 1e-6 for s in sts)  # the base stays on its own line
        drive, lift, cross, ext, down = sts  # this card lifts away from the start and the target's x
        assert "ee" not in drive and any(t.type == "relative_pose" for t in p.stages[0].terms)
        x = lift["base"][0]
        assert drive["base"][0] == pytest.approx(x) and seeds._mm2_gap(scene, x + seeds.STRETCH_EE0[0]) >= \
            seeds.MM2_LIFT_GAP_M
        assert seeds._mm2_gap(scene, seeds.STRETCH_EE0[0]) < seeds.MM2_LIFT_GAP_M  # the start is not clear here
        assert lift["ee"][1] == pytest.approx(y0) and cross["ee"][1] == pytest.approx(y0)
        zs = lift["ee"][2]
        assert zs >= tgt[2] and cross["ee"][2] == pytest.approx(zs) and ext["ee"][2] == pytest.approx(zs)
        sponge = scene.get("sponge_0")
        assert zs - seeds.MM2_TIP[1] >= sponge.pose[2] + sponge.extent[2] + seeds.MM2_TIP_PAD_M - 1e-9
        # the target is held against the named object at a cm-rounded offset
        assert cross["ee"][0] == pytest.approx(tgt[0], abs=0.006) and ext["ee"][:2] == pytest.approx(tgt[:2], abs=0.006)
        assert down["ee"] == pytest.approx(tgt, abs=0.006)


@pytest.mark.parametrize("name", [NAME, "reach-fast-stretch-7540f4-s9000.json"])
def test_stretch_reach_anchors_on_the_named_object_and_fast_caps_no_speed(name):
    # R3d: every base and ee pose_to of the stretch reach seeds is held against the object the command names, and a
    # fast card's seeds carry no speed limit
    card, scene = _load(name)
    (named,) = [e.id for e in scene.entities if e.kind == "object" and getattr(e, "label", None)
                and e.label in card.public.command]
    lib = seeds.library(card.public.goal, card, scene)
    for p in lib[:2]:
        assert {t.args[1] for st in p.stages for t in st.terms if t.type == "pose_to"} == {named}
        assert ("limit(speed" in p.to_text()) == ("-fast-" not in name)


def test_arm_reach_library_unchanged():
    card, scene = _load(ARM)
    g = seeds.bind(card, scene).goals[0]
    lib = seeds.library(card.public.goal, card, scene)
    assert [p.to_text() for p in lib] == [p.to_text() for p in seeds._reach(g, card.public.robot)]

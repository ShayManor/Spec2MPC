"""ARM4: the fixed-arm open_drawer seeds hold every stage, the pull included, against the drawer handle the command
names, never against the unnamed cabinet_0 (R3d b062/b064: 14/14 r1_arm2 open_drawer labels marked fix). The pull
target leads the handle toward the robot (-x, the generator's opening direction)."""
from __future__ import annotations

from pathlib import Path

import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds, style
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


@pytest.mark.parametrize("name", ["open_drawer-neutral-vx300s-025c7e-s1000.json",
                                  "open_drawer-careful-xarm7-8883ff-s0.json"])
def test_open_drawer_pull_anchors_on_the_handle(name):
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    scene = ground_truth_scene(card)
    lib = seeds.library(card.public.goal, card, scene)
    assert len(lib) == 6
    for p in lib:
        poses = [t for st in p.stages for t in st.terms if t.type == "pose_to"]
        assert poses and all(t.args == ["ee", "drawer_0_handle"] for t in poses)
        pull = poses[-1]
        assert pull.params["x_offset_m"] < 0.0 and pull.params.get("y_offset_m", 0.0) == 0.0
        assert any(t.type == "gripper" and t.args == ["close"] for t in p.stages[-1].terms)
    assert len({p.stages[-1].terms[1].params["x_offset_m"] for p in lib}) == 3
    # the second three are the first three entered from 0.25 m above the approach point
    for lo, hi in zip(lib[:3], lib[3:]):
        assert hi.stages[1:] == lo.stages
        top, near = hi.stages[0].terms[1].params, lo.stages[0].terms[1].params
        assert top["x_offset_m"] == near["x_offset_m"] and abs(top["z_offset_m"] - near["z_offset_m"] - 0.25) < 1e-12


def _caps(p):
    return [[t.params["value"] for t in st.terms if t.type == "limit" and t.args == ["speed"]] for st in p.stages]


@pytest.mark.parametrize("sty", ["fast", "energy_saving", "careful"])
def test_open_drawer_seeds_follow_the_style(sty):
    # R3d b079-b081: fast pulls were capped, energy copied fast, careful had no clearance term
    name = f"open_drawer-{sty}-vx300s-7637a1-s75001.json"
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    lib = seeds.library(card.public.goal, card, ground_truth_scene(card))
    assert len(lib) == 6
    for p in lib:
        caps = _caps(p)
        if sty == "fast":
            assert min(sum(caps, []), default=1.0) >= style.GATE_FAST_CAP
        elif sty == "energy_saving":
            assert all(c and max(c) <= 0.25 for c in caps)
        else:
            assert all(c and min(c) <= style.GATE_CAREFUL_CAP for c in caps)
            cl = {t.args[1]: t.params["margin_m"] for st in p.stages for t in st.terms if t.type == "clearance"}
            assert {"drawer_1", "drawer_1_handle", "cabinet_0"} <= set(cl) and "drawer_0_handle" not in cl
            assert min(cl.values()) >= 0.12

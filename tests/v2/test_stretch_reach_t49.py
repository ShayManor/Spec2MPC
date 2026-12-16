"""T49: stretch's telescoping arm reaches 0.19 to 0.75 m sideways from its base, so its tables sit closer than the
family layout and items stay within side reach; the base-first side seed parks the base on its own line (a sideways
stand-off is a move the diff-drive base cannot plan)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card
from spec2mpc.robots.v2 import load_robot
from spec2mpc.tasks import make_scene
from spec2mpc.tasks import scenes as S

CARDS = Path("data/v2/cards/train")


@pytest.mark.parametrize("kind", ["tabletop", "shelf", "kitchen"])
def test_stretch_items_lie_within_side_reach(kind):
    # the layout turns to stretch's arm side (sensor_yaw -pi/2), so the lateral distance from the base line is -y
    s = load_robot("mobile_manipulator", "stretch", 0)
    for seed in range(4):
        _, sc = make_scene(kind, s, seed)
        lat = [-e.pose[1] for e in sc.entities if e.kind == "object"]
        assert lat and max(lat) <= 0.72 + 1e-6
        if kind != "kitchen":
            t = sc.get("table_0")
            assert -t.pose[1] - t.extent[0] >= 0.38  # the near edge clears the retracted fingertips (0.37 m out)


def test_tiago_layout_has_no_side_reach_limit(monkeypatch):
    t = load_robot("mobile_manipulator", "tiago", 0)
    before = [make_scene(k, t, 0)[1] for k in ("tabletop", "shelf", "kitchen", "drawer_cabinet")]
    monkeypatch.setattr(S, "MEMBER_LAYOUT", {})
    assert before == [make_scene(k, t, 0)[1] for k in ("tabletop", "shelf", "kitchen", "drawer_cabinet")]


def test_stretch_side_seed_parks_the_base_on_its_own_line():
    name = "pick-neutral-stretch-0dac50-s1.json"
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    scene = ground_truth_scene(card)
    lib = seeds.library(card.public.goal, card, scene)
    base = [t for p in lib for st in p.stages for t in st.terms if t.type == "pose_to" and t.args[0] == "base"]
    # the table lies off the base's -y side: an in-line base target keeps world y = 0
    ys = [scene.get(t.args[1]).pose[1] + t.params["y_offset_m"] for t in base]
    assert any(abs(y) < 1e-6 for y in ys)

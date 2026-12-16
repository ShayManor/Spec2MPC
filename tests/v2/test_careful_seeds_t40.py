"""T40: careful legged cards get seeds capped in every stage. The careful route seed exists only for a route that ends at
its goal, so a careful walk_to or a follow_course with its finish short of the route end walked at the fast seeds' speed."""
from __future__ import annotations

from pathlib import Path

import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CARDS = Path("data/v2/cards/train")


def _lib(name: str) -> tuple[list[seeds.Program], object]:
    if not (CARDS / name).exists():
        pytest.skip(f"{name} not generated")
    card = localize_card(load_json(CARDS / name))
    return seeds.library(card.public.goal, card, ground_truth_scene(card)), card


def _caps(p: seeds.Program) -> list[float] | None:
    # the speed limit of every stage, or None when a stage lacks a limit(speed) or smooth
    out = []
    for st in p.stages:
        lim = [t.params["value"] for t in st.terms if t.type == "limit" and t.args == ["speed"]]
        if len(lim) != 1 or not any(t.type == "smooth" for t in st.terms):
            return None
        out.append(lim[0])
    return out


@pytest.mark.parametrize("name, n", [("follow_course-careful-go2-82acda-s0.json", 2),  # pose_to and follow_path
                                     ("walk_to-careful-g1-7b01c5-s0.json", 1)])  # pose_to only
def test_careful_cards_get_seeds_capped_in_every_stage(name: str, n: int):
    lib, card = _lib(name)
    floor = card.public.robot.floors["min_clearance_m"]
    want = [(seeds._careful_speed(card.public.robot, k), m * floor) for m in seeds.CAREFUL_MARGIN for k in seeds.CAREFUL_V]
    got = []
    for p in lib[:len(want) * n]:  # queued first
        c, m = _caps(p), {t.params["margin_m"] for st in p.stages for t in st.terms if t.type == "clearance"}
        assert c is not None and len(set(c)) == 1 and len(m) == 1 and all(
            any(t.type == "clearance" for t in st.terms) for st in p.stages)
        got.append((c[0], m.pop()))
    for v, m in want:
        assert sum(g == pytest.approx((v, m)) for g in got) == n


def test_fast_cards_get_no_careful_seeds():
    lib, _ = _lib("follow_course-fast-go2-82acda-s0.json")
    assert not [c for c in map(_caps, lib) if c is not None]


@pytest.mark.parametrize("name, n", [("walk_to-gentle-spot-e47eb8-s1.json", 1),  # pose_to only
                                     ("follow_course-gentle-go2-82acda-s0.json", 2)])  # pose_to and follow_path
def test_gentle_legged_cards_get_ramp_seeds(name: str, n: int):
    # the speed limit steps down RAMP_STEPS at RAMP_D from the goal instead of braking from cruise at the arrive
    lib, card = _lib(name)
    robot = card.public.robot
    for i, p in enumerate(lib[:len(seeds.CAREFUL_MARGIN) * n * len(seeds.RAMP_V)]):  # queued first
        k = seeds.RAMP_V[i % len(seeds.RAMP_V)]
        c = _caps(p)
        assert c is not None and c[-2:] == [pytest.approx(seeds._careful_speed(robot, k * seeds.RAMP_STEPS[-1]))] * 2
        assert [p.stages[-4].until.params["d"], p.stages[-3].until.params["d"]] == list(seeds.RAMP_D)
        assert c[-4:-2] == [pytest.approx(seeds._careful_speed(robot, k * f)) for f in seeds.RAMP_STEPS[:2]]
        assert c[0] == pytest.approx(seeds._careful_speed(robot, k))


def test_careful_cards_get_no_ramp_seeds():
    lib, _ = _lib("walk_to-careful-spot-e47eb8-s1.json")
    assert not [p for p in lib if any(st.until.type == "dist_below" and st.until.params["d"] == seeds.RAMP_D[0]
                                      for st in p.stages)]

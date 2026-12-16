"""T51: a CommonRoad kart card's horizon leaves a closed-loop kart time to drive its route and stop (as on the other
road sources), and the kart seeds pass a car parked on the route and enter the goal region in its heading."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import load_json
from spec2mpc.mpc.sampling.solver import load_cfg
from spec2mpc.oracle import seeds
from spec2mpc.oracle.search import ground_truth_scene, localize_card
from spec2mpc.tasks.goals import CFG
from spec2mpc.tasks.sources import _drive as D
from spec2mpc.tasks.sources import _nav as N
from spec2mpc.tasks.sources import commonroad

requires_commonroad = pytest.mark.skipif(not commonroad.available(), reason="CommonRoad scenarios absent")
OVER = Path(__file__).parents[2] / "data/v2/cards/train/commonroad__ZAM_Over-1_1:1__835202397.json"


def test_horizon_adds_the_required_stop_to_a_slack_drive():
    assert commonroad.stop_allowance_s() == pytest.approx(CFG["stop_window_s"] + load_cfg("kart")["env"]["settle_s"])
    for d in (5.0, 50.0, 300.0):
        assert commonroad.horizon_s(d) == pytest.approx(
            D.HORIZON_SLACK * commonroad.drive_time_s(d, D.SPEED_FRAC) + commonroad.stop_allowance_s())
        assert commonroad.horizon_s(d) > commonroad.drive_time_s(d)


@requires_commonroad
def test_commonroad_horizons_fit_a_closed_loop_drive_and_stop():
    ok, _ = commonroad.tasks()
    for pr in ok.values():
        assert pr["t_end_s"] >= commonroad.horizon_s(N.arclen(pr["route"])) - 1e-9


@pytest.mark.skipif(not OVER.exists(), reason="ZAM_Over-1_1 card absent")
def test_kart_road_seeds_pass_the_parked_car_and_arrive_turned():
    card = localize_card(load_json(OVER))
    sc = ground_truth_scene(card)
    lib = seeds.library(card.public.goal, card, sc)
    road = lib[:len(seeds.KART_ROAD_CAPS) + len(seeds.KART_PASS_PADS)]
    for p in road:
        # every road seed ends with the heading-weighted pose_to into the region and a stop, and names no car
        last = p.stages[-2].terms[0]
        assert last.type == "pose_to" and last.params["w_rot"] == seeds.W_ROT and p.stages[-1].terms[0].type == "velocity_to"
        assert not any("unknown_1402" in t.args for s in p.stages for t in s.terms)
    by = road[len(seeds.KART_ROAD_CAPS):]
    c, e = np.asarray(sc.get("unknown_1402").pose[:2]), np.asarray(sc.get("unknown_1402").extent[:2])
    lat = []
    for p in by:
        arcs = [s.terms[0].params for s in p.stages if s.terms[0].type == "velocity_to" and "vx_mps" in s.terms[0].params]
        # out, back to straight, past the car, out, back: the yaw rates of each pair cancel, so the heading returns
        assert len(arcs) == 5 and arcs[0]["wz_radps"] == -arcs[1]["wz_radps"] == -arcs[3]["wz_radps"] == arcs[4]["wz_radps"]
        v, t = arcs[0]["vx_mps"], seeds.KART_ARC_T_S
        lat.append(abs(arcs[0]["wz_radps"]) * v * t * t)
    # the lane change clears the car's half width plus the kart's, by each pad
    assert np.diff(lat) == pytest.approx(np.diff(seeds.KART_PASS_PADS))
    assert min(lat) >= min(e) + seeds.KART_HALF_W + seeds.KART_PASS_PADS[0] - 0.5

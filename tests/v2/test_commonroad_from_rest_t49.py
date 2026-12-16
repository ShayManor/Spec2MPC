"""T49: the kart starts from rest, so every CommonRoad route must be drivable within the card's goal time at the
kart's real top speed and start-from-rest acceleration (configs/v2/robots/kart.yaml motion)."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.core import load_family_config
from spec2mpc.tasks.sources import commonroad
from spec2mpc.tasks.sources import _nav as N

requires_commonroad = pytest.mark.skipif(not commonroad.available(), reason="CommonRoad scenarios absent")


def test_drive_time_reads_the_kart_motion_bounds():
    mo = load_family_config("kart")["motion"]
    v, a = mo["top_speed_mps"], mo["accel_mps2"]
    assert v == 17.5
    assert commonroad.drive_time_s(a * 1.0 ** 2) == pytest.approx(2.0)  # accelerate 1 s, brake 1 s
    assert commonroad.drive_time_s(v * v / a + v * 10.0) == pytest.approx(10.0 + 2 * v / a)  # cruise 10 s
    d = np.linspace(0.1, 400.0, 200)
    assert np.all(np.diff([commonroad.drive_time_s(x) for x in d]) > 0)


@requires_commonroad
def test_commonroad_goal_time_fits_a_start_from_rest():
    ok, _ = commonroad.tasks()
    assert ok
    stretched = 0
    for pr in ok.values():
        need = commonroad.drive_time_s(N.arclen(pr["route"]))
        assert pr["t_end_s"] >= need - 1e-9
        stretched += any(d.startswith("goal_time: stretched") for d in pr["dropped"])
    assert stretched > 0


@requires_commonroad
def test_commonroad_unstretched_problems_keep_their_goal_time():
    # the approved ZAM_TestPermittedLanes card (7.2 s from rest, 10 s goal time) keeps its scenario timing; T51: its
    # horizon grows to the closed-loop drive and stop (12.3 s), past which its traffic holds
    ok, _ = commonroad.tasks()
    pr = next(p for k, p in ok.items() if k.startswith("ZAM_TestPermittedLanes-1_1_T-1"))
    assert pr["t_end_s"] == 12.3 and not any(d.startswith("goal_time: stretched") for d in pr["dropped"])

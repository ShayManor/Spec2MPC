"""ARM5: the style gate's fast check reads a fixed-base arm's end effector (peak ee speed, smoothed over WINDOW_S, up
to completion, >= GATE_FAST_EE_FRAC * v_nom), since its base never moves (every fast arm pass failed the base check).
Other families keep the base arrival-speed check (tests/v2/test_style_gate_t54.py)."""
from __future__ import annotations

import numpy as np

from spec2mpc.core import Program, Stage, TaskTest, Term
from spec2mpc.oracle import style as ST


def _prog(*caps: float | None) -> Program:
    go = Term("pose_to", ["ee", "drawer_0_handle"], {})
    return Program([Stage([go] + ([] if c is None else [Term("limit", ["speed"], {"value": c})]),
                          Term("timeout", [], {"t_s": 1.0})) for c in caps])


def _arm_trace(v_ee: float, dist: float = 0.5, dwell_s: float = 3.0, dt: float = 0.02) -> dict:
    # base fixed at the origin; the ee dwells (grasp), then moves dist at v_ee
    n_d, n_m = int(dwell_s / dt), int(round(dist / v_ee / dt))
    xs = np.r_[np.zeros(n_d), np.linspace(0.0, dist, n_m)]
    q = np.tile([1.0, 0, 0, 0], (len(xs), 1))
    return {"t_s": np.arange(len(xs)) * dt, "entity_pose/base": np.c_[np.zeros((len(xs), 3)), q],
            "entity_pose/ee": np.c_[0.3 + xs, np.zeros(len(xs)), 0.2 * np.ones(len(xs)), q]}


def test_fixed_arm_fast_reads_the_end_effector():
    v = ST.FAMILIES["arm"]["v_nom_mps"]
    s, test = {"graded": {}}, TaskTest("x", [], [], 25.0)
    fast = _arm_trace(0.8 * v)  # mean ee speed to arrival far below v_nom (dwell), base still
    assert ST.arrival_speed(fast, test) == 0.0
    assert ST.gate("fast", s, fast, _prog(None, None), test, "arm", 1.0)
    assert not ST.gate("fast", s, _arm_trace(0.3 * v), _prog(None, None), test, "arm", 1.0)  # a crawl
    assert not ST.gate("fast", s, fast, _prog(0.4, None), test, "arm", 1.0)  # a low cap


def test_mobile_manipulator_keeps_the_base_check():
    s, test = {"graded": {}}, TaskTest("x", [], [], 25.0)
    assert not ST.gate("fast", s, _arm_trace(0.8 * ST.FAMILIES["arm"]["v_nom_mps"]), _prog(None), test,
                       "mobile_manipulator", 1.0)

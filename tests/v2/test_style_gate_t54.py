"""T54: the style gate (a rubric pass that moves against the command's style is unsolved) and the quadruped step-off
seeds (a box spawned between the feet: walk_to-*-spot-e47eb8-s0, payload_0 under the base)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import Program, Stage, TaskCard, TaskPublic, TaskTest, Term, load_json
from spec2mpc.oracle import seeds
from spec2mpc.oracle import style as ST
from spec2mpc.oracle.search import ground_truth_scene, localize_card


def _card(tid: str, cmd: str = "") -> TaskCard:
    pub = TaskPublic(tid, "rover2d", None, 0, cmd, "go_to")
    return TaskCard(pub, TaskTest(tid, [], [], 10.0), "train", "x")


def _prog(*caps: float | None) -> Program:
    go = Term("pose_to", ["base", "goal_0"], {})
    return Program([Stage([go] + ([] if c is None else [Term("limit", ["speed"], {"value": c})]),
                          Term("timeout", [], {"t_s": 1.0})) for c in caps])


def _trace(v: float, dist: float = 4.0, dt: float = 0.02) -> dict:
    xs = np.linspace(0.0, dist, int(round(dist / v / dt)))
    pose = np.c_[xs, np.zeros(len(xs)), np.zeros(len(xs)), np.tile([1.0, 0, 0, 0], (len(xs), 1))]
    return {"t_s": np.arange(len(xs)) * dt, "entity_pose/base": pose}


def test_gate_style_from_task_id_then_command():
    assert ST.gate_style(_card("go_to-gentle-rover2d-a938df-s0")) == "gentle"
    assert ST.gate_style(_card("barn/world_125/1", "Race through the cluttered course to the goal.")) == "fast"
    assert ST.gate_style(_card("barn/world_173/1", "Navigate ... and stay as far from the obstacles as you can.")) == "far"
    assert ST.gate_style(_card("barn/world_291/1", "Carefully make your way through, keeping well away.")) == "careful"
    assert ST.gate_style(_card("barn/world_1/1", "Get to the goal.")) == "neutral"


def test_fast_gate_rejects_low_cap_and_slow_motion():
    v = ST.FAMILIES["rover2d"]["v_nom_mps"]
    s, test = {"graded": {}}, TaskTest("x", [], [], 30.0)
    assert ST.gate("fast", s, _trace(1.2 * v), _prog(0.8, None), test, "rover2d", 1.0)
    assert not ST.gate("fast", s, _trace(1.2 * v), _prog(0.51, None), test, "rover2d", 1.0)
    assert not ST.gate("fast", s, _trace(0.7 * v), _prog(None, None), test, "rover2d", 1.0)
    assert ST.gate("fast", s, _trace(1.2 * ST.FAMILIES["kart"]["v_nom_mps"]), _prog(0.3, 0.15), test, "kart", 1.0)


def test_careful_gentle_far_gates():
    test, tr = TaskTest("x", [], [], 30.0), _trace(0.5)
    ok, low = {"graded": {"0:accel": 0.8}}, {"graded": {"0:accel": 0.3}}
    assert ST.gate("careful", ok, tr, _prog(0.4, 0.2), test, "rover2d", 0.3)
    assert not ST.gate("careful", ok, tr, _prog(0.6, 0.2), test, "rover2d", 0.3)  # uncapped careful
    assert not ST.gate("careful", ok, tr, _prog(0.4, 0.2), test, "rover2d", 0.21)  # near the floor
    assert not ST.gate("gentle", low, tr, _prog(None), test, "rover2d", 0.3)
    assert ST.gate("gentle", ok, tr, _prog(None), test, "rover2d", 0.3)
    assert not ST.gate("far", ok, tr, _prog(None), test, "rover2d", 0.22)
    assert ST.gate("neutral", low, tr, _prog(None), test, "rover2d", 0.0)


def test_composed_style_is_kept_and_gated_as_conjunction():
    # C2: "a+b" in the task id is the card's style; the gate passes only when every part passes
    assert ST.gate_style(_card("go_to-gentle+careful-rover2d-a938df-s0")) == "gentle+careful"
    assert ST.card_style(_card("go_to-gentle+careful-rover2d-a938df-s0")) == "gentle+careful"
    assert ST.gate_style(_card("go_to-gentle+bogus-rover2d-a938df-s0", "Get to the goal.")) == "neutral"
    test, tr = TaskTest("x", [], [], 30.0), _trace(0.5)
    ok = {"graded": {"0:accel": 0.8}}
    assert ST.gate("gentle+careful", ok, tr, _prog(0.4, 0.2), test, "rover2d", 0.3)
    assert not ST.gate("gentle+careful", ok, tr, _prog(0.6, 0.2), test, "rover2d", 0.3)  # careful part fails


def test_spot_step_off_seeds_only_with_a_box_between_the_feet():
    def lib(name):
        p = next((q for q in (Path("data/v2/cards") / sp / name for sp in ("train", "val")) if q.exists()), None)
        if p is None:
            pytest.skip(f"{name} not generated")
        card = localize_card(load_json(p))
        return seeds.library(card.public.goal, card, ground_truth_scene(card))
    on = [p for p in lib("walk_to-fast-spot-e47eb8-s0.json") if p.stages[0].terms[0].type == "velocity_to"]
    assert on and all(p.stages[0].terms[0].params["vy_mps"] != 0.0 for p in on)
    assert not [p for p in lib("walk_to-fast-spot-e47eb8-s1.json") if p.stages[0].terms[0].type == "velocity_to"]

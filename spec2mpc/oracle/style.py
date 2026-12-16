"""Task 27: style rank for the oracle search, and the distinct-program check across the styles of one task.

A card's graded terms often saturate (a fast walk meets every time limit), so every style accepts the same program.
style_value scores the episode trace by what the command's style asks for, and search._key uses it only to rank
candidates that already succeed on every seed; success never depends on it. Higher is better:
  fast           -time to completion / horizon (raw time, no saturation)
  neutral        -|mean speed - v_nom| / v_nom
  careful        -(distance of mean speed from the careful band of v_nom) / v_nom - max tilt / tilt_nom - jerk / j_nom
  gentle         -(accel / a_nom + jerk / j_nom)
  energy_saving  -(energy per metre) / energy_J_per_m
Time and energy run from the start to the completion step (predicates.completion_index), mean speed to arrival
(the completion step without "stopped"); tilt, accel
and jerk cover the whole episode, stop included, as the rubric's terms do. Scales are the family's nominal motion in
configs/v2/goals.yaml (families, style_rank).
"""
from __future__ import annotations

import re

import numpy as np

from spec2mpc.core import TaskCard, TaskTest
from spec2mpc.rubric.v2.graded import PCT, WINDOW_S, _pct, _peak, _smooth_derivs
from spec2mpc.rubric.v2.predicates import completion_index, normalize, pose, tilt_rad
from spec2mpc.tasks.goals import CFG, STYLES

FAMILIES = CFG["families"]
STYLE_FAMILIES = ("quadruped", "humanoid")  # the policy-driven families, whose style terms saturate
# distinct(): on equal rank, a shared program stays with the earlier style here (neutral, the plain command, last)
STYLE_ORDER = ("fast", "careful", "gentle", "energy_saving", "neutral")
BASE = "base"


def card_style(card: TaskCard) -> str:
    # generated cards name the style in the task id (<goal>-<style>-<robot>-<scene>-s<k>); source cards
    # (_legged.tests_for) carry time_below when fast and a tilt term when careful
    m = re.match(r"^[a-z_]+-([a-z_+]+)-", card.public.task_id)  # C2: a composed style "a+b" is kept whole
    if m and all(p in STYLES for p in m.group(1).split("+")):
        return m.group(1)
    if any(normalize(d)[0] == "time_below" for d in card.test.predicates):
        return "fast"
    if any(normalize(g)[0] == "tilt" for g in card.test.graded):
        return "careful"
    return "neutral"


def style_value(style: str, tr: dict, test: TaskTest, family: str) -> float:
    if "+" in style:  # C2: a composed style ranks by the sum of its parts
        return sum(style_value(p, tr, test, family) for p in style.split("+"))
    f, r = FAMILIES[family], CFG["style_rank"]
    t = np.asarray(tr["t_s"], np.float64)
    i = completion_index(test.predicates, tr)
    i = len(t) - 1 if i is None else i
    t_done = max(float(t[i] - t[0]), 1e-6)
    xy = pose(tr, BASE)[: i + 1, :2]
    dist = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if i > 0 else 0.0
    v, v_nom = arrival_speed(tr, test), float(f["v_nom_mps"])
    if style == "fast":
        return -t_done / float(test.horizon_s)
    if style == "neutral":
        return -abs(v - v_nom) / v_nom
    jerk = _pct(_smooth_derivs(tr, BASE, 3, WINDOW_S), PCT) / float(f["j_nom_mps3"])
    if style == "careful":
        lo, hi = (x * v_nom for x in r["careful_speed_frac"])
        tilt = float(tilt_rad(pose(tr, BASE)[:, 3:]).max()) / float(r["tilt_nom_rad"])
        return -(max(0.0, v - hi) + max(0.0, lo - v)) / v_nom - tilt - jerk
    if style == "gentle":
        return -_pct(_smooth_derivs(tr, BASE, 2, WINDOW_S), PCT) / float(f["a_nom_mps2"]) - jerk
    if style == "energy_saving":
        e = np.asarray(tr["energy_J"], np.float64)
        return -float(e[i] - e[0]) / max(dist, 0.1) / float(f["energy_J_per_m"])
    raise ValueError(f"unknown style {style!r}")


def arrival_speed(tr: dict, test: TaskTest) -> float:
    t = np.asarray(tr["t_s"], np.float64)
    i = completion_index(test.predicates, tr)
    i = len(t) - 1 if i is None else i
    xy = pose(tr, BASE)[: i + 1, :2]
    v = (float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if i > 0 else 0.0) / max(float(t[i] - t[0]), 1e-6)
    # Task 27 (t27q): mean speed runs to arrival, the completion step without "stopped"; a robot that shuffles in the
    # goal until its stage times out would otherwise dilute it (g1: 0.67 m/s to arrival scored 0.31)
    a = completion_index([d for d in test.predicates if normalize(d)[0] != "stopped"], tr)
    a = i if a is None else min(a, i)
    if a < i:
        xa = pose(tr, BASE)[: a + 1, :2]
        v = (float(np.linalg.norm(np.diff(xa, axis=0), axis=1).sum()) if a > 0 else 0.0) / max(float(t[a] - t[0]), 1e-6)
    return v


# T54 style gate (search(style_gate=True), review r2): a rubric pass that contradicts the command's style is unsolved
GATE_FAST_CAP = 0.6  # fast: no stage caps speed below this fraction of top speed (T46: a 0.5 cap on a race is a fix)
GATE_CAREFUL_CAP = 0.5  # careful (not kart): every moving stage caps speed at this fraction or less (T46)
GATE_GRADE = 0.5  # careful and gentle: every graded term at least this (T38)
GATE_FAR_M = 0.26  # careful, gentle and far: logged min clearance at least this, m (T46: 0.26-0.29 m approves)
# ARM5: a fixed-base arm's base never moves, so its fast check reads the end effector: peak ee speed (smoothed over
# the rubric's WINDOW_S) up to completion at least this fraction of v_nom (r1_arm4 vx300s open_drawer replays: fast
# peaks 0.17-0.30 m/s; a mean to arrival is 0.08-0.14 m/s, held down by the grasp dwell and the handle speed limit)
GATE_FAST_EE_FRAC = 0.5
GATE_KEYS = (("far", r"as far from|as far away"), ("careful", r"careful"), ("gentle", r"gentl|smooth|jerk"),
             ("fast", r"\brace\b|racing|fast|quick|hurry"))


def gate_style(card: TaskCard) -> str:
    # generated cards name the style in the task id; source cards by their command's words, then card_style
    m = re.match(r"^[a-z_]+-([a-z_+]+)-", card.public.task_id)
    if m and all(p in STYLES for p in m.group(1).split("+")):
        return m.group(1)
    cmd = (card.public.command or "").lower()
    return next((k for k, pat in GATE_KEYS if re.search(pat, cmd)), card_style(card))


def gate(sty: str, s: dict, tr: dict, prog, test: TaskTest, family: str, clr: float) -> bool:
    """True when a rubric pass (s: score()) also moves as style sty asks: fast at least the family's nominal speed
    with no low cap, careful and gentle with every graded term >= GATE_GRADE, and those and far wide of obstacles."""
    if "+" in sty:  # C2: a composed style passes when every part does
        return all(gate(p, s, tr, prog, test, family, clr) for p in sty.split("+"))
    caps = [[t.params["value"] for t in st.terms if t.type == "limit" and t.args[:1] == ["speed"]]
            for st in prog.stages]
    moving = [c for st, c in zip(prog.stages, caps) if any(t.type in ("pose_to", "follow_path") for t in st.terms)]
    if sty == "fast" and family == "arm":
        i = completion_index(test.predicates, tr)
        i = len(tr["t_s"]) - 1 if i is None else i
        ee = {"t_s": np.asarray(tr["t_s"])[: i + 1], "entity_pose/ee": pose(tr, "ee")[: i + 1]}
        return min(sum(caps, []), default=1.0) >= GATE_FAST_CAP and \
            _peak(_smooth_derivs(ee, "ee", 1, WINDOW_S)) >= GATE_FAST_EE_FRAC * float(FAMILIES[family]["v_nom_mps"])
    if sty == "fast":
        return (family == "kart" or min(sum(caps, []), default=1.0) >= GATE_FAST_CAP) and \
            arrival_speed(tr, test) >= float(FAMILIES[family]["v_nom_mps"])
    if sty == "careful" and family != "kart" and not all(c and min(c) <= GATE_CAREFUL_CAP for c in moving):
        return False
    if sty in ("careful", "gentle") and min(s.get("graded", {}).values(), default=1.0) < GATE_GRADE:
        return False
    return clr >= GATE_FAR_M if sty in ("careful", "gentle", "far") else True


def distinct(ranked: dict[str, list[str]]) -> dict[str, str | None]:
    """One task's styles (same goal, robot and scene): style -> its programs that pass every seed, best first.
    Returns style -> its program, no two styles sharing one; None: nothing distinct is left (a duplicate
    demonstration, excluded from training). A program two styles want stays with the style that ranks it higher
    (lower index; equal: STYLE_ORDER); the other takes its next program."""
    order = {s: STYLE_ORDER.index(s) if s in STYLE_ORDER else len(STYLE_ORDER) for s in ranked}
    pos = {s: 0 for s in ranked}
    owner: dict[str, str] = {}
    free = sorted(ranked, key=order.get)
    while free:
        s = free.pop(0)
        while pos[s] < len(ranked[s]):
            p = ranked[s][pos[s]]
            o = owner.get(p)
            if o is None:
                owner[p] = s
                break
            if (pos[s], order[s]) < (pos[o], order[o]):
                owner[p] = s
                pos[o] += 1
                free.append(o)
                break
            pos[s] += 1
    return {s: (ranked[s][pos[s]] if pos[s] < len(ranked[s]) else None) for s in ranked}

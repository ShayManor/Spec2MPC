"""Graded terms and penalties over an episode trace (trace format: predicates.py docstring).

TaskTest.graded entries use the predicate dict format: {"term": <name>, "args": [...], <param>: <value>}.
Graded terms return a value in [0, 1] through ramp(x, good, bad): 1 at or past `good`, 0 at or past `bad`,
linear between; good < bad means lower is better, good > bad means higher is better.
Penalty terms (names in PENALTIES) return a raw magnitude >= 0; score() subtracts weight * magnitude.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from spec2mpc.rubric.v2.predicates import (completion_index, contacts, match, normalize, not_fallen, pose, tilt_rad,
                                           touching)

Graded = Callable[[dict, list[str], dict, list[dict]], float]  # (trace, args, params, predicates) -> value


def ramp(x: float, good: float, bad: float) -> float:
    good, bad = float(good), float(bad)
    if good == bad:
        return float(x <= good)  # degenerate: a step, lower is better
    return float(np.clip((x - bad) / (good - bad), 0.0, 1.0))


def _derivs(tr: dict, id: str, n: int) -> np.ndarray:
    # n-th time derivative of an entity position, [T - n, 3]
    t = np.asarray(tr["t_s"], np.float64)
    x = pose(tr, id)[:, :3]
    for _ in range(n):
        if len(t) < 2:
            return np.zeros((0, 3))
        x = np.diff(x, axis=0) / np.maximum(np.diff(t), 1e-9)[:, None]
        t = 0.5 * (t[1:] + t[:-1])
    return x


WINDOW_S = 0.5  # smoothing window of the accel and jerk measures, s
PCT = 95.0  # percentile of the accel and jerk measures


def _smooth_derivs(tr: dict, id: str, n: int, w: float) -> np.ndarray:
    # n-th time derivative of an entity position by n nested central differences over a window of w seconds,
    # [T - 2nk, 3] with k = w / (2 dt) steps: controller jitter at the control rate averages out, motion stays
    t = np.asarray(tr["t_s"], np.float64)
    x = pose(tr, id)[:, :3]
    k = int(round(w / (2 * float(np.median(np.diff(t)))))) if len(t) > 1 else 0
    k = max(1, min(k, (len(t) - 1) // (2 * n)))
    for _ in range(n):
        if len(t) <= 2 * k:
            return np.zeros((0, 3))
        x = (x[2 * k:] - x[:-2 * k]) / np.maximum(t[2 * k:] - t[:-2 * k], 1e-9)[:, None]
        t = t[k:-k]
    return x


def _pct(v: np.ndarray, q: float) -> float:
    return float(np.percentile(np.linalg.norm(v, axis=1), q)) if len(v) else 0.0


def _peak(v: np.ndarray) -> float:
    return float(np.linalg.norm(v, axis=1).max()) if len(v) else 0.0


def time(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # time at which the predicates became true for good; 0 if they never did
    i = completion_index(preds, tr)
    return 0.0 if i is None else ramp(float(tr["t_s"][i]), p["good"], p["bad"])


def speed(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # peak speed; with window_s, of the window-smoothed speed (Task 35: careful cards)
    v = _derivs(tr, args[0], 1) if "window_s" not in p else _smooth_derivs(tr, args[0], 1, float(p["window_s"]))
    return ramp(_peak(v), p["good"], p["bad"])


def accel(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # high percentile of the window-smoothed acceleration magnitude
    a = _smooth_derivs(tr, args[0], 2, float(p.get("window_s", WINDOW_S)))
    return ramp(_pct(a, float(p.get("pct", PCT))), p["good"], p["bad"])


def jerk(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # high percentile of the window-smoothed jerk magnitude
    j = _smooth_derivs(tr, args[0], 3, float(p.get("window_s", WINDOW_S)))
    return ramp(_pct(j, float(p.get("pct", PCT))), p["good"], p["bad"])


def tilt(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    return ramp(float(tilt_rad(pose(tr, args[0])[:, 3:]).max()), p["good"], p["bad"])


def force(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # peak contact force between a and b (contacts without a force count as 0 N)
    a, b = args
    f = [float(c[2]) for cs in contacts(tr) for c in cs if len(c) > 2
         and ((match(c[0], a) and match(c[1], b)) or (match(c[0], b) and match(c[1], a)))]
    return ramp(max(f, default=0.0), p["good"], p["bad"])


# T19: the first argument of these predicates is a manipulated subject, which the robot may touch; destinations
# and regions (later arguments) stay obstacles
SUBJECT_PREDS = ("held", "in_region", "on", "inside", "kept_on", "set_down", "upright", "kept_upright", "open_frac",
                 "at_pose", "speed_below", "scrubbed", "tipped")


def clearance(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    per = {k.split("/", 1)[1]: v for k, v in tr.items() if k.startswith("clearance_m/")}
    if not per:  # frame-point metric (every family but arm, mobile_manipulator and rover2d)
        return ramp(float(np.min(tr["min_clearance_m"])), p["good"], p["bad"])
    subj = clearance_subjects(preds)
    return ramp(min((float(np.min(v)) for e, v in per.items() if e not in subj), default=10.0), p["good"], p["bad"])


def clearance_subjects(preds: list[dict]) -> set[str]:
    # the card's subjects, plus the drawer or door of a subject handle (welded to it, so it moves with the hand)
    subj = {a[0] for n, a, _ in map(normalize, preds) if n in SUBJECT_PREDS and a}
    return subj | {e[:-len("_handle")] for e in subj if e.endswith("_handle")}


# T53: destinations of a placement or pour, which the subject is meant to touch
DEST_PREDS = ("on", "set_down", "inside", "in_region", "tipped")
CLEARANCE_SUPPORTS = ("table_0", "counter_0", "floor", "world")


def release_clearance_exempt(preds: list[dict]) -> set[str]:
    # entities the release min-clearance floor skips: the card's subjects, their destinations and the supports,
    # matching the release contact rule (target and supports may be touched)
    dest = {a[1] for n, a, _ in map(normalize, preds) if n in DEST_PREDS and len(a) > 1}
    return clearance_subjects(preds) | dest | set(CLEARANCE_SUPPORTS)


def energy(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    return ramp(float(np.asarray(tr["energy_J"])[-1]), p["good"], p["bad"])


GRADED: dict[str, Graded] = {
    "time": time, "speed": speed, "accel": accel, "jerk": jerk, "tilt": tilt, "force": force,
    "clearance": clearance, "energy": energy,
}


# ---- penalties: raw magnitudes >= 0 ----

def contact_events(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # number of contact onsets between a and b
    c = touching(tr, *args).astype(int)
    return float(np.sum(np.diff(np.concatenate([[0], c])) == 1))


def fell(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    return float(not not_fallen(tr, args, p)[-1])


def count(tr: dict, args: list[str], p: dict, preds: list[dict]) -> float:
    # final value of a cumulative counter key, e.g. solver_failures
    return float(max(np.asarray(tr[args[0]], np.float64)[-1], 0.0))


PENALTIES: dict[str, Graded] = {"contact_events": contact_events, "fell": fell, "count": count}

"""Shared helpers for the quadrotor sources (mjdrones, pbdrones, guard).

Scene conventions are the _nav ones (start region, goal/finish region, route path, multi-geom entities named
"<entity id>:<k>"). Source arenas are sized for one drone; QUAD_SCALE maps them to each registry member, the same
ratio tracks.py uses for its gate courses. Task constants are read from the source files by static AST analysis
(literal assignments only), so no source code is imported or run.
"""
from __future__ import annotations

import ast
import functools
from pathlib import Path

import numpy as np

from spec2mpc.core import Entity
from spec2mpc.tasks.sources import pred
from spec2mpc.tasks.sources import _nav as N

QUAD_VMAX_MPS = {"skydio_x2": 6.0, "crazyflie2": 1.5}  # same nominal speeds as tracks.py
ROUTE_STEP_FRAC = 0.05  # route resampling step, fraction of the scale

STYLES = {
    "hover": {
        "default": ["Take off and hover in place at the marked spot.",
                    "Fly up to the marked point and hold a steady hover there."],
        "gentle": ["Climb smoothly to the marked spot and hover there without any jerky moves.",
                   "Gently take off and settle into a stable hover at the marker."],
        "careful": ["Take off carefully and hover at the marked spot, keep clear of everything around you.",
                    "Fly to the hover point with care and do not touch any obstacle."],
    },
    "goal": {
        "default": ["Fly to the goal area without touching any of the hazards.",
                    "Reach the goal zone and stay clear of the obstacles on the way."],
        "fast": ["Get to the goal area as quickly as you can, no contact with the hazards.",
                 "Fly fast to the goal zone but never touch an obstacle."],
        "careful": ["Carefully fly to the goal zone, keeping well away from the hazards.",
                    "Make your way to the goal area with care and avoid every obstacle."],
    },
    "push": {
        "default": ["Push the ball into the goal circle and do not touch any hazard.",
                    "Nudge the ball over into the goal area while avoiding the obstacles."],
        "careful": ["Carefully push the ball into the goal circle, keep away from the hazards.",
                    "Move the ball into the goal zone with care and stay clear of the obstacles."],
    },
    "gate": {
        "default": ["Fly through the gate to the marked point beyond it without touching the gate.",
                    "Pass through the gate and reach the target point on the other side, no contact with it."],
        "fast": ["Get through the gate to the far marker as quickly as you can without touching it.",
                 "Fly fast through the gate to the point behind it, do not hit the frame."],
        "gentle": ["Fly smoothly through the gate to the marked point, no aggressive moves.",
                   "Gently pass through the gate and settle at the target beyond it."],
    },
    "course": {
        "default": ["Fly through the gates in order to the finish without touching any gate.",
                    "Go through each gate in turn and reach the end of the course without a collision."],
        "fast": ["Race through the gates to the finish as quickly as you can, no gate contact.",
                 "Fly the gate course as fast as possible and do not crash."],
        "gentle": ["Fly the gate course smoothly to the finish, no aggressive moves.",
                   "Take the drone through the gates calmly and steadily to the end."],
    },
}


# ---- static extraction from source files ----

def _literal(node: ast.AST):
    # literal, or np.array(<literal>) / np.asarray(<literal>); "[row] * n" keeps one row; else raises ValueError
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("array", "asarray") \
            and node.args:
        a = node.args[0]
        if isinstance(a, ast.BinOp) and isinstance(a.op, ast.Mult):
            a = a.left
        return np.asarray(ast.literal_eval(a), np.float64)
    return ast.literal_eval(node)


@functools.lru_cache(maxsize=None)
def class_consts(path: str, cls: str) -> dict:
    """__init__ keyword defaults and the first literal `self.NAME = ...` per name in class `cls` of `path`."""
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
    out: dict = {}
    for fn in node.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name == "__init__"):
            continue
        a = fn.args
        for arg, d in zip(a.args[len(a.args) - len(a.defaults):], a.defaults):
            try:
                out[f"arg:{arg.arg}"] = _literal(d)
            except ValueError:
                pass
        for st in ast.walk(fn):
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                t = st.targets[0]
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    try:
                        out.setdefault(t.attr, _literal(st.value))
                    except ValueError:
                        pass
                elif isinstance(t, ast.Name):
                    try:
                        out.setdefault(f"local:{t.id}", _literal(st.value))
                    except ValueError:
                        pass
    return out


# ---- scene pieces ----

def floor_entity(half_m: float) -> Entity:
    return Entity("floor", "floor", "fixture", N.pose7([0, 0, 0]), np.array([half_m, half_m, 0.0]), None, None)


def route(pts: np.ndarray, s: float) -> np.ndarray:
    # polyline [K, 3] resampled along its 3D length -> [M, 3]
    pts = np.asarray(pts, np.float64)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    q = np.r_[np.arange(0.0, d[-1], ROUTE_STEP_FRAC * s), d[-1]]
    return np.stack([np.interp(q, d, pts[:, j]) for j in range(3)], 1)


def length3(pts: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1)))


def gate(w: N.World, gid: str, label: str, center: np.ndarray, yaw: float, inner_half: float,
         bar: float) -> Entity:
    # square frame (4 bars) around an opening of half-size inner_half, normal along yaw
    lat = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    h, b = inner_half, bar
    for j, (off, size) in enumerate([(np.array([0, 0, h + b]), [b, h + 2 * b, b]),
                                     (np.array([0, 0, -h - b]), [b, h + 2 * b, b]),
                                     (lat * (h + b), [b, b, h]), (-lat * (h + b), [b, b, h])]):
        w.geom(f"{gid}:{j}", "box", size, list(center + off), yaw, "0.9 0.5 0.1 1")
    return Entity(gid, label, "fixture", N.pose7(center, yaw), np.array([b, h + 2 * b, h + 2 * b]), None, None)


def add_obstacles(w: N.World, eid: str, label: str, obs: list[tuple[str, np.ndarray, np.ndarray, float]],
                  rgba: str = "0.5 0.5 0.55 1") -> Entity | None:
    # obs: (geom type, center [3], MuJoCo size, yaw) -> geoms "<eid>:<k>" and one fixture entity (points = centers)
    if not obs:
        return None
    for k, (typ, c, size, yaw) in enumerate(obs):
        w.geom(f"{eid}:{k}", typ, [float(x) for x in size], [float(x) for x in c], float(yaw), rgba)
    ctr = np.array([o[1] for o in obs], np.float64)
    ext = np.abs(ctr - ctr.mean(0)).max(0) + 0.1
    return Entity(eid, label, "fixture", N.pose7(ctr.mean(0)), ext, ctr, None)


def bounds(typ: str, c: np.ndarray, size: np.ndarray) -> tuple[float, float, float]:
    # (xy radius, z low, z high) of a geom, yaw-agnostic
    size = np.asarray(size, np.float64)
    if typ == "box":
        return float(np.hypot(size[0], size[1])), c[2] - size[2], c[2] + size[2]
    if typ == "cylinder":
        return float(size[0]), c[2] - size[1], c[2] + size[1]
    return float(size[0]), c[2] - size[0], c[2] + size[0]  # sphere


def clear_of(typ: str, c: np.ndarray, size: np.ndarray, pts: np.ndarray, margin: float) -> bool:
    # true if the geom keeps `margin` from every point pts [M, 3] (vertical-cylinder bound)
    r, z0, z1 = bounds(typ, c, size)
    near_z = (pts[:, 2] > z0 - margin) & (pts[:, 2] < z1 + margin)
    dxy = np.linalg.norm(pts[:, :2] - c[:2], axis=1)
    return not bool(np.any(near_z & (dxy < r + margin)))


def obstacle_preds(ids: list[str]) -> list[dict]:
    return [pred("no_contact", "robot", i) for i in ids]


def quad_graded(style: str, path_len_m: float, member: str, kind: str) -> tuple[list[dict], list[dict]]:
    # (extra predicates, graded terms) for a style, scaled by the reference flight time
    t_ref = max(path_len_m, 0.5) / QUAD_VMAX_MPS[member]
    extra: list[dict] = []
    graded = [{"term": "time", "args": [], "good": round(2.0 * t_ref + 2.0, 2), "bad": round(8.0 * t_ref + 8.0, 2)}]
    if style == "fast":
        extra.append(pred("time_below", t_s=round(4.0 * t_ref + 4.0, 2)))
    if style == "gentle":
        graded = [{"term": "tilt", "args": ["base"], "good": 0.2, "bad": 0.8},
                  {"term": "jerk", "args": ["base"], "good": 5.0, "bad": 50.0}]
    if style == "careful":
        graded = [{"term": "clearance", "args": [], "good": 0.3, "bad": 0.0}]
    return extra, graded

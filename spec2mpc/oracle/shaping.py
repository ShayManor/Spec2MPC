"""Task 47: shaped search progress for failed episodes. score.py's progress is the fraction of predicates true at
the end, so every failed candidate of a card ties and CEM wanders; here each false state predicate adds a
continuous closeness in [0, 1) instead of 0 (oracle side: reads the hidden test, like search.py's score call)."""
from __future__ import annotations

import numpy as np

from spec2mpc.rubric.v2 import predicates as P

FALSE_CAP = 0.9  # a false predicate counts at most this much, so one more true predicate still ranks higher


def _outside(loc: np.ndarray, half: np.ndarray) -> float:
    # distance from a point in a box frame to the box of half-sizes half (0 inside)
    return float(np.linalg.norm(np.maximum(np.abs(loc) - half, 0.0)))


def _poly_dist(xy: np.ndarray, poly: np.ndarray) -> float:
    if P._in_polygon(xy[None], poly)[0]:
        return 0.0
    return float(P._seg_dist(xy[None], np.vstack([poly, poly[:1]]))[0])


def closeness(d: dict, tr: dict, length_m: float) -> float:
    """[0, 1]: how near a false predicate came at the last step; 0 where no distance is defined."""
    name, args, p = P.normalize(d)
    try:
        if name == "at_pose":
            pa = P.pose(tr, args[0])[-1, :3]
            tgt = P.pose(tr, args[1])[-1, :3] if len(args) > 1 else np.asarray(p["pose"], np.float64)[:3]
            dist = max(float(np.linalg.norm(pa - tgt)) - float(p.get("tol_m", P.DEFAULT_TOL_M)), 0.0)
        elif name == "on":
            a, b = args
            pa, pb, ea, eb = P.pose(tr, a)[-1:], P.pose(tr, b)[-1:], P.extent(tr, a), P.extent(tr, b)
            loc = P.to_local(pa[:, :3], pb)[0]
            gap = (pa[0, 2] - P.half_height(pa[:, 3:], ea)[0]) - (pb[0, 2] + P.half_height(pb[:, 3:], eb)[0])
            dist = _outside(loc[:2], eb[:2]) + max(abs(float(gap)) - float(p.get("tol_m", P.DEFAULT_TOL_M)), 0.0)
        elif name in ("inside", "in_region"):
            a, r = args
            pa = P.pose(tr, a)[-1:, :3]
            if name == "in_region" and f"entity_points/{r}" in tr:
                dist = _poly_dist(pa[0, :2], np.asarray(tr[f"entity_points/{r}"], np.float64)[:, :2])
            else:
                loc = P.to_local(pa, P.pose(tr, r)[-1:])[0]
                dist = _outside(loc, P.extent(tr, r) + float(p.get("tol_m", 0.0)))
            if name == "in_region" and p.get("rest") and dist == 0.0:
                return 0.5  # in the region but not set down
        elif name == "open_frac":
            f = np.asarray(tr[f"open_frac/{args[0]}"], np.float64)
            return float(np.clip(f[-1] / max(float(p["min"]), 1e-6), 0.0, 1.0))
        elif name == "route_progress":
            xy, pts, tol = P.pose(tr, args[0])[:, :2], np.asarray(p["path"], np.float64)[:, :2], float(p["tol_m"])
            k = 0
            for i in range(len(xy)):
                while k < len(pts) and np.linalg.norm(xy[i] - pts[k]) <= tol:
                    k += 1
            return k / max(len(pts), 1)
        else:
            return 0.0
    except (KeyError, IndexError, ValueError):
        return 0.0
    return float(np.exp(-dist / length_m))


def progress(test, tr: dict, s: dict, length_m: float) -> float:
    """Mean over predicates of 1 (true) or FALSE_CAP * closeness (false); equals score's progress on success."""
    truth = list(s.get("per_predicate", {}).values())
    if not test.predicates or all(truth):
        return float(s.get("progress", 1.0))
    vals = [1.0 if ok else FALSE_CAP * closeness(d, tr, length_m) for d, ok in zip(test.predicates, truth)]
    return float(np.mean(vals))

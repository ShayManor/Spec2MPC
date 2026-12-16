"""Score one episode trace against a hidden TaskTest (trace format: predicates.py docstring)."""
from __future__ import annotations

import numpy as np

from spec2mpc.core import TaskTest
from spec2mpc.rubric.v2.graded import GRADED, PENALTIES
from spec2mpc.rubric.v2.predicates import evaluate, normalize


def score(test: TaskTest, trace: dict[str, np.ndarray]) -> dict:
    """success: every predicate true at episode end. score: on success, mean of (1, each graded term in [0, 1]),
    so 0 <= score <= 1 before penalties; a failed episode scores 0 (graded terms only refine successes); then
    sum(weight * magnitude) over penalties is subtracted. progress: fraction of predicates true at the end (search
    tiebreak and shaping; not part of score).
    """
    truth = evaluate(test.predicates, trace)
    per_pred = {f"{i}:{normalize(d)[0]}": v for i, (d, v) in enumerate(zip(test.predicates, truth))}
    graded, pens = {}, {}
    for i, d in enumerate(test.graded):
        name, args, params = normalize(d)
        if name in PENALTIES:
            pens[f"{i}:{name}"] = float(params.get("weight", 1.0)) * PENALTIES[name](trace, args, params,
                                                                                    test.predicates)
        elif name in GRADED:
            graded[f"{i}:{name}"] = GRADED[name](trace, args, params, test.predicates)
        else:
            raise ValueError(f"unknown graded term {name!r}")
    progress = float(np.mean(truth)) if truth else 1.0
    parts = ([progress] if truth else []) + list(graded.values())
    s = float(np.mean(parts)) if parts and all(truth) else 0.0
    return {"success": all(truth), "score": s - sum(pens.values()), "progress": progress, "per_predicate": per_pred,
            "graded": graded, "penalties": pens}

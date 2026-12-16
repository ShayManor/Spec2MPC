"""Program mutations for the oracle search: structure edits and the continuous parameter vector CEM tunes."""
from __future__ import annotations

import dataclasses

import numpy as np

from spec2mpc.core import Program, RobotSpec, Scene, Stage, Term
from spec2mpc.program.vocab import UNTIL, VOCAB

# CEM sampling std per param name (absolute; "rel" ones are a fraction of the current value)
STD_ABS = {"x_offset_m": 0.03, "y_offset_m": 0.03, "z_offset_m": 0.02, "d": 0.02, "tol_m": 0.01,
           "value": 0.15, "margin_m": 0.03, "dist_m": 0.03, "v_ref_frac": 0.15, "vx_mps": 0.2, "vy_mps": 0.2,
           "vz_mps": 0.2, "wz_radps": 0.2, "freq_hz": 0.3, "tol_rad": 0.1,
           "s_frac": 0.02}
STD_REL = 0.3  # weights, timeouts, forces: log-normal with this sigma


def _spec(t: Term, until: bool):
    return (UNTIL if until else VOCAB).get(t.type)


def param_slots(p: Program) -> list[tuple[int, int, str]]:
    # (stage, term index or -1 for until, param name) for every numeric param, in a fixed order
    out = []
    for i, st in enumerate(p.stages):
        for j, t in enumerate(st.terms):
            out += [(i, j, k) for k in t.params]
        out += [(i, -1, k) for k in st.until.params]
    return out


def get_params(p: Program) -> np.ndarray:
    return np.array([(p.stages[i].until if j < 0 else p.stages[i].terms[j]).params[k] for i, j, k in param_slots(p)],
                    np.float64)


def _clip(t: Term, k: str, v: float, until: bool) -> float:
    sp = _spec(t, until)
    lo, hi = sp.params.get(k, (-np.inf, np.inf)) if sp else (-np.inf, np.inf)
    return float(np.clip(v, lo, hi))


def set_params(p: Program, x: np.ndarray) -> Program:
    slots = param_slots(p)
    stages = [Stage([Term(t.type, list(t.args), dict(t.params)) for t in st.terms],
                    Term(st.until.type, list(st.until.args), dict(st.until.params))) for st in p.stages]
    for (i, j, k), v in zip(slots, x):
        t = stages[i].until if j < 0 else stages[i].terms[j]
        t.params[k] = _clip(t, k, float(v), j < 0)
    return Program(stages)


def sample_params(p: Program, mean: np.ndarray, scale: np.ndarray, rng: np.random.Generator) -> Program:
    # Gaussian for absolute-std params, log-normal for the relative ones; scale multiplies the base std
    slots = param_slots(p)
    x = mean.copy()
    for n, (_, _, k) in enumerate(slots):
        if k in STD_ABS:
            x[n] = mean[n] + scale[n] * STD_ABS[k] * rng.standard_normal()
        else:
            x[n] = mean[n] * np.exp(scale[n] * STD_REL * rng.standard_normal())
    return set_params(p, x)


# ---- structure ----

_EXTRA = [Term("smooth", [], {}), Term("clearance", ["robot", "scene"], {"margin_m": 0.05}),
          Term("limit", ["speed"], {"value": 0.5})]


def _pointers(scene: Scene, robot: RobotSpec, allowed: set[str] | None = None) -> list[str]:
    out = [e.id for e in scene.entities if e.kind in ("object", "fixture", "region")] + list(robot.frames)
    return out if allowed is None else [i for i in out if i in allowed]


def structure(p: Program, rng: np.random.Generator, scene: Scene | None = None,
              robot: RobotSpec | None = None, allowed: set[str] | None = None) -> Program:
    """One random structural edit: drop, duplicate, or swap stages; add or drop a term; switch an UNTIL between
    timeout and dist_below; repoint one pointer arg (to an id in allowed, when given). The caller validates the
    result."""
    stages = [Stage(list(st.terms), st.until) for st in p.stages]
    ops = ["add", "drop_term", "until", "dup"] + (["drop_stage", "swap"] if len(stages) > 1 else []) + \
        (["repoint"] if scene is not None and robot is not None else [])
    op = ops[int(rng.integers(len(ops)))]
    i = int(rng.integers(len(stages)))
    st = stages[i]
    if op == "add":
        t = _EXTRA[int(rng.integers(len(_EXTRA)))]
        if all(x.type != t.type for x in st.terms):
            stages[i] = Stage(st.terms + [t], st.until)
    elif op == "drop_term" and len(st.terms) > 1:
        drop = [j for j, t in enumerate(st.terms) if t.type in ("smooth", "clearance", "limit")]
        if drop:
            j = drop[int(rng.integers(len(drop)))]
            stages[i] = Stage(st.terms[:j] + st.terms[j + 1:], st.until)
    elif op == "until":
        if st.until.type == "timeout":
            pose = next((t for t in st.terms if t.type == "pose_to"), None)
            if pose is not None:
                stages[i] = Stage(st.terms, Term("dist_below", list(pose.args), {"d": 0.05}))
        else:
            stages[i] = Stage(st.terms, Term("timeout", [], {"t_s": 3.0}))
    elif op == "dup":
        stages.insert(i, Stage(list(st.terms), st.until))
    elif op == "drop_stage":
        stages.pop(i)
    elif op == "swap":
        j = min(i + 1, len(stages) - 1) if i < len(stages) - 1 else i - 1
        stages[i], stages[j] = stages[j], stages[i]
    elif op == "repoint":
        cands = [(j, a) for j, t in enumerate(st.terms) if t.type in ("pose_to", "contact", "approach_axis")
                 for a in range(1, 2)]
        ptrs = _pointers(scene, robot, allowed)
        if cands and ptrs:
            j, a = cands[int(rng.integers(len(cands)))]
            t = st.terms[j]
            new = dataclasses.replace(t, args=t.args[:a] + [ptrs[int(rng.integers(len(ptrs)))]] + t.args[a + 1:])
            stages[i] = Stage(st.terms[:j] + [new] + st.terms[j + 1:], st.until)
    return Program(stages)

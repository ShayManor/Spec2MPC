"""MetaDrive / ScenarioNet sample scenarios (Li et al. 2023; MetaDrive assets 0.4.3, Apache-2.0) for driving.

Assets: <ASSET_ROOT>/metadrive/assets/{waymo,nuscenes}/**/sd_*.pkl, the real-world samples bundled in MetaDrive's
assets.zip (3 Waymo Open Motion, 10 nuScenes-mini; their own non-commercial dataset terms apply). The pickles are
read with a restricted unpickler that only builds builtins, numpy arrays, and plain dicts, so no code from the file
runs and metadrive is not installed.

Each scenario is one task: start at the logged ego (SDC) state, end in a box around the ego's last logged pose,
never touch another road user. The logged ego path is the route. Other tracks valid over the whole ego interval
and within NEAR_M of the ego path become boxes (moving ones are mocap bodies, see `trajectories`); tracks valid only
part of the time are dropped and counted. Families and scaling follow _drive. Coordinates are recentred on the
ego start.
"""
from __future__ import annotations

import collections
import functools
import importlib
import pickle

import numpy as np

from spec2mpc.core import Entity, Scene, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _drive as D
from spec2mpc.tasks.sources import _nav as N

SOURCE = "scenarionet"
ROOT = N.ASSET_ROOT / "metadrive" / "assets"
NEAR_M = 30.0
MIN_TRAVEL_M = 5.0  # an ego that barely moves gives no task
GOAL_PAD_M = (2.0, 1.0)  # goal box: ego half-length + 2 m, ego half-width + 1 m
MOVING_M = 0.5  # a track that moves less than this is a static box
DROPPED = ["road_boundary", "traffic_lights", "reactive_traffic"]
STYLES = ["Drive along the road to the marked destination and do not hit anyone.",
          "Get to the marked destination through the traffic without a collision.",
          "Follow the street to the goal and keep clear of the cars, cyclists, and pedestrians."]
_SAFE = {("collections", "defaultdict"), ("collections", "OrderedDict"), ("builtins", "int"), ("builtins", "float"),
         ("builtins", "str"), ("builtins", "list"), ("builtins", "dict"), ("builtins", "tuple"), ("builtins", "set"),
         ("builtins", "bool")}
_NUMPY = {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}


class Skip(Exception):
    pass


class _Unpickler(pickle.Unpickler):
    # allowlist only: the files are downloaded data, so every other global is refused before it can load
    def find_class(self, module: str, name: str):
        if (module, name) in _SAFE or (module.split(".")[0] == "numpy" and name in _NUMPY):
            return getattr(importlib.import_module(module), name)
        if name == "ScenarioDescription":  # metadrive's dict subclass
            return dict
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def available() -> bool:
    return bool(scenario_files())


@functools.lru_cache(maxsize=None)
def scenario_files() -> dict[str, str]:
    # "<dataset>_<scenario id>" -> pkl path
    out = {}
    for p in sorted(ROOT.glob("*/**/sd_*.pkl")):
        out.setdefault(f"{p.parts[len(ROOT.parts)]}_{p.stem.split('_')[-1]}", str(p))
    return out


@functools.lru_cache(maxsize=None)
def _raw(name: str) -> dict:
    with open(scenario_files()[name], "rb") as f:
        return _Unpickler(f).load()


def _yaw_wrap(a: np.ndarray) -> np.ndarray:
    return np.unwrap(np.asarray(a, np.float64).reshape(-1))


@functools.lru_cache(maxsize=None)
def problem(name: str) -> dict:
    """Ego start, goal box, route, and kept tracks of one scenario (recentred, scale 1); raises Skip."""
    d = _raw(name)
    md = d["metadata"]
    ts = np.asarray(md["ts"], np.float64)
    ego = d["tracks"][md["sdc_id"]]["state"]
    valid = np.asarray(ego["valid"], bool).reshape(-1)
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        raise Skip("ego_not_logged")
    i0, i1 = idx[0], idx[-1]
    if not valid[i0:i1 + 1].all():
        raise Skip("ego_gap")
    pos = np.asarray(ego["position"], np.float64)[:, :2]
    yaw = _yaw_wrap(ego["heading"])
    org = pos[i0].copy()
    path = pos[i0:i1 + 1] - org
    if N.arclen(path) < MIN_TRAVEL_M:
        raise Skip("ego_static")
    L = float(np.ravel(ego["length"])[i1])
    W = float(np.ravel(ego["width"])[i1])
    goal = N.rect(path[-1], L / 2 + GOAL_PAD_M[0], W / 2 + GOAL_PAD_M[1], float(yaw[i1]))[:, :2]
    t = ts[i0:i1 + 1] - ts[i0]
    kept, partial, far = [], 0, 0
    for tid, tr in d["tracks"].items():
        if tid == md["sdc_id"]:
            continue
        st = tr["state"]
        v = np.asarray(st["valid"], bool).reshape(-1)[i0:i1 + 1]
        if not v.any():
            continue
        p = np.asarray(st["position"], np.float64)[i0:i1 + 1, :2] - org
        if np.min(np.linalg.norm(p[v][:, None] - path[None], axis=2)) > NEAR_M:
            far += 1
            continue
        if not v.all():
            partial += 1
            continue
        half = np.array([float(np.nanmax(np.ravel(st["length"])[i0:i1 + 1])) / 2,
                         float(np.nanmax(np.ravel(st["width"])[i0:i1 + 1])) / 2])
        if not np.all(np.isfinite(half)) or half.min() <= 0:
            half = np.array([0.3, 0.3])
        traj = np.c_[t, p, _yaw_wrap(np.asarray(st["heading"])[i0:i1 + 1])]
        kept.append({"id": f"{tr['type'].lower()}_{tid}", "type": tr["type"].lower(), "traj": traj, "half": half,
                     "moving": bool(np.ptp(p, axis=0).max() > MOVING_M)})
    sp = np.linalg.norm(np.diff(path, axis=0), axis=1) / np.diff(t)
    return {"yaw": float(yaw[i0]), "goal": goal, "goal_yaw": float(yaw[i1]), "route": path, "tracks": kept,
            "duration_s": float(t[-1]), "v_src_mps": float(max(np.max(sp), 1.0)), "partial": partial, "far": far,
            "dataset": md["dataset"]}


def tasks() -> tuple[dict[str, dict], dict[str, str]]:
    ok, skipped = {}, {}
    for name in scenario_files():
        try:
            pr = problem(name)
        except Skip as e:
            skipped.update({f"{name}@{f}": str(e) for f in D.FAMILIES})
            continue
        ok.update({f"{name}@{f}": pr for f in D.FAMILIES})
    return ok, skipped


def _scaled(pr: dict, fam: str) -> dict:
    s, k = D.scale(fam), D.stretch(pr["v_src_mps"], fam)
    tr = []
    for o in pr["tracks"]:
        a = o["traj"].copy()
        a[:, 0] *= k
        a[:, 1:3] *= s
        tr.append({**o, "traj": a, "half": o["half"] * s})
    return {"s": s, "goal": pr["goal"] * s, "route": pr["route"] * s, "tracks": tr,
            "horizon_s": D.horizon(pr["duration_s"], fam, pr["v_src_mps"])}


def _build(pub: TaskPublic) -> tuple[str, Scene, dict]:
    _, task, _ = N.parse_task_id(pub.task_id)
    name, fam = task.split("@")
    pr = problem(name)
    g = _scaled(pr, fam)
    w = N.World(f"{SOURCE}_{name}", floor_half_m=float(np.abs(g["route"]).max() + NEAR_M * g["s"] + 20.0))
    ents: list[Entity] = [N.start([0, 0, 0], pr["yaw"]),
                          N.region("goal", np.c_[g["goal"], np.zeros(len(g["goal"]))], yaw=pr["goal_yaw"]),
                          N.path("route", np.c_[g["route"], np.zeros(len(g["route"]))])]
    for o in g["tracks"]:
        ents.append(D.traffic(w, o["id"], o["type"], o["traj"], o["half"], g["s"], o["moving"]))
    info = {"objects": [o["id"] for o in g["tracks"]], "horizon_s": g["horizon_s"], "s": g["s"]}
    return w.xml(), N.scene_of(ents), info


def scene(card: TaskCard | TaskPublic) -> tuple[str, Scene]:
    """MJCF world xml (no robot) and the Scene at t = 0 for a scenarionet card."""
    xml, sc, _ = _build(card.public if isinstance(card, TaskCard) else card)
    return xml, sc


def trajectories(card: TaskCard | TaskPublic) -> dict[str, np.ndarray]:
    """Moving road users: entity id -> [T, 4] (t_s, x, y, yaw), scaled and time-stretched, for the mocap bodies."""
    pub = card.public if isinstance(card, TaskCard) else card
    name, fam = N.parse_task_id(pub.task_id)[1].split("@")
    return {o["id"]: o["traj"] for o in _scaled(problem(name), fam)["tracks"] if o["moving"]}


def _preds(objects: list[str]) -> list[dict]:
    return [pred("in_region", "base", "goal")] + [pred("no_contact", "robot", o) for o in objects]


def coverage() -> dict:
    ok, skipped = tasks()
    tr = []
    for k, pr in sorted(ok.items()):
        objs = [o["id"] for o in pr["tracks"]]
        fam = k.split("@")[1]
        tr.append(Translation(k, _preds(objs), ["base", "goal"] + objs, STYLES[0], "drive_to",
                              D.horizon(pr["duration_s"], fam, pr["v_src_mps"]),
                              DROPPED + [f"partial_tracks: {pr['partial']}"], fam))
    fam = {f: {"translated": sum(t.robot == f for t in tr), "skipped": sum(k.endswith("@" + f) for k in skipped)}
           for f in D.FAMILIES}
    per_ds = collections.Counter(v["dataset"] for v in ok.values())
    return write_coverage(SOURCE, sorted(ok) + sorted(skipped), tr, skipped,
                          {"per_family": fam, "scenario_files": len(scenario_files()),
                           "translated_per_dataset": dict(per_ds)})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated (scenario, family) pairs."""
    if not available():
        raise RuntimeError(f"MetaDrive scenarios missing under {ROOT}")
    ok, _ = tasks()
    names = sorted(ok)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    coverage()
    out = []
    for j in range(n):
        task = names[int(order[j % len(names)])]
        fam = task.split("@")[1]
        sseed = int(rng.integers(0, 2**31 - 1))
        rb = N.robot(fam, N.pick(rng, D.MEMBER[fam]), sseed)
        g = _scaled(ok[task], fam)
        graded = [{"term": "accel", "args": ["base"], "good": D.a_nom(fam) * 0.5, "bad": D.a_nom(fam) * 1.5}]
        out.append(N.card(SOURCE, task, sseed, rb, N.pick(rng, STYLES), "drive_to",
                          _preds([o["id"] for o in g["tracks"]]), graded, g["horizon_s"]))
    return out

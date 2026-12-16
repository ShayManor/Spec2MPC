"""highway-env scenarios (Leurent 2018, MIT) for the kart, rover2d, and mobile_base families.

Assets: <ASSET_ROOT>/highway/scenarios/<env>/<seed>.json, written by envs/highway/export.py in its own venv
(highway-env 1.10.1). Each file holds the ego start, the goal region the env's success or termination test
implies, the ego route along the lane graph, static obstacles (parking walls), and the other vehicles' trajectories
replayed with the ego removed. y is flipped on load (highway-env's y grows to the right of travel), so traffic keeps
to the right. Scaling per family and the time stretch follow _drive.

Translations (goal region from the env's code):
  highway-v0       survive the episode: reach the stretch of road the ego covers in `duration` at the lowest
                   rewarded speed, no collision (lane_follow)
  merge-v0         terminates past x = 370 m: reach the road beyond it, no collision (drive_to)
  roundabout-v0    planned route to the north exit: reach the exit lane's end, no collision (drive_to)
  intersection-v0  has_arrived: on the exit lane past exit_distance, no collision (drive_to)
  parking-v0       goal spot pose within the success threshold, split into position and heading tolerances,
                   no wall contact (park)
  racetrack-v0     follow the track for part of a lap (an end state cannot tell a full lap), no collision
                   (drive_course)
Dropped everywhere: road boundaries (off-road is not terminal in these envs), the ego's initial speed, traffic
reacting to the ego, and speed or lane-preference reward terms.
"""
from __future__ import annotations

import functools
import json

import numpy as np

from spec2mpc.core import Entity, Scene, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _drive as D
from spec2mpc.tasks.sources import _nav as N
from spec2mpc.tasks.scenes import WALL_THICK_M

SOURCE = "highway"
ROOT = N.ASSET_ROOT / "highway" / "scenarios"
ENVS = {"highway-v0": "lane_follow", "merge-v0": "drive_to", "roundabout-v0": "drive_to",
        "intersection-v0": "drive_to", "parking-v0": "park", "racetrack-v0": "drive_course"}
PARK_TOL_M = 1.0  # parking-v0: weighted |dx| + 0.3 |dy| (positions / 100) under the success threshold, about 1.4 m
PARK_TOL_RAD = 0.5  # parking-v0: heading term 0.02 (|dcos| + |dsin|) under the same threshold, about 0.55 rad
DROPPED = ["road_boundary", "initial_velocity", "reactive_traffic", "reward_terms"]

STYLES = {
    "lane_follow": ["Drive down the highway to the stretch ahead without hitting any other car.",
                    "Keep going along the motorway in traffic and do not collide with anyone."],
    "drive_to": ["Drive to the destination through the traffic without a collision.",
                 "Follow the road to the exit and keep clear of the other cars."],
    "park": ["Park in the marked parking spot without touching the walls.",
             "Pull into the free parking space and line up with it, do not hit anything."],
    "drive_course": ["Follow the track ahead to the marker without hitting the other car.",
                     "Drive along the circuit to the finish marker and avoid the other vehicle."],
}
CAREFUL = ["Drive carefully to the destination, keep a safe distance from the other cars.",
           "Take it slow and steady to the goal, no harsh braking or swerving."]


def available() -> bool:
    return all((ROOT / e / "0.json").exists() for e in ENVS)


@functools.lru_cache(maxsize=None)
def seeds(env: str) -> list[int]:
    return sorted(int(p.stem) for p in (ROOT / env).glob("*.json"))


@functools.lru_cache(maxsize=None)
def load(env: str, seed: int) -> dict:
    """One exported scenario, y flipped (headings negated) to a right-handed frame, numpy arrays."""
    d = json.loads((ROOT / env / f"{seed}.json").read_text())
    f = np.array([1.0, -1.0])
    g = d["goal"]
    out = {"ego_xy": np.asarray(d["ego"]["xy"]) * f, "ego_yaw": -d["ego"]["yaw"], "ego_speed": d["ego"]["speed"],
           "goal": np.asarray(g["poly"]) * f, "goal_yaw": -g["yaw"], "route": np.asarray(g["route"]) * f,
           "park": g["pose"] is not None, "src_horizon_s": g["src_horizon_s"],
           "objects": [(np.asarray(o["xy"]) * f, -o["yaw"], o["length"], o["width"]) for o in d["objects"]],
           "traffic": []}
    for t in d["traffic"]:
        a = np.asarray(t["traj"], np.float64).reshape(-1, 4)
        a[:, 2] *= -1
        a[:, 3] *= -1
        out["traffic"].append((a, t["length"], t["width"]))
    sp = [float(np.max(np.linalg.norm(np.diff(a[:, 1:3], axis=0), axis=1) / np.diff(a[:, 0])))
          for a, _, _ in out["traffic"] if len(a) > 1]
    out["v_src_mps"] = max([out["ego_speed"], *sp, 1.0])
    return out


def task_names() -> list[str]:
    return [f"{e}@{f}" for e in ENVS for f in D.FAMILIES]


def _scenario(pub: TaskPublic) -> tuple[str, str, dict]:
    _, task, sseed = N.parse_task_id(pub.task_id)
    env, fam = task.split("@")
    ss = seeds(env)
    return env, fam, load(env, ss[sseed % len(ss)])


def _scaled(env: str, fam: str, sc: dict) -> dict:
    s, k = D.scale(fam), D.stretch(sc["v_src_mps"], fam)
    org = sc["ego_xy"]
    tr = []
    for a, L, W in sc["traffic"]:
        b = a.copy()
        b[:, 0] *= k
        b[:, 1:3] = (b[:, 1:3] - org) * s
        tr.append((b, np.array([L / 2, W / 2]) * s))
    return {"s": s, "k": k, "goal": (sc["goal"] - org) * s, "route": (sc["route"] - org) * s,
            "objects": [((xy - org) * s, yaw, L * s / 2, W * s / 2) for xy, yaw, L, W in sc["objects"]],
            "traffic": tr, "horizon_s": D.horizon(sc["src_horizon_s"], fam, sc["v_src_mps"])}


def _build(pub: TaskPublic) -> tuple[str, Scene, dict]:
    env, fam, sc = _scenario(pub)
    g = _scaled(env, fam, sc)
    w = N.World(f"{SOURCE}_{env}", floor_half_m=float(np.abs(g["route"]).max() + 100.0 * g["s"] + 20.0))
    z = D.base_height(fam) if sc["park"] else 0.0
    ents: list[Entity] = [N.start([0, 0, 0], sc["ego_yaw"]),
                          N.region("goal", np.c_[g["goal"], np.zeros(len(g["goal"]))], z=z, yaw=sc["goal_yaw"]),
                          N.path("route", np.c_[g["route"], np.zeros(len(g["route"]))])]
    walls = []
    for k, (xy, yaw, hl, hw) in enumerate(g["objects"]):
        h = D.OBST_HALF_H_M * g["s"]
        hw = WALL_THICK_M / 2 if sc["park"] else hw  # Task 20: parking-lot walls are thin boundary slabs
        w.geom(f"walls:{k}", "box", [hl, hw, h], [xy[0], xy[1], h], yaw)
        walls.append([xy[0], xy[1], h])
    if walls and sc["park"]:
        # Task 20: the lot boundary as a scenes.walls() fixture (no extent, closed polyline through the wall ends),
        # which min_clearance, the planner's clearance and perception all read as WALL_THICK_M slabs; one box
        # around the wall centres would enclose the whole lot
        ends = np.unique(np.round([xy + s_ * hl * np.array([np.cos(yaw), np.sin(yaw)])
                                   for xy, yaw, hl, _ in g["objects"] for s_ in (-1.0, 1.0)], 3), axis=0)
        c = ends.mean(0)
        ring = ends[np.argsort(np.arctan2(ends[:, 1] - c[1], ends[:, 0] - c[0]))]
        ring = np.r_[ring, ring[:1]]
        ents.append(Entity("walls", "walls", "fixture", N.pose7([c[0], c[1], h]), None,
                           np.c_[ring, np.zeros(len(ring))], None))
    elif len(walls) == 1:
        # Task 20: a single obstacle (merge-v0) is its own oriented box, as its geom; the box around the centres
        # padded it to a 0.5 m half-extent whatever its size
        (xy, yaw, hl, hw), = g["objects"]
        ents.append(Entity("walls", "walls", "fixture", N.pose7(walls[0], yaw), np.array([hl, hw, walls[0][2]]),
                           np.asarray(walls), None))
    elif walls:
        p = np.asarray(walls)
        ents.append(Entity("walls", "walls", "fixture", N.pose7(p.mean(0)), np.abs(p - p.mean(0)).max(0) + 0.5, p,
                           None))
    cars = []
    for k, (a, half) in enumerate(g["traffic"]):
        moving = bool(np.ptp(a[:, 1:3], axis=0).max() > 1e-3)
        ents.append(D.traffic(w, f"car_{k}", "car", a, half, g["s"], moving))
        cars.append(f"car_{k}")
    info = {"park": sc["park"], "cars": cars, "walls": bool(walls), "horizon_s": g["horizon_s"], "s": g["s"],
            "goal_half_m": float(np.max(np.linalg.norm(g["goal"] - g["goal"].mean(0), axis=1)))}
    return w.xml(), N.scene_of(ents), info


def scene(card: TaskCard | TaskPublic) -> tuple[str, Scene]:
    """MJCF world xml (no robot) and the Scene at t = 0 for a highway card."""
    xml, sc, _ = _build(card.public if isinstance(card, TaskCard) else card)
    return xml, sc


def trajectories(card: TaskCard | TaskPublic) -> dict[str, np.ndarray]:
    """Moving traffic: entity id -> [T, 4] (t_s, x, y, yaw), scaled and time-stretched, for the mocap bodies."""
    pub = card.public if isinstance(card, TaskCard) else card
    env, fam, sc = _scenario(pub)
    return {f"car_{k}": a for k, (a, _) in enumerate(_scaled(env, fam, sc)["traffic"])
            if np.ptp(a[:, 1:3], axis=0).max() > 1e-3}


def _preds(info: dict) -> list[dict]:
    if info["park"]:
        p = [pred("at_pose", "base", "goal", tol_m=round(PARK_TOL_M * info["s"], 3), tol_rad=PARK_TOL_RAD)]
    else:
        p = [pred("in_region", "base", "goal")]
    p += [pred("no_contact", "robot", c) for c in info["cars"]]
    return p + ([pred("no_contact", "robot", "walls")] if info["walls"] else [])


@functools.lru_cache(maxsize=None)
def _nominal(fam: str):
    return N.robot(fam, D.MEMBER[fam][0], None)


def _info(task: str, sseed: int = 0) -> dict:
    fam = task.split("@")[1]
    return _build(TaskPublic(N.task_id(SOURCE, task, sseed), fam, _nominal(fam), sseed, "", None))[2]


def translations() -> list[Translation]:
    out = []
    for t in task_names():
        env, fam = t.split("@")
        info = _info(t)
        ents = ["base", "goal"] + info["cars"] + (["walls"] if info["walls"] else [])
        out.append(Translation(t, _preds(info), ents, STYLES[ENVS[env]][0], ENVS[env], info["horizon_s"],
                               DROPPED + (["weighted_pnorm: split tolerances"] if info["park"] else []), fam))
    return out


def coverage() -> dict:
    tr = translations() if available() else []
    fam = {f: {"translated": sum(t.robot == f for t in tr), "skipped": 0} for f in D.FAMILIES}
    return write_coverage(SOURCE, [t.task for t in tr], tr, {},
                          {"per_family": fam, "scenarios": {e: len(seeds(e)) for e in ENVS} if tr else {}})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the (env, family) pairs; the scene seed picks the exported scenario."""
    if not available():
        raise RuntimeError(f"highway-env scenarios missing under {ROOT}")
    names = task_names()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    coverage()
    out = []
    for j in range(n):
        task = names[int(order[j % len(names)])]
        env, fam = task.split("@")
        sseed = int(rng.integers(0, 2**31 - 1))
        rb = N.robot(fam, N.pick(rng, D.MEMBER[fam]), sseed)
        info = _info(task, sseed)
        careful = rng.random() < 0.3 and not info["park"]
        cmd = N.pick(rng, CAREFUL if careful else STYLES[ENVS[env]])
        graded = ([{"term": "clearance", "args": [], "good": round(1.0 * info["s"], 3), "bad": 0.0}] if careful else
                  [{"term": "accel", "args": ["base"], "good": D.a_nom(fam) * 0.5, "bad": D.a_nom(fam) * 1.5}])
        out.append(N.card(SOURCE, task, sseed, rb, cmd, ENVS[env], _preds(info), graded, info["horizon_s"]))
    return out

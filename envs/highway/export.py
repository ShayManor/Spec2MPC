"""Export highway-env scenarios (Leurent 2018, MIT) to JSON for spec2mpc/tasks/sources/highway.py.

Runs in its own venv with highway-env installed (no spec2mpc import), for example
  uv venv ~/languagespec-assets/venvs/highway && VIRTUAL_ENV=... uv pip install highway-env==1.10.1
  ~/languagespec-assets/venvs/highway/bin/python -I envs/highway/export.py ~/languagespec-assets/highway/scenarios
Per (env, seed): the ego start, the goal region the env's success or termination test implies, the ego route,
static objects (parking walls), and the other vehicles' trajectories replayed with the ego removed, so traffic
never reacts to the ego (as in CommonRoad). Coordinates are highway-env's (y grows to the right of travel).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401  registers the envs
import numpy as np

ENVS = ("highway-v0", "merge-v0", "roundabout-v0", "parking-v0", "intersection-v0", "racetrack-v0")
SEEDS = range(8)
REC_HZ = 5
GOAL_HALF_LEN_M = 5.0
RACE_LAP_FRAC = 0.45  # racetrack goal: this fraction of a lap ahead (end-state predicates cannot tell a lap)
MERGE_GOAL_X_M = 370.0  # merge-v0 terminates once the ego passes x = 370
EXIT_DISTANCE_M = 25.0  # intersection-v0 has_arrived exit_distance
ROUTE_STEP_M = 2.0
REC_MAX_S = 120.0


def _rect(c: np.ndarray, yaw: float, half_len: float, half_wid: float) -> list[list[float]]:
    d, n = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    return [list(map(float, c + sl * half_len * d + sw * half_wid * n)) for sl, sw in
            ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def _lane_pts(lane, s0: float, s1: float) -> list[list[float]]:
    s = np.r_[np.arange(s0, s1, ROUTE_STEP_M), s1]
    return [list(map(float, lane.position(float(x), 0.0))) for x in s]


def _road_rect(net, lane_index, s: float, half_len: float) -> tuple[list[list[float]], float]:
    # rectangle across every lane of the lane's road at longitudinal s
    a, b, _ = lane_index
    lanes = net.graph[a][b]
    pts = np.array([ln.position(s, 0.0) for ln in lanes])
    w = lanes[0].width_at(s)
    yaw = float(lanes[0].heading_at(s))
    n = np.array([-np.sin(yaw), np.cos(yaw)])
    lat = (pts - pts[0]) @ n
    ctr = pts[0] + n * 0.5 * (lat.min() + lat.max())
    return _rect(ctr, yaw, half_len, 0.5 * (lat.max() - lat.min()) + w / 2), yaw


def _route_along(net, lane_index, s0: float, dist: float, route=None) -> tuple[list, tuple, float]:
    # follow the lane graph (the ego's planned route where given) for dist metres from s0
    pts, idx, s, left = [], lane_index, s0, dist
    rng = np.random.default_rng(0)
    while True:
        lane = net.get_lane(idx)
        take = min(lane.length - s, left)
        pts += _lane_pts(lane, s, s + take)
        left -= take
        if left <= 1e-6:
            return pts, idx, s + take
        idx = net.next_lane(idx, route=list(route) if route else None, position=lane.position(lane.length, 0),
                            np_random=rng)
        s = 0.0


def _goal(u, name: str) -> dict:
    v, net = u.vehicle, u.road.network
    s0 = float(v.lane.local_coordinates(v.position)[0])
    cfg = u.config
    if name == "highway-v0":
        dist = cfg["duration"] * cfg["reward_speed_range"][0]
        pts, idx, s = _route_along(net, v.lane_index, s0, dist)
        poly, yaw = _road_rect(net, idx, s, GOAL_HALF_LEN_M)
        return {"poly": poly, "yaw": yaw, "route": pts, "pose": None, "src_horizon_s": float(cfg["duration"])}
    if name == "merge-v0":
        dist = MERGE_GOAL_X_M + GOAL_HALF_LEN_M - v.position[0]
        pts, idx, s = _route_along(net, v.lane_index, s0, dist)
        poly, yaw = _road_rect(net, idx, s, GOAL_HALF_LEN_M)
        # merge-v0 has no duration; allow twice the time the ego needs at its initial speed
        return {"poly": poly, "yaw": yaw, "route": pts, "pose": None, "src_horizon_s": float(2 * dist / v.speed)}
    if name in ("roundabout-v0", "intersection-v0"):
        # planned route entries may leave the lane id open (None): keep the ego's lane id
        route = [(a, b, v.lane_index[2] if i is None else i) for a, b, i in v.route]
        route = [(a, b, min(i, len(net.graph[a][b]) - 1)) for a, b, i in route]
        last = route[-1] if name == "roundabout-v0" else next(r for r in route if "il" in r[0] and "o" in r[1])
        pts = []
        k0 = next((k for k, r in enumerate(route) if r[:2] == v.lane_index[:2]), 0)
        for k, r in enumerate(route[k0:]):
            lane = net.get_lane(r)
            end = (min(EXIT_DISTANCE_M + 2 * GOAL_HALF_LEN_M, lane.length) if name == "intersection-v0" and r == last
                   else lane.length)
            pts += _lane_pts(lane, s0 if k == 0 else 0.0, end)
            if r == last:
                break
        lane = net.get_lane(last)
        sg = (EXIT_DISTANCE_M + GOAL_HALF_LEN_M) if name == "intersection-v0" else lane.length - GOAL_HALF_LEN_M
        yaw = float(lane.heading_at(sg))
        poly = _rect(np.asarray(lane.position(sg, 0.0)), yaw, GOAL_HALF_LEN_M, lane.width_at(sg) / 2)
        return {"poly": poly, "yaw": yaw, "route": pts, "pose": None, "src_horizon_s": float(cfg["duration"])}
    if name == "parking-v0":
        g = v.goal
        lane = net.get_closest_lane_index(g.position, g.heading)
        ln = net.get_lane(lane)
        yaw = float(g.heading)
        poly = _rect(np.asarray(g.position), yaw, ln.length / 2, ln.width_at(0) / 2)
        pts = [list(map(float, v.position)), list(map(float, np.asarray(g.position) - 0.5 * ln.length *
                                                      np.array([np.cos(yaw), np.sin(yaw)]))),
               list(map(float, g.position))]
        return {"poly": poly, "yaw": yaw, "route": pts, "pose": [*map(float, g.position), yaw],
                "src_horizon_s": float(cfg["duration"])}
    if name == "racetrack-v0":
        lap = sum(ln.length for a in net.graph for b in net.graph[a] for ln in net.graph[a][b][:1])
        pts, idx, s = _route_along(net, v.lane_index, s0, RACE_LAP_FRAC * lap)
        lane = net.get_lane(idx)
        yaw = float(lane.heading_at(s))
        poly = _rect(np.asarray(lane.position(s, 0.0)), yaw, GOAL_HALF_LEN_M, lane.width_at(s) / 2)
        return {"poly": poly, "yaw": yaw, "route": pts, "pose": None, "src_horizon_s": float(cfg["duration"]),
                "lap_m": float(lap)}
    raise KeyError(name)


def export(name: str, seed: int) -> dict:
    env = gym.make(name)
    env.reset(seed=seed)
    u = env.unwrapped
    v = u.vehicle
    out = {"env": name, "seed": seed, "goal": _goal(u, name),
           "ego": {"xy": list(map(float, v.position)), "yaw": float(v.heading), "speed": float(v.speed),
                   "length": float(v.LENGTH), "width": float(v.WIDTH)},
           "objects": [{"xy": list(map(float, o.position)), "yaw": float(o.heading), "length": float(o.LENGTH),
                        "width": float(o.WIDTH), "type": type(o).__name__} for o in u.road.objects
                       if type(o).__name__ == "Obstacle"]}
    u.road.vehicles.remove(v)
    sim_hz = int(u.config["simulation_frequency"])
    every = max(sim_hz // REC_HZ, 1)
    others = list(u.road.vehicles)
    traj = {i: [] for i in range(len(others))}
    t_end = min(out["goal"]["src_horizon_s"], REC_MAX_S)
    for k in range(int(t_end * sim_hz) + 1):
        if k % every == 0:
            for i, o in enumerate(others):
                traj[i].append([k / sim_hz, *map(float, o.position), float(o.heading)])
        u.road.act()
        u.road.step(1.0 / sim_hz)
    out["traffic"] = [{"length": float(o.LENGTH), "width": float(o.WIDTH), "traj": traj[i]}
                      for i, o in enumerate(others)]
    env.close()
    return out


def main(out_dir: str) -> None:
    root = Path(out_dir)
    for name in ENVS:
        (root / name).mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            if (root / name / f"{seed}.json").exists():
                continue
            d = export(name, seed)
            (root / name / f"{seed}.json").write_text(json.dumps(d))
            print(name, seed, len(d["traffic"]), "vehicles", len(d["goal"]["route"]), "route pts", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

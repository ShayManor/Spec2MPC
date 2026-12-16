"""nav_stack baseline: an orchestrator plus ROS 2 Nav2 with default parameters drives the kart (CLAUDE.md §8.1 item 8).

Nav2 sees only what the user's stacks provide: the perceived pose and velocity, a laser scan ray-cast in the perceived
occupancy frame, a static map of the venue walls (the corridor, no obstacles or pedestrians), and the goal: the path
end for go-to, waypoints along every lap in half-lap legs for laps. The statement never reaches it. Nav2's own default parameters stay
unchanged except robot-description fields (limits, footprint, Ackermann motion model, sim time), set in
nav2_overrides. Each episode of a chunk runs in its own lane (scripts/nav2_lane.py, one ROS_DOMAIN_ID per lane) in
lockstep with sim time; its /cmd_vel goes through the kart base driver in controllers.py.
"""
import atexit
import base64
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from omegaconf import DictConfig
from torch import Tensor

from spec2mpc.baselines.controllers import cmd_vel_to_targets, targets_to_rates
from spec2mpc.robots.kart import KartParams, Robot
from spec2mpc.sim.conditions import Conditions
from spec2mpc.sim.occupancy import GridSpec, clearance_grid, sdf_lookup
from spec2mpc.sim.paths import path_lookup
from spec2mpc.sim.rollout import _initial_state
from spec2mpc.sim.scenes import Scene

LANE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "nav2_lane.py"


def nav2_overrides(p: KartParams, i: int, robot_radius_m: float) -> dict:
    # robot-description fields of Nav2's default params for episode i; every tuning parameter keeps its default
    v_max = float(p.v_max_mps[i])
    a_long = float(p.a_long_max_mps2[i])
    r_min = float(p.min_turn_radius_m[i])
    wz_max = v_max / r_min
    sim = {"use_sim_time": True}
    return {
        "controller_server": {"ros__parameters": {**sim, "FollowPath": {
            "vx_max": v_max, "vx_min": 0.0, "vy_max": 0.0, "wz_max": wz_max, "ax_max": a_long, "ax_min": -a_long,
            "motion_model": "Ackermann", "AckermannConstraints": {"min_turning_r": r_min}}}},
        "local_costmap": {"local_costmap": {"ros__parameters": {**sim, "robot_radius": robot_radius_m}}},
        "global_costmap": {"global_costmap": {"ros__parameters": {**sim, "robot_radius": robot_radius_m}}},
        "velocity_smoother": {"ros__parameters": {**sim, "max_velocity": [v_max, 0.0, wz_max],
                                                  "min_velocity": [0.0, 0.0, -wz_max],
                                                  "max_accel": [a_long, 0.0, 3.2], "max_decel": [-a_long, 0.0, -3.2]}},
        # lockstep sim time stalls Nav2's wall-clock bond heartbeats; supervision only, not navigation behavior
        "lifecycle_manager_navigation": {"ros__parameters": {"bond_timeout": 0.0}},
        **{n: {"ros__parameters": sim} for n in ("bt_navigator", "planner_server", "smoother_server", "behavior_server",
                                                 "waypoint_follower", "collision_monitor", "docking_server",
                                                 "route_server")},
    }


def static_map(scene: Scene, res_m: float, margin_m: float) -> dict:
    # scene [1] -> occupancy of the venue walls (outside the corridor) over the path's bounding box, as a map message
    xy = scene.path.xy[0]
    hw = float(scene.path.half_width_m[0])
    lo, hi = xy.min(0).values - hw - margin_m, xy.max(0).values + hw + margin_m
    size = float((hi - lo).max())
    spec = GridSpec(size_m=math.ceil(size / res_m) * res_m, res_m=res_m, frame_offsets_s=(0.0,))
    center = ((lo + hi) / 2)[None]
    walls = replace(scene, obstacles_r=torch.zeros_like(scene.obstacles_r), ped_r=torch.zeros_like(scene.ped_r))
    length = scene.path.length_m
    clr = clearance_grid(walls, center, torch.zeros(1, device=xy.device), spec, (length / 2, float(length[0]) / 2 + 1.0))
    occ = (clr[0, 0] <= 0).to(torch.uint8).cpu().numpy()  # [n, n], row i <-> y
    x0, y0 = (center[0] - spec.size_m / 2).tolist()
    return {"res": res_m, "w": spec.n, "h": spec.n, "x0": x0, "y0": y0,
            "occ": base64.b64encode(occ.tobytes()).decode()}


def goal_legs(scene: Scene, spacing_m: float) -> List[List[List[float]]]:
    # scene [1] -> legs of [[x, y, yaw]] goals sent one after another: the path end for go-to; for laps, waypoints
    # every spacing_m ending at the start, in half-lap legs, so no leg ends where the kart stands when it is sent
    path = scene.path
    length = float(path.length_m[0])
    if not bool(path.closed[0]):
        xy, hd, _ = path_lookup(path, path.length_m[:, None])
        return [[[float(xy[0, 0, 0]), float(xy[0, 0, 1]), float(hd[0, 0])]]]
    total = length * int(scene.n_laps[0])
    s = torch.arange(spacing_m, total - 0.5 * spacing_m, spacing_m, dtype=path.xy.dtype, device=path.xy.device)
    s = torch.cat([s, s.new_tensor([total])])
    xy, hd, _ = path_lookup(path, torch.remainder(s, length)[None].contiguous())
    leg = torch.clamp(torch.ceil(s / (length / 2)).long() - 1, min=0).tolist()
    legs: List[List[List[float]]] = [[] for _ in range(max(leg) + 1)]
    for k, ((a, b), c) in enumerate(zip(xy[0].tolist(), hd[0].tolist())):
        legs[leg[k]].append([float(a), float(b), float(c)])
    return [g for g in legs if g]


def scan(sdf: Tensor, origin: Tensor, x_hat: Tensor, spec: GridSpec, n_beams: int, range_max_m: float,
         iters: int) -> Tensor:
    # sphere-traced laser ranges in the perceived current frame: sdf [B, F, n, n], origin [B, 2], x_hat [B, NX]
    # -> ranges [B, n_beams] over a full circle from the kart heading, inf where nothing is hit within range
    B = x_hat.shape[0]
    ang = x_hat[:, 2:3] + torch.linspace(-math.pi, math.pi, n_beams, device=x_hat.device, dtype=x_hat.dtype)[None]
    d = torch.stack([torch.cos(ang), torch.sin(ang)], -1)  # [B, K, 2]
    r = torch.zeros(B, n_beams, device=x_hat.device, dtype=x_hat.dtype)
    hit = torch.zeros_like(r, dtype=torch.bool)
    f0 = torch.zeros(n_beams, dtype=torch.long, device=x_hat.device)
    for _ in range(iters):
        v = sdf_lookup(sdf, origin, spec, x_hat[:, None, :2] + r[..., None] * d, f0)
        hit = hit | (v <= spec.res_m / 2)
        r = torch.where(hit, r, (r + v.clamp(min=spec.res_m / 2)).clamp(max=range_max_m))
    return torch.where(hit & (r < range_max_m), r, torch.full_like(r, float("inf")))


class NavStack:
    # one Nav2 lane per episode of a chunk; __call__ is a rollout Controller
    def __init__(self, robot: Robot, scene: Scene, cond: Conditions, rcfg: DictConfig, ncfg: DictConfig):
        self.p, self.ncfg, self.rcfg = robot.params, ncfg, rcfg
        self.spec = GridSpec.from_cfg(rcfg.sim.grid)
        self.rate = float(robot.runtime.control_rate_hz)
        self.dt = 1.0 / self.rate
        B = scene.batch_size
        self.procs: List[subprocess.Popen] = []
        env0 = dict(os.environ)
        base = int(ncfg.domain_id_base)
        x0 = _initial_state(scene, cond)  # [B, NX] true initial state; Nav2 plans from it at t = 0
        for i in range(B):
            env = dict(env0, ROS_DOMAIN_ID=str(base + i), PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(["bash", "-c", f"source {ncfg.ros_setup} && exec {ncfg.ros_python} {LANE_SCRIPT}"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
            self.procs.append(proc)
            sc = scene.index(slice(i, i + 1))
            init = {"params": nav2_overrides(self.p, i, float(self.p.radius_m[i])),
                    "map": static_map(sc, float(ncfg.map_res_m), float(ncfg.map_margin_m)),
                    "goal": {"legs": goal_legs(sc, float(ncfg.waypoint_spacing_m))},
                    "scale": {"range_m": float(ncfg.scan_range_m), "res_m": float(ncfg.map_res_m),
                              "sampling": bool(ncfg.get("scale_sampling", False))},
                    "scan": {"angle_min": -math.pi, "angle_max": math.pi, "range_max": float(ncfg.scan_range_m)},
                    "start": x0[i, :3].tolist(), "scan0": None,
                    "max_retries": int(ncfg.max_goal_retries), "cmd_wait_s": float(ncfg.cmd_wait_s),
                    "startup_timeout_s": float(ncfg.startup_timeout_s),
                    "cmd_vel_stamped": bool(ncfg.cmd_vel_stamped)}
            proc.stdin.write(json.dumps(init) + "\n")
            proc.stdin.flush()
        self.pool = ThreadPoolExecutor(max_workers=B)
        ready = list(self.pool.map(self._read, range(B)))
        bad = [i for i, r in enumerate(ready) if not r.get("ready")]
        if bad:
            raise RuntimeError(f"Nav2 lanes {bad} failed to start")
        self.last_tick = -1
        self.status: List[str] = [r["status"] for r in ready]

    def _read(self, i: int) -> dict:
        line = self.procs[i].stdout.readline()
        if not line:
            raise RuntimeError(f"Nav2 lane {i} exited (see $TMPDIR/nav2_lane_*.log)")
        return json.loads(line)

    def __call__(self, x_hat: Tensor, sdf: Tensor, origin: Tensor, t: float) -> Tuple[Tensor, Tensor]:
        B = x_hat.shape[0]
        tick_idx = math.floor(t * float(self.ncfg.controller_frequency_hz) + 1e-9)
        tick = tick_idx != self.last_tick
        self.last_tick = tick_idx
        ranges = scan(sdf, origin, x_hat, self.spec, int(self.ncfg.scan_beams), float(self.ncfg.scan_range_m),
                      int(self.ncfg.scan_iters)).cpu().tolist()
        xs = x_hat.detach().cpu().tolist()
        for i in range(B):
            x = xs[i]
            msg = {"t": t, "pose": x[0:3], "twist": x[3:6], "tick": tick,
                   "scan": [r if math.isfinite(r) else float("inf") for r in ranges[i]]}
            self.procs[i].stdin.write(json.dumps(msg) + "\n")
            self.procs[i].stdin.flush()
        rep = list(self.pool.map(self._read, range(B)))
        self.status = [r["status"] for r in rep]
        if os.environ.get("NAV2_TRACE") and tick and tick_idx % 20 == 0:
            print(f"t={t:.2f} " + " | ".join(f"{s} v={r['v']:.2f} w={r['w']:.2f} x=({xs[i][0]:.1f},{xs[i][1]:.1f}) "
                                          f"vx={xs[i][3]:.2f}" for i, (s, r) in enumerate(zip(self.status, rep))),
                  flush=True)
        v = torch.tensor([r["v"] for r in rep], dtype=x_hat.dtype, device=x_hat.device)
        w = torch.tensor([r["w"] for r in rep], dtype=x_hat.dtype, device=x_hat.device)
        steer, force = cmd_vel_to_targets(x_hat, v, w, self.p, float(self.ncfg.speed_tau_s),
                                          float(self.ncfg.min_speed_mps), float(self.rcfg.mpc.brake_vx_eps_mps))
        return targets_to_rates(x_hat, steer, force, self.p, self.dt), torch.ones(B, dtype=torch.bool,
                                                                                    device=x_hat.device)

    def close(self) -> None:
        for p in self.procs:
            try:
                p.stdin.write(json.dumps({"quit": True}) + "\n")
                p.stdin.flush()
            except (BrokenPipeError, ValueError):
                pass
        for p in self.procs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        self.pool.shutdown()
        self.procs = []


def nav_stack_factory(rcfg: DictConfig, ncfg: DictConfig) -> Callable[[Robot, Scene, Conditions, Tensor], NavStack]:
    # -> make_controller for run_thetas; the previous chunk's lanes close before the next chunk's start
    last: List[Optional[NavStack]] = [None]

    def close() -> None:
        if last[0] is not None:
            last[0].close()
            last[0] = None

    atexit.register(close)

    def make(robot: Robot, scene: Scene, cond: Conditions, episodes: Tensor) -> NavStack:
        close()
        last[0] = NavStack(robot, scene, cond, rcfg, ncfg)
        return last[0]

    return make


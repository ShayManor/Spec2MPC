"""nav_stack baseline on the v2 tasks (CLAUDE.md §8.1 item 8): an orchestrator plus ROS 2 Nav2 (Jazzy) with default
parameters drives the robot through the same closed loop as the program evals.

The orchestrator reads the public view only: the command is ignored, and the goal comes from the goal type and the
first perceived scene. go_to, walk_to, carry and drive_to: NavigateToPose to the goal region's centre. follow_course,
drive_course and drive_lap: NavigateThroughPoses along the scene's path every waypoint_spacing_m (one lap for
drive_lap, in half-lap legs), ending at the finish region. Region goals carry no heading, so each goal pose faces
along the approach (path tangent, or start to goal).

Nav2 runs its stock nav2_params.yaml (scripts/nav2_lane.py, one lane per episode, lockstep sim time); only robot-
description fields are set: footprint polygon (stages.footprint_box), motion model, velocity limits (the family's
base speed x its max_speed_frac floor, the actuator ranges, and for legged robots the joystick policy's measured
response), and the map. Sensing: a static map of the scene's map geometry (walls, world-geom fixtures; the same
static entities the programs' perception always holds) plus a 360-degree laser scan ray-cast against the perceived
obstacle boxes from the perceived base pose, at the perception rate. Odometry: the perceived base pose (latency
compensated, as the programs' qpos) and the true body velocity.

Base drivers turn Nav2's cmd_vel (vx, vy, wz, body frame) into actuator commands: rover2d forward/yaw velocity,
diffdrive wheel speeds, omni world-frame base velocity, kart Ackermann steer plus a speed loop on rear torque, and
legged robots the same joystick policy the program path uses (HierMPC's low level, via VLA3's _Joystick), with the
command inverted through the policy's measured response (hier.CALIB). Episode rules as run_episode: same plant,
reset, seeds, control period, perception latency, fall rule and horizon; when Nav2 reports the goal succeeded (or
aborted after max_goal_retries) the robot settles for settle_s under a zero command and the episode ends.
Output per (card, seed): replay_t24.py files, so check.py scores them unchanged.

Runs inside a code snapshot (cwd and PYTHONPATH = the snapshot), like closed_loop.py:
  python nav_v2.py --ids F --split SP --seeds N --out DIR --ros-python CMD [--lane LANE.py] [--domain D]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs" / "v2" / "nav_stack.yaml"
LANE = ROOT / "scripts" / "nav2_lane.py"
TO_GOAL = ("go_to", "walk_to", "carry", "drive_to")  # NavigateToPose to the goal region
ALONG_PATH = ("follow_course", "drive_course", "drive_lap")  # waypoints along the scene path, then the finish


def _cl():
    # VLA3's closed_loop helpers: from the package, or (code snapshots predate it) from a copy beside this file
    try:
        from spec2mpc.baselines.vla_v2 import closed_loop
    except ImportError:
        import closed_loop
    return closed_loop


def load_cfg(path: Path | None = None) -> dict:
    return yaml.safe_load(Path(path or CFG_PATH).read_text())


def fam_value(cfg_entry, robot) -> float | str:
    # per-family (or per-member) setting: member name, then family, then default
    if not isinstance(cfg_entry, dict):
        return cfg_entry
    return cfg_entry.get(robot.name, cfg_entry.get(robot.family, cfg_entry["default"]))


def yaw_of(q: np.ndarray) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ---- goals (public scene only) ----

def _first(scene, prefixes: tuple[str, ...], kind: str):
    for p in prefixes:
        for e in scene.entities:
            if e.kind == kind and (e.id == p or e.id.startswith(p + "_")) and not e.id.endswith("_slot"):
                return e
    return None


def resample(pts: np.ndarray, ds: float) -> tuple[np.ndarray, np.ndarray]:
    # polyline [N, 2] -> (points at uniform arc length ds [M, 2], their arc lengths [M]); the last point is kept
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    q = np.r_[np.arange(0.0, s[-1], ds), s[-1]]
    return np.c_[np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], q


def goal_legs(goal_type: str, scene, start_xy: np.ndarray, spacing_m: float) -> list[list[list[float]]]:
    # -> legs of [[x, y, yaw]] goals sent one after another (one NavigateThroughPoses / NavigateToPose per leg)
    if goal_type in TO_GOAL:
        g = _first(scene, ("goal",), "region")
        gxy = np.asarray(g.pose[:2], np.float64)
        d = gxy - start_xy
        return [[[float(gxy[0]), float(gxy[1]), math.atan2(d[1], d[0])]]]
    if goal_type not in ALONG_PATH:
        raise ValueError(f"goal type {goal_type!r} has no Nav2 goal")
    path = next(e for e in scene.entities if e.kind == "path")
    fin = _first(scene, ("finish", "goal"), "region")
    fxy = np.asarray(fin.pose[:2], np.float64)
    pts = np.asarray(path.points, np.float64)[:, :2]
    closed = goal_type == "drive_lap"
    if closed and np.linalg.norm(pts[0] - pts[-1]) > 1e-6:
        pts = np.r_[pts, pts[:1]]
    fine, s = resample(pts, 0.05)
    L = float(s[-1])
    s0 = float(s[np.argmin(np.linalg.norm(fine - start_xy, axis=1))])
    sf = float(s[np.argmin(np.linalg.norm(fine - fxy, axis=1))])
    if closed:
        s_end = sf if sf > s0 + 0.5 * L else sf + L  # one lap: the finish sits behind the start
    else:
        s_end = sf
    q = np.arange(s0 + spacing_m, s_end - 0.5 * spacing_m, spacing_m)
    if closed:
        qq = np.remainder(q, L)
    else:
        qq = q
    xy = np.c_[np.interp(qq, s, fine[:, 0]), np.interp(qq, s, fine[:, 1])]
    xy = np.r_[xy, fxy[None]]
    prev = np.r_[start_xy[None], xy[:-1]]
    yaw = np.arctan2(xy[:, 1] - prev[:, 1], xy[:, 0] - prev[:, 0])
    pos = np.r_[q, s_end]  # arc length of each goal from the path start (unwrapped)
    span = max(0.5 * L, spacing_m) if closed else np.inf  # no leg longer than half a lap (v1 nav_stack.goal_legs)
    leg = np.floor((pos - s0) / span - 1e-9).astype(int) if np.isfinite(span) else np.zeros(len(pos), int)
    leg = np.maximum(leg, 0)
    legs: list[list[list[float]]] = [[] for _ in range(int(leg.max()) + 1)]
    for k in range(len(xy)):
        legs[leg[k]].append([float(xy[k, 0]), float(xy[k, 1]), float(yaw[k])])
    return [g for g in legs if g]


# ---- map and scan ----

def obstacle_boxes(scene, robot_low_z: float, base_xy: np.ndarray, only: set | None = None) -> list:
    # the clearance cost's "scene" cloud (costs._clearance): object and fixture boxes, walls per segment, without
    # the floor, supports under the robot and the carried payload -> [(pos [n,3], mat [n,3,3], ext [n,3])]
    from spec2mpc.mpc.sampling.costs import _entity_boxes, carried
    out = []
    for e in scene.entities:
        if e.kind not in ("object", "fixture") or (only is not None and e.id not in only):
            continue
        if e.id == "floor":
            continue
        if e.extent is not None:
            if e.pose[2] + e.extent[2] <= robot_low_z and np.all(np.abs(base_xy - e.pose[:2]) <= e.extent[:2]):
                continue
            if carried(e.id, e.pose[2], e.extent):
                continue
        elif e.points is None or len(e.points) < 2:
            continue
        out.append(_entity_boxes(e))
    return out


def rasterize(boxes: list, x0: float, y0: float, res: float, w: int, h: int) -> np.ndarray:
    # boxes -> occupancy [h, w] uint8 (row i <-> y0 + (i + 0.5) res): cells whose centre lies in a box footprint
    occ = np.zeros((h, w), np.uint8)
    for pos, mat, ext in boxes:
        for p, R, e in zip(pos, mat, ext):
            R2 = np.asarray(R)[:2, :2]
            hx, hy = float(e[0]), float(e[1])
            if hx <= 0 and hy <= 0:
                continue
            r = abs(R2[0, 0]) * hx + abs(R2[0, 1]) * hy, abs(R2[1, 0]) * hx + abs(R2[1, 1]) * hy
            i0, i1 = int(math.floor((p[1] - r[1] - y0) / res)), int(math.ceil((p[1] + r[1] - y0) / res))
            j0, j1 = int(math.floor((p[0] - r[0] - x0) / res)), int(math.ceil((p[0] + r[0] - x0) / res))
            i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, h), min(j1, w)
            if i0 >= i1 or j0 >= j1:
                continue
            ys = y0 + (np.arange(i0, i1) + 0.5) * res
            xs = x0 + (np.arange(j0, j1) + 0.5) * res
            X, Y = np.meshgrid(xs - p[0], ys - p[1])
            lx = R2[0, 0] * X + R2[1, 0] * Y  # world -> box frame (R^T d)
            ly = R2[0, 1] * X + R2[1, 1] * Y
            half = res / 2  # a box thinner than a cell still marks the cells it crosses
            inside = (np.abs(lx) <= max(hx, half)) & (np.abs(ly) <= max(hy, half))
            occ[i0:i1, j0:j1] |= inside.astype(np.uint8)
    return occ


def scan(boxes: list, pose: np.ndarray, n_beams: int, range_m: float, res: float) -> list[float]:
    # 360-degree ranges from pose (x, y, yaw), beam 0 at yaw - pi; inf where nothing is within range_m
    n = int(math.ceil(2 * range_m / res)) + 2
    x0, y0 = pose[0] - n * res / 2, pose[1] - n * res / 2
    occ = rasterize(boxes, x0, y0, res, n, n)
    ang = pose[2] + np.linspace(-math.pi, math.pi, n_beams)
    r = np.arange(1, int(range_m / res) + 1) * res  # [K]
    px = pose[0] + np.cos(ang)[:, None] * r[None]
    py = pose[1] + np.sin(ang)[:, None] * r[None]
    j = np.clip(((px - x0) / res).astype(int), 0, n - 1)
    i = np.clip(((py - y0) / res).astype(int), 0, n - 1)
    hit = occ[i, j].astype(bool)  # [B, K]
    first = np.where(hit.any(1), hit.argmax(1), -1)
    return [float(r[k]) if k >= 0 else float("inf") for k in first]


def static_map(boxes: list, extra_xy: np.ndarray, res: float, margin_m: float) -> dict:
    # static boxes plus the points that must be on the map (start, goals) -> map message fields
    pts = [np.asarray(extra_xy, np.float64).reshape(-1, 2)]
    for pos, mat, ext in boxes:
        pts.append(pos[:, :2] - np.abs(ext[:, :2]).max(1, keepdims=True))
        pts.append(pos[:, :2] + np.abs(ext[:, :2]).max(1, keepdims=True))
    p = np.concatenate(pts)
    lo, hi = p.min(0) - margin_m, p.max(0) + margin_m
    w, h = int(math.ceil((hi[0] - lo[0]) / res)), int(math.ceil((hi[1] - lo[1]) / res))
    occ = rasterize(boxes, float(lo[0]), float(lo[1]), res, w, h)
    import base64
    return {"res": res, "w": w, "h": h, "x0": float(lo[0]), "y0": float(lo[1]),
            "occ": base64.b64encode(occ.tobytes()).decode()}


# ---- robot description and base drivers ----

def _inv(xs, ys):
    # inverse of a monotone non-decreasing table x -> y, flat stretches collapsed: (y knots, x knots)
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    keep = np.r_[True, np.diff(ys) > 1e-9]
    return ys[keep], xs[keep]


class Joystick:
    # legged: Nav2 cmd_vel (desired body velocity) -> joystick command through the inverse of hier.CALIB's measured
    # response (the same table HierMPC plans with), then VLA3's _Joystick (HierMPC's low level, clipped as there)
    def __init__(self, robot, seed: int):
        _Joystick = _cl()._Joystick
        from spec2mpc.mpc.sampling.hier import CALIB
        self.j = _Joystick(robot, seed)
        self.dt, self.info, self.status = self.j.dt, {}, "running"
        self.cal = cal = CALIB[robot.name]
        self.inv = {k: _inv(*cal[k]) for k in ("vx", "vy", "wz")}
        self.stop = np.asarray(cal["stop"], np.float64)

    def limits(self) -> dict:
        # achievable body velocities inside the command clip
        r = lambda k, c: float(np.interp(c, *self.cal[k]))  # noqa: E731
        lo, hi = self.j.lo, self.j.hi
        wz_hi = r("wz", min(hi[2], 1.0))
        if self.cal["wz_walk"] is not None:
            wz_hi = max(wz_hi, self.cal["wz_walk"] * min(hi[2], 1.0))
        return {"vx_max": r("vx", hi[0]), "vx_min": r("vx", lo[0]), "vy_max": r("vy", hi[1]), "wz_max": wz_hi}

    def command(self, v: np.ndarray, stop: bool) -> np.ndarray:
        if stop:
            return self.stop.copy()
        c = np.array([np.interp(v[i], *self.inv[k]) for i, k in enumerate(("vx", "vy", "wz"))])
        ww = self.cal["wz_walk"]
        if ww is not None:  # walking yaw is ~ wz_walk x command (hier response)
            s = float(np.clip(abs(c[0]) / 0.3, 0.0, 1.0))
            c[2] = (1 - s) * c[2] + s * v[2] / ww
        return c

    def reset(self):
        self.j.reset()

    def step(self, qpos, qvel, a):
        return self.j.step(qpos, qvel, a)


class Wheeled:
    # rover2d, diffdrive, omni, kart: cmd_vel -> actuator commands (robot actuator order)
    def __init__(self, robot, seed: int, rm, cfg: dict):
        _Direct = _cl()._Direct
        from spec2mpc.mpc.sampling.adapter import physical_limits
        import mujoco
        d = _Direct(robot, seed)
        self.dt, self.info, self.status = d.dt, {}, "running"
        self.robot, self.rm = robot, rm
        self.names = [rm.actuator(i).name for i in range(rm.nu)]
        self.lim = {n: rm.actuator_ctrlrange[i] for i, n in enumerate(self.names)}
        self.vmax = physical_limits(robot)["base_speed_mps"] * float(robot.floors.get("max_speed_frac", 1.0))
        self.tau = float(cfg["kart_speed_tau_s"])
        b = lambda n: mujoco.mj_name2id(rm, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        if robot.name == "diffdrive":
            self.track = float(abs(rm.body_pos[b("wheel_l"), 1] - rm.body_pos[b("wheel_r"), 1]))
            self.r = float(rm.geom_size[rm.body_geomadr[b("wheel_l")], 0])
        if robot.name == "kart":
            self.wb = float(rm.body_pos[b("steer_fl"), 0] - rm.body_pos[b("wheel_rl"), 0])
            self.r = float(rm.geom_size[rm.body_geomadr[b("wheel_rl")], 0])
            self.mass = float(sum(rm.body_mass))
            self.free = rm.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        self.v_now, self.yaw = 0.0, 0.0

    def limits(self) -> dict:
        n, L = self.robot.name, self.lim
        if n == "rover2d":
            return {"vx_max": min(self.vmax, L["forward"][1]), "vx_min": max(-self.vmax, L["forward"][0]),
                    "vy_max": 0.0, "wz_max": float(L["yaw"][1])}
        if n == "omni":
            v = min(self.vmax, L["base_x"][1])
            return {"vx_max": v, "vx_min": -v, "vy_max": min(self.vmax, L["base_y"][1]),
                    "wz_max": float(L["base_yaw"][1])}
        if n == "diffdrive":
            v = min(self.vmax, L["wheel_l"][1] * self.r)
            return {"vx_max": v, "vx_min": -v, "vy_max": 0.0, "wz_max": 2 * L["wheel_l"][1] * self.r / self.track}
        if n == "kart":
            smax = float(L["steer"][1])
            r_min = self.wb / math.tan(smax)
            return {"vx_max": self.vmax, "vx_min": 0.0, "vy_max": 0.0, "wz_max": self.vmax / r_min,
                    "min_turning_r": r_min}
        raise KeyError(n)

    def command(self, v: np.ndarray, stop: bool) -> np.ndarray:
        return np.zeros(3) if stop else np.asarray(v, np.float64)

    def observe(self, v_body_x: float, yaw: float) -> None:
        self.v_now, self.yaw = v_body_x, yaw

    def reset(self):
        pass

    def step(self, qpos, qvel, a):
        vx, vy, wz = (float(x) for x in a)
        u = np.zeros(len(self.names))
        n = self.robot.name
        put = lambda k, x: u.__setitem__(self.names.index(k), float(np.clip(x, *self.lim[k])))  # noqa: E731
        if n == "rover2d":
            put("forward", vx)
            put("yaw", wz)
        elif n == "omni":  # base_x / base_y slide along world axes
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            put("base_x", c * vx - s * vy)
            put("base_y", s * vx + c * vy)
            put("base_yaw", wz)
        elif n == "diffdrive":
            put("wheel_l", (vx - wz * self.track / 2) / self.r)
            put("wheel_r", (vx + wz * self.track / 2) / self.r)
        elif n == "kart":
            q = np.asarray(qvel[:2]) if self.free else np.zeros(2)
            self.v_now = math.cos(self.yaw) * float(q[0]) + math.sin(self.yaw) * float(q[1])
            steer = math.atan(self.wb * wz / vx) if abs(vx) > 0.1 else 0.0
            put("steer", steer)
            force = self.mass * (vx - self.v_now) / self.tau
            put("drive_rl", force * self.r / 2)
            put("drive_rr", force * self.r / 2)
        return u


def nav2_params(lim: dict, motion_model: str, footprint: list, accel_mps2: float | None = None) -> dict:
    # robot-description fields of Nav2's default params; every tuning parameter keeps its default
    sim = {"use_sim_time": True}
    fp = {"vx_max": lim["vx_max"], "vx_min": lim["vx_min"], "vy_max": lim["vy_max"], "wz_max": lim["wz_max"],
          "motion_model": motion_model}
    if footprint is not None:  # MPPI checks the same footprint the costmaps carry (else Nav2 warns of the mismatch)
        fp["CostCritic"] = {"consider_footprint": True}
    if motion_model == "Ackermann":
        fp["AckermannConstraints"] = {"min_turning_r": lim["min_turning_r"]}
    vs = {**sim, "max_velocity": [lim["vx_max"], lim["vy_max"], lim["wz_max"]],
          "min_velocity": [lim["vx_min"], -lim["vy_max"], -lim["wz_max"]]}
    if accel_mps2 is not None:  # the family's stated plant accel at full drive (kart); others keep Nav2's defaults
        a = float(accel_mps2)
        fp["ax_max"], fp["ax_min"] = a, -a
        vs["max_accel"], vs["max_decel"] = [a, 0.0, 3.2], [-a, 0.0, -3.2]
    # footprint polygon for collision checking; robot_radius (circumscribed) is the lane's inflation floor
    cm = {**sim, "footprint": json.dumps(footprint),
          "robot_radius": float(max(math.hypot(x, y) for x, y in footprint))}
    return {
        "controller_server": {"ros__parameters": {**sim, "FollowPath": fp}},
        "local_costmap": {"local_costmap": {"ros__parameters": cm}},
        "global_costmap": {"global_costmap": {"ros__parameters": cm}},
        "velocity_smoother": {"ros__parameters": vs},
        # lockstep sim time stalls Nav2's wall-clock bond heartbeats; supervision only, not navigation behavior
        "lifecycle_manager_navigation": {"ros__parameters": {"bond_timeout": 0.0}},
        **{n: {"ros__parameters": sim} for n in ("bt_navigator", "planner_server", "smoother_server", "behavior_server",
                                                 "waypoint_follower", "collision_monitor", "docking_server",
                                                 "route_server")},
    }


def footprint_poly(robot) -> list:
    from spec2mpc.mpc.sampling.stages import footprint_box
    c, h = footprint_box(robot)
    return [[float(c[0] + sx * h[0]), float(c[1] + sy * h[1])] for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


# ---- Nav2 lane ----

class LaneError(RuntimeError):
    # the lane (ROS/Nav2 process) failed: infrastructure, so the episode is retried rather than scored
    pass


class Lane:
    def __init__(self, init: dict, ros_python: str, domain: int, lane: Path):
        env = dict(os.environ, ROS_DOMAIN_ID=str(domain), PYTHONUNBUFFERED="1")
        self.p = subprocess.Popen(ros_python.split() + [str(lane)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env)
        self.send(init)
        r = self.read()
        if not r.get("ready"):
            raise LaneError(f"Nav2 lane failed to start: {r}")
        self.status = r["status"]

    def send(self, m: dict) -> None:
        try:
            self.p.stdin.write(json.dumps(m) + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise LaneError(f"Nav2 lane closed its input: {e!r}") from e

    def read(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            raise LaneError("Nav2 lane exited (see nav2_lane_<domain>.log in the lane's TMPDIR)")
        return json.loads(line)

    def step(self, m: dict) -> dict:
        self.send(m)
        return self.read()

    def close(self) -> None:
        try:
            self.send({"quit": True})
        except (LaneError, ValueError):
            pass
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.kill()


# ---- episode ----

def base_state(env, robot) -> tuple[np.ndarray, np.ndarray]:
    # perceived base pose (x, y, yaw) from env.qpos() (latency compensated, as the programs read it) and the true
    # body-frame base velocity (vx, vy, wz)
    import mujoco
    from spec2mpc.robots.v2.registry import frame_pose, frame_ref
    rm = env.rm
    d = getattr(env, "_nav_d", None)
    if d is None:
        d = env._nav_d = mujoco.MjData(rm)
    d.qpos[:], d.qvel[:] = env.qpos(), env.qvel()
    mujoco.mj_forward(rm, d)
    kind, ref = frame_ref(robot, "base")
    p = frame_pose(rm, d, kind, ref)
    obj = {"body": mujoco.mjtObj.mjOBJ_BODY, "site": mujoco.mjtObj.mjOBJ_SITE, "geom": mujoco.mjtObj.mjOBJ_GEOM}[kind]
    v6 = np.zeros(6)
    mujoco.mj_objectVelocity(rm, d, obj, mujoco.mj_name2id(rm, obj, ref), v6, 1)  # local frame [rot, lin]
    return np.array([p[0], p[1], yaw_of(p[3:7])]), np.array([v6[3], v6[4], v6[5]])


def nav_episode(card, seed: int, cfg: dict, ros_python: str, domain: int, lane: Path = LANE):
    # run_episode with Nav2 in place of the program -> (trace, status, info)
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import _fallen, fall_rule, min_clearance
    pub, test = card.public_view(), card.test
    robot = pub.robot
    env = MjSimEnv(robot, seed=seed)
    if _cl().legged_cmd(robot):
        ctl = Joystick(robot, seed)
    else:
        from spec2mpc.robots.v2 import build_model
        ctl = Wheeled(robot, seed, build_model(robot), cfg)
    env.mpc = ctl  # sets the control period (n_sub, perc_every) in reset, as the check's MPC does
    scene = env.reset(pub, seed)
    ctl.reset()
    pose, twist = base_state(env, robot)
    low_z = float(min(e.pose[2] for e in scene.entities if e.kind == "robot_frame"))
    static_ids = {e.id for e in env._static}
    spacing = float(fam_value(cfg["waypoint_spacing_m"], robot))
    legs = goal_legs(pub.goal, scene, pose[:2], spacing)
    res = float(fam_value(cfg["map_res_m"], robot))
    sboxes = obstacle_boxes(scene, low_z, pose[:2], only=static_ids)
    goals_xy = np.array([g[:2] for leg in legs for g in leg] + [list(pose[:2])])
    mmap = static_map(sboxes, goals_xy, res, float(cfg["map_margin_m"]))
    lim = ctl.limits()
    mm = str(fam_value(cfg["motion_model"], robot))
    rng_m = float(robot.perception.get("range_m", cfg["scan_range_default_m"]))
    from spec2mpc.robots.v2.registry import load_family_config
    acc = (load_family_config(robot.family).get("motion") or {}).get("accel_mps2")
    init = {"params": nav2_params(lim, mm, footprint_poly(robot), acc), "map": mmap, "goal": {"legs": legs},
            "scale": {"range_m": rng_m, "res_m": res, "sampling": False},
            "scan": {"angle_min": -math.pi, "angle_max": math.pi, "range_max": rng_m},
            "start": [float(x) for x in pose], "scan0": None, "max_retries": int(cfg["max_goal_retries"]),
            "cmd_wait_s": float(cfg["cmd_wait_s"]), "startup_timeout_s": float(cfg["startup_timeout_s"]),
            "cmd_vel_stamped": bool(cfg["cmd_vel_stamped"])}
    t_wall = time.time()
    nav = Lane(init, ros_python, domain, lane)
    t_start = time.time() - t_wall
    fall = fall_rule(test, pub.family)
    br_every = max(1, round(float(cfg["bridge_dt_s"]) / ctl.dt))
    f_ctl = float(cfg["controller_frequency_hz"])
    log, k = env._log_init(), 0
    t0 = float(env.d.time)
    t_end = t0 + float(test.horizon_s)
    status, t_stop, cmd, last_tick, nav_status = "running", None, np.zeros(3), -1, nav.status
    beams, fresh = None, False
    n_ticks, vs, cmds, n_cmd = 0, [], [], 0
    try:
        while True:
            if k % env.perc_every == 0:
                scene = env.observe()
                pose_b, _ = base_state(env, robot)
                beams = scan(obstacle_boxes(scene, low_z, pose_b[:2]), pose_b, int(cfg["scan_beams"]), rng_m, res)
                fresh = True
            if k % br_every == 0:
                pose, twist = base_state(env, robot)
                if isinstance(ctl, Wheeled):
                    ctl.observe(float(twist[0]), float(pose[2]))
                t = float(env.d.time) - t0
                ti = math.floor(t * f_ctl + 1e-9)
                tick, last_tick = ti != last_tick, ti
                r = nav.step({"t": t, "pose": [float(x) for x in pose], "twist": [float(x) for x in twist],
                              "tick": tick, "scan": beams if fresh else None})
                fresh = False
                n_ticks += tick
                nav_status = r["status"]
                final = nav_status == "succeeded" or (nav_status in ("aborted", "rejected", "canceled")
                                                      and r.get("retries", 0) >= int(cfg["max_goal_retries"]))
                if t_stop is None and final:
                    status, t_stop = ("done" if nav_status == "succeeded" else nav_status), float(env.d.time)
                cmd = np.array([r["v"], r.get("vy", 0.0), r["w"]])
                vs.append(float(np.hypot(cmd[0], cmd[1])))
                fresh_cmd = r.get("n_cmd", 0) > n_cmd
                n_cmd = r.get("n_cmd", 0)
                cmds.append([t, *cmd, float(tick), float(fresh_cmd)])
            if t_stop is not None and env.d.time >= t_stop + float(env.ecfg["settle_s"]) - 1e-9:
                break
            a = ctl.command(cmd, stop=t_stop is not None)
            env._apply(ctl.step(env.qpos(), env.qvel(), a))
            env._log(log)
            k += 1
            if fall and _fallen(log, fall):
                status = "fell"
                break
            if env.d.time >= t_end - 1e-9:
                status = "timeout" if t_stop is None else status
                break
    finally:
        nav.close()
    tr = env._log_done(log, {})
    tr["nav_cmd"] = np.asarray(cmds, np.float64).reshape(-1, 6)  # [t, vx, vy, wz, tick, new cmd_vel] per exchange
    if t_stop is not None:
        tr["settle_from_s"] = np.asarray(t_stop, np.float64)
    if "min_clearance_m" not in tr:
        tr["min_clearance_m"] = min_clearance(tr, robot, env.gt0)
    return tr, status, {"nav_status": nav_status, "sim_s": float(env.d.time) - t0, "t_stop": t_stop,
                        "n_ticks": int(n_ticks), "v_cmd_mean": float(np.mean(vs)) if vs else 0.0,
                        "v_cmd_max": max(vs, default=0.0),
                        "stale_ticks": int(sum(1 for c in cmds if c[4] and not c[5])), "startup_s": round(t_start, 1), "legs": legs,
                        "limits": lim, "motion_model": mm}


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, os.getcwd())
    cl = _cl()
    _card, _save, _score = cl._card, cl._save, cl._score
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ros-python", required=True, help="command that runs python with ROS 2 Jazzy + Nav2 sourced")
    ap.add_argument("--lane", default=str(LANE))
    ap.add_argument("--domain", type=int, default=1)
    ap.add_argument("--cfg", default=str(CFG_PATH))
    a = ap.parse_args(argv)
    cfg = load_cfg(Path(a.cfg))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for st in Path(a.ids).read_text().split():
        card = None
        for seed in range(a.seeds):
            if (out / f"{st}_s{seed}.json").exists():
                continue
            card = card or _card(a.split, st)
            t0 = time.time()
            try:
                tr, status, info = nav_episode(card, seed, cfg, a.ros_python, a.domain, Path(a.lane))
                r = {**_score(card, tr, status), **info}
                _save(out, st, seed, tr, {**r, "task_id": st, "seed": seed, "wall_s": time.time() - t0})
            except LaneError:
                raise  # no row: the item is retried
            except Exception as e:  # noqa: BLE001 (logged as an error row: the check counts it as a failure)
                r = {"success": False, "score": 0.0, "status": "error", "error": repr(e)[:300], "task_id": st,
                     "seed": seed, "per_predicate": {}, "min_clearance_m": float("nan")}
                (out / f"{st}_s{seed}.json").write_text(json.dumps(r))
            print(time.strftime("%T"), st, seed, r["status"], r.get("nav_status"), r["success"],
                  round(float(r["score"]), 3), f"{time.time() - t0:.0f}s", r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()

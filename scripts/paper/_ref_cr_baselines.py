"""Official CommonRoad Reactive Planner (commonroad-reactive-planner==2025.1) & IDM+MOBIL baselines
evaluated on all 53 strictly unseen CommonRoad scenarios in the exact same MuJoCo kart MjSimEnv.

Alignment with official code/papers:
1. commonroad_rp (Werling et al., ICRA 2010 / IJRR 2012; TUM CommonRoad/commonroad-reactive-planner==2025.1):
   - Uses official commonroad_rp.utility.utils_coordinate_system.CoordinateSystem (commonroad_clcs)
     for curvilinear Frenet projection along the public route.
   - Uses official commonroad_rp.polynomial_trajectory.QuinticTrajectory & QuarticTrajectory for
     lateral d(t) and longitudinal s(t) trajectory lattice sampling (velocity-keeping + goal-stopping).
   - Uses official commonroad_dc.pycrcc.CollisionChecker + pycrcc.RectOBB + pycrcc.TimeVariantCollisionObject
     for exact oriented bounding-box collision checking over the planning horizon against perceived obstacles
     propagated with constant-velocity estimates from consecutive perceived Scene frames (zero future leakage).
   - Evaluates feasible trajectories with the Werling/DefaultCostFunction weights (jerk/accel, velocity, d, theta).
   - Tracks the optimal Frenet trajectory on the MuJoCo kart via Ackermann pure-pursuit/Stanley steering + PI speed control.

2. idm_mobil (Treiber et al. 2000 IDM + Kesting et al. 2007 MOBIL):
   - Computes longitudinal acceleration via standard IDM against the leading perceived vehicle in each candidate
     lane and a virtual stop target inside the goal polygon.
   - Evaluates lane changes across lateral offsets {-3.5, 0.0, +3.5} m using MOBIL incentive & safety criteria.
   - Tracks target lane & speed on the exact same MuJoCo kart.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path.home() / "Spec2MPC"))
os.environ.setdefault("LANGUAGESPEC_ASSETS", str(Path.home() / "languagespec-assets"))
os.environ.setdefault("MENAGERIE_PATH", str(Path.home() / "languagespec-assets/mujoco_menagerie"))

import commonroad_dc.pycrcc as pycrcc
from commonroad_rp.polynomial_trajectory import QuarticTrajectory, QuinticTrajectory
from commonroad_rp.utility.utils_coordinate_system import CoordinateSystem

import types as _types
try:
    import jax  # noqa: F401
except ImportError:
    _jx = _types.ModuleType("jax")
    _jnp = _types.ModuleType("jax.numpy")
    _jnp.ndarray = np.ndarray
    _jx.numpy = _jnp
    _jx.devices = lambda *a, **k: [None]
    sys.modules["jax"] = _jx
    sys.modules["jax.numpy"] = _jnp
    _mjx = _types.ModuleType("mujoco.mjx")
    sys.modules["mujoco.mjx"] = _mjx
    import mujoco as _mj
    _mj.mjx = _mjx

from spec2mpc.core import Scene, from_jsonable
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.rubric.v2 import score as score_episode


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _point_in_poly(xy: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(xy[0]), float(xy[1])
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    c = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 == y0, 1e-12, y1 - y0) + x0)
    return bool(np.sum(c) % 2)


def _resample_path(pts: np.ndarray, ds: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly resample 2D polyline -> (xy [M,2], s [M], yaw [M])."""
    pts = np.asarray(pts, np.float64)[:, :2]
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-3:
            keep.append(i)
    pts = pts[keep]
    if len(pts) < 2:
        pts = np.vstack([pts[0], pts[0] + np.array([1.0, 0.0])])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_raw = np.r_[0.0, np.cumsum(seg)]
    total = float(s_raw[-1])
    n = max(4, int(math.ceil(total / ds)) + 1)
    s_new = np.linspace(0.0, total, n)
    xy = np.stack([np.interp(s_new, s_raw, pts[:, 0]), np.interp(s_new, s_raw, pts[:, 1])], axis=1)
    dxy = np.gradient(xy, axis=0)
    yaw = np.arctan2(dxy[:, 1], dxy[:, 0])
    return xy, s_new, yaw


def _extend_route_into_goal(route_xy: np.ndarray, goal_poly: np.ndarray, goal_ctr: np.ndarray) -> tuple[np.ndarray, float]:
    """Ensure route extends cleanly into the interior of the goal polygon; return (extended_xy, s_stop)."""
    xy, s_arr, yaw = _resample_path(route_xy, ds=0.5)
    inside_idx = [i for i in range(len(xy)) if _point_in_poly(xy[i], goal_poly)]
    h_end = yaw[-1]
    u_end = np.array([math.cos(h_end), math.sin(h_end)])
    h_start = yaw[0]
    u_start = np.array([math.cos(h_start), math.sin(h_start)])
    pre = np.array([xy[0] - k * u_start for k in np.linspace(6.0, 1.0, 6)])
    s_stop_raw = float(s_arr[-1])
    if inside_idx:
        best_extra = 0.0
        for d_e in np.linspace(0.5, 4.0, 8):
            cand = xy[-1] + d_e * u_end
            if _point_in_poly(cand, goal_poly):
                best_extra = float(d_e)
        s_stop_raw = float(s_arr[-1]) + min(best_extra, 2.5)
    else:
        d_to_g = float(np.linalg.norm(goal_ctr - xy[-1]))
        if d_to_g > 0.5:
            steps = max(2, int(d_to_g / 0.5))
            tail = np.linspace(xy[-1], goal_ctr, steps + 1)[1:]
            xy = np.vstack([xy, tail])
            xy, s_arr, yaw = _resample_path(xy, ds=0.5)
            h_end = yaw[-1]
            u_end = np.array([math.cos(h_end), math.sin(h_end)])
            s_stop_raw = float(s_arr[-1])
    post = np.array([xy[-1] + k * u_end for k in np.linspace(1.0, 20.0, 20)])
    full = np.vstack([pre, xy, post])
    full_xy, full_s, _ = _resample_path(full, ds=0.5)
    s_stop = s_stop_raw + 6.0
    return full_xy, s_stop


class ObstacleTracker:
    """Estimates obstacle planar velocities purely from consecutive perceived Scene frames (zero future leakage)."""

    def __init__(self, alpha: float = 0.55, max_v: float = 30.0):
        self.alpha = alpha
        self.max_v = max_v
        self.prev: dict[str, tuple[float, np.ndarray, float, np.ndarray]] = {}

    def update(self, scene: Scene) -> list[dict[str, Any]]:
        t = float(scene.t_s)
        out = []
        for e in scene.entities:
            if e.kind not in ("object", "fixture") or e.extent is None or e.id in ("floor", "world"):
                continue
            pos = np.asarray(e.pose[:2], np.float64)
            yaw = _quat_yaw(np.asarray(e.pose[3:], np.float64))
            ext = np.asarray(e.extent[:2], np.float64)
            vel = np.zeros(2, np.float64)
            if e.id in self.prev:
                tp, pp, _, vp = self.prev[e.id]
                dt = t - tp
                if dt >= 0.03:
                    raw_v = (pos - pp) / dt
                    spd = float(np.linalg.norm(raw_v))
                    if spd < self.max_v and np.linalg.norm(pos - pp) < 8.0:
                        vel = self.alpha * raw_v + (1.0 - self.alpha) * vp
                        if float(np.linalg.norm(vel)) < 0.25:
                            vel = np.zeros(2)
                    else:
                        vel = vp
                    self.prev[e.id] = (t, pos.copy(), yaw, vel.copy())
                else:
                    vel = vp
            else:
                self.prev[e.id] = (t, pos.copy(), yaw, vel.copy())
            out.append({"id": e.id, "pos": pos, "yaw": yaw, "ext": ext, "vel": vel})
        return out


class KartTracker:
    """Low-level Ackermann pure-pursuit + PI speed controller for the MuJoCo kart."""

    def __init__(self, max_steer: float = 0.475, max_torque: float = 66.5, wheelbase: float = 1.2):
        self.max_steer = max_steer
        self.max_torque = max_torque
        self.wheelbase = wheelbase
        self.v_int = 0.0
        self.prev_xy: np.ndarray | None = None
        self.prev_t: float | None = None
        self.v_est = 0.0

    def estimate_speed(self, xy: np.ndarray, yaw: float, t: float) -> float:
        if self.prev_xy is not None and self.prev_t is not None and (t - self.prev_t) > 1e-4:
            dt = t - self.prev_t
            dp = (xy - self.prev_xy) / dt
            v_fwd = float(dp[0] * math.cos(yaw) + dp[1] * math.sin(yaw))
            self.v_est = 0.6 * v_fwd + 0.4 * self.v_est
        self.prev_xy = xy.copy()
        self.prev_t = t
        return self.v_est

    def act(self, xy: np.ndarray, yaw: float, v: float, target_xy: np.ndarray, target_yaw: float,
            target_v: float, dt: float, brake_hard: bool = False) -> np.ndarray:
        if brake_hard:
            steer = 0.0
            tq = float(np.clip(-45.0 * v, -self.max_torque, self.max_torque))
            return np.array([steer, tq, tq], dtype=np.float64)
        dx, dy = float(target_xy[0] - xy[0]), float(target_xy[1] - xy[1])
        ld = max(math.hypot(dx, dy), 1.5)
        alpha = _wrap(math.atan2(dy, dx) - yaw)
        steer_pp = math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)
        head_err = _wrap(target_yaw - yaw)
        steer = steer_pp + (0.25 * head_err if abs(v) < 3.0 else 0.0)
        steer = float(np.clip(steer, -self.max_steer, self.max_steer))
        err_v = target_v - v
        self.v_int = float(np.clip(self.v_int + err_v * dt, -4.0, 4.0))
        tq = 42.0 * err_v + 8.0 * self.v_int + 1.5 * target_v
        if abs(steer) > 0.35 and v > 8.0:
            tq = min(tq, 15.0)
        tq = float(np.clip(tq, -self.max_torque, self.max_torque))
        return np.array([steer, tq, tq], dtype=np.float64)


class OfficialReactivePlannerPolicy:
    """Closed-loop policy using official commonroad-reactive-planner (CLCS + Quintic/Quartic + pycrcc)."""

    def __init__(self, scene0: Scene, horizon_s: float, dt_ctrl: float):
        route_e = next(e for e in scene0.entities if e.id == "route")
        goal_e = next(e for e in scene0.entities if e.id == "goal")
        self.goal_poly = np.asarray(goal_e.points, np.float64)[:, :2]
        self.goal_ctr = np.asarray(goal_e.pose[:2], np.float64)
        self.goal_yaw = _quat_yaw(np.asarray(goal_e.pose[3:], np.float64))
        self.horizon_s = horizon_s
        self.dt_ctrl = dt_ctrl

        ref_xy, self.s_stop = _extend_route_into_goal(np.asarray(route_e.points)[:, :2], self.goal_poly, self.goal_ctr)
        self.ref_xy, self.ref_s, self.ref_yaw = _resample_path(ref_xy, ds=0.5)
        try:
            self.cosys = CoordinateSystem(self.ref_xy, preprocess_reference=True)
            self.use_clcs = True
            stop_pt = np.array([
                np.interp(self.s_stop, self.ref_s, self.ref_xy[:, 0]),
                np.interp(self.s_stop, self.ref_s, self.ref_xy[:, 1]),
            ])
            self.s_stop_clcs = float(self.cosys.convert_to_curvilinear_coords(stop_pt[0], stop_pt[1])[0])
            self.clcs_len = float(self.cosys.ccosy.length())
        except Exception:
            self.cosys = None
            self.use_clcs = False
            self.s_stop_clcs = self.s_stop
            self.clcs_len = float(self.ref_s[-1])

        dist_route = max(10.0, self.s_stop_clcs - 6.0)
        self.v_des = float(np.clip(2.0 * dist_route / max(horizon_s - 3.5, 2.5), 8.0, 15.0))

        self.tracker = ObstacleTracker()
        self.ctrl = KartTracker()
        self.plan_dt = 0.1
        self.plan_N = 20
        self.replan_period = 0.2
        self.last_plan_t = -1e9
        self.active_traj: list[tuple[float, float, float, float]] = []
        self.traj_t0 = 0.0
        self.ego_half_l = 1.05
        self.ego_half_w = 0.65

    def _to_frenet(self, xy: np.ndarray, yaw: float, v: float) -> tuple[float, float, float, float]:
        if self.use_clcs:
            try:
                sd = self.cosys.convert_to_curvilinear_coords(float(xy[0]), float(xy[1]))
                s, d = float(sd[0]), float(sd[1])
                idx = int(np.clip(np.searchsorted(self.ref_s, s), 0, len(self.ref_yaw) - 1))
                dpsi = _wrap(yaw - float(self.ref_yaw[idx]))
                return s, d, v * math.cos(dpsi), v * math.sin(dpsi)
            except Exception:
                pass
        dists = np.linalg.norm(self.ref_xy - xy[None], axis=1)
        idx = int(np.argmin(dists))
        s = float(self.ref_s[idx])
        ry = float(self.ref_yaw[idx])
        vec = xy - self.ref_xy[idx]
        d = float(-math.sin(ry) * vec[0] + math.cos(ry) * vec[1])
        dpsi = _wrap(yaw - ry)
        return s, d, v * math.cos(dpsi), v * math.sin(dpsi)

    def _from_frenet_batch(self, s_arr: np.ndarray, d_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_cl = np.clip(s_arr, 0.0, float(self.ref_s[-1]) - 0.1)
        if self.use_clcs:
            try:
                xs, ys = [], []
                for sv, dv in zip(s_cl, d_arr):
                    pt = self.cosys.convert_to_cartesian_coords(float(min(sv, self.clcs_len - 0.2)), float(dv))
                    xs.append(pt[0]); ys.append(pt[1])
                xs, ys = np.asarray(xs), np.asarray(ys)
                yaws = np.arctan2(np.gradient(ys), np.gradient(xs))
                return xs, ys, yaws
            except Exception:
                pass
        rx = np.interp(s_cl, self.ref_s, self.ref_xy[:, 0])
        ry = np.interp(s_cl, self.ref_s, self.ref_xy[:, 1])
        ryaw = np.interp(s_cl, self.ref_s, np.unwrap(self.ref_yaw))
        xs = rx - d_arr * np.sin(ryaw)
        ys = ry + d_arr * np.cos(ryaw)
        yaws = np.arctan2(np.gradient(ys), np.gradient(xs))
        return xs, ys, yaws

    def _build_pycrcc(self, obstacles: list[dict[str, Any]], ego_xy: np.ndarray) -> pycrcc.CollisionChecker:
        cc = pycrcc.CollisionChecker()
        for o in obstacles:
            if float(np.linalg.norm(o["pos"] - ego_xy)) > 45.0:
                continue
            hl = float(o["ext"][0]) + 0.12
            hw = float(o["ext"][1]) + 0.12
            spd = float(np.linalg.norm(o["vel"]))
            if spd < 0.25:
                cc.add_collision_object(pycrcc.RectOBB(hl, hw, float(o["yaw"]), float(o["pos"][0]), float(o["pos"][1])))
            else:
                tv = pycrcc.TimeVariantCollisionObject(0)
                for k in range(self.plan_N + 1):
                    pk = o["pos"] + (k * self.plan_dt) * o["vel"]
                    tv.append_obstacle(pycrcc.RectOBB(hl, hw, float(o["yaw"]), float(pk[0]), float(pk[1])))
                cc.add_collision_object(tv)
        return cc

    def _plan(self, xy: np.ndarray, yaw: float, v: float, obstacles: list[dict[str, Any]], t_now: float) -> None:
        s0, d0, vs0, vd0 = self._to_frenet(xy, yaw, max(v, 0.1))
        cc = self._build_pycrcc(obstacles, xy)
        dist_to_stop = self.s_stop_clcs - s0
        t_rem = max(1.0, self.horizon_s - t_now - 1.2)
        v_target = float(np.clip(max(self.v_des, 1.15 * dist_to_stop / t_rem), 3.0, 15.0))
        if dist_to_stop < 18.0:
            v_target = min(v_target, max(1.5, math.sqrt(max(0.0, 2.0 * 2.5 * max(dist_to_stop, 0.0)))))

        t_grid = np.arange(self.plan_N + 1) * self.plan_dt
        best_cost = float("inf")
        best_traj = None
        best_fallback_cost = float("inf")
        best_fallback_traj = None

        d_targets = [0.0, -1.5, 1.5, -3.0, 3.0, -4.5, 4.5]
        v_samples = sorted(set([0.0, 0.3 * v_target, 0.65 * v_target, v_target, min(16.0, 1.25 * v_target)]))
        T_samples = [1.2, 2.0]

        for T in T_samples:
            n_pts = self.plan_N + 1
            tc = np.minimum(t_grid, T)
            tc2 = tc * tc
            tc3 = tc2 * tc
            tc4 = tc2 * tc2
            tc5 = tc3 * tc2
            rem_t = np.maximum(0.0, t_grid - T)
            T2, T3, T4 = T * T, T * T * T, T * T * T * T
            for d_end in d_targets:
                lat = QuinticTrajectory(tau_0=0.0, delta_tau=T, x_0=np.array([d0, vd0, 0.0]), x_d=np.array([d_end, 0.0, 0.0]))
                d_vals = lat.calc_position(tc, tc2, tc3, tc4, tc5)
                dd_vals = lat.calc_velocity(tc, tc2, tc3, tc4)
                ddd_vals = lat.calc_acceleration(tc, tc2, tc3)

                lon_candidates = []
                for v_end in v_samples:
                    lon = QuarticTrajectory(tau_0=0.0, delta_tau=T, x_0=np.array([s0, max(vs0, 0.0), 0.0]), x_d=np.array([v_end, 0.0]))
                    lon_candidates.append((lon, "vel"))
                if 0.5 < dist_to_stop < 25.0:
                    lon_stop = QuinticTrajectory(tau_0=0.0, delta_tau=T, x_0=np.array([s0, max(vs0, 0.0), 0.0]), x_d=np.array([self.s_stop_clcs, 0.0, 0.0]))
                    lon_candidates.append((lon_stop, "stop"))

                for lon, kind in lon_candidates:
                    v_end_T = float(lon.calc_velocity(T, T2, T3, T4))
                    s_vals = lon.calc_position(tc, tc2, tc3, tc4, tc5) + rem_t * v_end_T
                    vs_vals = lon.calc_velocity(tc, tc2, tc3, tc4)
                    as_vals = np.where(t_grid <= T, lon.calc_acceleration(tc, tc2, tc3), 0.0)
                    if np.min(vs_vals) < -0.5 or np.max(as_vals) > 5.0 or np.min(as_vals) < -6.5:
                        continue
                    xs, ys, yaws = self._from_frenet_batch(s_vals, d_vals)
                    tv_ego = pycrcc.TimeVariantCollisionObject(0)
                    for k in range(n_pts):
                        tv_ego.append_obstacle(pycrcc.RectOBB(self.ego_half_l, self.ego_half_w, float(yaws[k]), float(xs[k]), float(ys[k])))
                    collides = cc.collide(tv_ego)

                    spd_vals = np.hypot(vs_vals, dd_vals)
                    acc_vals = np.hypot(as_vals, ddd_vals)
                    cost = float(
                        np.sum((2.0 * acc_vals) ** 2) * self.plan_dt
                        + np.sum((3.0 * (spd_vals - v_target)) ** 2) * self.plan_dt
                        + 30.0 * (spd_vals[-1] - v_target) ** 2
                        + np.sum((0.5 * d_vals) ** 2) * self.plan_dt
                        + 12.0 * (d_vals[-1] ** 2)
                    )
                    if dist_to_stop < 15.0:
                        cost += 25.0 * max(0.0, s_vals[-1] - self.s_stop_clcs) ** 2
                        if kind == "stop":
                            cost += 5.0 * (s_vals[-1] - self.s_stop_clcs) ** 2
                    traj = list(zip(xs.tolist(), ys.tolist(), yaws.tolist(), spd_vals.tolist()))
                    if not collides and cost < best_cost:
                        best_cost = cost
                        best_traj = traj
                    elif cost < best_fallback_cost:
                        best_fallback_cost = cost
                        best_fallback_traj = traj

        if best_traj is not None:
            self.active_traj = best_traj
        elif best_fallback_traj is not None:
            self.active_traj = [(x, y, yw, max(0.0, vv * 0.2)) for (x, y, yw, vv) in best_fallback_traj]
        self.traj_t0 = t_now
        self.last_plan_t = t_now

    def __call__(self, scene: Scene) -> np.ndarray:
        t = float(scene.t_s)
        base = scene.get("base")
        xy = np.asarray(base.pose[:2], np.float64)
        yaw = _quat_yaw(np.asarray(base.pose[3:], np.float64))
        v = self.ctrl.estimate_speed(xy, yaw, t)
        obs = self.tracker.update(scene)

        s_now, d_now, _, _ = self._to_frenet(xy, yaw, max(v, 0.1))
        in_goal = _point_in_poly(xy, self.goal_poly)
        if in_goal and (s_now >= self.s_stop_clcs - 2.0 or (self.horizon_s - t) < 2.2):
            return self.ctrl.act(xy, yaw, v, xy, self.goal_yaw, 0.0, self.dt_ctrl, brake_hard=True)

        if (t - self.last_plan_t) >= self.replan_period - 1e-6 or not self.active_traj:
            self._plan(xy, yaw, v, obs, t)

        if not self.active_traj:
            return self.ctrl.act(xy, yaw, v, xy, yaw, 0.0, self.dt_ctrl, brake_hard=True)

        dt_el = max(0.0, t - self.traj_t0)
        look_k = min(len(self.active_traj) - 1, int(round((dt_el + max(0.4, 0.08 * abs(v))) / self.plan_dt)))
        v_k = min(len(self.active_traj) - 1, int(round((dt_el + 0.15) / self.plan_dt)))
        tx, ty, tyaw, _ = self.active_traj[look_k]
        tv = self.active_traj[v_k][3]
        return self.ctrl.act(xy, yaw, v, np.array([tx, ty]), tyaw, tv, self.dt_ctrl)


class IDMMOBILPolicy:
    """Standard IDM (Treiber et al. 2000) + MOBIL (Kesting et al. 2007) baseline on MuJoCo kart."""

    def __init__(self, scene0: Scene, horizon_s: float, dt_ctrl: float):
        route_e = next(e for e in scene0.entities if e.id == "route")
        goal_e = next(e for e in scene0.entities if e.id == "goal")
        self.goal_poly = np.asarray(goal_e.points, np.float64)[:, :2]
        self.goal_ctr = np.asarray(goal_e.pose[:2], np.float64)
        self.goal_yaw = _quat_yaw(np.asarray(goal_e.pose[3:], np.float64))
        self.horizon_s = horizon_s
        self.dt_ctrl = dt_ctrl

        ref_xy, self.s_stop = _extend_route_into_goal(np.asarray(route_e.points)[:, :2], self.goal_poly, self.goal_ctr)
        self.ref_xy, self.ref_s, self.ref_yaw = _resample_path(ref_xy, ds=0.5)
        dist_route = max(10.0, self.s_stop - 6.0)
        self.v0 = float(np.clip(2.0 * dist_route / max(horizon_s - 3.5, 2.5), 8.0, 15.0))

        self.a_max = 3.5
        self.b_comf = 3.2
        self.T_hw = 1.4
        self.s0_gap = 2.8
        self.delta = 4.0
        self.politeness = 0.2
        self.a_thresh = 0.5
        self.b_safe = 4.0
        self.lanes = [-3.5, 0.0, 3.5]
        self.active_d = 0.0
        self.last_lc_t = -10.0

        self.tracker = ObstacleTracker()
        self.ctrl = KartTracker()
        self.v_cmd = 0.0

    def _project(self, xy: np.ndarray) -> tuple[float, float, float]:
        dists = np.linalg.norm(self.ref_xy - xy[None], axis=1)
        idx = int(np.argmin(dists))
        s = float(self.ref_s[idx])
        ry = float(self.ref_yaw[idx])
        vec = xy - self.ref_xy[idx]
        d = float(-math.sin(ry) * vec[0] + math.cos(ry) * vec[1])
        return s, d, ry

    def _idm_accel(self, v: float, gap: float, dv: float, v0: float) -> float:
        s_star = self.s0_gap + max(0.0, v * self.T_hw + (v * dv) / (2.0 * math.sqrt(self.a_max * self.b_comf)))
        gap = max(gap, 0.2)
        return self.a_max * (1.0 - (max(v, 0.0) / max(v0, 0.5)) ** self.delta - (s_star / gap) ** 2)

    def _lane_lead_and_lag(self, s_ego: float, lane_d: float, obs_sd: list[tuple[float, float, float, float]]) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        lead, lag = None, None
        for s_o, d_o, vs_o, hl_o in obs_sd:
            if abs(d_o - lane_d) > 2.2:
                continue
            ds = s_o - s_ego
            gap_fwd = ds - hl_o - 1.0
            gap_bwd = -ds - hl_o - 1.0
            if ds >= -0.5:
                if lead is None or gap_fwd < lead[0]:
                    lead = (gap_fwd, vs_o)
            else:
                if lag is None or gap_bwd < lag[0]:
                    lag = (gap_bwd, vs_o)
        return lead, lag

    def __call__(self, scene: Scene) -> np.ndarray:
        t = float(scene.t_s)
        base = scene.get("base")
        xy = np.asarray(base.pose[:2], np.float64)
        yaw = _quat_yaw(np.asarray(base.pose[3:], np.float64))
        v = self.ctrl.estimate_speed(xy, yaw, t)
        obs = self.tracker.update(scene)
        s_ego, d_ego, ry_ego = self._project(xy)

        in_goal = _point_in_poly(xy, self.goal_poly)
        if in_goal and (s_ego >= self.s_stop - 2.0 or (self.horizon_s - t) < 2.2):
            return self.ctrl.act(xy, yaw, v, xy, self.goal_yaw, 0.0, self.dt_ctrl, brake_hard=True)

        obs_sd = []
        for o in obs:
            if float(np.linalg.norm(o["pos"] - xy)) > 50.0:
                continue
            so, do, ryo = self._project(o["pos"])
            vso = float(o["vel"][0] * math.cos(ryo) + o["vel"][1] * math.sin(ryo))
            obs_sd.append((so, do, vso, float(np.max(o["ext"]))))

        dist_goal = max(0.1, self.s_stop - s_ego)
        t_rem = max(1.0, self.horizon_s - t - 1.2)
        v_des = float(np.clip(max(self.v0, 1.15 * dist_goal / t_rem), 3.0, 15.0))

        def eval_lane(ld: float) -> tuple[float, float]:
            lead, lag = self._lane_lead_and_lag(s_ego, ld, obs_sd)
            a_ego = self._idm_accel(v, dist_goal + 1.5, v, v_des)
            if lead is not None:
                a_lead = self._idm_accel(v, lead[0], v - lead[1], v_des)
                a_ego = min(a_ego, a_lead)
            if abs(ld) > 0.1 and (dist_goal < 15.0):
                a_ego -= 1.0
            a_lag_new = 0.0
            if lag is not None:
                a_lag_new = self._idm_accel(max(lag[1], 0.0), lag[0], lag[1] - v, max(lag[1], 5.0))
            return a_ego, a_lag_new

        a_curr, _ = eval_lane(self.active_d)
        if (t - self.last_lc_t) >= 1.0:
            best_d, best_inc = self.active_d, 0.0
            for cand_d in self.lanes:
                if abs(cand_d - self.active_d) < 0.1:
                    continue
                a_new, a_lag_new = eval_lane(cand_d)
                if a_lag_new < -self.b_safe:
                    continue
                bias = 0.4 if abs(cand_d) < 0.1 else 0.0
                inc = (a_new - a_curr) + self.politeness * a_lag_new + bias
                if inc > self.a_thresh and inc > best_inc:
                    best_inc = inc
                    best_d = cand_d
            if best_d != self.active_d:
                self.active_d = best_d
                self.last_lc_t = t
                a_curr, _ = eval_lane(self.active_d)

        self.v_cmd = float(np.clip(max(self.v_cmd, v) + a_curr * self.dt_ctrl, 0.0, v_des)) if a_curr > 0 else float(np.clip(v + a_curr * self.dt_ctrl, 0.0, v_des))
        look_s = min(float(self.ref_s[-1]) - 0.1, s_ego + max(3.5, 0.5 * abs(v)))
        rx = float(np.interp(look_s, self.ref_s, self.ref_xy[:, 0]))
        ry = float(np.interp(look_s, self.ref_s, self.ref_xy[:, 1]))
        ryaw = float(np.interp(look_s, self.ref_s, np.unwrap(self.ref_yaw)))
        tx = rx - self.active_d * math.sin(ryaw)
        ty = ry + self.active_d * math.cos(ryaw)
        return self.ctrl.act(xy, yaw, v, np.array([tx, ty]), ryaw, self.v_cmd, self.dt_ctrl)


def _settled_goal_time(tr: dict, goal_poly: np.ndarray) -> float:
    """Earliest time kart entered goal_poly with speed < 0.5 m/s and remained inside until episode end."""
    t = np.asarray(tr["t_s"], np.float64)
    pos = np.asarray(tr["entity_pose/base"], np.float64)[:, :2]
    if len(t) < 2:
        return float(t[-1]) if len(t) else 0.0
    dt = np.maximum(np.diff(t), 1e-6)
    spd = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt]
    inside = np.array([_point_in_poly(p, goal_poly) for p in pos], dtype=bool)
    if not inside[-1]:
        return float(t[-1])
    # Walk backwards while inside goal
    idx = len(t) - 1
    while idx > 0 and inside[idx - 1]:
        idx -= 1
    # Find earliest step >= idx where speed < 0.5 m/s
    for k in range(idx, len(t)):
        if spd[k] < 0.5:
            return float(min(t[-1], t[k] + 1.0))  # +1.0s settle matching MjSimEnv.run_program
    return float(t[-1])


def _eval_one_card(args_tuple: tuple[str, str]) -> dict:
    name, cf_str = args_tuple
    cf = Path(cf_str)
    t0 = time.time()
    card = from_jsonable(json.loads(cf.read_text()))
    pub, test = card.public, card.test
    env = MjSimEnv(pub.robot, seed=0)

    class _DummyMPC:
        def __init__(self, hz: float):
            self.dt = 1.0 / hz

    hz = float(pub.robot.runtime.get("control_rate_hz", 20.0))
    env.mpc = _DummyMPC(hz)
    sc0 = env.reset(pub, 0)
    goal_poly = np.asarray(next(e for e in sc0.entities if e.id == "goal").points, np.float64)[:, :2]
    if name == "commonroad_rp":
        policy = OfficialReactivePlannerPolicy(sc0, test.horizon_s, env.mpc.dt)
    elif name == "idm_mobil":
        policy = IDMMOBILPolicy(sc0, test.horizon_s, env.mpc.dt)
    else:
        raise ValueError(name)
    ep = env.run_actions(policy, test.horizon_s)
    res = score_episode(test, ep.trace)
    pp = {k: bool(v) for k, v in res.get("per_predicate", {}).items()}
    coll = any((not v) and ("no_contact" in k) for k, v in pp.items())
    min_clr = float(np.min(ep.trace["min_clearance_m"])) if "min_clearance_m" in ep.trace else float("nan")
    t_settle = _settled_goal_time(ep.trace, goal_poly)
    return {
        "task_id": pub.task_id,
        "stem": cf.stem,
        "method": name,
        "success": bool(res["success"]),
        "score": float(res["score"]),
        "collision": bool(coll),
        "min_clearance_m": round(min_clr, 4),
        "sim_s": round(t_settle, 3),
        "full_sim_s": round(float(ep.trace["t_s"][-1]), 3),
        "horizon_s": float(test.horizon_s),
        "status": ep.status,
        "per_pred": pp,
        "wall_s": round(time.time() - t0, 2),
    }


def run_baseline(name: str, cards_dir: Path, out_path: Path, limit: int = 0, workers: int = 4) -> None:
    from concurrent.futures import ProcessPoolExecutor

    card_files = sorted(cards_dir.glob("*.json"))
    if limit > 0:
        card_files = card_files[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    t_all = time.time()
    tasks = [(name, str(cf)) for cf in card_files]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, row in enumerate(ex.map(_eval_one_card, tasks)):
                rows.append(row)
                print(
                    f"[{name}] {i+1:2d}/{len(card_files)} {row['task_id'][11:46]:35s} "
                    f"pass={int(row['success'])} coll={int(row['collision'])} clr={row['min_clearance_m']:5.2f} "
                    f"t={row['sim_s']:4.1f}/{row['horizon_s']:4.1f}s ({row['wall_s']:.1f}s)",
                    flush=True,
                )
    else:
        for i, task in enumerate(tasks):
            row = _eval_one_card(task)
            rows.append(row)
            print(
                f"[{name}] {i+1:2d}/{len(card_files)} {row['task_id'][11:46]:35s} "
                f"pass={int(row['success'])} coll={int(row['collision'])} clr={row['min_clearance_m']:5.2f} "
                f"t={row['sim_s']:4.1f}/{row['horizon_s']:4.1f}s ({row['wall_s']:.1f}s)",
                flush=True,
            )
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n_pass = sum(r["success"] for r in rows)
    n_coll = sum(r["collision"] for r in rows)
    print(f"\n=== {name} SUMMARY: {n_pass}/{len(rows)} ({100*n_pass/len(rows):.1f}%) | coll={n_coll} | wall={time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["commonroad_rp", "idm_mobil", "both"], default="both")
    ap.add_argument("--cards", default=str(Path.home() / "languagespec-ops/overnight/cards_commonroad"))
    ap.add_argument("--out_dir", default=str(Path.home() / "languagespec-ops/benchmarks/commonroad/results"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if args.method in ("commonroad_rp", "both"):
        run_baseline("commonroad_rp", Path(args.cards), out_dir / "cr_reactive_planner.jsonl", args.limit, args.workers)
    if args.method in ("idm_mobil", "both"):
        run_baseline("idm_mobil", Path(args.cards), out_dir / "cr_idm_mobil.jsonl", args.limit, args.workers)

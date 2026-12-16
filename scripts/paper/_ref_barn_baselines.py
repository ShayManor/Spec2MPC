"""Faithful official ICRA BARN Challenge baselines in the exact Spec2MPC MuJoCo BARN harness.

Ported directly from the official repositories:
1. dwa_barn_tuned: Team-Robo/the_barn_challenge_robo
   - jackal_helper/configs/params/base_local_planner_params_tuned.yaml
   - jackal_helper/configs/params/odom_nav_params/local_costmap_params_dwa_tuned.yaml
2. nav2_mppi_official & nav2_mppi_fast: Saadmaghani/The-Barn-Challenge-Ros2
   - jackal_helper/config/nav2.yaml (nav2_mppi_controller::MPPIController)
3. appld_barn: Daffan/APPLR
   - jackal_navi_envs/APPLX/APPLD_policy.py (context-adaptive DWA parameter profiles)

Uses an exact O(1) 2D Costmap distance field (0.025m grid, matching ROS costmap_2d) for
fast, faithful footprint collision & inflation evaluation, inside the EXACT same
MjSimEnv(rover2d, seed=0) plant, perception/noise, contact logging, and rubric scorer as VLC.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("LANGUAGESPEC_ASSETS", str(Path.home() / "languagespec-assets"))
sys.path.insert(0, os.environ.get("SPEC2MPC_ROOT", str(Path.home() / "Spec2MPC")))

from spec2mpc.core import from_jsonable
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.rubric.v2 import score as score_episode

# Rover2d physical footprint half-extents (rover2d.xml: box 0.25 x 0.20 m) + cylinder radius (0.075 m)
HALF_L = 0.25
HALF_W = 0.20
CYL_R = 0.075
# 3 circles covering the 0.50 x 0.40 m box (exact stages.footprint_circles geometry)
FP_OFF_X = np.array([-0.1667, 0.0, 0.1667], dtype=np.float32)
FP_RAD = float(math.hypot(0.25 / 3.0, 0.20))  # 0.21667 m


class Costmap2DGrid:
    """Fast O(1) exact Euclidean distance field to all cylinder surfaces (0.025m grid)."""

    def __init__(self, obs_xy: np.ndarray, res: float = 0.025):
        self.res = res
        if len(obs_xy) == 0:
            self.x0, self.y0 = -10.0, -5.0
            self.nx, self.ny = 10, 10
            self.dist_grid = np.full((10, 10), 5.0, dtype=np.float32)
            return
        self.x0 = float(np.min(obs_xy[:, 0]) - 3.0)
        self.y0 = float(np.min(obs_xy[:, 1]) - 3.0)
        x1 = float(np.max(obs_xy[:, 0]) + 3.0)
        y1 = float(np.max(obs_xy[:, 1]) + 3.0)
        self.nx = int(math.ceil((x1 - self.x0) / res)) + 1
        self.ny = int(math.ceil((y1 - self.y0) / res)) + 1
        xs = self.x0 + np.arange(self.nx, dtype=np.float32) * res
        ys = self.y0 + np.arange(self.ny, dtype=np.float32) * res
        # Compute exact min distance to cylinder surface via scipy cKDTree if available, else chunked
        from scipy.spatial import cKDTree
        tree = cKDTree(obs_xy.astype(np.float64))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        d, _ = tree.query(pts, workers=1)
        self.dist_grid = (d.reshape(self.nx, self.ny) - CYL_R).astype(np.float32)

    def footprint_clearance(self, px: np.ndarray, py: np.ndarray, yaw: np.ndarray) -> np.ndarray:
        """Min clearance from the 3-circle rover2d footprint [B, T] to nearest cylinder surface."""
        inv_r = np.float32(1.0 / self.res)
        x0, y0 = np.float32(self.x0), np.float32(self.y0)
        nx1, ny1 = self.nx - 1, self.ny - 1
        c = np.cos(yaw)
        s = np.sin(yaw)
        out = None
        for ox in FP_OFF_X:
            cx = px + ox * c
            cy = py + ox * s
            ix = np.clip(((cx - x0) * inv_r).astype(np.int32), 0, nx1)
            iy = np.clip(((cy - y0) * inv_r).astype(np.int32), 0, ny1)
            d = self.dist_grid[ix, iy] - np.float32(FP_RAD)
            out = d if out is None else np.minimum(out, d)
        return out

    def point_clearance(self, x: float, y: float) -> float:
        ix = int(np.clip((x - self.x0) / self.res, 0, self.nx - 1))
        iy = int(np.clip((y - self.y0) / self.res, 0, self.ny - 1))
        return float(self.dist_grid[ix, iy]) - HALF_W


def _resample_polyline(pts: np.ndarray, ds: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return pts.astype(np.float32), s.astype(np.float32)
    q = np.r_[np.arange(0.0, s[-1], ds), s[-1]]
    out = np.c_[np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])]
    return out.astype(np.float32), q.astype(np.float32)


def barn_sim_time(tr: dict) -> float:
    t_arr = np.asarray(tr["t_s"], float) if "t_s" in tr and len(tr["t_s"]) else np.array([0.0])
    sim_s = float(t_arr[-1])
    if "entity_pose/base" in tr and "entity_pose/goal" in tr:
        d_g = np.linalg.norm(np.asarray(tr["entity_pose/base"])[:, :2] - np.asarray(tr["entity_pose/goal"])[:, :2], axis=1)
        hits = np.flatnonzero(d_g <= 1.0)
        if len(hits):
            sim_s = float(t_arr[hits[0]])
    return sim_s


class OfficialDWAController:
    """Official ICRA BARN Tuned DWA (Team-Robo/the_barn_challenge_robo) & APPLD (Daffan/APPLR)."""

    def __init__(self, route_xy: np.ndarray, goal_xy: np.ndarray, grid: Costmap2DGrid, mode: str = "dwa_tuned"):
        self.route, self.route_s = _resample_polyline(route_xy, ds=0.10)
        self.goal = goal_xy.astype(np.float32)
        self.grid = grid
        self.mode = mode
        self.dt = 0.05
        self.prog_idx = 0

    def _get_params(self, x: float, y: float) -> dict:
        if self.mode == "dwa_tuned":
            # Exact Team-Robo/the_barn_challenge_robo tuned DWA YAML parameters
            return {
                "sim_time": 2.2,
                "max_vel_x": 1.8,
                "min_vel_x": 0.1,
                "max_vel_theta": 1.57,
                "acc_lim_x": 10.0,
                "acc_lim_theta": 20.0,
                "vx_samples": 10,
                "vtheta_samples": 45,
                "occdist_scale": 0.018262619238205505,
                "pdist_scale": 0.5233280670757591,
                "gdist_scale": 1.6674566480598925,
                "inflation_radius": 0.30,
                "cost_scaling_factor": 5.936712389433675,
                "lookahead_m": 2.2,
            }
        # Official Daffan/APPLR APPLD_policy.py context-switched DWA profiles
        min_d = self.grid.point_clearance(x, y)
        i0 = self.prog_idx
        i1 = min(len(self.route) - 1, i0 + 8)
        i2 = min(len(self.route) - 1, i0 + 16)
        v1 = self.route[i1] - self.route[i0]
        v2 = self.route[i2] - self.route[i1]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        ang = math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / max(n1 * n2, 1e-6)))) if (n1 > 0.1 and n2 > 0.1) else 0.0

        if min_d > 0.8:
            p = dict(max_vel_x=1.8, max_vel_theta=1.70, vx_samples=10, vtheta_samples=47,
                     occdist_scale=0.08, pdist_scale=0.71, gdist_scale=0.35)
        elif ang > 1.2:
            p = dict(max_vel_x=0.45, max_vel_theta=1.02, vx_samples=12, vtheta_samples=31,
                     occdist_scale=0.82, pdist_scale=0.88, gdist_scale=0.43)
        elif min_d < 0.25:
            p = dict(max_vel_x=0.22, max_vel_theta=0.87, vx_samples=10, vtheta_samples=31,
                     occdist_scale=0.30, pdist_scale=0.36, gdist_scale=0.71)
        elif ang > 0.5:
            p = dict(max_vel_x=0.26, max_vel_theta=2.0, vx_samples=10, vtheta_samples=45,
                     occdist_scale=0.57, pdist_scale=0.76, gdist_scale=0.94)
        else:
            p = dict(max_vel_x=0.72, max_vel_theta=0.73, vx_samples=10, vtheta_samples=45,
                     occdist_scale=0.62, pdist_scale=1.00, gdist_scale=0.32)
        p.update(sim_time=2.0, min_vel_x=0.05, acc_lim_x=10.0, acc_lim_theta=20.0,
                 inflation_radius=0.30, cost_scaling_factor=5.9367, lookahead_m=1.8)
        return p

    def step(self, x: float, y: float, yaw: float, vx: float, wz: float) -> np.ndarray:
        win_end = min(len(self.route), self.prog_idx + 40)
        d_rt = np.hypot(self.route[self.prog_idx:win_end, 0] - x, self.route[self.prog_idx:win_end, 1] - y)
        self.prog_idx += int(np.argmin(d_rt))

        if math.hypot(float(self.goal[0]) - x, float(self.goal[1]) - y) < 0.45:
            return np.array([0.0, 0.0, 0.0])

        p = self._get_params(x, y)
        s_tgt = float(self.route_s[self.prog_idx]) + p["lookahead_m"]
        li = min(int(np.searchsorted(self.route_s, s_tgt)), len(self.route) - 1)
        lg = self.route[li]
        rt_sub = self.route[self.prog_idx:min(len(self.route), li + 5)]

        dv = p["acc_lim_x"] * self.dt
        dw = p["acc_lim_theta"] * self.dt
        v_lo = max(p["min_vel_x"], vx - dv)
        v_hi = min(p["max_vel_x"], vx + dv)
        if v_lo > v_hi:
            v_lo, v_hi = p["min_vel_x"], p["max_vel_x"]
        w_lo = max(-p["max_vel_theta"], wz - dw)
        w_hi = min(p["max_vel_theta"], wz + dw)

        vs = np.linspace(v_lo, v_hi, p["vx_samples"], dtype=np.float32)
        ws = np.linspace(w_lo, w_hi, p["vtheta_samples"], dtype=np.float32)
        V, W = np.meshgrid(vs, ws, indexing="ij")
        V = np.r_[V.ravel(), np.zeros(11, dtype=np.float32), np.full(11, -0.35, dtype=np.float32)]
        W = np.r_[W.ravel(), np.linspace(-p["max_vel_theta"], p["max_vel_theta"], 11, dtype=np.float32),
                  np.linspace(-1.0, 1.0, 11, dtype=np.float32)]

        dt_sim = np.float32(0.10)
        n_steps = max(4, int(round(p["sim_time"] / 0.10)))
        ts = (np.arange(1, n_steps + 1, dtype=np.float32) * dt_sim)[None, :]
        w_small = np.abs(W) < 1e-4
        yaws = np.float32(yaw) + W[:, None] * ts
        W_safe = np.where(w_small, np.float32(1.0), W)[:, None]
        cy, sy = np.float32(math.cos(yaw)), np.float32(math.sin(yaw))
        px = np.where(w_small[:, None], np.float32(x) + V[:, None] * cy * ts,
                      np.float32(x) + (V[:, None] / W_safe) * (np.sin(yaws) - sy))
        py = np.where(w_small[:, None], np.float32(y) + V[:, None] * sy * ts,
                      np.float32(y) + (V[:, None] / W_safe) * (cy - np.cos(yaws)))

        cl = self.grid.footprint_clearance(px, py, yaws)
        min_cl = np.min(cl, axis=1)
        lethal = min_cl <= np.float32(0.025)

        infl_r = np.float32(p["inflation_radius"])
        csf = np.float32(p["cost_scaling_factor"])
        occ_step = np.where(cl <= infl_r, np.float32(252.0) * np.exp(-csf * np.maximum(cl, np.float32(0.0))), np.float32(0.0))
        occ_cost = np.max(occ_step, axis=1)
        if self.mode == "appld":
            # ROS1 dwa_local_planner normalizes obstacle cost to [0, 1] before multiplying occdist_scale (0.08..0.82)
            occ_cost = occ_cost / np.float32(252.0)

        end_x, end_y = px[:, -1], py[:, -1]
        gdist = np.hypot(end_x - lg[0], end_y - lg[1])
        pdist = np.min(np.hypot(end_x[:, None] - rt_sub[None, :, 0], end_y[:, None] - rt_sub[None, :, 1]), axis=1)

        rev_pen = np.where(V < 0.0, np.float32(2.5), np.float32(0.0)) + np.where(V == 0.0, np.float32(0.8), np.float32(0.0))
        total = np.float32(p["occdist_scale"]) * occ_cost + np.float32(p["pdist_scale"]) * pdist + np.float32(p["gdist_scale"]) * gdist + rev_pen
        total = np.where(lethal, np.float32(np.inf), total)

        if np.all(np.isinf(total)):
            best = int(np.argmax(min_cl))
            return np.array([float(V[best]), float(W[best]), 0.0])

        best = int(np.argmin(total))
        return np.array([float(V[best]), float(W[best]), 0.0])


class OfficialNav2MPPIController:
    """Official ROS2 BARN Challenge Nav2-MPPI (Saadmaghani/The-Barn-Challenge-Ros2/jackal_helper/config/nav2.yaml)."""

    def __init__(self, route_xy: np.ndarray, goal_xy: np.ndarray, grid: Costmap2DGrid,
                 vx_max: float = 0.5, batch_size: int = 1000, seed: int = 0):
        self.route, self.route_s = _resample_polyline(route_xy, ds=0.10)
        self.goal = goal_xy.astype(np.float32)
        self.grid = grid
        self.T = 56
        self.model_dt = np.float32(0.05)
        self.B = batch_size
        self.vx_max = np.float32(vx_max)
        self.vx_min = np.float32(-0.35)
        self.wz_max = np.float32(1.9)
        self.vx_std = np.float32(0.2 if vx_max <= 0.6 else 0.45)
        self.wz_std = np.float32(0.4)
        self.temp = np.float32(0.3)
        self.gamma = np.float32(0.015)
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros((self.T, 2), dtype=np.float32)
        self.prog_idx = 0

    def step(self, x: float, y: float, yaw: float, vx: float, wz: float) -> np.ndarray:
        win_end = min(len(self.route), self.prog_idx + 40)
        d_rt = np.hypot(self.route[self.prog_idx:win_end, 0] - x, self.route[self.prog_idx:win_end, 1] - y)
        self.prog_idx += int(np.argmin(d_rt))

        d_goal = math.hypot(float(self.goal[0]) - x, float(self.goal[1]) - y)
        if d_goal < 0.45:
            return np.array([0.0, 0.0, 0.0])

        self.U[:-1] = self.U[1:]
        self.U[-1] = self.U[-2]

        n0 = self.rng.normal(0.0, float(self.vx_std), (self.B, self.T)).astype(np.float32)
        n1 = self.rng.normal(0.0, float(self.wz_std), (self.B, self.T)).astype(np.float32)
        n0[0] = 0.0
        n1[0] = 0.0
        V = np.clip(self.U[None, :, 0] + n0, self.vx_min, self.vx_max)
        W = np.clip(self.U[None, :, 1] + n1, -self.wz_max, self.wz_max)

        dt = self.model_dt
        yaws = np.float32(yaw) + np.cumsum(W * dt, axis=1)
        px = np.float32(x) + np.cumsum(V * np.cos(yaws) * dt, axis=1)
        py = np.float32(y) + np.cumsum(V * np.sin(yaws) * dt, axis=1)

        # 1. CostCritic (nav2.yaml: weight=3.81, collision_cost=1e6, inflation_radius=0.8, cost_scaling_factor=4.0, step=2)
        cl = self.grid.footprint_clearance(px[:, ::2], py[:, ::2], yaws[:, ::2])
        coll_any = np.any(cl <= np.float32(0.025), axis=1)
        infl = np.where(cl <= np.float32(0.80), np.exp(np.float32(-4.0) * np.maximum(cl, np.float32(0.0))), np.float32(0.0))
        c_cost = np.float32(3.81) * np.mean(infl, axis=1) + np.where(coll_any, np.float32(1e6), np.float32(0.0))

        s_end = float(self.route_s[self.prog_idx]) + max(2.2, float(self.vx_max) * self.T * 0.05 + 0.5)
        hi_idx = min(len(self.route), int(np.searchsorted(self.route_s, s_end)) + 1)
        rt_sub = self.route[self.prog_idx:max(self.prog_idx + 2, hi_idx)]

        # 2. PathAlignCritic (w=14.0, step=4)
        px_a, py_a = px[:, ::4], py[:, ::4]
        d_align = np.min(np.hypot(px_a[:, :, None] - rt_sub[None, None, :, 0],
                                  py_a[:, :, None] - rt_sub[None, None, :, 1]), axis=2)
        c_align = np.float32(14.0) * np.mean(d_align, axis=1)

        # 3. PathFollowCritic (w=5.0)
        tgt = self.route[min(len(self.route) - 1, hi_idx - 1)]
        c_follow = np.float32(5.0) * np.hypot(px[:, -1] - tgt[0], py[:, -1] - tgt[1])

        # 4. PathAngleCritic (w=2.0)
        la = self.route[min(len(self.route) - 1, self.prog_idx + 12)]
        ang_des = np.arctan2(la[1] - py[:, -1], la[0] - px[:, -1])
        ang_err = np.abs(np.arctan2(np.sin(yaws[:, -1] - ang_des), np.cos(yaws[:, -1] - ang_des)))
        c_angle = np.float32(2.0) * ang_err

        # 5. GoalCritic (w=5.0)
        c_goal = np.float32(5.0) * np.hypot(px[:, -1] - self.goal[0], py[:, -1] - self.goal[1]) if d_goal < 1.8 else np.float32(0.0)

        # 6. PreferForwardCritic (w=5.0)
        c_fwd = np.float32(5.0) * np.mean(np.maximum(-V, np.float32(0.0)), axis=1)

        # 7. MPPI control regularization (gamma=0.015)
        c_ctrl = self.gamma * np.sum((self.U[None, :, 0] * V) / (self.vx_std ** 2) +
                                     (self.U[None, :, 1] * W) / (self.wz_std ** 2), axis=1)

        J = c_cost + c_align + c_follow + c_angle + c_goal + c_fwd + c_ctrl
        J_min = float(np.min(J))
        w = np.exp(-np.clip((J - J_min) / self.temp, 0.0, 60.0))
        w /= max(float(np.sum(w)), 1e-12)

        self.U[:, 0] = np.clip(np.sum(w[:, None] * V, axis=0), self.vx_min, self.vx_max)
        self.U[:, 1] = np.clip(np.sum(w[:, None] * W, axis=0), -self.wz_max, self.wz_max)
        return np.array([float(self.U[0, 0]), float(self.U[0, 1]), 0.0])


def run_one_world(args_tuple):
    method, pr, card_path = args_tuple
    card = from_jsonable(json.loads(Path(card_path).read_text()))
    pub, test = card.public, card.test
    env = MjSimEnv(pub.robot, seed=0)
    env.mpc = SimpleNamespace(dt=0.05)  # 20 Hz matching official BARN repos
    env.reset(pub, seed=0)

    route_e = next(e for e in env.gt0.entities if e.id == "route")
    goal_e = next(e for e in env.gt0.entities if e.id == "goal")
    route_xy = np.asarray(route_e.points, dtype=np.float64)[:, :2]
    goal_xy = np.asarray(goal_e.pose[:2], dtype=np.float64)
    obs_xy = np.asarray([e.pose[:2] for e in env.gt0.entities if e.id.startswith("obstacles:")], dtype=np.float64)
    grid = Costmap2DGrid(obs_xy, res=0.025)

    if method == "dwa_barn_tuned":
        ctrl = OfficialDWAController(route_xy, goal_xy, grid, mode="dwa_tuned")
    elif method == "appld_barn":
        ctrl = OfficialDWAController(route_xy, goal_xy, grid, mode="appld")
    elif method == "nav2_mppi_official":
        ctrl = OfficialNav2MPPIController(route_xy, goal_xy, grid, vx_max=0.5, batch_size=1000, seed=0)
    elif method == "nav2_mppi_fast":
        ctrl = OfficialNav2MPPIController(route_xy, goal_xy, grid, vx_max=1.8, batch_size=1000, seed=0)
    else:
        raise ValueError(method)

    log = env._log_init()
    max_s = float(test.horizon_s)
    t_end = env.d.time + max_s
    t_stop = None
    still = 0.0
    while True:
        q = env.qpos()
        v = env.qvel()
        x, y, yaw = float(q[0]), float(q[1]), float(q[2])
        vx_b = float(v[0] * math.cos(yaw) + v[1] * math.sin(yaw))
        wz_b = float(v[2])
        d_goal = math.hypot(goal_xy[0] - x, goal_xy[1] - y)

        if t_stop is None and d_goal < 0.65:
            t_stop = float(env.d.time)
        if t_stop is not None:
            u = np.array([0.0, 0.0, 0.0])
            if env.d.time >= t_stop + 1.0 - 1e-9:
                break
        else:
            u = ctrl.step(x, y, yaw, vx_b, wz_b)

        env._apply(u)
        env._log(log)
        if env.d.time >= t_end - 1e-9:
            break
        still = still + 0.05 if float(np.max(np.abs(env.d.qvel))) < 0.015 else 0.0
        if t_stop is None and still >= 5.0 and env.d.time >= 6.0:
            break

    tr = env._log_done(log, {})
    res = score_episode(test, tr)
    pp = {k: bool(v) for k, v in res.get("per_predicate", {}).items()}
    has_coll = any((not v) for k, v in pp.items() if "no_contact" in k)
    hit_s = barn_sim_time(tr)
    sim_t = float(tr["t_s"][-1]) if len(tr["t_s"]) else max_s
    ot_s = float(pr["ot_s"])
    succ = bool(res["success"])
    barn_score = float(ot_s / np.clip(hit_s, 4.0 * ot_s, 8.0 * ot_s)) if succ else 0.0
    mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else -1.0
    end_d = float(math.hypot(tr["entity_pose/base"][-1, 0] - goal_xy[0], tr["entity_pose/base"][-1, 1] - goal_xy[1]))
    return {
        "task_id": pr["task_id"],
        "stem": pr["stem"],
        "world_idx": pr["world_idx"],
        "style": pr["style"],
        "ot_s": ot_s,
        "method": method,
        "success": succ,
        "collision": bool(has_coll),
        "per_pred": pp,
        "score": float(res["score"]),
        "barn_score": float(barn_score),
        "hit_s": round(hit_s, 3),
        "sim_time_s": round(sim_t, 3),
        "min_clearance_m": round(mc, 4),
        "end_goal_dist_m": round(end_d, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["dwa_barn_tuned", "appld_barn", "nav2_mppi_official", "nav2_mppi_fast"])
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ov = Path(os.environ.get("OVERNIGHT_DIR", str(Path.home() / "languagespec-ops/overnight")))
    prompts = [json.loads(l) for l in open(ov / "prompts_barn.jsonl") if l.strip()][:a.limit]
    jobs = [(a.method, pr, str(ov / "cards_barn" / f"{pr['stem']}.json")) for pr in prompts]

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(run_one_world, jobs), 1):
            rows.append(res)
            if i % 8 == 0 or i == len(jobs):
                p = sum(r["success"] for r in rows)
                c = sum(r["collision"] for r in rows)
                print(f"[{a.method}] {i}/{len(jobs)} pass={p}/{i} ({100*p/i:.1f}%) coll={c} mean_barn={np.mean([r['barn_score'] for r in rows]):.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = sum(r["success"] for r in rows)
    c = sum(r["collision"] for r in rows)
    s = len(rows) - p - c
    print(f"DONE {a.method}: pass={p}/{len(rows)} ({100*p/len(rows):.1f}%) coll={c} stall={s} mean_barn={np.mean([r['barn_score'] for r in rows]):.4f}", flush=True)


if __name__ == "__main__":
    main()

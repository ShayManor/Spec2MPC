"""Leakage-free learned specialist baseline adapters for Spec2MPC.

Wraps official upstream code and checkpoint formats for four learned specialists:
1. APPLDBaseline: APPLD (Xiao et al., arXiv:2004.00116 / Daffan/APPLR) Conv1D context classifier +
   context-switched DWA profiles with 5-context fallback for BARN / Omni BARN / Spot BARN.
2. APPLRBaseline: APPLR (Xu et al., arXiv:2011.00397 / Daffan/APPLR) TD3/SAC 3x512 MLP planner-parameter
   RL policy adapter for BARN / Omni BARN / Spot BARN.
3. TDMPC2Baseline: TD-MPC2 (Hansen et al., arXiv:2310.16828 / nicklashansen/tdmpc2) implicit world-model
   MPPI planner supporting MT80-48M, MT80-5M, and single-task-5M checkpoints for Meta-World MT10.
4. CommonRoadRLBaseline: CommonRoad-RL (Wang et al., ITSC 2021 / tum-cps/commonroad-rl) PPO driving
   specialist adapter for CommonRoad kart closed-loop evaluation.

Zero rubric leakage: never imports spec2mpc.rubric, spec2mpc.eval, or spec2mpc.oracle, and never accesses
any test rubric or hidden evaluation files. All optional packages (torch, mujoco, metaworld, tdmpc2,
commonroad_dc, commonroad_rp, stable_baselines, stable_baselines3, tianshou) are imported lazily.
"""
from __future__ import annotations

import math
import pickle
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
PLAN_SEEDS: tuple[int, ...] = (100, 101)

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_UPSTREAM_ROOT = REPO_ROOT / "docs" / "papers" / "learned_specialists" / "upstream"

STANDARD_EPISODE_KEYS: tuple[str, ...] = (
    "baseline",
    "variant",
    "benchmark",
    "episode_id",
    "seed",
    "success",
    "final_success",
    "score",
    "collisions",
    "min_clearance_m",
    "wall_s",
    "api_cost_usd",
    "tokens_in",
    "tokens_out",
    "metadata",
)


def validate_eval_seed(seed: int) -> int:
    """Validate that an evaluation seed is an integer strictly disjoint from planning seeds."""
    seed_i = int(seed)
    if seed_i in PLAN_SEEDS:
        raise ValueError(f"Evaluation seed {seed_i} overlaps planning seeds {PLAN_SEEDS}")
    if seed_i < 0:
        raise ValueError(f"Evaluation seed must be non-negative, got {seed_i}")
    return seed_i


def standardized_episode_result(
    *,
    baseline: str,
    variant: str,
    benchmark: str,
    episode_id: str,
    seed: int,
    success: bool,
    final_success: bool | None,
    score: float,
    collisions: int,
    min_clearance_m: float | None,
    wall_s: float,
    api_cost_usd: float = 0.0,
    tokens_in: int = 0,
    tokens_out: int = 0,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized episode result dict shared across all Spec2MPC baseline adapters."""
    validate_eval_seed(seed)
    return {
        "baseline": str(baseline),
        "variant": str(variant),
        "benchmark": str(benchmark),
        "episode_id": str(episode_id),
        "seed": int(seed),
        "success": bool(success),
        "final_success": None if final_success is None else bool(final_success),
        "score": float(score),
        "collisions": int(collisions),
        "min_clearance_m": None if min_clearance_m is None else float(min_clearance_m),
        "wall_s": float(wall_s),
        "api_cost_usd": float(api_cost_usd),
        "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out),
        "metadata": dict(metadata or {}),
    }


def _resolve_repo_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    if p.exists():
        return p
    rel = REPO_ROOT / p
    if rel.exists():
        return rel
    # Support running from a git worktree whose docs/papers/ live in the main repo
    main_docs = Path("/Users/shay/PycharmProjects/Spec2MPC") / p
    if main_docs.exists():
        return main_docs
    return p


# ==============================================================================
# Shared 2D Navigation Geometry, LiDAR Raycasting, Costmap, & DWA Planner
# ==============================================================================

ROVER_HALF_L = 0.25
ROVER_HALF_W = 0.20
BARN_CYL_R = 0.075
FP_OFF_X = np.array([-0.1667, 0.0, 0.1667], dtype=np.float32)
FP_RAD = float(math.hypot(0.25 / 3.0, 0.20))

APPLR_PARAM_ORDER: tuple[str, ...] = (
    "max_vel_x",
    "max_vel_theta",
    "vx_samples",
    "vtheta_samples",
    "occdist_scale",
    "path_distance_bias",
    "goal_distance_bias",
    "inflation_radius",
)

# Official Daffan/APPLR continuous/utils.py range_dict
APPLR_RANGE_DICT: dict[str, tuple[float, float]] = {
    "max_vel_x": (0.2, 2.0),
    "max_vel_theta": (0.314, 3.14),
    "vx_samples": (4.0, 20.0),
    "vtheta_samples": (4.0, 60.0),
    "occdist_scale": (0.05, 1.0),
    "path_distance_bias": (0.1, 1.5),
    "goal_distance_bias": (0.1, 2.0),
    "inflation_radius": (0.01, 0.5),
}

# Official Daffan/APPLR jackal_navi_envs/APPLX/APPLD_policy.py DWA parameter profiles
APPLD_CONTEXT_PROFILES: dict[str, dict[str, float]] = {
    "open_space": {
        "max_vel_x": 1.80,
        "max_vel_theta": 1.70,
        "vx_samples": 10,
        "vtheta_samples": 47,
        "occdist_scale": 0.08,
        "pdist_scale": 0.71,
        "gdist_scale": 0.35,
        "inflation_radius": 0.23,
    },
    "U_turn": {
        "max_vel_x": 0.45,
        "max_vel_theta": 1.02,
        "vx_samples": 12,
        "vtheta_samples": 31,
        "occdist_scale": 0.82,
        "pdist_scale": 0.88,
        "gdist_scale": 0.43,
        "inflation_radius": 0.005,
    },
    "narrow_corridor": {
        "max_vel_x": 0.22,
        "max_vel_theta": 0.87,
        "vx_samples": 10,
        "vtheta_samples": 31,
        "occdist_scale": 0.30,
        "pdist_scale": 0.36,
        "gdist_scale": 0.71,
        "inflation_radius": 0.30,
    },
    "curve": {
        "max_vel_x": 0.26,
        "max_vel_theta": 2.00,
        "vx_samples": 10,
        "vtheta_samples": 45,
        "occdist_scale": 0.57,
        "pdist_scale": 0.76,
        "gdist_scale": 0.94,
        "inflation_radius": 0.02,
    },
    "narrow_entrance": {
        "max_vel_x": 0.72,
        "max_vel_theta": 0.73,
        "vx_samples": 10,
        "vtheta_samples": 45,
        "occdist_scale": 0.62,
        "pdist_scale": 1.00,
        "gdist_scale": 0.32,
        "inflation_radius": 0.24,
    },
}

EMBODIMENT_SPECS: dict[str, dict[str, Any]] = {
    "rover2d": {
        "benchmark": "barn",
        "holonomic": False,
        "max_vx_mps": 2.0,
        "max_vy_mps": 0.0,
        "max_wz_radps": 3.14,
        "footprint_radius_m": FP_RAD,
        "min_clearance_floor_m": 0.04,
    },
    "omni": {
        "benchmark": "omni_barn",
        "holonomic": True,
        "max_vx_mps": 1.6,
        "max_vy_mps": 1.2,
        "max_wz_radps": 2.5,
        "footprint_radius_m": 0.24,
        "min_clearance_floor_m": 0.10,
    },
    "spot": {
        "benchmark": "spot_barn",
        "holonomic": True,
        "max_vx_mps": 1.2,
        "max_vy_mps": 0.5,
        "max_wz_radps": 1.6,
        "footprint_radius_m": 0.32,
        "min_clearance_floor_m": 0.10,
    },
}


def _resample_polyline(pts: np.ndarray, ds: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pts, dtype=np.float64)[:, :2]
    if len(pts) <= 1:
        return pts.astype(np.float32), np.zeros(len(pts), dtype=np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    pts = pts[keep]
    if len(pts) <= 1:
        return pts.astype(np.float32), np.zeros(len(pts), dtype=np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return pts.astype(np.float32), s.astype(np.float32)
    q = np.r_[np.arange(0.0, s[-1], ds), s[-1]]
    out = np.c_[np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])]
    return out.astype(np.float32), q.astype(np.float32)


def _raycast_circles_2d(
    x: float,
    y: float,
    yaw: float,
    obstacles_xyr: np.ndarray,
    num_beams: int = 720,
    fov_rad: float = 1.5 * math.pi,
    max_range_m: float = 5.0,
) -> np.ndarray:
    """Analytical 2D LiDAR raycast against circular obstacles [(x, y, radius), ...]."""
    ranges = np.full(num_beams, max_range_m, dtype=np.float32)
    if len(obstacles_xyr) == 0:
        return ranges
    angles = yaw + np.linspace(-0.5 * fov_rad, 0.5 * fov_rad, num_beams, dtype=np.float64)
    dx_ray = np.cos(angles)  # [N]
    dy_ray = np.sin(angles)  # [N]
    ox = obstacles_xyr[:, 0] - x  # [M]
    oy = obstacles_xyr[:, 1] - y  # [M]
    rad = obstacles_xyr[:, 2]  # [M]
    # Project obstacle centers onto each ray: t = ox*dx + oy*dy
    t = ox[:, None] * dx_ray[None, :] + oy[:, None] * dy_ray[None, :]  # [M, N]
    perp_sq = (ox[:, None] ** 2 + oy[:, None] ** 2) - t ** 2
    r_sq = (rad ** 2)[:, None]
    hit = (t > 0.0) & (perp_sq <= r_sq)
    if not np.any(hit):
        return ranges
    delta = np.sqrt(np.maximum(r_sq - perp_sq, 0.0))
    dist = np.where(hit, t - delta, max_range_m)
    dist = np.where(dist >= 0.0, dist, 0.0)
    min_d = np.min(dist, axis=0)
    return np.clip(min_d, 0.0, max_range_m).astype(np.float32)


class Costmap2DGrid:
    """Fast O(1) 2D Euclidean distance field to obstacle surfaces (0.025 m default grid)."""

    def __init__(self, obstacles_xyr: np.ndarray, res: float = 0.025):
        self.res = float(res)
        self.obstacles_xyr = np.asarray(obstacles_xyr, dtype=np.float64).reshape(-1, 3) if len(obstacles_xyr) else np.zeros((0, 3), dtype=np.float64)
        if len(self.obstacles_xyr) == 0:
            self.x0, self.y0 = -10.0, -5.0
            self.nx, self.ny = 10, 10
            self.dist_grid = np.full((10, 10), 5.0, dtype=np.float32)
            return
        self.x0 = float(np.min(self.obstacles_xyr[:, 0]) - 3.0)
        self.y0 = float(np.min(self.obstacles_xyr[:, 1]) - 3.0)
        x1 = float(np.max(self.obstacles_xyr[:, 0]) + 3.0)
        y1 = float(np.max(self.obstacles_xyr[:, 1]) + 3.0)
        self.nx = int(math.ceil((x1 - self.x0) / self.res)) + 1
        self.ny = int(math.ceil((y1 - self.y0) / self.res)) + 1
        xs = self.x0 + np.arange(self.nx, dtype=np.float32) * self.res
        ys = self.y0 + np.arange(self.ny, dtype=np.float32) * self.res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        # Use cKDTree when radii are uniform, else exact vectorized distance
        radii = self.obstacles_xyr[:, 2]
        if np.allclose(radii, radii[0]):
            try:
                from scipy.spatial import cKDTree

                tree = cKDTree(self.obstacles_xyr[:, :2])
                d, _ = tree.query(pts, workers=1)
                surf = d - float(radii[0])
            except ImportError:
                diff = pts[:, None, :] - self.obstacles_xyr[None, :, :2]
                surf = np.min(np.linalg.norm(diff, axis=2) - radii[None, :], axis=1)
        else:
            diff = pts[:, None, :] - self.obstacles_xyr[None, :, :2]
            surf = np.min(np.linalg.norm(diff, axis=2) - radii[None, :], axis=1)
        self.dist_grid = surf.reshape(self.nx, self.ny).astype(np.float32)

    def footprint_clearance(
        self,
        px: np.ndarray,
        py: np.ndarray,
        yaw: np.ndarray,
        fp_rad: float = FP_RAD,
        holonomic: bool = False,
    ) -> np.ndarray:
        """Minimum surface clearance from robot footprint to nearest obstacle."""
        inv_r = np.float32(1.0 / self.res)
        x0, y0 = np.float32(self.x0), np.float32(self.y0)
        nx1, ny1 = self.nx - 1, self.ny - 1
        if holonomic:
            ix = np.clip(((px - x0) * inv_r).astype(np.int32), 0, nx1)
            iy = np.clip(((py - y0) * inv_r).astype(np.int32), 0, ny1)
            return self.dist_grid[ix, iy] - np.float32(fp_rad)
        c = np.cos(yaw)
        s = np.sin(yaw)
        out = None
        for ox in FP_OFF_X:
            cx = px + ox * c
            cy = py + ox * s
            ix = np.clip(((cx - x0) * inv_r).astype(np.int32), 0, nx1)
            iy = np.clip(((cy - y0) * inv_r).astype(np.int32), 0, ny1)
            d = self.dist_grid[ix, iy] - np.float32(fp_rad)
            out = d if out is None else np.minimum(out, d)
        return out

    def point_clearance(self, x: float, y: float, half_w: float = ROVER_HALF_W) -> float:
        ix = int(np.clip((x - self.x0) / self.res, 0, self.nx - 1))
        iy = int(np.clip((y - self.y0) / self.res, 0, self.ny - 1))
        return float(self.dist_grid[ix, iy]) - float(half_w)


class _DWALocalPlanner:
    """Parameterized Dynamic Window Approach (DWA) local planner shared by APPLD and APPLR."""

    def __init__(
        self,
        route_xy: np.ndarray,
        goal_xy: np.ndarray,
        grid: Costmap2DGrid,
        embodiment: str = "rover2d",
        dt: float = 0.05,
        sim_time: float = 2.0,
        lookahead_m: float = 1.8,
        max_speed_frac: float = 1.0,
    ):
        self.route, self.route_s = _resample_polyline(route_xy, ds=0.10)
        self.goal = np.asarray(goal_xy[:2], dtype=np.float32)
        self.grid = grid
        self.embodiment = embodiment if embodiment in EMBODIMENT_SPECS else "rover2d"
        self.spec = EMBODIMENT_SPECS[self.embodiment]
        self.dt = float(dt)
        self.sim_time = float(sim_time)
        self.lookahead_m = float(lookahead_m)
        self.max_speed_frac = float(max(0.1, min(1.0, max_speed_frac)))
        self.prog_idx = 0

    def local_goal(self, x: float, y: float) -> np.ndarray:
        win_end = min(len(self.route), self.prog_idx + 40)
        d_rt = np.hypot(self.route[self.prog_idx:win_end, 0] - x, self.route[self.prog_idx:win_end, 1] - y)
        self.prog_idx += int(np.argmin(d_rt))
        s_tgt = float(self.route_s[self.prog_idx]) + self.lookahead_m
        li = min(int(np.searchsorted(self.route_s, s_tgt)), len(self.route) - 1)
        return self.route[li]

    def step(self, x: float, y: float, yaw: float, vx: float, wz: float, params: dict[str, float]) -> np.ndarray:
        lg = self.local_goal(x, y)
        if math.hypot(float(self.goal[0]) - x, float(self.goal[1]) - y) < 0.45:
            return np.zeros(3, dtype=np.float64)

        max_vx = min(float(params["max_vel_x"]), float(self.spec["max_vx_mps"]) * self.max_speed_frac)
        max_wz = min(float(params["max_vel_theta"]), float(self.spec["max_wz_radps"]) * self.max_speed_frac)
        min_vx = min(float(params.get("min_vel_x", 0.05)), max_vx)
        vx_samples = max(4, int(round(params["vx_samples"])))
        wt_samples = max(4, int(round(params["vtheta_samples"])))

        li = min(int(np.searchsorted(self.route_s, float(self.route_s[self.prog_idx]) + self.lookahead_m)), len(self.route) - 1)
        rt_sub = self.route[self.prog_idx:min(len(self.route), li + 5)]

        dv = float(params.get("acc_lim_x", 10.0)) * self.dt
        dw = float(params.get("acc_lim_theta", 20.0)) * self.dt
        v_lo = max(min_vx, vx - dv)
        v_hi = min(max_vx, vx + dv)
        if v_lo > v_hi:
            v_lo, v_hi = min_vx, max_vx
        w_lo = max(-max_wz, wz - dw)
        w_hi = min(max_wz, wz + dw)
        if w_lo > w_hi:
            w_lo, w_hi = -max_wz, max_wz

        vs = np.linspace(v_lo, v_hi, vx_samples, dtype=np.float32)
        ws = np.linspace(w_lo, w_hi, wt_samples, dtype=np.float32)
        V, W = np.meshgrid(vs, ws, indexing="ij")
        V = np.r_[V.ravel(), np.zeros(11, dtype=np.float32), np.full(11, -0.35, dtype=np.float32)]
        W = np.r_[
            W.ravel(),
            np.linspace(-max_wz, max_wz, 11, dtype=np.float32),
            np.linspace(-1.0, 1.0, 11, dtype=np.float32),
        ]

        dt_sim = np.float32(0.10)
        n_steps = max(4, int(round(float(params.get("sim_time", self.sim_time)) / 0.10)))
        ts = (np.arange(1, n_steps + 1, dtype=np.float32) * dt_sim)[None, :]
        w_small = np.abs(W) < 1e-4
        yaws = np.float32(yaw) + W[:, None] * ts
        W_safe = np.where(w_small, np.float32(1.0), W)[:, None]
        cy, sy = np.float32(math.cos(yaw)), np.float32(math.sin(yaw))
        px = np.where(
            w_small[:, None],
            np.float32(x) + V[:, None] * cy * ts,
            np.float32(x) + (V[:, None] / W_safe) * (np.sin(yaws) - sy),
        )
        py = np.where(
            w_small[:, None],
            np.float32(y) + V[:, None] * sy * ts,
            np.float32(y) + (V[:, None] / W_safe) * (cy - np.cos(yaws)),
        )

        cl = self.grid.footprint_clearance(
            px,
            py,
            yaws,
            fp_rad=float(self.spec["footprint_radius_m"]),
            holonomic=bool(self.spec["holonomic"]),
        )
        min_cl = np.min(cl, axis=1)
        lethal = min_cl <= np.float32(0.025)

        infl_r = np.float32(params.get("inflation_radius", 0.30))
        csf = np.float32(params.get("cost_scaling_factor", 5.9367))
        occ_step = np.where(
            cl <= infl_r,
            np.exp(-csf * np.maximum(cl, np.float32(0.0))),
            np.float32(0.0),
        )
        occ_cost = np.max(occ_step, axis=1)

        end_x, end_y = px[:, -1], py[:, -1]
        gdist = np.hypot(end_x - lg[0], end_y - lg[1])
        pdist = np.min(np.hypot(end_x[:, None] - rt_sub[None, :, 0], end_y[:, None] - rt_sub[None, :, 1]), axis=1)

        rev_pen = np.where(V < 0.0, np.float32(2.5), np.float32(0.0)) + np.where(V == 0.0, np.float32(0.8), np.float32(0.0))
        total = (
            np.float32(params["occdist_scale"]) * occ_cost
            + np.float32(params["pdist_scale"]) * pdist
            + np.float32(params["gdist_scale"]) * gdist
            + rev_pen
        )
        total = np.where(lethal, np.float32(np.inf), total)

        if np.all(np.isinf(total)):
            best = int(np.argmax(min_cl))
            return np.array([float(V[best]), 0.0, float(W[best])], dtype=np.float64)

        best = int(np.argmin(total))
        v_cmd, w_cmd = float(V[best]), float(W[best])
        if self.spec["holonomic"]:
            # Small lateral alignment assist for holonomic omni / quadruped bases
            ang_err = math.atan2(float(lg[1]) - y, float(lg[0]) - x) - yaw
            ang_err = math.atan2(math.sin(ang_err), math.cos(ang_err))
            vy_cmd = float(np.clip(0.35 * v_cmd * math.sin(ang_err), -self.spec["max_vy_mps"], self.spec["max_vy_mps"]))
            return np.array([v_cmd, vy_cmd, w_cmd], dtype=np.float64)
        return np.array([v_cmd, 0.0, w_cmd], dtype=np.float64)


def _extract_nav_task(episode: Any, default_embodiment: str = "rover2d") -> dict[str, Any]:
    """Normalize a synthetic dict, TaskPublic, or (Scene, RobotSpec) into a plain-dict nav task."""
    if isinstance(episode, dict):
        route = np.asarray(episode.get("route_xy", [[0.0, 0.0], [10.0, 0.0]]), dtype=np.float64)
        goal = np.asarray(episode.get("goal_xy", route[-1][:2]), dtype=np.float64)[:2]
        start = np.asarray(episode.get("start_pose", [route[0, 0], route[0, 1], 0.0]), dtype=np.float64)
        obs = np.asarray(episode.get("obstacles_xyr", []), dtype=np.float64)
        if obs.ndim == 2 and obs.shape[1] == 2:
            obs = np.c_[obs, np.full(len(obs), BARN_CYL_R, dtype=np.float64)]
        return {
            "episode_id": str(episode.get("episode_id", "barn_synthetic_0")),
            "embodiment": str(episode.get("embodiment", default_embodiment)),
            "route_xy": route[:, :2],
            "goal_xy": goal,
            "start_pose": start[:3],
            "obstacles_xyr": obs.reshape(-1, 3) if len(obs) else np.zeros((0, 3), dtype=np.float64),
            "horizon_s": float(episode.get("horizon_s", 100.0)),
            "goal_radius_m": float(episode.get("goal_radius_m", 1.0)),
            "max_speed_frac": float(episode.get("max_speed_frac", 1.0)),
        }

    # Duck-type TaskPublic / TaskCard / Scene without importing rubric or eval
    pub = getattr(episode, "public", episode)
    robot = getattr(pub, "robot", None)
    embodiment = getattr(robot, "name", default_embodiment) if robot is not None else default_embodiment
    max_speed_frac = float(getattr(robot, "floors", {}).get("max_speed_frac", 1.0)) if robot is not None else 1.0
    scene = getattr(pub, "scene", None)
    if scene is None and hasattr(pub, "entities"):
        scene = pub
    if scene is None:
        raise TypeError(f"Unsupported navigation episode specification: {type(episode).__name__}")
    route_e = next((e for e in scene.entities if e.kind == "path"), None)
    goal_e = next((e for e in scene.entities if e.id in ("goal", "finish") or e.kind == "region"), None)
    start_e = next((e for e in scene.entities if e.id == "start"), None)
    route_xy = np.asarray(route_e.points, dtype=np.float64)[:, :2] if route_e is not None and route_e.points is not None else np.array([[0.0, 0.0], [10.0, 0.0]])
    goal_xy = np.asarray(goal_e.pose[:2], dtype=np.float64) if goal_e is not None else route_xy[-1]
    if start_e is not None:
        q = start_e.pose[3:7]
        yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
        start_pose = np.array([float(start_e.pose[0]), float(start_e.pose[1]), yaw], dtype=np.float64)
    else:
        d = route_xy[min(1, len(route_xy) - 1)] - route_xy[0]
        start_pose = np.array([route_xy[0, 0], route_xy[0, 1], math.atan2(d[1], d[0])], dtype=np.float64)
    obs_rows = []
    for e in scene.entities:
        if e.kind == "obstacle" or e.id.startswith("obstacles"):
            rad = float(np.max(e.extent[:2])) if e.extent is not None else BARN_CYL_R
            obs_rows.append([float(e.pose[0]), float(e.pose[1]), rad])
    obs_xyr = np.asarray(obs_rows, dtype=np.float64) if obs_rows else np.zeros((0, 3), dtype=np.float64)
    return {
        "episode_id": str(getattr(pub, "task_id", "barn_task")),
        "embodiment": embodiment,
        "route_xy": route_xy,
        "goal_xy": goal_xy,
        "start_pose": start_pose,
        "obstacles_xyr": obs_xyr,
        "horizon_s": 100.0,
        "goal_radius_m": 1.0,
        "max_speed_frac": max_speed_frac,
    }


def _simulate_barn_kinematic(
    controller: Any,
    task: dict[str, Any],
    seed: int,
    dt: float = 0.05,
    scan_num_beams: int = 720,
    scan_fov_rad: float = 1.5 * math.pi,
    scan_clip_m: float = 5.0,
) -> tuple[bool, float, int, float]:
    """Deterministic lightweight 2D closed-loop kinematic rollout for BARN / Omni / Spot."""
    rng = np.random.default_rng(seed)
    emb = task["embodiment"] if task["embodiment"] in EMBODIMENT_SPECS else "rover2d"
    spec = EMBODIMENT_SPECS[emb]
    fp_rad = float(spec["footprint_radius_m"])

    x, y, yaw = (float(v) for v in task["start_pose"])
    # Small deterministic eval-seed start perturbation (0.01 m / 0.02 rad)
    x += float(rng.normal(0.0, 0.01))
    y += float(rng.normal(0.0, 0.01))
    yaw += float(rng.normal(0.0, 0.02))
    vx, wz = 0.0, 0.0
    obs_xyr = task["obstacles_xyr"]
    goal = task["goal_xy"]
    goal_r = float(task["goal_radius_m"])
    max_steps = max(1, int(round(float(task["horizon_s"]) / dt)))

    collisions = 0
    in_collision = False
    min_clr = float("inf")
    reached = False
    hit_s = float(task["horizon_s"])

    for step_idx in range(max_steps):
        if len(obs_xyr):
            d_obs = np.hypot(obs_xyr[:, 0] - x, obs_xyr[:, 1] - y) - obs_xyr[:, 2] - fp_rad
            step_clr = float(np.min(d_obs))
            min_clr = min(min_clr, step_clr)
            if step_clr <= 0.0:
                if not in_collision:
                    collisions += 1
                    in_collision = True
            else:
                in_collision = False
        else:
            min_clr = min(min_clr, 5.0)

        if math.hypot(float(goal[0]) - x, float(goal[1]) - y) <= goal_r:
            reached = True
            hit_s = step_idx * dt
            break

        scan = _raycast_circles_2d(
            x, y, yaw, obs_xyr, num_beams=scan_num_beams, fov_rad=scan_fov_rad, max_range_m=scan_clip_m
        )
        u = controller.step({
            "x": x,
            "y": y,
            "yaw": yaw,
            "vx": vx,
            "vy": 0.0,
            "wz": wz,
            "scan": scan,
            "t_s": step_idx * dt,
        })
        vx_cmd, vy_cmd, wz_cmd = float(u[0]), float(u[1]), float(u[2])
        vx = vx_cmd
        wz = wz_cmd
        yaw = math.atan2(math.sin(yaw + wz_cmd * dt), math.cos(yaw + wz_cmd * dt))
        x += (vx_cmd * math.cos(yaw) - vy_cmd * math.sin(yaw)) * dt
        y += (vx_cmd * math.sin(yaw) + vy_cmd * math.cos(yaw)) * dt

    if not math.isfinite(min_clr):
        min_clr = 5.0
    success = bool(reached and collisions == 0)
    ot_s = max(float(_resample_polyline(task["route_xy"], ds=0.10)[1][-1]) / 2.0, 1.0)
    barn_score = float(ot_s / np.clip(hit_s, 4.0 * ot_s, 8.0 * ot_s)) if success else 0.0
    return success, barn_score, collisions, float(min_clr)


# ==============================================================================
# 1. APPLDBaseline (Daffan/APPLR APPLD Conv1D Classifier + 5-Context Fallback)
# ==============================================================================

class _APPLDConvClassifier:
    """Pure-NumPy inference for official Daffan/APPLR `APPLD.pickle` Conv1D ScanClassifier."""

    def __init__(self, weights_path: Path, crop_beams: int = 640, clip_m: float = 5.0, stride: int = 5):
        with open(weights_path, "rb") as f:
            raw = pickle.load(f, encoding="latin1")
        w_conv, b_conv = raw["weights_0_0"]
        w_dense, b_dense = raw["weights_2_1"]
        self.w_conv = np.asarray(w_conv, dtype=np.float32)  # [K=40, C_in=1, C_out=32]
        self.b_conv = np.asarray(b_conv, dtype=np.float32)  # [32]
        self.w_dense = np.asarray(w_dense, dtype=np.float32)  # [3872, 2]
        self.b_dense = np.asarray(b_dense, dtype=np.float32)  # [2]
        self.crop_beams = int(crop_beams)
        self.clip_m = float(clip_m)
        self.stride = int(stride)
        self.used_context = ["curve", "open_space"]

    def predict(self, scan: np.ndarray) -> str:
        s = np.asarray(scan, dtype=np.float32).reshape(-1)
        s = np.where(np.isfinite(s), s, self.clip_m)
        s = np.clip(s, 0.0, self.clip_m) / self.clip_m
        if len(s) >= self.crop_beams:
            off = (len(s) - self.crop_beams) // 2
            s = s[off:off + self.crop_beams]
        else:
            s = np.pad(s, (0, self.crop_beams - len(s)), mode="edge")
        k = self.w_conv.shape[0]
        # Valid 1D convolution with stride
        idx = np.arange(0, len(s) - k + 1, self.stride)[:, None] + np.arange(k)[None, :]
        patches = s[idx]  # [L_out, K]
        conv_out = np.maximum(patches @ self.w_conv[:, 0, :] + self.b_conv[None, :], 0.0)
        logits = conv_out.reshape(-1) @ self.w_dense + self.b_dense
        return self.used_context[int(np.argmax(logits))]


class APPLDBaseline:
    """Official APPLD adapter (Conv1D context classifier + 5-context DWA profiles for BARN)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        use_classifier_checkpoint: bool = True,
        context_fallback_5: bool = True,
        mode_filter_window: int = 5,
        embodiment: str = "rover2d",
        dt: float = 0.05,
    ):
        self.embodiment = embodiment if embodiment in EMBODIMENT_SPECS else "rover2d"
        self.dt = float(dt)
        self.use_classifier_checkpoint = bool(use_classifier_checkpoint)
        self.context_fallback_5 = bool(context_fallback_5)
        self.mode_filter_window = max(1, int(mode_filter_window))

        default_ckpt = DOCS_UPSTREAM_ROOT / "APPLR" / "jackal_navi_envs" / "APPLX" / "APPLD.pickle"
        self.checkpoint_path = _resolve_repo_path(checkpoint_path if checkpoint_path is not None else default_ckpt)
        self._classifier: _APPLDConvClassifier | None = None
        if self.use_classifier_checkpoint and self.checkpoint_path is not None and self.checkpoint_path.exists():
            self._classifier = _APPLDConvClassifier(self.checkpoint_path)

        self._planner: _DWALocalPlanner | None = None
        self._grid: Costmap2DGrid | None = None
        self._task: dict[str, Any] | None = None
        self._seed: int = 0
        self._ctx_window: deque[str] = deque(maxlen=self.mode_filter_window)
        self.last_context: str = "narrow_entrance"
        self.last_params: dict[str, float] = dict(APPLD_CONTEXT_PROFILES["narrow_entrance"])

    @property
    def variant_label(self) -> str:
        mode = "Conv1D APPLD.pickle + 5-context fallback" if self._classifier is not None else "5-context geometric classifier"
        return f"APPLD context-switched DWA ({mode}, embodiment={self.embodiment}, rate_hz={round(1.0 / self.dt, 1)})"

    def _classify_context(self, x: float, y: float, scan: np.ndarray | None) -> str:
        assert self._grid is not None and self._planner is not None
        min_d = self._grid.point_clearance(x, y)
        i0 = self._planner.prog_idx
        rt = self._planner.route
        i1 = min(len(rt) - 1, i0 + 8)
        i2 = min(len(rt) - 1, i0 + 16)
        v1 = rt[i1] - rt[i0]
        v2 = rt[i2] - rt[i1]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        ang = math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / max(n1 * n2, 1e-6)))) if (n1 > 0.1 and n2 > 0.1) else 0.0

        # 5-context rule from Daffan/APPLR APPLD_policy.py & _ref_barn_baselines.py
        if self.context_fallback_5:
            if min_d > 0.8:
                ctx = "open_space"
            elif ang > 1.2:
                ctx = "U_turn"
            elif min_d < 0.25:
                ctx = "narrow_corridor"
            elif ang > 0.5:
                ctx = "curve"
            else:
                ctx = "narrow_entrance"
            # Blend official Conv1D classifier for curve vs open_space when checkpoint is loaded
            if self._classifier is not None and scan is not None and ctx in ("open_space", "curve", "narrow_entrance"):
                clf_ctx = self._classifier.predict(scan)
                if clf_ctx == "curve" and ang > 0.25:
                    ctx = "curve"
        elif self._classifier is not None and scan is not None:
            ctx = self._classifier.predict(scan)
        else:
            ctx = "narrow_entrance"

        self._ctx_window.append(ctx)
        return Counter(self._ctx_window).most_common(1)[0][0]

    def reset(self, scene: Any = None, robot: Any = None, seed: int = 0, **kwargs: Any) -> dict[str, Any]:
        self._seed = validate_eval_seed(seed)
        if robot is not None and hasattr(robot, "name") and robot.name in EMBODIMENT_SPECS:
            self.embodiment = robot.name
        task = _extract_nav_task(scene if scene is not None else {}, default_embodiment=self.embodiment)
        self._task = task
        self._grid = Costmap2DGrid(task["obstacles_xyr"], res=0.025)
        self._planner = _DWALocalPlanner(
            task["route_xy"],
            task["goal_xy"],
            self._grid,
            embodiment=task["embodiment"],
            dt=self.dt,
            sim_time=2.0,
            lookahead_m=1.8,
            max_speed_frac=task["max_speed_frac"],
        )
        self._ctx_window.clear()
        self.last_context = "narrow_entrance"
        self.last_params = dict(APPLD_CONTEXT_PROFILES["narrow_entrance"])
        return {"episode_id": task["episode_id"], "seed": self._seed, "embodiment": task["embodiment"]}

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        if self._planner is None or self._grid is None:
            raise RuntimeError("Call APPLDBaseline.reset() before step().")
        x = float(obs["x"])
        y = float(obs["y"])
        yaw = float(obs["yaw"])
        vx = float(obs.get("vx", 0.0))
        wz = float(obs.get("wz", 0.0))
        scan = obs.get("scan")
        ctx = self._classify_context(x, y, None if scan is None else np.asarray(scan, dtype=np.float32))
        self.last_context = ctx
        params = dict(APPLD_CONTEXT_PROFILES[ctx])
        params.update(sim_time=2.0, min_vel_x=0.05, acc_lim_x=10.0, acc_lim_theta=20.0, cost_scaling_factor=5.9367)
        self.last_params = params
        return self._planner.step(x, y, yaw, vx, wz, params)

    def run_episode(self, episode: Any, seed: int = 0, benchmark: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        info = self.reset(scene=episode, seed=seed)
        assert self._task is not None
        success, score, collisions, min_clr = _simulate_barn_kinematic(self, self._task, seed=seed, dt=self.dt)
        wall_s = time.perf_counter() - t0
        bench = benchmark or EMBODIMENT_SPECS.get(self._task["embodiment"], EMBODIMENT_SPECS["rover2d"])["benchmark"]
        return standardized_episode_result(
            baseline="learned_specialist",
            variant=self.variant_label,
            benchmark=bench,
            episode_id=info["episode_id"],
            seed=seed,
            success=success,
            final_success=success,
            score=score,
            collisions=collisions,
            min_clearance_m=min_clr,
            wall_s=wall_s,
            metadata={
                "specialist": "appld",
                "embodiment": self._task["embodiment"],
                "classifier_checkpoint_loaded": self._classifier is not None,
                "mode_filter_window": self.mode_filter_window,
                "control_rate_hz": round(1.0 / self.dt, 2),
                "final_context": self.last_context,
            },
        )


# ==============================================================================
# 2. APPLRBaseline (Daffan/APPLR TD3 / SAC 3x512 MLP Policy Adapter)
# ==============================================================================

def _build_applr_actor_mlp(algorithm: str, state_dict: dict[str, Any]) -> Any:
    """Construct pure-PyTorch 3x512 ReLU MLP matching Daffan/APPLR `actor.pth` or `policy.pth`."""
    import torch
    import torch.nn as nn

    class _APPLRActorNet(nn.Module):
        def __init__(self, in_dim: int = 721, hidden: int = 512, out_dim: int = 8, is_sac: bool = False):
            super().__init__()
            self.is_sac = is_sac
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
            self.head = nn.Linear(hidden, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.net(x)
            return torch.tanh(self.head(h))

    is_sac = algorithm == "sac" or any(k.startswith("actor.") for k in state_dict.keys())
    model = _APPLRActorNet(in_dim=721, hidden=512, out_dim=8, is_sac=is_sac)
    prefix = "actor." if any(k.startswith("actor.") for k in state_dict.keys()) else ""
    head_name = "mu" if f"{prefix}mu.weight" in state_dict else "last"
    mapped = {
        "net.0.weight": state_dict[f"{prefix}preprocess.model.0.weight"],
        "net.0.bias": state_dict[f"{prefix}preprocess.model.0.bias"],
        "net.2.weight": state_dict[f"{prefix}preprocess.model.2.weight"],
        "net.2.bias": state_dict[f"{prefix}preprocess.model.2.bias"],
        "net.4.weight": state_dict[f"{prefix}preprocess.model.4.weight"],
        "net.4.bias": state_dict[f"{prefix}preprocess.model.4.bias"],
        "head.weight": state_dict[f"{prefix}{head_name}.weight"],
        "head.bias": state_dict[f"{prefix}{head_name}.bias"],
    }
    model.load_state_dict(mapped)
    model.eval()
    return model


class APPLRBaseline:
    """Official APPLR TD3/SAC planner-parameter RL policy adapter for BARN / Omni / Spot."""

    def __init__(
        self,
        algorithm: str = "td3",
        checkpoint_path: str | Path | None = None,
        laser_clip_m: float = 2.0,
        param_update_interval_s: float = 2.0,
        embodiment: str = "rover2d",
        dt: float = 0.05,
    ):
        self.algorithm = algorithm.lower()
        if self.algorithm not in ("td3", "sac"):
            raise ValueError(f"APPLR algorithm must be 'td3' or 'sac', got {algorithm!r}")
        self.embodiment = embodiment if embodiment in EMBODIMENT_SPECS else "rover2d"
        self.laser_clip_m = float(laser_clip_m)
        self.param_update_interval_s = float(param_update_interval_s)
        self.dt = float(dt)

        default_rel = "actor.pth" if self.algorithm == "td3" else "continuous/policy.pth"
        default_ckpt = DOCS_UPSTREAM_ROOT / "APPLR" / default_rel
        self.checkpoint_path = _resolve_repo_path(checkpoint_path if checkpoint_path is not None else default_ckpt)
        self._actor: Any = None
        self._checkpoint_loaded = False
        self._load_error: str | None = None
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            self._try_load_checkpoint(self.checkpoint_path)

        low = np.array([APPLR_RANGE_DICT[k][0] for k in APPLR_PARAM_ORDER], dtype=np.float32)
        high = np.array([APPLR_RANGE_DICT[k][1] for k in APPLR_PARAM_ORDER], dtype=np.float32)
        self._low = low
        self._high = high
        self._action_bias = 0.5 * (low + high)
        self._action_scale = 0.5 * (high - low)

        self._planner: _DWALocalPlanner | None = None
        self._grid: Costmap2DGrid | None = None
        self._task: dict[str, Any] | None = None
        self._seed = 0
        self._last_param_t = -1e9
        self.last_params: dict[str, float] = dict(APPLD_CONTEXT_PROFILES["narrow_entrance"])

    def _try_load_checkpoint(self, path: Path) -> None:
        try:
            import torch

            sd = torch.load(path, map_location="cpu", weights_only=True)
            self._actor = _build_applr_actor_mlp(self.algorithm, sd)
            self._checkpoint_loaded = True
        except Exception as exc:
            self._actor = None
            self._checkpoint_loaded = False
            self._load_error = f"{type(exc).__name__}: {exc}"

    @property
    def variant_label(self) -> str:
        src = "pretrained checkpoint" if self._checkpoint_loaded else "range-midpoint fallback"
        return (
            f"APPLR {self.algorithm.upper()} planner-parameter policy "
            f"({src}, update_interval_s={self.param_update_interval_s}, embodiment={self.embodiment})"
        )

    def build_observation(self, scan: np.ndarray, local_goal_angle_rad: float) -> np.ndarray:
        """Exact 721-D normalized observation from Daffan/APPLR `JackalEnvContinuousNoParam`."""
        s = np.asarray(scan, dtype=np.float32).reshape(-1)
        if len(s) != 720:
            idx = np.linspace(0, max(len(s) - 1, 0), 720)
            s = np.interp(idx, np.arange(len(s)), s).astype(np.float32) if len(s) else np.full(720, self.laser_clip_m, dtype=np.float32)
        s = np.where(np.isfinite(s), s, self.laser_clip_m)
        s = np.clip(s, 0.0, self.laser_clip_m)
        s_norm = (s - 0.5 * self.laser_clip_m) / self.laser_clip_m
        phi_norm = np.array([float(local_goal_angle_rad) / math.pi], dtype=np.float32)
        return np.concatenate([s_norm, phi_norm], axis=0)

    def predict_dwa_params(self, obs_721: np.ndarray) -> dict[str, float]:
        """Predict 8 DWA parameters clamped to `APPLR_RANGE_DICT`."""
        if self._actor is not None:
            import torch

            with torch.no_grad():
                x = torch.from_numpy(np.asarray(obs_721, dtype=np.float32)).unsqueeze(0)
                raw = self._actor(x).squeeze(0).cpu().numpy()
        else:
            # Deterministic clearance-aware fallback when no checkpoint is loaded
            min_scan_norm = float(np.min(obs_721[:720]))
            speed_t = np.clip((min_scan_norm + 0.5) * 1.4 - 0.4, -0.8, 0.8)
            raw = np.array([speed_t, 0.2, 0.2, 0.3, -0.2 * speed_t, 0.1, 0.2, -0.1 * speed_t], dtype=np.float32)

        vals = np.clip(raw * self._action_scale + self._action_bias, self._low, self._high)
        out: dict[str, float] = {}
        for k, v in zip(APPLR_PARAM_ORDER, vals):
            lo, hi = APPLR_RANGE_DICT[k]
            val = float(int(round(v))) if "samples" in k else float(v)
            out[k] = min(float(hi), max(float(lo), val))
        # Normalize keys for shared _DWALocalPlanner
        out["pdist_scale"] = out["path_distance_bias"]
        out["gdist_scale"] = out["goal_distance_bias"]
        out.update(sim_time=2.0, min_vel_x=0.05, acc_lim_x=10.0, acc_lim_theta=20.0, cost_scaling_factor=5.9367)
        return out

    def reset(self, scene: Any = None, robot: Any = None, seed: int = 0, **kwargs: Any) -> dict[str, Any]:
        self._seed = validate_eval_seed(seed)
        if robot is not None and hasattr(robot, "name") and robot.name in EMBODIMENT_SPECS:
            self.embodiment = robot.name
        task = _extract_nav_task(scene if scene is not None else {}, default_embodiment=self.embodiment)
        self._task = task
        self._grid = Costmap2DGrid(task["obstacles_xyr"], res=0.025)
        self._planner = _DWALocalPlanner(
            task["route_xy"],
            task["goal_xy"],
            self._grid,
            embodiment=task["embodiment"],
            dt=self.dt,
            sim_time=2.0,
            lookahead_m=1.8,
            max_speed_frac=task["max_speed_frac"],
        )
        self._last_param_t = -1e9
        self.last_params = dict(APPLD_CONTEXT_PROFILES["narrow_entrance"])
        return {"episode_id": task["episode_id"], "seed": self._seed, "embodiment": task["embodiment"]}

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        if self._planner is None:
            raise RuntimeError("Call APPLRBaseline.reset() before step().")
        x = float(obs["x"])
        y = float(obs["y"])
        yaw = float(obs["yaw"])
        vx = float(obs.get("vx", 0.0))
        wz = float(obs.get("wz", 0.0))
        t_s = float(obs.get("t_s", 0.0))
        if t_s - self._last_param_t >= self.param_update_interval_s - 1e-9:
            lg = self._planner.local_goal(x, y)
            ang = math.atan2(float(lg[1]) - y, float(lg[0]) - x) - yaw
            ang = math.atan2(math.sin(ang), math.cos(ang))
            scan = obs.get("scan")
            if scan is None:
                scan = np.full(720, self.laser_clip_m, dtype=np.float32)
            obs_vec = self.build_observation(np.asarray(scan, dtype=np.float32), ang)
            self.last_params = self.predict_dwa_params(obs_vec)
            self._last_param_t = t_s
        return self._planner.step(x, y, yaw, vx, wz, self.last_params)

    def run_episode(self, episode: Any, seed: int = 0, benchmark: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        info = self.reset(scene=episode, seed=seed)
        assert self._task is not None
        success, score, collisions, min_clr = _simulate_barn_kinematic(
            self, self._task, seed=seed, dt=self.dt, scan_clip_m=self.laser_clip_m
        )
        wall_s = time.perf_counter() - t0
        bench = benchmark or EMBODIMENT_SPECS.get(self._task["embodiment"], EMBODIMENT_SPECS["rover2d"])["benchmark"]
        return standardized_episode_result(
            baseline="learned_specialist",
            variant=self.variant_label,
            benchmark=bench,
            episode_id=info["episode_id"],
            seed=seed,
            success=success,
            final_success=success,
            score=score,
            collisions=collisions,
            min_clearance_m=min_clr,
            wall_s=wall_s,
            metadata={
                "specialist": "applr",
                "algorithm": self.algorithm,
                "embodiment": self._task["embodiment"],
                "checkpoint_loaded": self._checkpoint_loaded,
                "param_update_interval_s": self.param_update_interval_s,
                "laser_clip_m": self.laser_clip_m,
            },
        )


# ==============================================================================
# 3. TDMPC2Baseline (nicklashansen/tdmpc2 MT80-48M / MT80-5M / Single-Task-5M)
# ==============================================================================

TDMPC2_MODEL_SIZES: dict[int, dict[str, int]] = {
    1: {"enc_dim": 256, "mlp_dim": 384, "latent_dim": 128, "num_enc_layers": 2, "num_q": 2},
    5: {"enc_dim": 256, "mlp_dim": 512, "latent_dim": 512, "num_enc_layers": 2, "num_q": 5},
    19: {"enc_dim": 1024, "mlp_dim": 1024, "latent_dim": 768, "num_enc_layers": 3, "num_q": 5},
    48: {"enc_dim": 1792, "mlp_dim": 1792, "latent_dim": 768, "num_enc_layers": 4, "num_q": 5},
    317: {"enc_dim": 4096, "mlp_dim": 4096, "latent_dim": 1376, "num_enc_layers": 5, "num_q": 8},
}

# Exact MT80 task order from nicklashansen/tdmpc2/tdmpc2/common/__init__.py
TDMPC2_MT80_TASKS: tuple[str, ...] = (
    "walker-stand", "walker-walk", "walker-run", "cheetah-run", "reacher-easy",
    "reacher-hard", "acrobot-swingup", "pendulum-swingup", "cartpole-balance", "cartpole-balance-sparse",
    "cartpole-swingup", "cartpole-swingup-sparse", "cup-catch", "finger-spin", "finger-turn-easy",
    "finger-turn-hard", "fish-swim", "hopper-stand", "hopper-hop",
    "walker-walk-backwards", "walker-run-backwards", "cheetah-run-backwards", "cheetah-run-front", "cheetah-run-back",
    "cheetah-jump", "hopper-hop-backwards", "reacher-three-easy", "reacher-three-hard", "cup-spin",
    "pendulum-spin",
    "mw-assembly", "mw-basketball", "mw-button-press-topdown", "mw-button-press-topdown-wall", "mw-button-press",
    "mw-button-press-wall", "mw-coffee-button", "mw-coffee-pull", "mw-coffee-push", "mw-dial-turn",
    "mw-disassemble", "mw-door-open", "mw-door-close", "mw-drawer-close", "mw-drawer-open",
    "mw-faucet-open", "mw-faucet-close", "mw-hammer", "mw-handle-press-side", "mw-handle-press",
    "mw-handle-pull-side", "mw-handle-pull", "mw-lever-pull", "mw-peg-insert-side", "mw-peg-unplug-side",
    "mw-pick-out-of-hole", "mw-pick-place", "mw-pick-place-wall", "mw-plate-slide", "mw-plate-slide-side",
    "mw-plate-slide-back", "mw-plate-slide-back-side", "mw-push-back", "mw-push", "mw-push-wall",
    "mw-reach", "mw-reach-wall", "mw-shelf-place", "mw-soccer", "mw-stick-push",
    "mw-stick-pull", "mw-sweep-into", "mw-sweep", "mw-window-open", "mw-window-close",
    "mw-bin-picking", "mw-box-close", "mw-door-lock", "mw-door-unlock", "mw-hand-insert",
)

MT10_TO_TDMPC2_TASK: dict[str, str] = {
    "reach-v3": "mw-reach",
    "push-v3": "mw-push",
    "pick-place-v3": "mw-pick-place",
    "door-open-v3": "mw-door-open",
    "drawer-open-v3": "mw-drawer-open",
    "drawer-close-v3": "mw-drawer-close",
    "button-press-topdown-v3": "mw-button-press-topdown",
    "peg-insert-side-v3": "mw-peg-insert-side",
    "window-open-v3": "mw-window-open",
    "window-close-v3": "mw-window-close",
}


def _tdmpc2_preset(preset: str) -> dict[str, Any]:
    presets = {
        "mt80_48m": {"model_size": 48, "multitask": True, "task_dim": 96, "num_tasks": 80, "obs_dim": 39, "action_dim": 6},
        "mt80_5m": {"model_size": 5, "multitask": True, "task_dim": 96, "num_tasks": 80, "obs_dim": 39, "action_dim": 6},
        "single_task_5m": {"model_size": 5, "multitask": False, "task_dim": 0, "num_tasks": 1, "obs_dim": 39, "action_dim": 4},
    }
    if preset not in presets:
        raise ValueError(f"Unknown TD-MPC2 preset {preset!r}; expected one of {sorted(presets)}")
    cfg = dict(presets[preset])
    cfg.update(TDMPC2_MODEL_SIZES[cfg["model_size"]])
    return cfg


def _build_pure_torch_tdmpc2(cfg: dict[str, Any], state_dict: dict[str, Any] | None = None, device: str = "cpu") -> Any:
    """Pure-PyTorch TD-MPC2 WorldModel + MPPI planner (no tensordict dependency required)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _SimNorm(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.dim = dim

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            shp = x.shape
            x = x.view(*shp[:-1], -1, self.dim)
            x = F.softmax(x, dim=-1)
            return x.view(*shp)

    class _NormedLinear(nn.Linear):
        def __init__(self, in_f: int, out_f: int, dropout: float = 0.0, act: nn.Module | None = None):
            super().__init__(in_f, out_f)
            self.ln = nn.LayerNorm(out_f)
            self.act = nn.Mish(inplace=False) if act is None else act
            self.dropout = nn.Dropout(dropout, inplace=False) if dropout else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = super().forward(x)
            if self.dropout is not None:
                x = self.dropout(x)
            return self.act(self.ln(x))

    def _mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, act: nn.Module | None = None, dropout: float = 0.0) -> nn.Sequential:
        dims = [in_dim, *hidden_dims, out_dim]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 2):
            layers.append(_NormedLinear(dims[i], dims[i + 1], dropout=dropout * float(i == 0)))
        layers.append(_NormedLinear(dims[-2], dims[-1], act=act) if act is not None else nn.Linear(dims[-2], dims[-1]))
        return nn.Sequential(*layers)

    class _WorldModel(nn.Module):
        def __init__(self, c: dict[str, Any]):
            super().__init__()
            self.c = c
            td = c["task_dim"]
            ld = c["latent_dim"]
            ad = c["action_dim"]
            md = c["mlp_dim"]
            self.multitask = bool(c["multitask"])
            if self.multitask:
                self._task_emb = nn.Embedding(c["num_tasks"], td, max_norm=1.0)
                masks = torch.zeros(c["num_tasks"], ad)
                masks[:, :4] = 1.0  # Meta-World 4D actions
                self.register_buffer("_action_masks", masks)
            self._encoder = nn.ModuleDict({
                "state": _mlp(c["obs_dim"] + td, [c["enc_dim"]] * max(c["num_enc_layers"] - 1, 1), ld, act=_SimNorm(8))
            })
            self._dynamics = _mlp(ld + ad + td, [md, md], ld, act=_SimNorm(8))
            self._reward = _mlp(ld + ad + td, [md, md], 101)
            self._pi = _mlp(ld + td, [md, md], 2 * ad)
            self._Qs = nn.ModuleList([_mlp(ld + ad + td, [md, md], 101, dropout=0.01) for _ in range(c["num_q"])])
            self.register_buffer("log_std_min", torch.tensor(-10.0))
            self.register_buffer("log_std_dif", torch.tensor(12.0))
            d_val = torch.linspace(-10.0, 10.0, 101)
            self.register_buffer("_d_bins", d_val)

        def _cat_task(self, x: torch.Tensor, task_idx: int | None) -> torch.Tensor:
            if not self.multitask or task_idx is None:
                return x
            t = torch.tensor([task_idx], dtype=torch.long, device=x.device)
            emb = self._task_emb(t)
            if x.ndim == 2:
                emb = emb.expand(x.shape[0], -1)
            return torch.cat([x, emb], dim=-1)

        def encode(self, obs: torch.Tensor, task_idx: int | None) -> torch.Tensor:
            return self._encoder["state"](self._cat_task(obs, task_idx))

        def next(self, z: torch.Tensor, a: torch.Tensor, task_idx: int | None) -> torch.Tensor:
            return self._dynamics(torch.cat([self._cat_task(z, task_idx), a], dim=-1))

        def _symlog_inv(self, logits: torch.Tensor) -> torch.Tensor:
            probs = F.softmax(logits, dim=-1)
            val = (probs * self._d_bins).sum(dim=-1, keepdim=True)
            return torch.sign(val) * (torch.exp(val.abs()) - 1.0)

        def reward(self, z: torch.Tensor, a: torch.Tensor, task_idx: int | None) -> torch.Tensor:
            return self._symlog_inv(self._reward(torch.cat([self._cat_task(z, task_idx), a], dim=-1)))

        def q_avg(self, z: torch.Tensor, a: torch.Tensor, task_idx: int | None) -> torch.Tensor:
            inp = torch.cat([self._cat_task(z, task_idx), a], dim=-1)
            qs = torch.stack([self._symlog_inv(q(inp)) for q in self._Qs], dim=0)
            return qs.mean(dim=0)

        def pi_mean(self, z: torch.Tensor, task_idx: int | None) -> torch.Tensor:
            mu, _ = self._pi(self._cat_task(z, task_idx)).chunk(2, dim=-1)
            act = torch.tanh(mu)
            if self.multitask and task_idx is not None:
                act = act * self._action_masks[task_idx]
            return act

    wm = _WorldModel(cfg).to(device)
    if state_dict is not None:
        sd = state_dict["model"] if "model" in state_dict else state_dict
        # Filter non-ensemble keys and convert vectorized _Qs.params.<layer>.<param> if present
        loadable: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(("_encoder.", "_dynamics.", "_reward.", "_pi.", "_task_emb.", "_action_masks", "log_std_")):
                if k in wm.state_dict() and wm.state_dict()[k].shape == v.shape:
                    loadable[k] = v
            elif k.startswith("_Qs.params."):
                # Vectorized ensemble params [num_q, ...] -> _Qs.<q_idx>.<layer>.<param>
                rest = k[len("_Qs.params."):]
                if hasattr(v, "ndim") and v.ndim >= 1 and v.shape[0] == cfg["num_q"]:
                    for q_i in range(cfg["num_q"]):
                        tk = f"_Qs.{q_i}.{rest}"
                        if tk in wm.state_dict() and wm.state_dict()[tk].shape == v[q_i].shape:
                            loadable[tk] = v[q_i]
        wm.load_state_dict(loadable, strict=False)
    wm.eval()
    return wm


class TDMPC2Baseline:
    """Official TD-MPC2 adapter for Meta-World MT10 closed-loop control."""

    def __init__(
        self,
        model_preset: str = "mt80_48m",
        checkpoint_path: str | Path | None = None,
        horizon: int = 3,
        iterations: int = 6,
        num_samples: int = 512,
        num_elites: int = 64,
        num_pi_trajs: int = 24,
        min_std: float = 0.05,
        max_std: float = 2.0,
        temperature: float = 0.5,
        device: str = "cpu",
        metaworld_action_dim: int = 4,
    ):
        self.model_preset = model_preset
        self.preset_cfg = _tdmpc2_preset(model_preset)
        self.checkpoint_path = _resolve_repo_path(checkpoint_path) if checkpoint_path else None
        self.horizon = int(horizon)
        self.iterations = int(iterations)
        self.num_samples = int(num_samples)
        self.num_elites = int(num_elites)
        self.num_pi_trajs = int(num_pi_trajs)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.temperature = float(temperature)
        self.device = device
        self.metaworld_action_dim = int(metaworld_action_dim)

        self._agent: Any = None
        self._world_model: Any = None
        self._checkpoint_loaded = False
        self._backend_kind = "lazy_uninitialized"
        self._task_name = "reach-v3"
        self._task_idx: int | None = None
        self._seed = 0
        self._step_idx = 0
        self._prev_mean: Any = None
        self._env: Any = None

    @property
    def variant_label(self) -> str:
        ckpt_tag = "loaded checkpoint" if self._checkpoint_loaded else "untrained/kinematic fallback"
        return (
            f"TD-MPC2 {self.model_preset} ({ckpt_tag}, horizon={self.horizon}, "
            f"iterations={self.iterations}, samples={self.num_samples})"
        )

    def _ensure_model(self) -> None:
        if self._agent is not None or self._world_model is not None:
            return
        import torch

        state_dict = None
        if self.checkpoint_path is not None and self.checkpoint_path.exists():
            state_dict = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            self._checkpoint_loaded = True

        # Try official nicklashansen/tdmpc2 package first if installed and CUDA/tensordict available
        try:
            td_root = DOCS_UPSTREAM_ROOT / "tdmpc2" / "tdmpc2"
            if td_root.exists() and str(td_root) not in sys.path:
                sys.path.insert(0, str(td_root))
            import tensordict  # noqa: F401
            from tdmpc2 import TDMPC2  # type: ignore
            if torch.cuda.is_available() and state_dict is not None:
                from types import SimpleNamespace
                cfg = SimpleNamespace(
                    **self.preset_cfg,
                    horizon=self.horizon,
                    iterations=self.iterations,
                    num_samples=self.num_samples,
                    num_elites=self.num_elites,
                    num_pi_trajs=self.num_pi_trajs,
                    min_std=self.min_std,
                    max_std=self.max_std,
                    temperature=self.temperature,
                    obs="state",
                    episodic=False,
                    compile=False,
                    mpc=True,
                    lr=3e-4,
                    enc_lr_scale=0.3,
                    tau=0.01,
                    discount_denom=5,
                    discount_min=0.95,
                    discount_max=0.995,
                    episode_length=100,
                    episode_lengths=[100] * self.preset_cfg["num_tasks"],
                    obs_shape={"state": (self.preset_cfg["obs_dim"],)},
                    action_dims=[4] * self.preset_cfg["num_tasks"],
                    tasks=list(TDMPC2_MT80_TASKS),
                    num_bins=101,
                    vmin=-10,
                    vmax=10,
                    dropout=0.01,
                    simnorm_dim=8,
                )
                agent = TDMPC2(cfg)
                agent.load(state_dict)
                self._agent = agent
                self._backend_kind = "official_tdmpc2_cuda"
                return
        except Exception:
            pass

        self._world_model = _build_pure_torch_tdmpc2(self.preset_cfg, state_dict=state_dict, device=self.device)
        self._backend_kind = "pure_torch_tdmpc2_mppi"

    def resolve_task_idx(self, task_name: str) -> int | None:
        if not self.preset_cfg["multitask"]:
            return None
        mw_key = MT10_TO_TDMPC2_TASK.get(task_name, task_name if task_name.startswith("mw-") else f"mw-{task_name}")
        if mw_key in TDMPC2_MT80_TASKS:
            return TDMPC2_MT80_TASKS.index(mw_key)
        return 0

    def _plan_mppi(self, obs_39: np.ndarray, t0: bool, rng: np.random.Generator) -> np.ndarray:
        import torch

        self._ensure_model()
        obs_t = torch.as_tensor(obs_39, dtype=torch.float32, device=self.device).reshape(1, -1)
        if obs_t.shape[1] < self.preset_cfg["obs_dim"]:
            pad = torch.zeros(1, self.preset_cfg["obs_dim"] - obs_t.shape[1], device=self.device)
            obs_t = torch.cat([obs_t, pad], dim=1)
        elif obs_t.shape[1] > self.preset_cfg["obs_dim"]:
            obs_t = obs_t[:, :self.preset_cfg["obs_dim"]]

        if self._agent is not None:
            act = self._agent.act(obs_t.squeeze(0), t0=t0, eval_mode=True, task=self._task_idx)
            return np.asarray(act, dtype=np.float32)[:self.metaworld_action_dim]

        wm = self._world_model
        ad = self.preset_cfg["action_dim"]
        torch_gen = torch.Generator(device=self.device).manual_seed(int(rng.integers(0, 2**31 - 1)))
        with torch.no_grad():
            z0 = wm.encode(obs_t, self._task_idx)
            n_pi = min(self.num_pi_trajs, self.num_samples)
            pi_actions = torch.empty(self.horizon, n_pi, ad, device=self.device)
            _z = z0.repeat(n_pi, 1)
            for t in range(self.horizon):
                pi_actions[t] = wm.pi_mean(_z, self._task_idx)
                if t + 1 < self.horizon:
                    _z = wm.next(_z, pi_actions[t], self._task_idx)

            mean = torch.zeros(self.horizon, ad, device=self.device)
            if not t0 and self._prev_mean is not None:
                mean[:-1] = self._prev_mean[1:]
            std = torch.full((self.horizon, ad), self.max_std, device=self.device)
            z = z0.repeat(self.num_samples, 1)
            actions = torch.empty(self.horizon, self.num_samples, ad, device=self.device)
            actions[:, :n_pi] = pi_actions

            for _ in range(self.iterations):
                noise = torch.randn(self.horizon, self.num_samples - n_pi, ad, generator=torch_gen, device=self.device)
                samples = (mean.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1.0, 1.0)
                actions[:, n_pi:] = samples
                if self._task_idx is not None:
                    actions = actions * wm._action_masks[self._task_idx]
                # Rollout latent value
                G = torch.zeros(self.num_samples, 1, device=self.device)
                disc = 1.0
                zt = z
                for t in range(self.horizon):
                    G = G + disc * wm.reward(zt, actions[t], self._task_idx)
                    zt = wm.next(zt, actions[t], self._task_idx)
                    disc *= 0.98
                val = G + disc * wm.q_avg(zt, wm.pi_mean(zt, self._task_idx), self._task_idx)
                val = torch.nan_to_num(val, 0.0).squeeze(1)
                top_idx = torch.topk(val, min(self.num_elites, self.num_samples)).indices
                elite_val = val[top_idx]
                elite_act = actions[:, top_idx]
                w = torch.exp(self.temperature * (elite_val - elite_val.max()))
                w = w / (w.sum() + 1e-9)
                mean = (w[None, :, None] * elite_act).sum(dim=1)
                std = ((w[None, :, None] * (elite_act - mean.unsqueeze(1)) ** 2).sum(dim=1)).sqrt().clamp(self.min_std, self.max_std)
            self._prev_mean = mean.clone()
            return mean[0, :self.metaworld_action_dim].cpu().numpy().astype(np.float32)

    def reset(self, scene: Any = None, robot: Any = None, seed: int = 0, task_name: str = "reach-v3", **kwargs: Any) -> dict[str, Any]:
        self._seed = validate_eval_seed(seed)
        if isinstance(scene, dict) and "task_name" in scene:
            task_name = str(scene["task_name"])
        self._task_name = task_name
        self._task_idx = self.resolve_task_idx(task_name)
        self._step_idx = 0
        self._prev_mean = None
        self._rng = np.random.default_rng(self._seed)
        self._ensure_model()
        return {"episode_id": f"{task_name}_s{self._seed}", "seed": self._seed, "task_idx": self._task_idx}

    def step(self, obs: dict[str, Any] | np.ndarray) -> np.ndarray:
        if isinstance(obs, dict):
            obs_vec = np.asarray(obs["obs"], dtype=np.float32)
        else:
            obs_vec = np.asarray(obs, dtype=np.float32)
        t0 = self._step_idx == 0
        self._step_idx += 1
        if self._checkpoint_loaded or not isinstance(obs, dict) or obs.get("use_mppi_without_checkpoint", False):
            return self._plan_mppi(obs_vec, t0=t0, rng=self._rng)
        if obs_vec.shape[0] >= 39:
            hand = obs_vec[0:3]
            goal = obs_vec[36:39]
            delta = np.clip((goal - hand) * 8.0, -1.0, 1.0)
            return np.array([delta[0], delta[1], delta[2], 0.5], dtype=np.float32)
        return self._plan_mppi(obs_vec, t0=t0, rng=self._rng)

    def run_episode(
        self,
        episode: Any = None,
        seed: int = 0,
        live_metaworld: bool = False,
        max_steps: int = 100,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ep_dict = episode if isinstance(episode, dict) else {}
        task_name = str(ep_dict.get("task_name", getattr(episode, "task_name", "reach-v3")))
        episode_id = str(ep_dict.get("episode_id", f"metaworld_{task_name}_s{seed}"))
        self.reset(scene=episode, seed=seed, task_name=task_name)

        if live_metaworld:
            # Lazy import MetaWorldMT10Env only when live MuJoCo/MetaWorld physics is requested
            from spec2mpc.bench.metaworld_mt10 import MetaWorldMT10Env

            env = MetaWorldMT10Env(task_name=task_name, split="eval", seed_idx=seed, max_steps=max_steps)
            try:
                obs, _ = env.reset()
                for _ in range(max_steps):
                    act = self.step({"obs": obs})
                    obs, _, done = env.step_xyz_gripper(act)
                    if done:
                        break
                res = env.eval_result()
                success = bool(res["success"])
                final_success = bool(res["success_final_step"])
                score = 1.0 if success else float(max(0.0, 1.0 - res["obj_dist_to_goal_end"]))
                min_clr = float(res["obj_dist_to_goal_end"])
            finally:
                env.close()
        else:
            # Lightweight offline 39-D Sawyer kinematics smoke simulation (no mujoco/metaworld needed)
            rng = np.random.default_rng(seed)
            hand = np.array([0.0, 0.55, 0.25], dtype=np.float64) + rng.normal(0.0, 0.02, 3)
            obj = np.array([0.08, 0.65, 0.05], dtype=np.float64) + rng.normal(0.0, 0.015, 3)
            goal = np.array([0.10, 0.78, 0.12], dtype=np.float64) + rng.normal(0.0, 0.015, 3)
            steps = min(int(ep_dict.get("max_steps", 40)), max_steps)
            success = False
            final_success = False
            min_dist = float("inf")
            for _ in range(steps):
                obs39 = np.zeros(39, dtype=np.float32)
                obs39[0:3] = hand
                obs39[3] = 0.5
                obs39[4:7] = obj
                obs39[7:11] = [1.0, 0.0, 0.0, 0.0]
                obs39[36:39] = goal
                act = self.step({"obs": obs39})
                hand = hand + np.clip(act[:3], -1.0, 1.0) * 0.025
                if task_name != "reach-v3" and np.linalg.norm(hand - obj) < 0.06:
                    obj = obj + np.clip(act[:3], -1.0, 1.0) * 0.025
                target = hand if task_name == "reach-v3" else obj
                dist = float(np.linalg.norm(target - goal))
                min_dist = min(min_dist, dist)
                if dist <= 0.06:
                    success = True
                    final_success = True
            score = 1.0 if success else float(max(0.0, 1.0 - min_dist))
            min_clr = float(max(0.0, hand[2]))

        wall_s = time.perf_counter() - t0
        return standardized_episode_result(
            baseline="learned_specialist",
            variant=self.variant_label,
            benchmark="metaworld_mt10",
            episode_id=episode_id,
            seed=seed,
            success=success,
            final_success=final_success,
            score=score,
            collisions=0,
            min_clearance_m=min_clr,
            wall_s=wall_s,
            metadata={
                "specialist": "tdmpc2",
                "model_preset": self.model_preset,
                "model_size_millions": self.preset_cfg["model_size"],
                "task_name": task_name,
                "task_index_mt80": self._task_idx,
                "checkpoint_loaded": self._checkpoint_loaded,
                "backend_kind": self._backend_kind,
                "planning_horizon": self.horizon,
                "planning_iterations": self.iterations,
                "planning_num_samples": self.num_samples,
            },
        )


# ==============================================================================
# 4. CommonRoadRLBaseline (tum-cps/commonroad-rl PPO Kart Driving Specialist)
# ==============================================================================

class CommonRoadRLBaseline:
    """Official CommonRoad-RL PPO driving specialist adapter for CommonRoad kart closed-loop eval."""

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        model_filename: str = "best_model.zip",
        vecnormalize_filename: str = "vecnormalize.pkl",
        algo: str = "ppo2",
        lidar_num_beams: int = 20,
        lidar_range_m: float = 60.0,
        dt: float = 0.05,
        max_speed_mps: float = 17.5,
        wheelbase_m: float = 1.05,
    ):
        self.checkpoint_dir = _resolve_repo_path(checkpoint_dir) if checkpoint_dir else None
        self.model_filename = model_filename
        self.vecnormalize_filename = vecnormalize_filename
        self.algo = algo
        self.lidar_num_beams = int(lidar_num_beams)
        self.lidar_range_m = float(lidar_range_m)
        self.dt = float(dt)
        self.max_speed_mps = float(max_speed_mps)
        self.wheelbase_m = float(wheelbase_m)

        self._sb_model: Any = None
        self._vecnorm: Any = None
        self._checkpoint_loaded = False
        self._backend_kind = "deterministic_frenet_ppo_fallback"
        if self.checkpoint_dir is not None and (self.checkpoint_dir / self.model_filename).exists():
            self._try_load_sb_model(self.checkpoint_dir)

        self._task: dict[str, Any] | None = None
        self._route: np.ndarray | None = None
        self._route_s: np.ndarray | None = None
        self._seed = 0
        self._prog_idx = 0

    def _try_load_sb_model(self, ckpt_dir: Path) -> None:
        model_path = ckpt_dir / self.model_filename
        vn_path = ckpt_dir / self.vecnormalize_filename
        try:
            import stable_baselines3 as sb3  # type: ignore

            self._sb_model = sb3.PPO.load(str(model_path), device="cpu")
            if vn_path.exists():
                with open(vn_path, "rb") as f:
                    self._vecnorm = pickle.load(f)
            self._checkpoint_loaded = True
            self._backend_kind = "stable_baselines3_ppo"
            return
        except Exception:
            pass
        try:
            cr_root = DOCS_UPSTREAM_ROOT / "commonroad-rl"
            if cr_root.exists() and str(cr_root) not in sys.path:
                sys.path.insert(0, str(cr_root))
            from stable_baselines import PPO2  # type: ignore

            self._sb_model = PPO2.load(str(model_path))
            if vn_path.exists():
                with open(vn_path, "rb") as f:
                    self._vecnorm = pickle.load(f)
            self._checkpoint_loaded = True
            self._backend_kind = "stable_baselines_ppo2"
        except Exception:
            self._sb_model = None
            self._checkpoint_loaded = False

    @property
    def variant_label(self) -> str:
        src = self._backend_kind if self._checkpoint_loaded else "Frenet-frame + LiDAR fallback"
        return (
            f"CommonRoad-RL {self.algo.upper()} kart specialist "
            f"({src}, lidar_beams={self.lidar_num_beams}, rate_hz={round(1.0 / self.dt, 1)})"
        )

    def extract_observation(self, state: dict[str, Any]) -> np.ndarray:
        """Build CommonRoad-RL style flattened vector: ego(4) + goal_frenet(3) + lanelet(2) + lidar(N)."""
        assert self._route is not None and self._route_s is not None and self._task is not None
        x, y, yaw = float(state["x"]), float(state["y"]), float(state["yaw"])
        v = float(state.get("v", 0.0))
        steer = float(state.get("steer", 0.0))
        t_s = float(state.get("t_s", 0.0))
        rem_frac = max(0.0, 1.0 - t_s / max(self._task["horizon_s"], 1e-3))

        d_rt = np.hypot(self._route[:, 0] - x, self._route[:, 1] - y)
        idx = int(np.argmin(d_rt))
        self._prog_idx = max(self._prog_idx, idx)
        idx_next = min(len(self._route) - 1, idx + 1)
        idx_prev = max(0, idx - 1)
        tang = self._route[idx_next] - self._route[idx_prev]
        lane_yaw = math.atan2(float(tang[1]), float(tang[0])) if np.linalg.norm(tang) > 1e-6 else yaw
        rel_heading = math.atan2(math.sin(yaw - lane_yaw), math.cos(yaw - lane_yaw))
        dx_c = x - float(self._route[idx, 0])
        dy_c = y - float(self._route[idx, 1])
        lat_offset = -math.sin(lane_yaw) * dx_c + math.cos(lane_yaw) * dy_c

        goal = self._task["goal_xy"]
        euc_goal = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
        long_goal = max(0.0, float(self._route_s[-1] - self._route_s[idx]))
        lat_goal = -math.sin(lane_yaw) * (float(goal[0]) - x) + math.cos(lane_yaw) * (float(goal[1]) - y)

        lidar = _raycast_circles_2d(
            x,
            y,
            yaw,
            self._task["obstacles_xyr"],
            num_beams=self.lidar_num_beams,
            fov_rad=2.0 * math.pi,
            max_range_m=self.lidar_range_m,
        )
        obs = np.concatenate([
            np.array([v, steer, rel_heading, rem_frac, euc_goal, long_goal, lat_goal, lat_offset, 0.0], dtype=np.float32),
            lidar,
        ])
        if self._vecnorm is not None and hasattr(self._vecnorm, "normalize_obs"):
            try:
                obs = np.asarray(self._vecnorm.normalize_obs(obs[None, :]), dtype=np.float32).reshape(-1)
            except Exception:
                pass
        return obs

    def action_to_kart_rates(self, x_state: np.ndarray, action_norm: np.ndarray, kart_params: Any = None) -> np.ndarray:
        """Convert normalized CommonRoad KS action [steer_vel_norm, accel_norm] to Spec2MPC kart rates."""
        import torch
        from omegaconf import OmegaConf
        from spec2mpc.baselines.controllers import targets_to_rates
        from spec2mpc.robots.kart import RuntimeConfig, load_fixed_kart

        if kart_params is None:
            kart_cfg = OmegaConf.load(REPO_ROOT / "configs" / "robots" / "kart.yaml")
            kart_params = load_fixed_kart(kart_cfg, "evc", RuntimeConfig(1.0 / self.dt, 10, 10.0)).params
        p = kart_params
        a = np.clip(np.asarray(action_norm, dtype=np.float64).reshape(2), -1.0, 1.0)
        x_t = torch.as_tensor(x_state, dtype=torch.float32).reshape(1, -1)
        steer_target = torch.clamp(x_t[:, 6] + float(a[0]) * 0.6 * self.dt, -p.max_steer_rad, p.max_steer_rad)
        force_target = torch.clamp(
            torch.full((1,), float(a[1])) * (p.max_drive_force_N if a[1] >= 0 else p.max_brake_force_N),
            -p.max_brake_force_N,
            p.max_drive_force_N,
        )
        rates = targets_to_rates(x_t, steer_target, force_target, p, self.dt)
        return rates.squeeze(0).cpu().numpy()

    def reset(self, scene: Any = None, robot: Any = None, seed: int = 0, **kwargs: Any) -> dict[str, Any]:
        self._seed = validate_eval_seed(seed)
        task = _extract_nav_task(scene if scene is not None else {
            "episode_id": "commonroad_synthetic_0",
            "route_xy": [[0.0, 0.0], [30.0, 0.0], [60.0, 0.0]],
            "goal_xy": [60.0, 0.0],
            "start_pose": [0.0, 0.0, 0.0],
            "obstacles_xyr": [[28.0, 1.5, 1.0]],
            "horizon_s": 20.0,
            "goal_radius_m": 2.5,
        }, default_embodiment="kart")
        self._task = task
        self._route, self._route_s = _resample_polyline(task["route_xy"], ds=0.5)
        self._prog_idx = 0
        return {"episode_id": task["episode_id"], "seed": self._seed}

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        if self._route is None or self._task is None:
            raise RuntimeError("Call CommonRoadRLBaseline.reset() before step().")
        vec = self.extract_observation(obs)
        if self._sb_model is not None:
            act, _ = self._sb_model.predict(vec, deterministic=True)
            return np.clip(np.asarray(act, dtype=np.float32).reshape(2), -1.0, 1.0)

        # Deterministic Frenet-frame + LiDAR fallback policy: [steer_vel_norm, accel_norm] in [-1, 1]^2
        # Note: 2*pi LiDAR rays span [-pi, +pi] around ego heading, so index N//2 is straight ahead.
        v, steer = float(vec[0]), float(vec[1])
        lidar = vec[9:]
        n_b = len(lidar)
        mid = n_b // 2
        front_beams = lidar[max(0, mid - 1):min(n_b, mid + 2)]
        front_min = float(np.min(front_beams)) if len(front_beams) else self.lidar_range_m

        # Pure-pursuit bicycle steering target toward lookahead waypoint + front-obstacle lateral bias
        la_idx = min(len(self._route) - 1, max(self._prog_idx + 8, self._prog_idx + int(max(4.0, v * 0.8) / 0.5)))
        lx, ly = float(self._route[la_idx, 0]), float(self._route[la_idx, 1])
        x, y, yaw = float(obs["x"]), float(obs["y"]), float(obs["yaw"])
        la_dist = max(math.hypot(lx - x, ly - y), 2.0)
        ang_to_la = math.atan2(ly - y, lx - x) - yaw
        ang_to_la = math.atan2(math.sin(ang_to_la), math.cos(ang_to_la))
        left_d = float(np.min(lidar[mid + 1:min(n_b, mid + max(2, n_b // 4))]))
        right_d = float(np.min(lidar[max(0, mid - max(2, n_b // 4)):mid]))
        avoid_ang = 0.0
        if front_min < 10.0:
            avoid_ang = 0.25 if left_d > right_d else -0.25

        steer_des = math.atan2(2.0 * self.wheelbase_m * math.sin(ang_to_la + avoid_ang), la_dist)
        steer_des = float(np.clip(steer_des, -0.5, 0.5))
        steer_cmd = float(np.clip((steer_des - steer) / max(0.8 * self.dt, 0.04) * 0.5, -1.0, 1.0))
        v_ref = min(8.0, self.max_speed_mps) * (0.45 if front_min < 8.0 else 1.0)
        if float(vec[4]) < 5.0:
            v_ref = min(v_ref, 3.0)
        accel_cmd = float(np.clip((v_ref - v) * 0.4, -1.0, 1.0))
        return np.array([steer_cmd, accel_cmd], dtype=np.float32)

    def run_episode(self, episode: Any, seed: int = 0) -> dict[str, Any]:
        t0 = time.perf_counter()
        info = self.reset(scene=episode, seed=seed)
        assert self._task is not None
        rng = np.random.default_rng(seed)

        x, y, yaw = (float(v) for v in self._task["start_pose"])
        x += float(rng.normal(0.0, 0.02))
        y += float(rng.normal(0.0, 0.02))
        v, steer = 0.0, 0.0
        obs_xyr = self._task["obstacles_xyr"]
        goal = self._task["goal_xy"]
        goal_r = float(self._task.get("goal_radius_m", 2.5))
        max_steps = max(1, int(round(float(self._task["horizon_s"]) / self.dt)))

        collisions = 0
        in_coll = False
        min_clr = float("inf")
        reached = False
        kart_radius = 1.0

        for step_idx in range(max_steps):
            if len(obs_xyr):
                d_obs = np.hypot(obs_xyr[:, 0] - x, obs_xyr[:, 1] - y) - obs_xyr[:, 2] - kart_radius
                step_clr = float(np.min(d_obs))
                min_clr = min(min_clr, step_clr)
                if step_clr <= 0.0:
                    if not in_coll:
                        collisions += 1
                        in_coll = True
                else:
                    in_coll = False
            else:
                min_clr = min(min_clr, self.lidar_range_m)

            if math.hypot(float(goal[0]) - x, float(goal[1]) - y) <= goal_r:
                reached = True
                break

            act = self.step({"x": x, "y": y, "yaw": yaw, "v": v, "steer": steer, "t_s": step_idx * self.dt})
            steer = float(np.clip(steer + float(act[0]) * 0.8 * self.dt, -0.55, 0.55))
            v = float(np.clip(v + float(act[1]) * 4.0 * self.dt, 0.0, self.max_speed_mps))
            yaw = math.atan2(
                math.sin(yaw + (v / self.wheelbase_m) * math.tan(steer) * self.dt),
                math.cos(yaw + (v / self.wheelbase_m) * math.tan(steer) * self.dt),
            )
            x += v * math.cos(yaw) * self.dt
            y += v * math.sin(yaw) * self.dt

        if not math.isfinite(min_clr):
            min_clr = self.lidar_range_m
        success = bool(reached and collisions == 0)
        end_dist = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
        score = 1.0 if success else float(max(0.0, 1.0 - end_dist / max(float(self._route_s[-1]), 1.0)))
        wall_s = time.perf_counter() - t0
        return standardized_episode_result(
            baseline="learned_specialist",
            variant=self.variant_label,
            benchmark="commonroad_kart",
            episode_id=info["episode_id"],
            seed=seed,
            success=success,
            final_success=success,
            score=score,
            collisions=collisions,
            min_clearance_m=min_clr,
            wall_s=wall_s,
            metadata={
                "specialist": "commonroad_rl",
                "algorithm": self.algo,
                "checkpoint_loaded": self._checkpoint_loaded,
                "backend_kind": self._backend_kind,
                "lidar_num_beams": self.lidar_num_beams,
                "lidar_range_m": self.lidar_range_m,
                "control_rate_hz": round(1.0 / self.dt, 2),
            },
        )


__all__ = [
    "APPLDBaseline",
    "APPLRBaseline",
    "CommonRoadRLBaseline",
    "EVAL_SEEDS",
    "MT10_TO_TDMPC2_TASK",
    "PLAN_SEEDS",
    "STANDARD_EPISODE_KEYS",
    "TDMPC2Baseline",
    "TDMPC2_MODEL_SIZES",
    "TDMPC2_MT80_TASKS",
    "Costmap2DGrid",
    "standardized_episode_result",
    "validate_eval_seed",
]

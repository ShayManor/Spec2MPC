"""Unified, zero-leakage classical specialist baselines for Spec2MPC v2.

Provides six self-contained classical planners grounded in literature and audited
upstream repositories, with lazy imports of optional simulation/ROS packages
(mujoco, metaworld, commonroad_rp, commonroad_dc) so offline Mac .venv tests pass:

1. BARNTunedDWABaseline: Team-Robo ICRA BARN tuned DWA & APPLD context-adaptive DWA,
   generalized for rover2d, omni base, and Spot quadruped, plus nav_v2 bridge.
2. Nav2MPPIBaseline: ROS 2 Nav2 MPPIController (The-Barn-Challenge-Ros2 nav2.yaml),
   supporting official (0.5 m/s) and fast (1.8 m/s) variants across rover2d/omni/spot.
3. CommonRoadReactivePlannerBaseline: Werling Frenet Quintic/Quartic lattice +
   pycrcc OBB collision checking + causal ObstacleTracker + KartTracker, with exact
   pure-NumPy Frenet & SAT OBB fallback when commonroad_rp/commonroad_dc are absent.
4. IDMMOBILBaseline: Treiber (2000) IDM + Kesting (2007) MOBIL multi-lane controller.
5. MoveItStyleArmBaseline: Staged geometric / damped-least-squares IK / RRT-Connect
   arm planner + quintic JTC interpolation + bridge to spec2mpc.baselines.moveit_v2.
6. MetaWorldScriptedClassicalBaseline: Lazy metaworld.policies scripted OSC wrapper
   for Meta-World MT10 with deterministic pure-NumPy scripted OSC fallback.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
PLAN_SEEDS: tuple[int, ...] = (100, 101)
CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "v2" / "baselines" / "classical_specialists.yaml"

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

MT10_TASKS: tuple[str, ...] = (
    "reach-v3",
    "push-v3",
    "pick-place-v3",
    "door-open-v3",
    "drawer-open-v3",
    "drawer-close-v3",
    "button-press-topdown-v3",
    "peg-insert-side-v3",
    "window-open-v3",
    "window-close-v3",
)


def load_classical_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the classical specialists YAML configuration."""
    return yaml.safe_load(Path(path or CFG_PATH).read_text())


def make_episode_dict(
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
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Construct a standardized episode result dictionary."""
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
        "api_cost_usd": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "metadata": dict(metadata),
    }


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _point_in_poly(xy: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(xy[0]), float(xy[1])
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    denom = np.where(y1 == y0, 1e-12, y1 - y0)
    c = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / denom + x0)
    return bool(np.sum(c) % 2)


def _resample_polyline(pts: np.ndarray, ds: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pts, dtype=np.float64)[:, :2]
    if len(pts) == 0:
        raise ValueError("Route polyline must have at least one point")
    if len(pts) == 1:
        return pts.astype(np.float32), np.array([0.0], dtype=np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    pts = pts[keep]
    if len(pts) < 2:
        return pts.astype(np.float32), np.array([0.0], dtype=np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return pts.astype(np.float32), s.astype(np.float32)
    q = np.r_[np.arange(0.0, s[-1], ds), s[-1]]
    out = np.c_[np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])]
    return out.astype(np.float32), q.astype(np.float32)


def _resample_path_with_yaw(pts: np.ndarray, ds: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


# ---------------------------------------------------------------------------
# 1. Robot Footprint Profiles & 2D Costmap Distance Field (BARN / Nav2 / Spot)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobotFootprintProfile:
    """Physical footprint and velocity limits for 2D/legged navigation robots."""

    name: str
    half_length_m: float
    half_width_m: float
    circle_offsets_x_m: tuple[float, ...]
    circle_radius_m: float
    max_forward_velocity_mps: float
    min_forward_velocity_mps: float
    max_reverse_velocity_mps: float
    max_lateral_velocity_mps: float
    max_yaw_rate_radps: float
    holonomic: bool
    min_clearance_floor_m: float


def get_robot_profile(robot_or_name: Any = "rover2d", cfg: dict[str, Any] | None = None) -> RobotFootprintProfile:
    """Resolve robot profile from name ('rover2d', 'omni', 'spot') or RobotSpec."""
    cfg = cfg or load_classical_config()
    robots_cfg = cfg["robots"]
    if isinstance(robot_or_name, str):
        key = robot_or_name.lower()
        if key not in robots_cfg:
            raise ValueError(f"Unknown navigation robot profile {robot_or_name!r}; expected one of {sorted(robots_cfg)}")
        r = robots_cfg[key]
        return RobotFootprintProfile(
            name=key,
            half_length_m=float(r["half_length_m"]),
            half_width_m=float(r["half_width_m"]),
            circle_offsets_x_m=tuple(float(v) for v in r["circle_offsets_x_m"]),
            circle_radius_m=float(r["circle_radius_m"]),
            max_forward_velocity_mps=float(r["max_forward_velocity_mps"]),
            min_forward_velocity_mps=float(r["min_forward_velocity_mps"]),
            max_reverse_velocity_mps=float(r["max_reverse_velocity_mps"]),
            max_lateral_velocity_mps=float(r["max_lateral_velocity_mps"]),
            max_yaw_rate_radps=float(r["max_yaw_rate_radps"]),
            holonomic=bool(r["holonomic"]),
            min_clearance_floor_m=float(r["min_clearance_floor_m"]),
        )
    # RobotSpec duck-typed extraction
    name = str(getattr(robot_or_name, "name", "rover2d")).lower()
    if name in robots_cfg:
        prof = get_robot_profile(name, cfg)
    else:
        prof = get_robot_profile("omni" if getattr(robot_or_name, "family", "") == "mobile_base" else "rover2d", cfg)
    floors = getattr(robot_or_name, "floors", {}) or {}
    max_frac = float(floors.get("max_speed_frac", 1.0))
    clr_floor = float(floors.get("min_clearance_m", prof.min_clearance_floor_m))
    return RobotFootprintProfile(
        name=name,
        half_length_m=prof.half_length_m,
        half_width_m=prof.half_width_m,
        circle_offsets_x_m=prof.circle_offsets_x_m,
        circle_radius_m=prof.circle_radius_m,
        max_forward_velocity_mps=prof.max_forward_velocity_mps * max_frac,
        min_forward_velocity_mps=prof.min_forward_velocity_mps,
        max_reverse_velocity_mps=prof.max_reverse_velocity_mps * max_frac,
        max_lateral_velocity_mps=prof.max_lateral_velocity_mps * max_frac,
        max_yaw_rate_radps=prof.max_yaw_rate_radps,
        holonomic=prof.holonomic,
        min_clearance_floor_m=clr_floor,
    )


class Costmap2DGrid:
    """Fast O(1) Euclidean distance field to cylinder and oriented-box obstacles."""

    def __init__(
        self,
        obs_xy: np.ndarray | None = None,
        res: float = 0.025,
        cyl_radius_m: float = 0.075,
        box_obstacles: list[tuple[float, float, float, float, float]] | None = None,
        fp_offsets_x: tuple[float, ...] = (-0.1667, 0.0, 0.1667),
        fp_radius_m: float = 0.21667,
        half_width_m: float = 0.20,
    ):
        self.res = float(res)
        self.cyl_radius_m = float(cyl_radius_m)
        self.fp_offsets_x = np.asarray(fp_offsets_x, dtype=np.float32)
        self.fp_radius_m = float(fp_radius_m)
        self.half_width_m = float(half_width_m)

        obs_arr = np.zeros((0, 2), dtype=np.float64) if obs_xy is None else np.asarray(obs_xy, dtype=np.float64).reshape(-1, 2)
        boxes = list(box_obstacles or [])
        if len(obs_arr) == 0 and not boxes:
            self.x0, self.y0 = -10.0, -5.0
            self.nx, self.ny = 10, 10
            self.dist_grid = np.full((10, 10), 5.0, dtype=np.float32)
            return

        xs_all, ys_all = [], []
        if len(obs_arr) > 0:
            xs_all.append(obs_arr[:, 0])
            ys_all.append(obs_arr[:, 1])
        for cx, cy, hl, hw, _ in boxes:
            pad = max(hl, hw)
            xs_all.append(np.array([cx - pad, cx + pad]))
            ys_all.append(np.array([cy - pad, cy + pad]))
        x_cat = np.concatenate(xs_all)
        y_cat = np.concatenate(ys_all)

        self.x0 = float(np.min(x_cat) - 3.0)
        self.y0 = float(np.min(y_cat) - 3.0)
        x1 = float(np.max(x_cat) + 3.0)
        y1 = float(np.max(y_cat) + 3.0)
        self.nx = int(math.ceil((x1 - self.x0) / self.res)) + 1
        self.ny = int(math.ceil((y1 - self.y0) / self.res)) + 1
        xs = self.x0 + np.arange(self.nx, dtype=np.float64) * self.res
        ys = self.y0 + np.arange(self.ny, dtype=np.float64) * self.res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        dist = np.full((self.nx, self.ny), 50.0, dtype=np.float64)
        if len(obs_arr) > 0:
            from scipy.spatial import cKDTree

            tree = cKDTree(obs_arr)
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            d, _ = tree.query(pts, workers=1)
            dist = np.minimum(dist, d.reshape(self.nx, self.ny) - self.cyl_radius_m)

        for cx, cy, hl, hw, yaw in boxes:
            c, s = math.cos(yaw), math.sin(yaw)
            dx = gx - cx
            dy = gy - cy
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            qx = np.abs(lx) - hl
            qy = np.abs(ly) - hw
            outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
            inside = np.minimum(np.maximum(qx, qy), 0.0)
            dist = np.minimum(dist, outside + inside)

        self.dist_grid = dist.astype(np.float32)

    def footprint_clearance(
        self,
        px: np.ndarray,
        py: np.ndarray,
        yaw: np.ndarray,
        offsets_x: np.ndarray | None = None,
        fp_radius_m: float | None = None,
    ) -> np.ndarray:
        """Minimum surface clearance from multi-circle footprint to nearest obstacle."""
        offs = self.fp_offsets_x if offsets_x is None else np.asarray(offsets_x, dtype=np.float32)
        rad = np.float32(self.fp_radius_m if fp_radius_m is None else fp_radius_m)
        inv_r = np.float32(1.0 / self.res)
        x0, y0 = np.float32(self.x0), np.float32(self.y0)
        nx1, ny1 = self.nx - 1, self.ny - 1
        c = np.cos(yaw)
        s = np.sin(yaw)
        out = None
        for ox in offs:
            cx = px + ox * c
            cy = py + ox * s
            ix = np.clip(((cx - x0) * inv_r).astype(np.int32), 0, nx1)
            iy = np.clip(((cy - y0) * inv_r).astype(np.int32), 0, ny1)
            d = self.dist_grid[ix, iy] - rad
            out = d if out is None else np.minimum(out, d)
        return out

    def point_clearance(self, x: float, y: float) -> float:
        ix = int(np.clip((x - self.x0) / self.res, 0, self.nx - 1))
        iy = int(np.clip((y - self.y0) / self.res, 0, self.ny - 1))
        return float(self.dist_grid[ix, iy]) - self.half_width_m


def _extract_nav_scene_inputs(
    scene: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float, float, float]]]:
    """Extract (route_xy, goal_xy, cyl_obs_xy, box_obstacles) from a Spec2MPC Scene."""
    route_e = next((e for e in scene.entities if e.id == "route" or e.kind == "path"), None)
    goal_e = next((e for e in scene.entities if e.id in ("goal", "finish") or e.kind == "region"), None)
    base_e = next((e for e in scene.entities if e.id == "base"), None)
    if goal_e is None:
        raise ValueError("Navigation scene must contain a 'goal' or 'region' entity")
    goal_xy = np.asarray(goal_e.pose[:2], dtype=np.float64)
    if route_e is not None and route_e.points is not None and len(route_e.points) >= 2:
        route_xy = np.asarray(route_e.points, dtype=np.float64)[:, :2]
    elif base_e is not None:
        route_xy = np.vstack([np.asarray(base_e.pose[:2], dtype=np.float64), goal_xy])
    else:
        route_xy = np.vstack([np.zeros(2), goal_xy])

    cyl_obs = []
    box_obs = []
    for e in scene.entities:
        if e.kind not in ("object", "fixture") or e.id in ("floor", "world"):
            continue
        if e.id.startswith("obstacles:"):
            cyl_obs.append(np.asarray(e.pose[:2], dtype=np.float64))
        elif e.extent is not None:
            yaw = _quat_yaw(np.asarray(e.pose[3:], dtype=np.float64))
            box_obs.append((float(e.pose[0]), float(e.pose[1]), float(e.extent[0]), float(e.extent[1]), yaw))
    obs_xy = np.asarray(cyl_obs, dtype=np.float64).reshape(-1, 2) if cyl_obs else np.zeros((0, 2), dtype=np.float64)
    return route_xy, goal_xy, obs_xy, box_obs


def _build_nav2_bridge_spec(
    scene: Any,
    profile: RobotFootprintProfile,
    goal_type: str = "go_to",
    robot_spec: Any = None,
) -> dict[str, Any]:
    """Build ROS 2 Nav2 bridge payload reusing spec2mpc.baselines.nav_v2 helpers."""
    from spec2mpc.baselines import nav_v2

    nav_cfg = nav_v2.load_cfg()
    base_e = next((e for e in scene.entities if e.id == "base"), None)
    start_xy = np.asarray(base_e.pose[:2], dtype=np.float64) if base_e is not None else np.zeros(2)
    start_yaw = _quat_yaw(np.asarray(base_e.pose[3:], dtype=np.float64)) if base_e is not None else 0.0
    spacing = float(nav_v2.fam_value(nav_cfg["waypoint_spacing_m"], robot_spec)) if robot_spec is not None else 1.0
    legs = nav_v2.goal_legs(goal_type, scene, start_xy, spacing)

    boxes = []
    for e in scene.entities:
        if e.kind in ("object", "fixture") and e.id not in ("floor", "world") and e.extent is not None:
            yaw = _quat_yaw(np.asarray(e.pose[3:], dtype=np.float64))
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            boxes.append((np.asarray([e.pose[:3]], np.float64), R[None], np.asarray([e.extent[:3]], np.float64)))

    res = 0.05
    goals_xy = np.array([g[:2] for leg in legs for g in leg] + [list(start_xy)], dtype=np.float64)
    mmap = nav_v2.static_map(boxes, goals_xy, res, float(nav_cfg["map_margin_m"]))
    ranges = nav_v2.scan(boxes, np.array([start_xy[0], start_xy[1], start_yaw]), int(nav_cfg["scan_beams"]),
                         float(nav_cfg["scan_range_default_m"]), res)
    footprint = [
        [profile.half_length_m, profile.half_width_m],
        [-profile.half_length_m, profile.half_width_m],
        [-profile.half_length_m, -profile.half_width_m],
        [profile.half_length_m, -profile.half_width_m],
    ]
    lim = {
        "vx_max": profile.max_forward_velocity_mps,
        "vx_min": profile.max_reverse_velocity_mps,
        "vy_max": profile.max_lateral_velocity_mps,
        "wz_max": profile.max_yaw_rate_radps,
    }
    motion_model = "Omni" if profile.holonomic else "DiffDrive"
    params = nav_v2.nav2_params(lim, motion_model, footprint)
    return {"legs": legs, "static_map": mmap, "scan_ranges": ranges, "nav2_params": params}


def _simulate_2d_nav(
    controller: Any,
    route_xy: np.ndarray,
    goal_xy: np.ndarray,
    grid: Costmap2DGrid,
    profile: RobotFootprintProfile,
    *,
    seed: int = 0,
    max_steps: int = 400,
    dt: float = 0.05,
    goal_tol_m: float = 0.65,
) -> dict[str, Any]:
    """Deterministic closed-loop kinematic/dynamic 2D rollout for offline verification."""
    rng = np.random.default_rng(seed)
    start_xy = np.asarray(route_xy[0], dtype=np.float64)
    d0 = np.asarray(route_xy[min(1, len(route_xy) - 1)], dtype=np.float64) - start_xy
    yaw = math.atan2(float(d0[1]), float(d0[0])) if np.linalg.norm(d0) > 1e-6 else 0.0
    # Slight deterministic initial pose perturbation per seed (bounded by 0.02 m, 0.03 rad)
    x = float(start_xy[0] + rng.uniform(-0.02, 0.02))
    y = float(start_xy[1] + rng.uniform(-0.02, 0.02))
    yaw = _wrap_angle(yaw + float(rng.uniform(-0.03, 0.03)))
    vx, vy, wz = 0.0, 0.0, 0.0

    min_clr = float("inf")
    collisions = 0
    reached_step: int | None = None
    start_dist = max(float(math.hypot(goal_xy[0] - x, goal_xy[1] - y)), 1e-6)

    for step_idx in range(max_steps):
        clr = float(
            grid.footprint_clearance(
                np.array([x], dtype=np.float32),
                np.array([y], dtype=np.float32),
                np.array([yaw], dtype=np.float32),
                profile.circle_offsets_x_m,
                profile.circle_radius_m,
            )[0]
        )
        min_clr = min(min_clr, clr)
        if clr <= 0.0:
            collisions += 1

        dist_goal = math.hypot(float(goal_xy[0]) - x, float(goal_xy[1]) - y)
        if dist_goal <= goal_tol_m:
            if reached_step is None:
                reached_step = step_idx
            break

        cmd = controller.step((x, y, yaw, vx, vy, wz))
        vx = float(np.clip(cmd[0], profile.max_reverse_velocity_mps, profile.max_forward_velocity_mps))
        vy = float(np.clip(cmd[1], -profile.max_lateral_velocity_mps, profile.max_lateral_velocity_mps)) if profile.holonomic else 0.0
        wz = float(np.clip(cmd[2], -profile.max_yaw_rate_radps, profile.max_yaw_rate_radps))

        c, s = math.cos(yaw), math.sin(yaw)
        x += (c * vx - s * vy) * dt
        y += (s * vx + c * vy) * dt
        yaw = _wrap_angle(yaw + wz * dt)

    end_dist = math.hypot(float(goal_xy[0]) - x, float(goal_xy[1]) - y)
    final_success = end_dist <= goal_tol_m
    success = bool(final_success and collisions == 0)
    if success:
        time_efficiency = max(0.0, 1.0 - float(reached_step or max_steps) / float(max_steps))
        score = 0.7 + 0.3 * time_efficiency
    else:
        progress = float(np.clip(1.0 - end_dist / start_dist, 0.0, 1.0))
        score = 0.5 * progress if collisions == 0 else 0.1 * progress
    return {
        "success": success,
        "final_success": final_success,
        "score": float(score),
        "collisions": collisions,
        "min_clearance_m": min_clr if math.isfinite(min_clr) else None,
        "end_goal_distance_m": float(end_dist),
        "steps": int(reached_step + 1 if reached_step is not None else max_steps),
    }


def _parse_nav_obs(obs_or_scene: Any) -> tuple[float, float, float, float, float, float]:
    """Parse (x, y, yaw, vx, vy, wz) from tuple, dict, or Scene."""
    if isinstance(obs_or_scene, (tuple, list, np.ndarray)):
        arr = np.asarray(obs_or_scene, dtype=np.float64).ravel()
        if len(arr) == 5:
            return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), 0.0, float(arr[4])
        if len(arr) >= 6:
            return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4]), float(arr[5])
        if len(arr) == 3:
            return float(arr[0]), float(arr[1]), float(arr[2]), 0.0, 0.0, 0.0
    if isinstance(obs_or_scene, dict):
        return (
            float(obs_or_scene["x"]),
            float(obs_or_scene["y"]),
            float(obs_or_scene["yaw"]),
            float(obs_or_scene.get("vx", 0.0)),
            float(obs_or_scene.get("vy", 0.0)),
            float(obs_or_scene.get("wz", 0.0)),
        )
    base = obs_or_scene.get("base")
    yaw = _quat_yaw(np.asarray(base.pose[3:], dtype=np.float64))
    return float(base.pose[0]), float(base.pose[1]), yaw, 0.0, 0.0, 0.0


class BARNTunedDWABaseline:
    """Official ICRA BARN Tuned DWA (Team-Robo) & APPLD, generalized for rover2d/omni/spot."""

    def __init__(
        self,
        robot_name: str | Any = "rover2d",
        mode: str = "dwa_tuned",
        cfg: dict[str, Any] | None = None,
    ):
        if mode not in ("dwa_tuned", "appld"):
            raise ValueError(f"mode must be 'dwa_tuned' or 'appld', got {mode!r}")
        self.cfg = cfg or load_classical_config()
        self.dwa_cfg = self.cfg["barn_tuned_dwa"]
        self.profile = get_robot_profile(robot_name, self.cfg)
        self.mode = mode
        self.dt = 1.0 / float(self.dwa_cfg["control_rate_hz"])
        self.route: np.ndarray | None = None
        self.route_s: np.ndarray | None = None
        self.goal: np.ndarray | None = None
        self.grid: Costmap2DGrid | None = None
        self.prog_idx = 0

    def reset(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        route_xy: np.ndarray | None = None,
        goal_xy: np.ndarray | None = None,
        obs_xy: np.ndarray | None = None,
        box_obstacles: list[tuple[float, float, float, float, float]] | None = None,
        robot: Any = None,
    ) -> None:
        del seed
        if robot is not None:
            self.profile = get_robot_profile(robot, self.cfg)
        if scene_or_env is not None and hasattr(scene_or_env, "entities"):
            r_xy, g_xy, o_xy, b_obs = _extract_nav_scene_inputs(scene_or_env)
            route_xy = r_xy if route_xy is None else route_xy
            goal_xy = g_xy if goal_xy is None else goal_xy
            obs_xy = o_xy if obs_xy is None else obs_xy
            box_obstacles = b_obs if box_obstacles is None else box_obstacles
        if route_xy is None or goal_xy is None:
            route_xy, goal_xy, obs_xy, box_obstacles = _default_barn_scene_arrays(obs_xy, box_obstacles)
        self.route, self.route_s = _resample_polyline(route_xy, ds=0.10)
        self.goal = np.asarray(goal_xy, dtype=np.float32)
        self.grid = Costmap2DGrid(
            obs_xy=obs_xy,
            res=float(self.dwa_cfg["costmap_resolution_m"]),
            box_obstacles=box_obstacles,
            fp_offsets_x=self.profile.circle_offsets_x_m,
            fp_radius_m=self.profile.circle_radius_m,
            half_width_m=self.profile.half_width_m,
        )
        self.prog_idx = 0

    def _get_params(self, x: float, y: float) -> dict[str, float]:
        max_vx = min(1.8, self.profile.max_forward_velocity_mps)
        min_vx = min(float(self.profile.min_forward_velocity_mps), max_vx * 0.5)
        if self.profile.holonomic:
            min_vx = max(self.profile.max_reverse_velocity_mps, -max_vx)
        max_wz = min(1.57, self.profile.max_yaw_rate_radps) if self.profile.name == "rover2d" else self.profile.max_yaw_rate_radps

        if self.mode == "dwa_tuned":
            return {
                "sim_time": float(self.dwa_cfg["sim_time_s"]),
                "max_vel_x": max_vx,
                "min_vel_x": max(0.1, min_vx) if not self.profile.holonomic else 0.05,
                "max_vel_theta": max_wz,
                "acc_lim_x": float(self.dwa_cfg["max_linear_accel_mps2"]),
                "acc_lim_theta": float(self.dwa_cfg["max_angular_accel_radps2"]),
                "vx_samples": int(self.dwa_cfg["vx_samples"]),
                "vy_samples": int(self.dwa_cfg["vy_samples"]),
                "vtheta_samples": int(self.dwa_cfg["vtheta_samples"]),
                "occdist_scale": float(self.dwa_cfg["obstacle_cost_weight"]),
                "pdist_scale": float(self.dwa_cfg["path_distance_weight"]),
                "gdist_scale": float(self.dwa_cfg["goal_distance_weight"]),
                "inflation_radius": float(self.dwa_cfg["inflation_radius_m"]),
                "cost_scaling_factor": float(self.dwa_cfg["cost_scaling_factor"]),
                "lookahead_m": float(self.dwa_cfg["lookahead_m"]),
            }
        # APPLD context-switched DWA profiles
        assert self.grid is not None and self.route is not None
        min_d = self.grid.point_clearance(x, y)
        i0 = self.prog_idx
        i1 = min(len(self.route) - 1, i0 + 8)
        i2 = min(len(self.route) - 1, i0 + 16)
        v1 = self.route[i1] - self.route[i0]
        v2 = self.route[i2] - self.route[i1]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        ang = math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / max(n1 * n2, 1e-6)))) if (n1 > 0.1 and n2 > 0.1) else 0.0

        if min_d > 0.8:
            p = dict(max_vel_x=min(1.8, max_vx), max_vel_theta=min(1.70, max_wz), vx_samples=10, vtheta_samples=47,
                     occdist_scale=0.08, pdist_scale=0.71, gdist_scale=0.35)
        elif ang > 1.2:
            p = dict(max_vel_x=min(0.45, max_vx), max_vel_theta=min(1.02, max_wz), vx_samples=12, vtheta_samples=31,
                     occdist_scale=0.82, pdist_scale=0.88, gdist_scale=0.43)
        elif min_d < 0.25:
            p = dict(max_vel_x=min(0.22, max_vx), max_vel_theta=min(0.87, max_wz), vx_samples=10, vtheta_samples=31,
                     occdist_scale=0.30, pdist_scale=0.36, gdist_scale=0.71)
        elif ang > 0.5:
            p = dict(max_vel_x=min(0.26, max_vx), max_vel_theta=min(2.0, max_wz), vx_samples=10, vtheta_samples=45,
                     occdist_scale=0.57, pdist_scale=0.76, gdist_scale=0.94)
        else:
            p = dict(max_vel_x=min(0.72, max_vx), max_vel_theta=min(0.73, max_wz), vx_samples=10, vtheta_samples=45,
                     occdist_scale=0.62, pdist_scale=1.00, gdist_scale=0.32)
        p.update(sim_time=2.0, min_vel_x=0.05, acc_lim_x=10.0, acc_lim_theta=20.0,
                 vy_samples=int(self.dwa_cfg["vy_samples"]),
                 inflation_radius=0.30, cost_scaling_factor=5.9367, lookahead_m=1.8)
        return p

    def step(self, obs_or_scene: Any) -> np.ndarray:
        if self.route is None or self.route_s is None or self.goal is None or self.grid is None:
            raise RuntimeError("BARNTunedDWABaseline.reset() must be called before step()")
        x, y, yaw, vx, vy, wz = _parse_nav_obs(obs_or_scene)
        del vy
        win_end = min(len(self.route), self.prog_idx + 40)
        d_rt = np.hypot(self.route[self.prog_idx:win_end, 0] - x, self.route[self.prog_idx:win_end, 1] - y)
        self.prog_idx += int(np.argmin(d_rt))

        stop_tol = float(self.dwa_cfg["goal_stop_tolerance_m"])
        if math.hypot(float(self.goal[0]) - x, float(self.goal[1]) - y) < stop_tol:
            return np.zeros(3, dtype=np.float64)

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

        vs = np.linspace(v_lo, v_hi, int(p["vx_samples"]), dtype=np.float32)
        ws = np.linspace(w_lo, w_hi, int(p["vtheta_samples"]), dtype=np.float32)
        if self.profile.holonomic and self.profile.max_lateral_velocity_mps > 0.0:
            vy_lim = min(0.6, self.profile.max_lateral_velocity_mps)
            vys = np.linspace(-vy_lim, vy_lim, int(p["vy_samples"]), dtype=np.float32)
            V, Vy, W = np.meshgrid(vs, vys, ws, indexing="ij")
            V, Vy, W = V.ravel(), Vy.ravel(), W.ravel()
        else:
            V, W = np.meshgrid(vs, ws, indexing="ij")
            V, W = V.ravel(), W.ravel()
            Vy = np.zeros_like(V)

        # Escape / turn-in-place candidates matching _ref_barn_baselines.py
        V = np.r_[V, np.zeros(11, dtype=np.float32), np.full(11, -0.35, dtype=np.float32)]
        Vy = np.r_[Vy, np.zeros(22, dtype=np.float32)]
        W = np.r_[
            W,
            np.linspace(-p["max_vel_theta"], p["max_vel_theta"], 11, dtype=np.float32),
            np.linspace(-1.0, 1.0, 11, dtype=np.float32),
        ]

        dt_sim = np.float32(self.dwa_cfg["sim_step_s"])
        n_steps = max(4, int(round(p["sim_time"] / float(dt_sim))))
        ts = (np.arange(1, n_steps + 1, dtype=np.float32) * dt_sim)[None, :]
        yaws = np.float32(yaw) + W[:, None] * ts
        if self.profile.holonomic:
            px = np.float32(x) + np.cumsum((V[:, None] * np.cos(yaws) - Vy[:, None] * np.sin(yaws)) * dt_sim, axis=1)
            py = np.float32(y) + np.cumsum((V[:, None] * np.sin(yaws) + Vy[:, None] * np.cos(yaws)) * dt_sim, axis=1)
        else:
            w_small = np.abs(W) < 1e-4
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
            px, py, yaws, self.profile.circle_offsets_x_m, self.profile.circle_radius_m
        )
        min_cl = np.min(cl, axis=1)
        lethal_thr = np.float32(max(float(self.dwa_cfg["lethal_clearance_m"]), self.profile.min_clearance_floor_m * 0.125))
        lethal = min_cl <= lethal_thr

        infl_r = np.float32(p["inflation_radius"])
        csf = np.float32(p["cost_scaling_factor"])
        occ_step = np.where(
            cl <= infl_r,
            np.float32(252.0) * np.exp(-csf * np.maximum(cl, np.float32(0.0))),
            np.float32(0.0),
        )
        occ_cost = np.max(occ_step, axis=1)
        if self.mode == "appld":
            occ_cost = occ_cost / np.float32(252.0)

        end_x, end_y = px[:, -1], py[:, -1]
        gdist = np.hypot(end_x - lg[0], end_y - lg[1])
        pdist = np.min(
            np.hypot(end_x[:, None] - rt_sub[None, :, 0], end_y[:, None] - rt_sub[None, :, 1]),
            axis=1,
        )
        rev_pen = (
            np.where(V < 0.0, np.float32(2.5), np.float32(0.0))
            + np.where(V == 0.0, np.float32(0.8), np.float32(0.0))
            + np.float32(0.25) * np.abs(Vy)
        )
        total = (
            np.float32(p["occdist_scale"]) * occ_cost
            + np.float32(p["pdist_scale"]) * pdist
            + np.float32(p["gdist_scale"]) * gdist
            + rev_pen
        )
        total = np.where(lethal, np.float32(np.inf), total)

        best = int(np.argmax(min_cl)) if np.all(np.isinf(total)) else int(np.argmin(total))
        return np.array([float(V[best]), float(Vy[best]), float(W[best])], dtype=np.float64)

    def to_nav2_bridge_spec(self, scene: Any, goal_type: str = "go_to", robot_spec: Any = None) -> dict[str, Any]:
        """Bridge scene & robot footprint into spec2mpc.baselines.nav_v2 parameter format."""
        return _build_nav2_bridge_spec(scene, self.profile, goal_type=goal_type, robot_spec=robot_spec)

    def run_episode(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        episode_id: str = "barn_synthetic_0",
        benchmark: str = "barn",
        max_steps: int = 400,
        dt: float = 0.05,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.reset(scene_or_env, seed=seed)
        assert self.route is not None and self.goal is not None and self.grid is not None
        sim = _simulate_2d_nav(self, self.route, self.goal, self.grid, self.profile, seed=seed, max_steps=max_steps, dt=dt)
        wall_s = time.perf_counter() - t0
        return make_episode_dict(
            baseline="barn_tuned_dwa",
            variant=f"{self.mode}_{self.profile.name}",
            benchmark=benchmark,
            episode_id=episode_id,
            seed=seed,
            success=sim["success"],
            final_success=sim["final_success"],
            score=sim["score"],
            collisions=sim["collisions"],
            min_clearance_m=sim["min_clearance_m"],
            wall_s=wall_s,
            metadata={
                "controller_description": (
                    f"Team-Robo ICRA BARN {self.mode} on {self.profile.name} "
                    f"(max forward velocity {self.profile.max_forward_velocity_mps:.2f} m/s, "
                    f"max yaw rate {self.profile.max_yaw_rate_radps:.2f} rad/s, "
                    f"simulation horizon {float(self.dwa_cfg['sim_time_s']):.2f} s, "
                    f"inflation radius {float(self.dwa_cfg['inflation_radius_m']):.2f} m)"
                ),
                "robot_name": self.profile.name,
                "holonomic": self.profile.holonomic,
                "max_forward_velocity_mps": self.profile.max_forward_velocity_mps,
                "max_lateral_velocity_mps": self.profile.max_lateral_velocity_mps,
                "max_yaw_rate_radps": self.profile.max_yaw_rate_radps,
                "footprint_circle_radius_m": self.profile.circle_radius_m,
                "simulation_horizon_s": float(self.dwa_cfg["sim_time_s"]),
                "end_goal_distance_m": sim["end_goal_distance_m"],
                "steps_executed": sim["steps"],
            },
        )

    def run_5_seeds(self, scene_or_env: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.run_episode(scene_or_env, seed=s, **kwargs) for s in EVAL_SEEDS]


class Nav2MPPIBaseline:
    """Official ROS 2 Nav2 MPPI Controller (Saadmaghani BARN nav2.yaml), generalized for rover2d/omni/spot."""

    def __init__(
        self,
        robot_name: str | Any = "rover2d",
        variant: str = "official",
        cfg: dict[str, Any] | None = None,
        batch_size: int | None = None,
    ):
        if variant not in ("official", "fast"):
            raise ValueError(f"variant must be 'official' or 'fast', got {variant!r}")
        self.cfg = cfg or load_classical_config()
        self.mppi_cfg = self.cfg["nav2_mppi"]
        self.profile = get_robot_profile(robot_name, self.cfg)
        self.variant = variant
        self.T = int(self.mppi_cfg["time_steps"])
        self.model_dt = np.float32(self.mppi_cfg["model_dt_s"])
        self.B = int(batch_size or self.mppi_cfg["batch_size"])
        self.temp = np.float32(self.mppi_cfg["temperature"])
        self.gamma = np.float32(self.mppi_cfg["control_reg_gamma"])

        req_vx = float(
            self.mppi_cfg["official_max_forward_velocity_mps"]
            if variant == "official"
            else self.mppi_cfg["fast_max_forward_velocity_mps"]
        )
        self.vx_max = np.float32(min(req_vx, self.profile.max_forward_velocity_mps))
        self.vx_min = np.float32(max(float(self.mppi_cfg["min_forward_velocity_mps"]), self.profile.max_reverse_velocity_mps))
        self.vy_max = np.float32(self.profile.max_lateral_velocity_mps if self.profile.holonomic else 0.0)
        self.wz_max = np.float32(min(float(self.mppi_cfg["max_yaw_rate_radps"]), self.profile.max_yaw_rate_radps))
        self.vx_std = np.float32(
            self.mppi_cfg["vx_noise_std_low_mps"] if float(self.vx_max) <= 0.6 else self.mppi_cfg["vx_noise_std_high_mps"]
        )
        self.vy_std = np.float32(self.mppi_cfg["vy_noise_std_mps"] if self.profile.holonomic else 0.0)
        self.wz_std = np.float32(self.mppi_cfg["wz_noise_std_radps"])

        self.rng = np.random.default_rng(0)
        self.U = np.zeros((self.T, 3), dtype=np.float32)
        self.route: np.ndarray | None = None
        self.route_s: np.ndarray | None = None
        self.goal: np.ndarray | None = None
        self.grid: Costmap2DGrid | None = None
        self.prog_idx = 0

    def reset(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        route_xy: np.ndarray | None = None,
        goal_xy: np.ndarray | None = None,
        obs_xy: np.ndarray | None = None,
        box_obstacles: list[tuple[float, float, float, float, float]] | None = None,
        robot: Any = None,
    ) -> None:
        if robot is not None:
            self.profile = get_robot_profile(robot, self.cfg)
        if scene_or_env is not None and hasattr(scene_or_env, "entities"):
            r_xy, g_xy, o_xy, b_obs = _extract_nav_scene_inputs(scene_or_env)
            route_xy = r_xy if route_xy is None else route_xy
            goal_xy = g_xy if goal_xy is None else goal_xy
            obs_xy = o_xy if obs_xy is None else obs_xy
            box_obstacles = b_obs if box_obstacles is None else box_obstacles
        if route_xy is None or goal_xy is None:
            route_xy, goal_xy, obs_xy, box_obstacles = _default_barn_scene_arrays(obs_xy, box_obstacles)
        self.route, self.route_s = _resample_polyline(route_xy, ds=0.10)
        self.goal = np.asarray(goal_xy, dtype=np.float32)
        self.grid = Costmap2DGrid(
            obs_xy=obs_xy,
            res=float(self.mppi_cfg["costmap_resolution_m"]),
            box_obstacles=box_obstacles,
            fp_offsets_x=self.profile.circle_offsets_x_m,
            fp_radius_m=self.profile.circle_radius_m,
            half_width_m=self.profile.half_width_m,
        )
        self.rng = np.random.default_rng(int(seed))
        self.U = np.zeros((self.T, 3), dtype=np.float32)
        self.prog_idx = 0

    def step(self, obs_or_scene: Any) -> np.ndarray:
        if self.route is None or self.route_s is None or self.goal is None or self.grid is None:
            raise RuntimeError("Nav2MPPIBaseline.reset() must be called before step()")
        x, y, yaw, _, _, _ = _parse_nav_obs(obs_or_scene)
        win_end = min(len(self.route), self.prog_idx + 40)
        d_rt = np.hypot(self.route[self.prog_idx:win_end, 0] - x, self.route[self.prog_idx:win_end, 1] - y)
        self.prog_idx += int(np.argmin(d_rt))

        d_goal = math.hypot(float(self.goal[0]) - x, float(self.goal[1]) - y)
        if d_goal < float(self.mppi_cfg["goal_stop_tolerance_m"]):
            return np.zeros(3, dtype=np.float64)

        self.U[:-1] = self.U[1:]
        self.U[-1] = self.U[-2]

        n0 = self.rng.normal(0.0, float(self.vx_std), (self.B, self.T)).astype(np.float32)
        n2 = self.rng.normal(0.0, float(self.wz_std), (self.B, self.T)).astype(np.float32)
        n0[0] = 0.0
        n2[0] = 0.0
        V = np.clip(self.U[None, :, 0] + n0, self.vx_min, self.vx_max)
        W = np.clip(self.U[None, :, 2] + n2, -self.wz_max, self.wz_max)

        if self.profile.holonomic and float(self.vy_max) > 0.0:
            n1 = self.rng.normal(0.0, float(self.vy_std), (self.B, self.T)).astype(np.float32)
            n1[0] = 0.0
            Vy = np.clip(self.U[None, :, 1] + n1, -self.vy_max, self.vy_max)
        else:
            Vy = np.zeros_like(V)

        dt = self.model_dt
        yaws = np.float32(yaw) + np.cumsum(W * dt, axis=1)
        px = np.float32(x) + np.cumsum((V * np.cos(yaws) - Vy * np.sin(yaws)) * dt, axis=1)
        py = np.float32(y) + np.cumsum((V * np.sin(yaws) + Vy * np.cos(yaws)) * dt, axis=1)

        # 1. CostCritic
        cl = self.grid.footprint_clearance(
            px[:, ::2], py[:, ::2], yaws[:, ::2], self.profile.circle_offsets_x_m, self.profile.circle_radius_m
        )
        coll_any = np.any(cl <= np.float32(0.025), axis=1)
        infl_r = np.float32(self.mppi_cfg["inflation_radius_m"])
        csf = np.float32(self.mppi_cfg["cost_scaling_factor"])
        infl = np.where(cl <= infl_r, np.exp(-csf * np.maximum(cl, np.float32(0.0))), np.float32(0.0))
        c_cost = np.float32(self.mppi_cfg["cost_critic_weight"]) * np.mean(infl, axis=1) + np.where(
            coll_any, np.float32(self.mppi_cfg["collision_cost"]), np.float32(0.0)
        )

        s_end = float(self.route_s[self.prog_idx]) + max(2.2, float(self.vx_max) * self.T * float(dt) + 0.5)
        hi_idx = min(len(self.route), int(np.searchsorted(self.route_s, s_end)) + 1)
        rt_sub = self.route[self.prog_idx:max(self.prog_idx + 2, hi_idx)]

        # 2. PathAlignCritic
        px_a, py_a = px[:, ::4], py[:, ::4]
        d_align = np.min(
            np.hypot(px_a[:, :, None] - rt_sub[None, None, :, 0], py_a[:, :, None] - rt_sub[None, None, :, 1]),
            axis=2,
        )
        c_align = np.float32(self.mppi_cfg["path_align_critic_weight"]) * np.mean(d_align, axis=1)

        # 3. PathFollowCritic
        tgt = self.route[min(len(self.route) - 1, hi_idx - 1)]
        c_follow = np.float32(self.mppi_cfg["path_follow_critic_weight"]) * np.hypot(px[:, -1] - tgt[0], py[:, -1] - tgt[1])

        # 4. PathAngleCritic
        la = self.route[min(len(self.route) - 1, self.prog_idx + 12)]
        ang_des = np.arctan2(la[1] - py[:, -1], la[0] - px[:, -1])
        ang_err = np.abs(np.arctan2(np.sin(yaws[:, -1] - ang_des), np.cos(yaws[:, -1] - ang_des)))
        c_angle = np.float32(self.mppi_cfg["path_angle_critic_weight"]) * ang_err

        # 5. GoalCritic
        c_goal = (
            np.float32(self.mppi_cfg["goal_critic_weight"])
            * np.hypot(px[:, -1] - self.goal[0], py[:, -1] - self.goal[1])
            if d_goal < 1.8
            else np.float32(0.0)
        )

        # 6. PreferForwardCritic
        c_fwd = np.float32(self.mppi_cfg["prefer_forward_critic_weight"]) * np.mean(np.maximum(-V, np.float32(0.0)), axis=1)

        # 7. MPPI control regularization
        c_ctrl = self.gamma * np.sum(
            (self.U[None, :, 0] * V) / (self.vx_std**2) + (self.U[None, :, 2] * W) / (self.wz_std**2),
            axis=1,
        )
        if self.profile.holonomic and float(self.vy_std) > 1e-6:
            c_ctrl = c_ctrl + self.gamma * np.sum((self.U[None, :, 1] * Vy) / (self.vy_std**2), axis=1)

        J = c_cost + c_align + c_follow + c_angle + c_goal + c_fwd + c_ctrl
        J_min = float(np.min(J))
        w = np.exp(-np.clip((J - J_min) / self.temp, 0.0, 60.0))
        w /= max(float(np.sum(w)), 1e-12)

        self.U[:, 0] = np.clip(np.sum(w[:, None] * V, axis=0), self.vx_min, self.vx_max)
        self.U[:, 1] = np.clip(np.sum(w[:, None] * Vy, axis=0), -self.vy_max, self.vy_max) if self.profile.holonomic else 0.0
        self.U[:, 2] = np.clip(np.sum(w[:, None] * W, axis=0), -self.wz_max, self.wz_max)
        return np.array([float(self.U[0, 0]), float(self.U[0, 1]), float(self.U[0, 2])], dtype=np.float64)

    def to_nav2_bridge_spec(self, scene: Any, goal_type: str = "go_to", robot_spec: Any = None) -> dict[str, Any]:
        """Bridge scene & robot footprint into spec2mpc.baselines.nav_v2 parameter format."""
        return _build_nav2_bridge_spec(scene, self.profile, goal_type=goal_type, robot_spec=robot_spec)

    def run_episode(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        episode_id: str = "barn_mppi_synthetic_0",
        benchmark: str = "barn",
        max_steps: int = 400,
        dt: float = 0.05,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.reset(scene_or_env, seed=seed)
        assert self.route is not None and self.goal is not None and self.grid is not None
        sim = _simulate_2d_nav(self, self.route, self.goal, self.grid, self.profile, seed=seed, max_steps=max_steps, dt=dt)
        wall_s = time.perf_counter() - t0
        return make_episode_dict(
            baseline="nav2_mppi",
            variant=f"{self.variant}_{self.profile.name}",
            benchmark=benchmark,
            episode_id=episode_id,
            seed=seed,
            success=sim["success"],
            final_success=sim["final_success"],
            score=sim["score"],
            collisions=sim["collisions"],
            min_clearance_m=sim["min_clearance_m"],
            wall_s=wall_s,
            metadata={
                "controller_description": (
                    f"ROS 2 Nav2 MPPI ({self.variant} velocity profile) on {self.profile.name} "
                    f"(max forward velocity {float(self.vx_max):.2f} m/s, batch size {self.B}, "
                    f"horizon steps {self.T}, temperature {float(self.temp):.2f})"
                ),
                "robot_name": self.profile.name,
                "holonomic": self.profile.holonomic,
                "max_forward_velocity_mps": float(self.vx_max),
                "max_lateral_velocity_mps": float(self.vy_max),
                "max_yaw_rate_radps": float(self.wz_max),
                "mppi_batch_size": self.B,
                "mppi_horizon_steps": self.T,
                "mppi_temperature": float(self.temp),
                "end_goal_distance_m": sim["end_goal_distance_m"],
                "steps_executed": sim["steps"],
            },
        )

    def run_5_seeds(self, scene_or_env: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.run_episode(scene_or_env, seed=s, **kwargs) for s in EVAL_SEEDS]


def _default_barn_scene_arrays(
    obs_xy: np.ndarray | None = None,
    box_obstacles: list[tuple[float, float, float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float, float, float]]]:
    """Synthetic slalom BARN corridor used when run_episode is called without an external scene."""
    route_xy = np.array([[0.0, 0.0], [2.5, 0.45], [5.0, -0.45], [7.5, 0.2], [9.5, 0.0]], dtype=np.float64)
    goal_xy = np.array([9.5, 0.0], dtype=np.float64)
    if obs_xy is None:
        obs_xy = np.array(
            [[2.2, -0.55], [2.8, 1.35], [4.7, 0.55], [5.3, -1.35], [7.2, -0.75], [7.8, 1.15]],
            dtype=np.float64,
        )
    return route_xy, goal_xy, obs_xy, list(box_obstacles or [])


# ---------------------------------------------------------------------------
# 2. CommonRoad Reactive Planner & IDM+MOBIL (with Pure-NumPy Fallbacks)
# ---------------------------------------------------------------------------


class NumpyQuinticTrajectory:
    """Exact pure-NumPy 5th-order boundary-value polynomial matching commonroad_rp.QuinticTrajectory."""

    def __init__(self, tau_0: float = 0.0, delta_tau: float = 1.0, x_0: np.ndarray | None = None, x_d: np.ndarray | None = None):
        self.tau_0 = float(tau_0)
        self.delta_tau = float(delta_tau)
        x0 = np.zeros(3) if x_0 is None else np.asarray(x_0, dtype=np.float64)
        xd = np.zeros(3) if x_d is None else np.asarray(x_d, dtype=np.float64)
        t = self.delta_tau
        t2 = t * t
        t3 = t2 * t
        t4 = t2 * t2
        t5 = t4 * t
        A = np.array([[t3, t4, t5], [3.0 * t2, 4.0 * t3, 5.0 * t4], [6.0 * t, 12.0 * t2, 20.0 * t3]], dtype=np.float64)
        b = np.array(
            [
                xd[0] - (x0[0] + x0[1] * t + 0.5 * x0[2] * t2),
                xd[1] - (x0[1] + x0[2] * t),
                xd[2] - x0[2],
            ],
            dtype=np.float64,
        )
        c345 = np.linalg.solve(A, b)
        self.coeffs = np.array([x0[0], x0[1], 0.5 * x0[2], c345[0], c345[1], c345[2]], dtype=np.float64)

    def calc_position(self, tau, tau2, tau3, tau4, tau5):
        c = self.coeffs
        return c[0] + c[1] * tau + c[2] * tau2 + c[3] * tau3 + c[4] * tau4 + c[5] * tau5

    def calc_velocity(self, tau, tau2, tau3, tau4):
        c = self.coeffs
        return c[1] + 2.0 * c[2] * tau + 3.0 * c[3] * tau2 + 4.0 * c[4] * tau3 + 5.0 * c[5] * tau4

    def calc_acceleration(self, tau, tau2, tau3):
        c = self.coeffs
        return 2.0 * c[2] + 6.0 * c[3] * tau + 12.0 * c[4] * tau2 + 20.0 * c[5] * tau3


class NumpyQuarticTrajectory:
    """Exact pure-NumPy 4th-order velocity-keeping polynomial matching commonroad_rp.QuarticTrajectory."""

    def __init__(self, tau_0: float = 0.0, delta_tau: float = 1.0, x_0: np.ndarray | None = None, x_d: np.ndarray | None = None):
        self.tau_0 = float(tau_0)
        self.delta_tau = float(delta_tau)
        x0 = np.zeros(3) if x_0 is None else np.asarray(x_0, dtype=np.float64)
        xd = np.zeros(2) if x_d is None else np.asarray(x_d, dtype=np.float64)
        t = self.delta_tau
        t2 = t * t
        t3 = t2 * t
        A = np.array([[3.0 * t2, 4.0 * t3], [6.0 * t, 12.0 * t2]], dtype=np.float64)
        b = np.array([xd[0] - x0[1] - x0[2] * t, xd[1] - x0[2]], dtype=np.float64)
        c34 = np.linalg.solve(A, b)
        self.coeffs = np.array([x0[0], x0[1], 0.5 * x0[2], c34[0], c34[1], 0.0], dtype=np.float64)

    def calc_position(self, tau, tau2, tau3, tau4, tau5):
        del tau5
        c = self.coeffs
        return c[0] + c[1] * tau + c[2] * tau2 + c[3] * tau3 + c[4] * tau4

    def calc_velocity(self, tau, tau2, tau3, tau4):
        del tau4
        c = self.coeffs
        return c[1] + 2.0 * c[2] * tau + 3.0 * c[3] * tau2 + 4.0 * c[4] * tau3

    def calc_acceleration(self, tau, tau2, tau3):
        del tau3
        c = self.coeffs
        return 2.0 * c[2] + 6.0 * c[3] * tau + 12.0 * c[4] * tau2


@dataclass(frozen=True)
class NumpyRectOBB:
    """2D oriented bounding box matching commonroad_dc.pycrcc.RectOBB signature."""

    half_l: float
    half_w: float
    yaw: float
    cx: float
    cy: float

    def intersects(self, other: "NumpyRectOBB") -> bool:
        c1, s1 = math.cos(self.yaw), math.sin(self.yaw)
        c2, s2 = math.cos(other.yaw), math.sin(other.yaw)
        u1, v1 = (c1, s1), (-s1, c1)
        u2, v2 = (c2, s2), (-s2, c2)
        dx, dy = other.cx - self.cx, other.cy - self.cy
        for ax, ay in (u1, v1, u2, v2):
            proj = abs(dx * ax + dy * ay)
            r1 = self.half_l * abs(u1[0] * ax + u1[1] * ay) + self.half_w * abs(v1[0] * ax + v1[1] * ay)
            r2 = other.half_l * abs(u2[0] * ax + u2[1] * ay) + other.half_w * abs(v2[0] * ax + v2[1] * ay)
            if proj > r1 + r2:
                return False
        return True


class NumpyTimeVariantCollisionObject:
    """Pure-NumPy counterpart to pycrcc.TimeVariantCollisionObject."""

    def __init__(self, time_start_idx: int = 0):
        self.time_start_idx = int(time_start_idx)
        self.obstacles: list[NumpyRectOBB] = []

    def append_obstacle(self, obb: NumpyRectOBB) -> None:
        self.obstacles.append(obb)


class NumpyOBBCollisionChecker:
    """Pure-NumPy SAT collision checker matching pycrcc.CollisionChecker."""

    def __init__(self) -> None:
        self.static_objs: list[NumpyRectOBB] = []
        self.tv_objs: list[NumpyTimeVariantCollisionObject] = []

    def add_collision_object(self, obj: NumpyRectOBB | NumpyTimeVariantCollisionObject) -> None:
        if isinstance(obj, NumpyRectOBB):
            self.static_objs.append(obj)
        else:
            self.tv_objs.append(obj)

    def collide(self, tv_ego: NumpyTimeVariantCollisionObject) -> bool:
        for k, ego_obb in enumerate(tv_ego.obstacles):
            for st in self.static_objs:
                if ego_obb.intersects(st):
                    return True
            t_idx = tv_ego.time_start_idx + k
            for tv in self.tv_objs:
                rel = t_idx - tv.time_start_idx
                if 0 <= rel < len(tv.obstacles) and ego_obb.intersects(tv.obstacles[rel]):
                    return True
        return False


class ObstacleTracker:
    """Causal planar obstacle velocity estimator from consecutive perceived Scene frames."""

    def __init__(self, alpha: float = 0.55, max_v: float = 30.0):
        self.alpha = float(alpha)
        self.max_v = float(max_v)
        self.prev: dict[str, tuple[float, np.ndarray, float, np.ndarray]] = {}

    def update(self, scene: Any) -> list[dict[str, Any]]:
        t = float(scene.t_s)
        out: list[dict[str, Any]] = []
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
    """Ackermann pure-pursuit + PI speed controller for MuJoCo / kinematic kart."""

    def __init__(self, max_steer: float = 0.475, max_torque: float = 66.5, wheelbase: float = 1.2):
        self.max_steer = float(max_steer)
        self.max_torque = float(max_torque)
        self.wheelbase = float(wheelbase)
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

    def act(
        self,
        xy: np.ndarray,
        yaw: float,
        v: float,
        target_xy: np.ndarray,
        target_yaw: float,
        target_v: float,
        dt: float,
        brake_hard: bool = False,
    ) -> np.ndarray:
        if brake_hard:
            tq = float(np.clip(-45.0 * v, -self.max_torque, self.max_torque))
            return np.array([0.0, tq, tq], dtype=np.float64)
        dx, dy = float(target_xy[0] - xy[0]), float(target_xy[1] - xy[1])
        ld = max(math.hypot(dx, dy), 1.5)
        alpha = _wrap_angle(math.atan2(dy, dx) - yaw)
        steer_pp = math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)
        head_err = _wrap_angle(target_yaw - yaw)
        steer = steer_pp + (0.25 * head_err if abs(v) < 3.0 else 0.0)
        steer = float(np.clip(steer, -self.max_steer, self.max_steer))
        err_v = target_v - v
        self.v_int = float(np.clip(self.v_int + err_v * dt, -4.0, 4.0))
        tq = 42.0 * err_v + 8.0 * self.v_int + 1.5 * target_v
        if abs(steer) > 0.35 and v > 8.0:
            tq = min(tq, 15.0)
        tq = float(np.clip(tq, -self.max_torque, self.max_torque))
        return np.array([steer, tq, tq], dtype=np.float64)


def _extend_route_into_goal(route_xy: np.ndarray, goal_poly: np.ndarray, goal_ctr: np.ndarray) -> tuple[np.ndarray, float]:
    xy, s_arr, yaw = _resample_path_with_yaw(route_xy, ds=0.5)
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
            xy, s_arr, yaw = _resample_path_with_yaw(xy, ds=0.5)
            h_end = yaw[-1]
            u_end = np.array([math.cos(h_end), math.sin(h_end)])
            s_stop_raw = float(s_arr[-1])
    post = np.array([xy[-1] + k * u_end for k in np.linspace(1.0, 20.0, 20)])
    full = np.vstack([pre, xy, post])
    full_xy, _, _ = _resample_path_with_yaw(full, ds=0.5)
    return full_xy, s_stop_raw + 6.0


def _default_commonroad_scene(seed: int = 0) -> tuple[Any, float]:
    """Build a deterministic synthetic CommonRoad two-lane overtaking Scene."""
    from spec2mpc.core import Entity, Scene

    rng = np.random.default_rng(seed)
    lane_obs_y = 0.0 if (seed % 2 == 0) else 0.15
    obs_x0 = 18.0 + float(rng.uniform(-1.0, 1.0))
    route_pts = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [65.0, 0.0, 0.0]], dtype=np.float64)
    goal_poly = np.array([[58.0, -2.5, 0.0], [68.0, -2.5, 0.0], [68.0, 2.5, 0.0], [58.0, 2.5, 0.0]], dtype=np.float64)
    entities = [
        Entity("base", "kart", "robot_frame", np.array([2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), None, None, None),
        Entity("route", "route", "path", np.zeros(7), None, route_pts, None),
        Entity("goal", "goal", "region", np.array([63.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), None, goal_poly, None),
        Entity(
            "traffic_lead",
            "car",
            "object",
            np.array([obs_x0, lane_obs_y, 0.0, 1.0, 0.0, 0.0, 0.0]),
            np.array([2.0, 0.9, 0.7]),
            None,
            None,
        ),
        Entity(
            "traffic_side",
            "car",
            "object",
            np.array([34.0, -3.5, 0.0, 1.0, 0.0, 0.0, 0.0]),
            np.array([2.0, 0.9, 0.7]),
            None,
            None,
        ),
    ]
    return Scene(entities=entities, image=None, t_s=0.0), 14.0


def _simulate_commonroad_kart(policy: Any, scene0: Any, horizon_s: float, dt: float) -> dict[str, Any]:
    """Deterministic pure-NumPy Ackermann bicycle rollout against dynamic scene entities."""
    from spec2mpc.core import Entity, Scene

    base = scene0.get("base")
    x, y = float(base.pose[0]), float(base.pose[1])
    yaw = _quat_yaw(np.asarray(base.pose[3:], dtype=np.float64))
    v = 0.0
    wheelbase = 1.2
    mass = 70.0
    wheel_r = 0.20

    goal_e = next(e for e in scene0.entities if e.id == "goal")
    goal_poly = np.asarray(goal_e.points, dtype=np.float64)[:, :2]
    goal_ctr = np.asarray(goal_e.pose[:2], dtype=np.float64)

    # Lead vehicle moves slowly forward at 2.5 m/s so reactive planner / IDM+MOBIL must pass or follow safely
    obs_vels = {"traffic_lead": np.array([2.5, 0.0]), "traffic_side": np.array([3.5, 0.0])}
    static_init = {e.id: np.asarray(e.pose[:2], dtype=np.float64) for e in scene0.entities if e.kind in ("object", "fixture")}

    n_steps = max(1, int(round(horizon_s / dt)))
    min_clr = float("inf")
    collisions = 0
    reached = False
    ego_half_l, ego_half_w = 1.05, 0.65

    for k in range(n_steps):
        t = k * dt
        new_entities = []
        ego_obb = NumpyRectOBB(ego_half_l, ego_half_w, yaw, x, y)
        for e in scene0.entities:
            if e.id == "base":
                q = np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)])
                new_entities.append(Entity("base", e.label, e.kind, np.r_[x, y, 0.0, q], e.extent, e.points, e.parent))
            elif e.id in static_init:
                p_now = static_init[e.id] + obs_vels.get(e.id, np.zeros(2)) * t
                pose_now = e.pose.copy()
                pose_now[:2] = p_now
                new_entities.append(Entity(e.id, e.label, e.kind, pose_now, e.extent, e.points, e.parent))
                if e.extent is not None:
                    oyaw = _quat_yaw(np.asarray(e.pose[3:], dtype=np.float64))
                    obs_obb = NumpyRectOBB(float(e.extent[0]), float(e.extent[1]), oyaw, float(p_now[0]), float(p_now[1]))
                    if ego_obb.intersects(obs_obb):
                        collisions += 1
                        min_clr = min(min_clr, 0.0)
                    else:
                        dist_c = math.hypot(p_now[0] - x, p_now[1] - y) - (ego_half_l + float(e.extent[0]))
                        min_clr = min(min_clr, max(0.01, dist_c))
            else:
                new_entities.append(e)

        scene_k = Scene(entities=new_entities, image=None, t_s=t)
        u = policy.step(scene_k)
        steer = float(np.clip(u[0], -0.475, 0.475))
        tq = float(np.clip(0.5 * (u[1] + u[2]), -66.5, 66.5))
        accel = (tq / wheel_r) / mass - 0.15 * v
        v = float(np.clip(v + accel * dt, -2.0, 16.0))
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw = _wrap_angle(yaw + (v / wheelbase) * math.tan(steer) * dt)

        if _point_in_poly(np.array([x, y]), goal_poly) and abs(v) < 1.5:
            reached = True
            break

    in_goal_end = _point_in_poly(np.array([x, y]), goal_poly)
    final_success = bool(reached or in_goal_end)
    success = bool(final_success and collisions == 0)
    dist_end = float(np.linalg.norm(np.array([x, y]) - goal_ctr))
    dist_start = max(float(np.linalg.norm(np.asarray(base.pose[:2]) - goal_ctr)), 1.0)
    score = 1.0 if success else (0.5 * float(np.clip(1.0 - dist_end / dist_start, 0.0, 1.0)) if collisions == 0 else 0.0)
    return {
        "success": success,
        "final_success": final_success,
        "score": float(score),
        "collisions": collisions,
        "min_clearance_m": min_clr if math.isfinite(min_clr) else None,
        "end_goal_distance_m": dist_end,
    }


class CommonRoadReactivePlannerBaseline:
    """CommonRoad Reactive Planner (Werling Frenet Quintic/Quartic + pycrcc / SAT OBB fallback)."""

    def __init__(self, use_official_if_available: bool = True, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_classical_config()
        self.rp_cfg = self.cfg["commonroad_reactive_planner"]
        self.use_official_if_available = bool(use_official_if_available)
        self.backend_used = "uninitialized"

        self._Quintic: Any = NumpyQuinticTrajectory
        self._Quartic: Any = NumpyQuarticTrajectory
        self._CoordinateSystem: Any = None
        self._pycrcc: Any = None
        self.use_clcs = False
        self.cosys: Any = None

        self.tracker = ObstacleTracker()
        self.ctrl = KartTracker(
            max_steer=float(self.rp_cfg["kart_max_steer_rad"]),
            max_torque=float(self.rp_cfg["kart_max_torque_nm"]),
            wheelbase=float(self.rp_cfg["kart_wheelbase_m"]),
        )
        self.horizon_s = 12.0
        self.dt_ctrl = 1.0 / float(self.rp_cfg["control_rate_hz"])
        self.plan_dt = float(self.rp_cfg["planning_dt_s"])
        self.plan_N = int(self.rp_cfg["planning_steps"])
        self.replan_period = float(self.rp_cfg["replan_period_s"])
        self.last_plan_t = -1e9
        self.active_traj: list[tuple[float, float, float, float]] = []
        self.traj_t0 = 0.0
        self.ego_half_l = float(self.rp_cfg["ego_half_length_m"])
        self.ego_half_w = float(self.rp_cfg["ego_half_width_m"])
        self.goal_poly: np.ndarray | None = None
        self.goal_ctr: np.ndarray | None = None
        self.goal_yaw = 0.0
        self.ref_xy: np.ndarray | None = None
        self.ref_s: np.ndarray | None = None
        self.ref_yaw: np.ndarray | None = None
        self.s_stop = 0.0
        self.s_stop_clcs = 0.0
        self.clcs_len = 0.0
        self.v_des = 8.0

    def _init_backend(self) -> None:
        if self.use_official_if_available:
            try:
                import commonroad_dc.pycrcc as pycrcc
                from commonroad_rp.polynomial_trajectory import QuarticTrajectory, QuinticTrajectory
                from commonroad_rp.utility.utils_coordinate_system import CoordinateSystem

                self._Quintic = QuinticTrajectory
                self._Quartic = QuarticTrajectory
                self._CoordinateSystem = CoordinateSystem
                self._pycrcc = pycrcc
                self.backend_used = "commonroad_rp+pycrcc"
                return
            except ImportError:
                pass
        self._Quintic = NumpyQuinticTrajectory
        self._Quartic = NumpyQuarticTrajectory
        self._CoordinateSystem = None
        self._pycrcc = None
        self.backend_used = "numpy_frenet_sat_fallback"

    def reset(self, scene0: Any = None, *, horizon_s: float = 12.0, dt_ctrl: float = 0.05, seed: int = 0) -> None:
        del seed
        self._init_backend()
        if scene0 is None:
            scene0, horizon_s = _default_commonroad_scene(0)
        route_e = next(e for e in scene0.entities if e.id == "route" or e.kind == "path")
        goal_e = next(e for e in scene0.entities if e.id == "goal" or e.kind == "region")
        self.goal_poly = (
            np.asarray(goal_e.points, np.float64)[:, :2]
            if goal_e.points is not None
            else np.array([[goal_e.pose[0] - 2.0, goal_e.pose[1] - 2.0], [goal_e.pose[0] + 2.0, goal_e.pose[1] - 2.0],
                           [goal_e.pose[0] + 2.0, goal_e.pose[1] + 2.0], [goal_e.pose[0] - 2.0, goal_e.pose[1] + 2.0]])
        )
        self.goal_ctr = np.asarray(goal_e.pose[:2], np.float64)
        self.goal_yaw = _quat_yaw(np.asarray(goal_e.pose[3:], np.float64))
        self.horizon_s = float(horizon_s)
        self.dt_ctrl = float(dt_ctrl)

        ref_xy, self.s_stop = _extend_route_into_goal(np.asarray(route_e.points)[:, :2], self.goal_poly, self.goal_ctr)
        self.ref_xy, self.ref_s, self.ref_yaw = _resample_path_with_yaw(ref_xy, ds=0.5)

        if self._CoordinateSystem is not None:
            try:
                self.cosys = self._CoordinateSystem(self.ref_xy, preprocess_reference=True)
                self.use_clcs = True
                stop_pt = np.array([
                    np.interp(self.s_stop, self.ref_s, self.ref_xy[:, 0]),
                    np.interp(self.s_stop, self.ref_s, self.ref_xy[:, 1]),
                ])
                self.s_stop_clcs = float(self.cosys.convert_to_curvilinear_coords(stop_pt[0], stop_pt[1])[0])
                self.clcs_len = float(self.cosys.ccosy.length())
            except Exception:
                self.use_clcs = False
                self.s_stop_clcs = self.s_stop
                self.clcs_len = float(self.ref_s[-1])
        else:
            self.use_clcs = False
            self.s_stop_clcs = self.s_stop
            self.clcs_len = float(self.ref_s[-1])

        dist_route = max(10.0, self.s_stop_clcs - 6.0)
        self.v_des = float(
            np.clip(2.0 * dist_route / max(self.horizon_s - 3.5, 2.5), float(self.rp_cfg["min_speed_mps"]), float(self.rp_cfg["max_speed_mps"]))
        )
        self.tracker = ObstacleTracker()
        self.ctrl = KartTracker(
            max_steer=float(self.rp_cfg["kart_max_steer_rad"]),
            max_torque=float(self.rp_cfg["kart_max_torque_nm"]),
            wheelbase=float(self.rp_cfg["kart_wheelbase_m"]),
        )
        self.last_plan_t = -1e9
        self.active_traj = []
        self.traj_t0 = 0.0

    def _to_frenet(self, xy: np.ndarray, yaw: float, v: float) -> tuple[float, float, float, float]:
        assert self.ref_xy is not None and self.ref_s is not None and self.ref_yaw is not None
        if self.use_clcs and self.cosys is not None:
            try:
                sd = self.cosys.convert_to_curvilinear_coords(float(xy[0]), float(xy[1]))
                s, d = float(sd[0]), float(sd[1])
                idx = int(np.clip(np.searchsorted(self.ref_s, s), 0, len(self.ref_yaw) - 1))
                dpsi = _wrap_angle(yaw - float(self.ref_yaw[idx]))
                return s, d, v * math.cos(dpsi), v * math.sin(dpsi)
            except Exception:
                pass
        dists = np.linalg.norm(self.ref_xy - xy[None], axis=1)
        idx = int(np.argmin(dists))
        s = float(self.ref_s[idx])
        ry = float(self.ref_yaw[idx])
        vec = xy - self.ref_xy[idx]
        d = float(-math.sin(ry) * vec[0] + math.cos(ry) * vec[1])
        dpsi = _wrap_angle(yaw - ry)
        return s, d, v * math.cos(dpsi), v * math.sin(dpsi)

    def _from_frenet_batch(self, s_arr: np.ndarray, d_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.ref_xy is not None and self.ref_s is not None and self.ref_yaw is not None
        s_cl = np.clip(s_arr, 0.0, float(self.ref_s[-1]) - 0.1)
        if self.use_clcs and self.cosys is not None:
            try:
                xs, ys = [], []
                for sv, dv in zip(s_cl, d_arr):
                    pt = self.cosys.convert_to_cartesian_coords(float(min(sv, self.clcs_len - 0.2)), float(dv))
                    xs.append(pt[0])
                    ys.append(pt[1])
                xs_a, ys_a = np.asarray(xs), np.asarray(ys)
                return xs_a, ys_a, np.arctan2(np.gradient(ys_a), np.gradient(xs_a))
            except Exception:
                pass
        rx = np.interp(s_cl, self.ref_s, self.ref_xy[:, 0])
        ry = np.interp(s_cl, self.ref_s, self.ref_xy[:, 1])
        ryaw = np.interp(s_cl, self.ref_s, np.unwrap(self.ref_yaw))
        xs = rx - d_arr * np.sin(ryaw)
        ys = ry + d_arr * np.cos(ryaw)
        yaws = np.arctan2(np.gradient(ys), np.gradient(xs))
        return xs, ys, yaws

    def _build_collision_checker(self, obstacles: list[dict[str, Any]], ego_xy: np.ndarray) -> Any:
        pad = float(self.rp_cfg["obstacle_padding_m"])
        if self._pycrcc is not None:
            cc = self._pycrcc.CollisionChecker()
            RectOBB = self._pycrcc.RectOBB
            TVObj = self._pycrcc.TimeVariantCollisionObject
        else:
            cc = NumpyOBBCollisionChecker()
            RectOBB = NumpyRectOBB
            TVObj = NumpyTimeVariantCollisionObject

        for o in obstacles:
            if float(np.linalg.norm(o["pos"] - ego_xy)) > 45.0:
                continue
            hl = float(o["ext"][0]) + pad
            hw = float(o["ext"][1]) + pad
            spd = float(np.linalg.norm(o["vel"]))
            if spd < 0.25:
                cc.add_collision_object(RectOBB(hl, hw, float(o["yaw"]), float(o["pos"][0]), float(o["pos"][1])))
            else:
                tv = TVObj(0)
                for k in range(self.plan_N + 1):
                    pk = o["pos"] + (k * self.plan_dt) * o["vel"]
                    tv.append_obstacle(RectOBB(hl, hw, float(o["yaw"]), float(pk[0]), float(pk[1])))
                cc.add_collision_object(tv)
        return cc

    def _plan(self, xy: np.ndarray, yaw: float, v: float, obstacles: list[dict[str, Any]], t_now: float) -> None:
        s0, d0, vs0, vd0 = self._to_frenet(xy, yaw, max(v, 0.1))
        cc = self._build_collision_checker(obstacles, xy)
        dist_to_stop = self.s_stop_clcs - s0
        t_rem = max(1.0, self.horizon_s - t_now - 1.2)
        v_target = float(np.clip(max(self.v_des, 1.15 * dist_to_stop / t_rem), float(self.rp_cfg["min_speed_mps"]), float(self.rp_cfg["max_speed_mps"])))
        if dist_to_stop < 28.0:
            v_target = min(v_target, math.sqrt(max(0.0, 2.0 * 1.6 * max(dist_to_stop - 4.0, 0.0))))

        t_grid = np.arange(self.plan_N + 1) * self.plan_dt
        best_cost = float("inf")
        best_traj = None
        best_fb_cost = float("inf")
        best_fb_traj = None

        d_targets = [float(x) for x in self.rp_cfg["lateral_offsets_m"]]
        v_samples = sorted(set([
            0.0,
            min(v_target, max(vs0, 0.0) + 4.0),
            0.3 * v_target,
            0.65 * v_target,
            v_target,
            min(16.0, 1.25 * v_target),
        ]))
        T_samples = [float(x) for x in self.rp_cfg["horizon_durations_s"]]
        RectOBB = self._pycrcc.RectOBB if self._pycrcc is not None else NumpyRectOBB
        TVObj = self._pycrcc.TimeVariantCollisionObject if self._pycrcc is not None else NumpyTimeVariantCollisionObject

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
                lat = self._Quintic(tau_0=0.0, delta_tau=T, x_0=np.array([d0, vd0, 0.0]), x_d=np.array([d_end, 0.0, 0.0]))
                d_vals = lat.calc_position(tc, tc2, tc3, tc4, tc5)
                dd_vals = lat.calc_velocity(tc, tc2, tc3, tc4)
                ddd_vals = lat.calc_acceleration(tc, tc2, tc3)

                lon_cands = [
                    (self._Quartic(tau_0=0.0, delta_tau=T, x_0=np.array([s0, max(vs0, 0.0), 0.0]), x_d=np.array([v_end, 0.0])), "vel")
                    for v_end in v_samples
                ]
                if 0.5 < dist_to_stop < 25.0:
                    lon_cands.append(
                        (self._Quintic(tau_0=0.0, delta_tau=T, x_0=np.array([s0, max(vs0, 0.0), 0.0]), x_d=np.array([self.s_stop_clcs, 0.0, 0.0])), "stop")
                    )

                for lon, kind in lon_cands:
                    v_end_T = float(lon.calc_velocity(T, T2, T3, T4))
                    s_vals = lon.calc_position(tc, tc2, tc3, tc4, tc5) + rem_t * v_end_T
                    vs_vals = lon.calc_velocity(tc, tc2, tc3, tc4)
                    as_vals = np.where(t_grid <= T, lon.calc_acceleration(tc, tc2, tc3), 0.0)
                    if np.min(vs_vals) < -0.5 or np.max(as_vals) > float(self.rp_cfg["max_accel_mps2"]) or np.min(as_vals) < float(self.rp_cfg["min_accel_mps2"]):
                        continue
                    xs, ys, yaws = self._from_frenet_batch(s_vals, d_vals)
                    tv_ego = TVObj(0)
                    for k in range(n_pts):
                        tv_ego.append_obstacle(RectOBB(self.ego_half_l, self.ego_half_w, float(yaws[k]), float(xs[k]), float(ys[k])))
                    collides = cc.collide(tv_ego)

                    spd_vals = np.hypot(vs_vals, dd_vals)
                    acc_vals = np.hypot(as_vals, ddd_vals)
                    cost = float(
                        np.sum((2.0 * acc_vals) ** 2) * self.plan_dt
                        + np.sum((3.0 * (vs_vals - v_target)) ** 2) * self.plan_dt
                        + 30.0 * (vs_vals[-1] - v_target) ** 2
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
                    elif cost < best_fb_cost:
                        best_fb_cost = cost
                        best_fb_traj = traj

        if best_traj is not None:
            self.active_traj = best_traj
        elif best_fb_traj is not None:
            self.active_traj = [(x, y, yw, max(0.0, vv * 0.2)) for (x, y, yw, vv) in best_fb_traj]
        self.traj_t0 = t_now
        self.last_plan_t = t_now

    def step(self, scene: Any) -> np.ndarray:
        if self.goal_poly is None or self.ref_xy is None:
            raise RuntimeError("CommonRoadReactivePlannerBaseline.reset() must be called before step()")
        t = float(scene.t_s)
        base = scene.get("base")
        xy = np.asarray(base.pose[:2], np.float64)
        yaw = _quat_yaw(np.asarray(base.pose[3:], np.float64))
        v = self.ctrl.estimate_speed(xy, yaw, t)
        obs = self.tracker.update(scene)

        s_now, _, _, _ = self._to_frenet(xy, yaw, max(v, 0.1))
        in_goal = _point_in_poly(xy, self.goal_poly)
        if (in_goal and (s_now >= self.s_stop_clcs - 7.5 or (self.horizon_s - t) < 2.5)) or s_now >= self.s_stop_clcs:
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

    def __call__(self, scene: Any) -> np.ndarray:
        return self.step(scene)

    def run_episode(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        episode_id: str = "commonroad_rp_synthetic_0",
        benchmark: str = "commonroad",
        max_steps: int = 240,
        dt: float = 0.05,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        scene0, horizon_s = _default_commonroad_scene(seed) if scene_or_env is None else (scene_or_env, max_steps * dt)
        self.reset(scene0, horizon_s=horizon_s, dt_ctrl=dt, seed=seed)
        sim = _simulate_commonroad_kart(self, scene0, horizon_s, dt)
        wall_s = time.perf_counter() - t0
        return make_episode_dict(
            baseline="commonroad_reactive_planner",
            variant=self.backend_used,
            benchmark=benchmark,
            episode_id=episode_id,
            seed=seed,
            success=sim["success"],
            final_success=sim["final_success"],
            score=sim["score"],
            collisions=sim["collisions"],
            min_clearance_m=sim["min_clearance_m"],
            wall_s=wall_s,
            metadata={
                "controller_description": (
                    f"Werling Frenet Quintic/Quartic Reactive Planner ({self.backend_used}, "
                    f"planning horizon {self.plan_N} steps at {self.plan_dt:.2f} s, "
                    f"replan period {self.replan_period:.2f} s)"
                ),
                "backend_used": self.backend_used,
                "planning_steps": self.plan_N,
                "planning_dt_s": self.plan_dt,
                "replan_period_s": self.replan_period,
                "desired_speed_mps": self.v_des,
                "end_goal_distance_m": sim["end_goal_distance_m"],
            },
        )

    def run_5_seeds(self, scene_or_env: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.run_episode(scene_or_env, seed=s, **kwargs) for s in EVAL_SEEDS]


class IDMMOBILBaseline:
    """Treiber (2000) Intelligent Driver Model + Kesting (2007) MOBIL lane-changing controller."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_classical_config()
        self.im_cfg = self.cfg["idm_mobil"]
        self.a_max = float(self.im_cfg["max_accel_mps2"])
        self.b_comf = float(self.im_cfg["comfortable_braking_mps2"])
        self.T_hw = float(self.im_cfg["time_headway_s"])
        self.s0_gap = float(self.im_cfg["min_standstill_gap_m"])
        self.delta = float(self.im_cfg["acceleration_exponent_delta"])
        self.politeness = float(self.im_cfg["mobil_politeness"])
        self.a_thresh = float(self.im_cfg["mobil_accel_threshold_mps2"])
        self.b_safe = float(self.im_cfg["mobil_safe_braking_mps2"])
        self.lanes = [float(x) for x in self.im_cfg["lane_offsets_m"]]
        self.lc_cooldown = float(self.im_cfg["lane_change_cooldown_s"])

        self.tracker = ObstacleTracker()
        self.ctrl = KartTracker()
        self.horizon_s = 12.0
        self.dt_ctrl = 1.0 / float(self.im_cfg["control_rate_hz"])
        self.goal_poly: np.ndarray | None = None
        self.goal_ctr: np.ndarray | None = None
        self.goal_yaw = 0.0
        self.ref_xy: np.ndarray | None = None
        self.ref_s: np.ndarray | None = None
        self.ref_yaw: np.ndarray | None = None
        self.s_stop = 0.0
        self.v0 = 10.0
        self.active_d = 0.0
        self.last_lc_t = -10.0
        self.v_cmd = 0.0

    def reset(self, scene0: Any = None, *, horizon_s: float = 12.0, dt_ctrl: float = 0.05, seed: int = 0) -> None:
        del seed
        if scene0 is None:
            scene0, horizon_s = _default_commonroad_scene(0)
        route_e = next(e for e in scene0.entities if e.id == "route" or e.kind == "path")
        goal_e = next(e for e in scene0.entities if e.id == "goal" or e.kind == "region")
        self.goal_poly = (
            np.asarray(goal_e.points, np.float64)[:, :2]
            if goal_e.points is not None
            else np.array([[goal_e.pose[0] - 2.0, goal_e.pose[1] - 2.0], [goal_e.pose[0] + 2.0, goal_e.pose[1] - 2.0],
                           [goal_e.pose[0] + 2.0, goal_e.pose[1] + 2.0], [goal_e.pose[0] - 2.0, goal_e.pose[1] + 2.0]])
        )
        self.goal_ctr = np.asarray(goal_e.pose[:2], np.float64)
        self.goal_yaw = _quat_yaw(np.asarray(goal_e.pose[3:], np.float64))
        self.horizon_s = float(horizon_s)
        self.dt_ctrl = float(dt_ctrl)

        ref_xy, self.s_stop = _extend_route_into_goal(np.asarray(route_e.points)[:, :2], self.goal_poly, self.goal_ctr)
        self.ref_xy, self.ref_s, self.ref_yaw = _resample_path_with_yaw(ref_xy, ds=0.5)
        dist_route = max(10.0, self.s_stop - 6.0)
        self.v0 = float(np.clip(2.0 * dist_route / max(self.horizon_s - 3.5, 2.5), 8.0, 15.0))
        self.active_d = 0.0
        self.last_lc_t = -10.0
        self.v_cmd = 0.0
        self.tracker = ObstacleTracker()
        self.ctrl = KartTracker()

    def _project(self, xy: np.ndarray) -> tuple[float, float, float]:
        assert self.ref_xy is not None and self.ref_s is not None and self.ref_yaw is not None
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

    def _lane_lead_and_lag(
        self, s_ego: float, lane_d: float, obs_sd: list[tuple[float, float, float, float]]
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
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

    def step(self, scene: Any) -> np.ndarray:
        if self.goal_poly is None or self.ref_xy is None or self.ref_s is None or self.ref_yaw is None:
            raise RuntimeError("IDMMOBILBaseline.reset() must be called before step()")
        t = float(scene.t_s)
        base = scene.get("base")
        xy = np.asarray(base.pose[:2], np.float64)
        yaw = _quat_yaw(np.asarray(base.pose[3:], np.float64))
        v = self.ctrl.estimate_speed(xy, yaw, t)
        obs = self.tracker.update(scene)
        s_ego, _, _ = self._project(xy)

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
                a_ego = min(a_ego, self._idm_accel(v, lead[0], v - lead[1], v_des))
            if abs(ld) > 0.1 and dist_goal < 15.0:
                a_ego -= 1.0
            a_lag_new = 0.0
            if lag is not None:
                a_lag_new = self._idm_accel(max(lag[1], 0.0), lag[0], lag[1] - v, max(lag[1], 5.0))
            return a_ego, a_lag_new

        a_curr, _ = eval_lane(self.active_d)
        if (t - self.last_lc_t) >= self.lc_cooldown:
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

        base_v = max(self.v_cmd, v) if a_curr > 0 else v
        self.v_cmd = float(np.clip(base_v + a_curr * self.dt_ctrl, 0.0, v_des))
        look_s = min(float(self.ref_s[-1]) - 0.1, s_ego + max(3.5, 0.5 * abs(v)))
        rx = float(np.interp(look_s, self.ref_s, self.ref_xy[:, 0]))
        ry = float(np.interp(look_s, self.ref_s, self.ref_xy[:, 1]))
        ryaw = float(np.interp(look_s, self.ref_s, np.unwrap(self.ref_yaw)))
        tx = rx - self.active_d * math.sin(ryaw)
        ty = ry + self.active_d * math.cos(ryaw)
        return self.ctrl.act(xy, yaw, v, np.array([tx, ty]), ryaw, self.v_cmd, self.dt_ctrl)

    def __call__(self, scene: Any) -> np.ndarray:
        return self.step(scene)

    def run_episode(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        episode_id: str = "idm_mobil_synthetic_0",
        benchmark: str = "commonroad",
        max_steps: int = 240,
        dt: float = 0.05,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        scene0, horizon_s = _default_commonroad_scene(seed) if scene_or_env is None else (scene_or_env, max_steps * dt)
        self.reset(scene0, horizon_s=horizon_s, dt_ctrl=dt, seed=seed)
        sim = _simulate_commonroad_kart(self, scene0, horizon_s, dt)
        wall_s = time.perf_counter() - t0
        return make_episode_dict(
            baseline="idm_mobil",
            variant="idm_treiber2000_mobil_kesting2007",
            benchmark=benchmark,
            episode_id=episode_id,
            seed=seed,
            success=sim["success"],
            final_success=sim["final_success"],
            score=sim["score"],
            collisions=sim["collisions"],
            min_clearance_m=sim["min_clearance_m"],
            wall_s=wall_s,
            metadata={
                "controller_description": (
                    f"Treiber (2000) IDM + Kesting (2007) MOBIL "
                    f"(max accel {self.a_max:.1f} m/s^2, comfortable braking {self.b_comf:.1f} m/s^2, "
                    f"time headway {self.T_hw:.1f} s, politeness {self.politeness:.2f})"
                ),
                "max_accel_mps2": self.a_max,
                "comfortable_braking_mps2": self.b_comf,
                "time_headway_s": self.T_hw,
                "mobil_politeness": self.politeness,
                "lane_offsets_m": list(self.lanes),
                "end_goal_distance_m": sim["end_goal_distance_m"],
            },
        )

    def run_5_seeds(self, scene_or_env: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.run_episode(scene_or_env, seed=s, **kwargs) for s in EVAL_SEEDS]


# ---------------------------------------------------------------------------
# 3. MoveIt-Style Arm Planner (DLS IK + RRT-Connect + Quintic JTC + moveit_v2 bridge)
# ---------------------------------------------------------------------------


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class Arm6DOFKinematics:
    """Lightweight 6-DOF articulated arm kinematics (shoulder yaw/pitch, elbow, wrist pitch/roll/yaw)."""

    def __init__(self, link_lengths_m: tuple[float, ...] = (0.33, 0.40, 0.35, 0.12)):
        self.l0, self.l1, self.l2, self.l3 = [float(v) for v in link_lengths_m]
        self.joint_limits = np.array(
            [
                [-2.9, 2.9],
                [-1.75, 1.75],
                [-2.4, 2.4],
                [-2.8, 2.8],
                [-2.2, 2.2],
                [-3.14, 3.14],
            ],
            dtype=np.float64,
        )
        self.n_joints = 6

    def link_positions(self, q: np.ndarray) -> list[np.ndarray]:
        q = np.asarray(q, dtype=np.float64)
        p0 = np.array([0.0, 0.0, self.l0], dtype=np.float64)
        R = _rot_z(q[0]) @ _rot_y(q[1])
        p1 = p0 + R @ np.array([0.0, 0.0, self.l1], dtype=np.float64)
        R = R @ _rot_y(q[2])
        p2 = p1 + R @ np.array([self.l2, 0.0, 0.0], dtype=np.float64)
        R = R @ _rot_y(q[3]) @ _rot_x(q[4]) @ _rot_z(q[5])
        p_ee = p2 + R @ np.array([self.l3, 0.0, 0.0], dtype=np.float64)
        return [np.zeros(3), p0, p1, p2, p_ee]

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.link_positions(q)[-1]

    def jacobian_pos(self, q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        J = np.zeros((3, self.n_joints), dtype=np.float64)
        for i in range(self.n_joints):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            J[:, i] = (self.fk(qp) - self.fk(qm)) / (2.0 * eps)
        return J

    def solve_ik(
        self,
        target_pos: np.ndarray,
        q_init: np.ndarray,
        *,
        damping: float = 0.05,
        max_iters: int = 150,
        pos_tol_m: float = 0.005,
    ) -> tuple[np.ndarray, bool]:
        target_pos = np.asarray(target_pos, dtype=np.float64)[:3]
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.joint_limits[:, 0], self.joint_limits[:, 1])
        I3 = np.eye(3, dtype=np.float64)
        for _ in range(max_iters):
            err = target_pos - self.fk(q)
            if float(np.linalg.norm(err)) <= pos_tol_m:
                return q, True
            J = self.jacobian_pos(q)
            dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * I3, err)
            q = np.clip(q + 0.6 * dq, self.joint_limits[:, 0], self.joint_limits[:, 1])
        return q, float(np.linalg.norm(target_pos - self.fk(q))) <= pos_tol_m * 2.0


def _segment_box_clearance(p0: np.ndarray, p1: np.ndarray, box_center: np.ndarray, box_half: np.ndarray) -> float:
    ts = np.linspace(0.0, 1.0, 6)[:, None]
    pts = p0[None, :] + ts * (p1 - p0)[None, :]
    q = np.abs(pts - box_center[None, :]) - box_half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return float(np.min(outside + inside))


class QuinticJTC:
    """Quintic joint trajectory interpolator matching spec2mpc.baselines.moveit_v2.JTC."""

    def __init__(self, waypoints: np.ndarray, duration_s: float):
        self.q = np.asarray(waypoints, dtype=np.float64)
        n = len(self.q)
        self.t = np.linspace(0.0, max(duration_s, 1e-3), n)
        self.v = np.zeros_like(self.q)
        if n >= 3:
            dt_arr = np.diff(self.t)[:, None]
            self.v[1:-1] = (self.q[2:] - self.q[:-2]) / (self.t[2:, None] - self.t[:-2, None])
        self.a = np.zeros_like(self.q)
        self.T = float(self.t[-1])

    def __call__(self, t: float) -> np.ndarray:
        if t >= self.T:
            return self.q[-1].copy()
        if t <= self.t[0]:
            return self.q[0].copy()
        k = int(np.searchsorted(self.t, t, side="right") - 1)
        h = float(self.t[k + 1] - self.t[k])
        if h <= 0:
            return self.q[k + 1].copy()
        s = t - float(self.t[k])
        q0, v0, a0, q1, v1, a1 = self.q[k], self.v[k], self.a[k], self.q[k + 1], self.v[k + 1], self.a[k + 1]
        c3 = (20.0 * (q1 - q0) - (8.0 * v1 + 12.0 * v0) * h - (3.0 * a0 - a1) * h * h) / (2.0 * h**3)
        c4 = (-30.0 * (q1 - q0) + (14.0 * v1 + 16.0 * v0) * h + (3.0 * a0 - 2.0 * a1) * h * h) / (2.0 * h**4)
        c5 = (12.0 * (q1 - q0) - 6.0 * (v1 + v0) * h - (a1 - a0) * h * h) / (2.0 * h**5)
        return q0 + v0 * s + 0.5 * a0 * s * s + c3 * s**3 + c4 * s**4 + c5 * s**5


class MoveItStyleArmBaseline:
    """Staged geometric / DLS-IK / RRT-Connect arm planner with moveit_v2 bridge."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_classical_config()
        self.arm_cfg = self.cfg["moveit_style_arm"]
        self.kin = Arm6DOFKinematics()
        self.dt = 1.0 / float(self.arm_cfg["control_rate_hz"])
        self.obstacles: list[tuple[np.ndarray, np.ndarray]] = []
        self.q_curr = np.array([0.0, 0.3, 0.4, -0.3, 0.0, 0.0], dtype=np.float64)
        self.jtc: QuinticJTC | None = None
        self.t_elapsed = 0.0
        self.target_pos = np.array([0.45, 0.15, 0.55], dtype=np.float64)
        self.planned_waypoints: np.ndarray | None = None

    def min_clearance_at(self, q: np.ndarray) -> float:
        pts = self.kin.link_positions(q)
        min_c = float("inf")
        link_r = 0.035
        for c_box, h_box in self.obstacles:
            for i in range(1, len(pts) - 1):
                c = _segment_box_clearance(pts[i], pts[i + 1], c_box, h_box) - link_r
                min_c = min(min_c, c)
        return min_c

    def is_collision_free(self, q: np.ndarray) -> bool:
        return self.min_clearance_at(q) > 0.0

    def _edge_free(self, q0: np.ndarray, q1: np.ndarray, steps: int = 8) -> bool:
        for alpha in np.linspace(0.0, 1.0, steps):
            if not self.is_collision_free((1.0 - alpha) * q0 + alpha * q1):
                return False
        return True

    def plan_rrt_connect(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        seed: int = 0,
        max_iters: int | None = None,
        step_size: float | None = None,
    ) -> list[np.ndarray] | None:
        max_iters = int(max_iters or self.arm_cfg["rrt_max_iterations"])
        step_size = float(step_size or self.arm_cfg["rrt_step_size_rad"])
        rng = np.random.default_rng(seed)
        lo, hi = self.kin.joint_limits[:, 0], self.kin.joint_limits[:, 1]
        if not self.is_collision_free(q_start) or not self.is_collision_free(q_goal):
            return None
        if self._edge_free(q_start, q_goal, steps=12):
            return [q_start.copy(), q_goal.copy()]

        tree_a: list[tuple[np.ndarray, int]] = [(q_start.copy(), -1)]
        tree_b: list[tuple[np.ndarray, int]] = [(q_goal.copy(), -1)]
        swapped = False

        def extend(tree: list[tuple[np.ndarray, int]], q_tgt: np.ndarray) -> tuple[str, int]:
            pts = np.array([n[0] for n in tree])
            idx = int(np.argmin(np.linalg.norm(pts - q_tgt[None, :], axis=1)))
            q_near = tree[idx][0]
            diff = q_tgt - q_near
            d = float(np.linalg.norm(diff))
            if d < 1e-6:
                return "reached", idx
            q_new = q_near + (diff / d) * min(step_size, d)
            if not self._edge_free(q_near, q_new, steps=5):
                return "trapped", idx
            tree.append((q_new, idx))
            return ("reached" if d <= step_size else "advanced"), len(tree) - 1

        def trace(tree: list[tuple[np.ndarray, int]], idx: int) -> list[np.ndarray]:
            out = []
            while idx >= 0:
                out.append(tree[idx][0])
                idx = tree[idx][1]
            out.reverse()
            return out

        for _ in range(max_iters):
            q_rand = q_goal.copy() if rng.random() < float(self.arm_cfg["rrt_goal_bias"]) else rng.uniform(lo, hi)
            status, idx_a = extend(tree_a, q_rand)
            if status != "trapped":
                q_conn = tree_a[idx_a][0]
                for _ in range(25):
                    st_b, idx_b = extend(tree_b, q_conn)
                    if st_b == "reached":
                        pa = trace(tree_a, idx_a)
                        pb = trace(tree_b, idx_b)
                        path = (pb + pa[::-1][1:]) if swapped else (pa + pb[::-1][1:])
                        return self._shortcut_path(path, rng)
                    if st_b == "trapped":
                        break
            tree_a, tree_b = tree_b, tree_a
            swapped = not swapped
        return None

    def _shortcut_path(self, path: list[np.ndarray], rng: np.random.Generator, tries: int = 30) -> list[np.ndarray]:
        pts = list(path)
        for _ in range(tries):
            if len(pts) <= 2:
                break
            i = int(rng.integers(0, len(pts) - 2))
            j = int(rng.integers(i + 2, len(pts)))
            if self._edge_free(pts[i], pts[j], steps=10):
                pts = pts[: i + 1] + pts[j:]
        return pts

    def build_moveit_bridge_plan(
        self,
        command: str,
        scene: Any,
        goal_type: str = "reach",
        ee_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        """Bridge scene & command to spec2mpc.baselines.moveit_v2 orchestrator goals."""
        from spec2mpc.baselines import moveit_v2

        mv_cfg = moveit_v2.load_cfg()
        if goal_type == "reach":
            tgt, why = moveit_v2.resolve_target(command, scene, lambda _: np.array([0.85, 0.15, 0.15]))
            if tgt is None:
                return {"ok": False, "reason": why, "goals": []}
            g_pose = moveit_v2.reach_goal(tgt, np.asarray(ee_quat_wxyz, float), float(mv_cfg["reach_above_m"]))
            return {"ok": True, "target_id": tgt.id, "goals": [("plan", g_pose)]}
        if goal_type == "open_drawer":
            dr, h = moveit_v2.pick_drawer(command, scene)
            if h is None:
                return {"ok": False, "reason": "no drawer handle in the scene", "goals": []}
            R = moveit_v2.align(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
            try:
                dg = moveit_v2.drawer_goals(dr, h, R, mv_cfg)
            except ImportError:
                # Pure-NumPy fallback when mujoco is absent locally (moveit_v2.quat_to_mat imports mujoco)
                qw, qx, qy, qz = (float(v) for v in dr.pose[3:7])
                R_dr = np.array([
                    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                    [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                    [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
                ])
                u = -R_dr[:, 0]
                u = np.r_[u[:2] / max(float(np.linalg.norm(u[:2])), 1e-9), 0.0]
                hp = np.asarray(h.pose[:3], dtype=float)
                travel = float(mv_cfg["drawer_travel_m"])
                qx_ee = [0.0, 0.0, 0.0, 1.0]
                dg = {
                    "pull_dir": u,
                    "pregrasp": [*(hp + u * float(mv_cfg["pregrasp_m"])), *qx_ee],
                    "grasp": [*hp, *qx_ee],
                    "pulled": [*(hp + u * travel), *qx_ee],
                    "travel_m": travel,
                }
            return {
                "ok": True,
                "target_id": dr.id,
                "goals": [("plan", dg["pregrasp"]), ("cart", [dg["grasp"]]), ("cart", [dg["pulled"]])],
            }
        raise ValueError(f"Unsupported goal_type {goal_type!r}")

    def reset(
        self,
        scene_or_target: Any = None,
        *,
        seed: int = 0,
        q_start: np.ndarray | None = None,
        obstacles: list[tuple[np.ndarray, np.ndarray]] | None = None,
        goal_type: str = "reach",
        command: str = "Reach above the red mug",
    ) -> None:
        rng = np.random.default_rng(seed)
        if q_start is not None:
            self.q_curr = np.asarray(q_start, dtype=np.float64).copy()
        else:
            self.q_curr = np.array([-0.35, 0.25, 0.35, -0.25, 0.0, 0.0], dtype=np.float64) + rng.uniform(-0.02, 0.02, size=6)
        self.t_elapsed = 0.0

        if obstacles is not None:
            self.obstacles = [(np.asarray(c, np.float64), np.asarray(h, np.float64)) for c, h in obstacles]
        elif scene_or_target is not None and hasattr(scene_or_target, "entities"):
            self.obstacles = [
                (np.asarray(e.pose[:3], np.float64), np.asarray(e.extent[:3], np.float64))
                for e in scene_or_target.entities
                if e.kind in ("object", "fixture") and e.extent is not None and e.id not in ("floor", "world")
            ]
        else:
            # Pillar obstacle between initial pose and goal
            self.obstacles = [(np.array([0.42, 0.0, 0.50]), np.array([0.04, 0.05, 0.14]))]

        if scene_or_target is not None and hasattr(scene_or_target, "entities"):
            plan_meta = self.build_moveit_bridge_plan(command, scene_or_target, goal_type=goal_type)
            if plan_meta["ok"]:
                self.target_pos = np.asarray(plan_meta["goals"][0][1][:3], dtype=np.float64)
            else:
                self.target_pos = np.array([0.45, 0.22, 0.58], dtype=np.float64)
        elif scene_or_target is not None and isinstance(scene_or_target, (list, tuple, np.ndarray)):
            self.target_pos = np.asarray(scene_or_target, dtype=np.float64)[:3]
        else:
            self.target_pos = np.array([0.45, 0.24, 0.56], dtype=np.float64)

        q_goal, ik_ok = self.kin.solve_ik(
            self.target_pos,
            self.q_curr,
            damping=float(self.arm_cfg["ik_damping"]),
            max_iters=int(self.arm_cfg["ik_max_iterations"]),
            pos_tol_m=float(self.arm_cfg["ik_pos_tolerance_m"]),
        )
        if not ik_ok or not self.is_collision_free(q_goal):
            # Try seeded multi-start IK to find collision-free goal configuration
            for _ in range(12):
                q_try, ok = self.kin.solve_ik(
                    self.target_pos,
                    rng.uniform(self.kin.joint_limits[:, 0] * 0.5, self.kin.joint_limits[:, 1] * 0.5),
                    damping=float(self.arm_cfg["ik_damping"]),
                    max_iters=int(self.arm_cfg["ik_max_iterations"]),
                    pos_tol_m=float(self.arm_cfg["ik_pos_tolerance_m"]),
                )
                if ok and self.is_collision_free(q_try):
                    q_goal = q_try
                    break

        path = self.plan_rrt_connect(self.q_curr, q_goal, seed=seed)
        if path is None:
            path = [self.q_curr.copy(), q_goal.copy()]
        # Subdivide RRT edges so quintic JTC interpolation tracks the collision-free polyline tightly
        dense_path: list[np.ndarray] = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            n_sub = max(2, int(math.ceil(float(np.linalg.norm(b - a)) / 0.12)))
            for alpha in np.linspace(0.0, 1.0, n_sub + 1)[1:]:
                dense_path.append((1.0 - alpha) * a + alpha * b)
        self.planned_waypoints = np.asarray(dense_path, dtype=np.float64)
        dur = max(1.0, 0.4 * max(1, len(path) - 1))
        self.jtc = QuinticJTC(self.planned_waypoints, duration_s=dur)

    def step(self, obs_or_state: Any = None) -> np.ndarray:
        if self.jtc is None:
            raise RuntimeError("MoveItStyleArmBaseline.reset() must be called before step()")
        if obs_or_state is not None and isinstance(obs_or_state, (list, tuple, np.ndarray)):
            self.q_curr = np.asarray(obs_or_state, dtype=np.float64)[:6]
        self.t_elapsed += self.dt
        q_cmd = self.jtc(self.t_elapsed)
        self.q_curr = q_cmd.copy()
        return q_cmd

    def run_episode(
        self,
        scene_or_env: Any = None,
        *,
        seed: int = 0,
        episode_id: str = "moveit_arm_synthetic_0",
        benchmark: str = "arm_manipulation",
        max_steps: int = 120,
        dt: float = 0.02,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.dt = float(dt)
        self.reset(scene_or_env, seed=seed)
        assert self.jtc is not None

        min_clr = float("inf")
        collisions = 0
        n_steps = min(max_steps, int(math.ceil(self.jtc.T / dt)) + 5)
        for _ in range(n_steps):
            q = self.step()
            clr = self.min_clearance_at(q)
            if math.isfinite(clr):
                min_clr = min(min_clr, clr)
                if clr <= 0.0:
                    collisions += 1

        ee_final = self.kin.fk(self.q_curr)
        err_m = float(np.linalg.norm(ee_final - self.target_pos))
        final_success = err_m <= 0.025
        success = bool(final_success and collisions == 0)
        score = 1.0 if success else float(np.clip(1.0 - err_m, 0.0, 0.8))
        wall_s = time.perf_counter() - t0
        return make_episode_dict(
            baseline="moveit_style_arm",
            variant="rrt_connect_dls_ik_quintic_jtc",
            benchmark=benchmark,
            episode_id=episode_id,
            seed=seed,
            success=success,
            final_success=final_success,
            score=score,
            collisions=collisions,
            min_clearance_m=min_clr if math.isfinite(min_clr) else None,
            wall_s=wall_s,
            metadata={
                "controller_description": (
                    f"MoveIt-style Staged Arm Planner (RRT-Connect, DLS IK damping "
                    f"{float(self.arm_cfg['ik_damping']):.2f}, quintic JTC trajectory, "
                    f"max RRT iterations {int(self.arm_cfg['rrt_max_iterations'])})"
                ),
                "planner_id": str(self.arm_cfg["planner_id"]),
                "rrt_waypoints": int(len(self.planned_waypoints)) if self.planned_waypoints is not None else 0,
                "end_effector_error_m": err_m,
            },
        )

    def run_5_seeds(self, scene_or_env: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.run_episode(scene_or_env, seed=s, **kwargs) for s in EVAL_SEEDS]


# ---------------------------------------------------------------------------
# 4. Meta-World MT10 Scripted Operational Space Control Wrapper
# ---------------------------------------------------------------------------

_METAWORLD_POLICY_CLASSES: dict[str, tuple[str, str]] = {
    "reach-v3": ("metaworld.policies.sawyer_reach_v3_policy", "SawyerReachV3Policy"),
    "push-v3": ("metaworld.policies.sawyer_push_v3_policy", "SawyerPushV3Policy"),
    "pick-place-v3": ("metaworld.policies.sawyer_pick_place_v3_policy", "SawyerPickPlaceV3Policy"),
    "door-open-v3": ("metaworld.policies.sawyer_door_open_v3_policy", "SawyerDoorOpenV3Policy"),
    "drawer-open-v3": ("metaworld.policies.sawyer_drawer_open_v3_policy", "SawyerDrawerOpenV3Policy"),
    "drawer-close-v3": ("metaworld.policies.sawyer_drawer_close_v3_policy", "SawyerDrawerCloseV3Policy"),
    "button-press-topdown-v3": ("metaworld.policies.sawyer_button_press_topdown_v3_policy", "SawyerButtonPressTopdownV3Policy"),
    "peg-insert-side-v3": ("metaworld.policies.sawyer_peg_insertion_side_v3_policy", "SawyerPegInsertionSideV3Policy"),
    "window-open-v3": ("metaworld.policies.sawyer_window_open_v3_policy", "SawyerWindowOpenV3Policy"),
    "window-close-v3": ("metaworld.policies.sawyer_window_close_v3_policy", "SawyerWindowCloseV3Policy"),
}


def _load_metaworld_policy(task_name: str) -> Any | None:
    """Lazy-import official metaworld.policies scripted policy if metaworld is installed."""
    if task_name not in _METAWORLD_POLICY_CLASSES:
        return None
    mod_name, cls_name = _METAWORLD_POLICY_CLASSES[task_name]
    try:
        import importlib

        mod = importlib.import_module(mod_name)
        return getattr(mod, cls_name)()
    except ImportError:
        return None


class MetaWorldScriptedClassicalBaseline:
    """Scripted Operational Space Control (OSC) baseline for Meta-World MT10."""

    def __init__(self, task_name: str = "reach-v3", cfg: dict[str, Any] | None = None):
        if task_name not in MT10_TASKS:
            raise ValueError(f"Unknown Meta-World MT10 task {task_name!r}; expected one of {MT10_TASKS}")
        self.cfg = cfg or load_classical_config()
        self.mw_cfg = self.cfg["metaworld_scripted_classical"]
        self.task_name = task_name
        self.official_policy: Any = None
        self.backend_used = "uninitialized"
        self.gain = float(self.mw_cfg["ee_speed_gain"])
        self.phase = 0

    def reset(self, task_name: str | None = None, *, seed: int = 0) -> None:
        del seed
        if task_name is not None:
            if task_name not in MT10_TASKS:
                raise ValueError(f"Unknown Meta-World MT10 task {task_name!r}")
            self.task_name = task_name
        self.official_policy = _load_metaworld_policy(self.task_name)
        self.backend_used = "metaworld_policies_scripted_osc" if self.official_policy is not None else "numpy_scripted_osc_fallback"
        self.phase = 0

    def step(self, obs: Any) -> np.ndarray:
        """Compute 4D OSC action [dx, dy, dz, gripper] in [-1, 1]."""
        if self.official_policy is not None and isinstance(obs, np.ndarray) and obs.ndim == 1 and len(obs) >= 39:
            act = np.asarray(self.official_policy.get_action(obs), dtype=np.float64)
            return np.clip(act, -1.0, 1.0)

        if isinstance(obs, dict):
            ee = np.asarray(obs["ee_pos"], dtype=np.float64)
            obj = np.asarray(obs.get("obj_pos", obs["goal_pos"]), dtype=np.float64)
            goal = np.asarray(obs["goal_pos"], dtype=np.float64)
        else:
            # Standard Meta-World 39-D observation slice: ee=obs[0:3], obj=obs[4:7], goal=obs[-3:]
            arr = np.asarray(obs, dtype=np.float64).ravel()
            ee = arr[0:3]
            obj = arr[4:7] if len(arr) >= 7 else arr[-3:]
            goal = arr[-3:]

        grip = -1.0  # open by default
        if self.task_name == "reach-v3":
            target = goal
        elif self.task_name in ("button-press-topdown-v3", "drawer-close-v3", "window-open-v3", "window-close-v3"):
            if self.phase == 0:
                target = obj + np.array([0.0, 0.0, 0.06])
                if np.linalg.norm(ee - target) < 0.03:
                    self.phase = 1
            elif self.phase == 1:
                target = obj
                if np.linalg.norm(ee - obj) < 0.03:
                    self.phase = 2
                    grip = 0.8
            else:
                target = goal
                grip = 0.8
        elif self.task_name in ("door-open-v3", "drawer-open-v3", "pick-place-v3", "peg-insert-side-v3"):
            if self.phase == 0:
                target = obj + np.array([0.0, 0.0, 0.06])
                if np.linalg.norm(ee - target) < 0.03:
                    self.phase = 1
            elif self.phase == 1:
                target = obj
                if np.linalg.norm(ee - obj) < 0.025:
                    self.phase = 2
                    grip = 1.0
            else:
                target = goal
                grip = 1.0
        else:  # push-v3
            push_dir = goal - obj
            norm_d = float(np.linalg.norm(push_dir[:2]))
            u_push = push_dir / max(norm_d, 1e-6)
            if self.phase == 0:
                target = obj - 0.04 * np.array([u_push[0], u_push[1], 0.0])
                if np.linalg.norm(ee - target) < 0.03:
                    self.phase = 1
            else:
                target = goal
        delta = np.clip(self.gain * (target - ee), -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], grip], dtype=np.float64)

    def run_episode(
        self,
        env: Any = None,
        *,
        seed: int = 0,
        episode_id: str | None = None,
        benchmark: str = "metaworld_mt10",
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.reset(self.task_name, seed=seed)
        n_steps = int(max_steps or self.mw_cfg["max_steps"])
        tol = float(self.mw_cfg["goal_tolerance_m"])

        if env is not None and hasattr(env, "step_xyz_gripper"):
            # Support MetaWorldMT10 wrapper without touching rubric/reward
            scene = env.reset(seed=seed) if hasattr(env, "reset") else None
            del scene
            raise ValueError("Pass offline observation dict or run inside MetaWorldMT10 runner")

        rng = np.random.default_rng(seed)
        ee = np.array([0.0, 0.60, 0.25], dtype=np.float64) + rng.uniform(-0.02, 0.02, size=3)
        obj = np.array([0.05, 0.72, 0.05], dtype=np.float64) + rng.uniform(-0.02, 0.02, size=3)
        goal = np.array([-0.08, 0.85, 0.12 if self.task_name != "button-press-topdown-v3" else 0.05], dtype=np.float64) + rng.uniform(-0.02, 0.02, size=3)

        max_d = float(self.mw_cfg["max_delta_pos_m"])
        reached = False
        for _ in range(n_steps):
            act = self.step({"ee_pos": ee, "obj_pos": obj, "goal_pos": goal})
            carrying = (
                self.task_name != "reach-v3"
                and float(np.linalg.norm(ee - obj)) < 0.045
                and (act[3] > 0.0 or self.task_name == "push-v3")
            )
            ee = ee + np.clip(act[:3], -1.0, 1.0) * max_d
            if carrying:
                obj = ee.copy()
            tracked = ee if self.task_name == "reach-v3" else obj
            if float(np.linalg.norm(tracked - goal)) <= tol:
                reached = True
                break

        tracked = ee if self.task_name == "reach-v3" else obj
        err_m = float(np.linalg.norm(tracked - goal))
        final_success = bool(reached or err_m <= tol)
        wall_s = time.perf_counter() - t0
        return make_episode_dict(
            baseline="metaworld_scripted_classical",
            variant=f"{self.task_name}_{self.backend_used}",
            benchmark=benchmark,
            episode_id=episode_id or f"metaworld_{self.task_name}_s{seed}",
            seed=seed,
            success=final_success,
            final_success=final_success,
            score=1.0 if final_success else float(np.clip(1.0 - err_m, 0.0, 0.9)),
            collisions=0,
            min_clearance_m=None,
            wall_s=wall_s,
            metadata={
                "controller_description": (
                    f"Meta-World Scripted Operational Space Control on {self.task_name} "
                    f"({self.backend_used}, EE speed gain {self.gain:.1f}, goal tolerance {tol:.3f} m)"
                ),
                "task_name": self.task_name,
                "backend_used": self.backend_used,
                "end_goal_distance_m": err_m,
            },
        )

    def run_5_seeds(self, env: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return [self.run_episode(env, seed=s, **kwargs) for s in EVAL_SEEDS]


__all__ = [
    "EVAL_SEEDS",
    "PLAN_SEEDS",
    "STANDARD_EPISODE_KEYS",
    "MT10_TASKS",
    "RobotFootprintProfile",
    "Costmap2DGrid",
    "BARNTunedDWABaseline",
    "Nav2MPPIBaseline",
    "NumpyQuinticTrajectory",
    "NumpyQuarticTrajectory",
    "NumpyRectOBB",
    "NumpyTimeVariantCollisionObject",
    "NumpyOBBCollisionChecker",
    "ObstacleTracker",
    "KartTracker",
    "CommonRoadReactivePlannerBaseline",
    "IDMMOBILBaseline",
    "Arm6DOFKinematics",
    "QuinticJTC",
    "MoveItStyleArmBaseline",
    "MetaWorldScriptedClassicalBaseline",
    "load_classical_config",
    "get_robot_profile",
    "make_episode_dict",
]

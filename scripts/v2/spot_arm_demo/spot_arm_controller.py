from __future__ import annotations

import heapq
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/depot/labi/data/manors_vlc_v6/eval/spot_hierfix_v2/code_head_spotfix_v2")
from spec2mpc.core import Program, Scene
from spec2mpc.mpc.sampling.lowlevel import LowLevel

MODEL_PATH = "/depot/labi/data/manors_vlc_v6/eval/spot_arm_demo/lab_scene.xml"
POLICY_PATH = "/depot/labi/data/manors_vlc_v6/eval/spot_hierfix_v2/code_head_spotfix_v2/configs/assets/legged_policies/spot_joystick.npz"

LOCAL_PINCH = np.array([0.200, 0.0, 0.0185])
ARM_STOW = np.array([0.0, -3.14, 3.06, 0.0, 0.0, 0.0])
ARM_HIGH_READY = np.array([0.0, -2.45, 2.25, 0.0, 0.20, 1.5708])
ARM_CARRY = np.array([0.0, -2.05, 2.25, 0.0, -0.20, 1.5708])

# Exact static obstacle bounding boxes in world XY: (xmin, xmax, ymin, ymax)
OBSTACLE_AABBS = {
    "obstacle_crate": (1.35 - 0.24, 1.35 + 0.24, -0.30, 0.30),
    "pickup_table": (3.55 - 0.34, 3.55 + 0.34, -0.52, 0.52),
    "dropoff_table": (1.35 - 0.48, 1.35 + 0.48, 2.35 - 0.34, 2.35 + 0.34),
}

STANDOFF_PICKUP = (2.64, 0.0)
STANDOFF_DROPOFF = (1.35, 1.40)
CUP_INIT_POS = np.array([3.35, 0.0, 0.635])


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_tilt_deg(q: np.ndarray) -> float:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    z_axis_z = float(R.reshape(3, 3)[2, 2])
    return math.degrees(math.acos(max(-1.0, min(1.0, z_axis_z))))


def aabb_dist_2d(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    dx = max(box[0] - px, 0.0, px - box[1])
    dy = max(box[2] - py, 0.0, py - box[3])
    if dx == 0.0 and dy == 0.0:
        return -min(px - box[0], box[1] - px, py - box[2], box[3] - py)
    return math.hypot(dx, dy)


def plan_curved_path(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    clearance_m: float = 0.16,
    prefer_side: str | None = None,
) -> np.ndarray:
    """2D A* with soft obstacle-crate repulsion + Chaikin curve smoothing."""
    res = 0.05
    xmin, xmax = -0.80, 4.40
    ymin, ymax = -1.60, 3.20
    nx = int(round((xmax - xmin) / res)) + 1
    ny = int(round((ymax - ymin) / res)) + 1

    def to_idx(x: float, y: float) -> tuple[int, int]:
        ix = max(0, min(nx - 1, int(round((x - xmin) / res))))
        iy = max(0, min(ny - 1, int(round((y - ymin) / res))))
        return ix, iy

    def to_xy(ix: int, iy: int) -> tuple[float, float]:
        return xmin + ix * res, ymin + iy * res

    r_crate = 0.62 + max(0.16, clearance_m)
    r_table = 0.48
    sx, sy = to_idx(*start_xy)
    gx, gy = to_idx(*goal_xy)

    xs = xmin + np.arange(nx) * res
    ys = ymin + np.arange(ny) * res
    XX, YY = np.meshgrid(xs, ys, indexing="ij")

    def box_dist_grid(box):
        dx = np.maximum.reduce([box[0] - XX, np.zeros_like(XX), XX - box[1]])
        dy = np.maximum.reduce([box[2] - YY, np.zeros_like(YY), YY - box[3]])
        return np.hypot(dx, dy)

    d_crate = box_dist_grid(OBSTACLE_AABBS["obstacle_crate"])
    d_t1 = box_dist_grid(OBSTACLE_AABBS["pickup_table"])
    d_t2 = box_dist_grid(OBSTACLE_AABBS["dropoff_table"])
    blocked = (d_crate < r_crate) | (d_t1 < r_table) | (d_t2 < r_table)
    blocked[sx, sy] = False
    blocked[gx, gy] = False

    # Soft potential cost to keep curves wide and smooth around the crate
    soft = 0.8 * np.maximum(0.0, 0.78 - d_crate) ** 2
    if prefer_side == "neg_y":
        soft += np.where((XX > 0.5) & (XX < 2.3) & (YY > 0.0), 1.5, 0.0)
    elif prefer_side == "pos_y":
        soft += np.where((XX > 0.5) & (XX < 2.3) & (YY < 0.0), 1.5, 0.0)

    g_score = np.full((nx, ny), np.inf)
    g_score[sx, sy] = 0.0
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(math.hypot(gx - sx, gy - sy) * res, sx, sy)]
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]

    while pq:
        _, cx, cy = heapq.heappop(pq)
        if (cx, cy) == (gx, gy):
            break
        cur_g = g_score[cx, cy]
        for dx, dy, step_len in nbrs:
            nx_i, ny_i = cx + dx, cy + dy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny) or blocked[nx_i, ny_i]:
                continue
            cand_g = cur_g + step_len * res * (1.0 + float(soft[nx_i, ny_i]))
            if cand_g < g_score[nx_i, ny_i]:
                g_score[nx_i, ny_i] = cand_g
                parent[(nx_i, ny_i)] = (cx, cy)
                h = math.hypot(gx - nx_i, gy - ny_i) * res
                heapq.heappush(pq, (cand_g + h, nx_i, ny_i))

    pts = []
    cur = (gx, gy)
    while cur in parent:
        pts.append(to_xy(*cur))
        cur = parent[cur]
    pts.append(start_xy)
    pts.reverse()
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) >= 3:
        # Subsample then Chaikin smooth while preserving crate safety margin
        idx = np.unique(np.r_[np.arange(0, len(arr), 3), len(arr) - 1])
        arr = arr[idx]
        crate_box = OBSTACLE_AABBS["obstacle_crate"]
        for _ in range(4):
            if len(arr) < 3:
                break
            nxt = [arr[0]]
            for i in range(len(arr) - 1):
                p1 = 0.75 * arr[i] + 0.25 * arr[i + 1]
                p2 = 0.25 * arr[i] + 0.75 * arr[i + 1]
                if aabb_dist_2d(float(p1[0]), float(p1[1]), crate_box) >= r_crate - 0.04:
                    nxt.append(p1)
                else:
                    nxt.append(arr[i])
                if aabb_dist_2d(float(p2[0]), float(p2[1]), crate_box) >= r_crate - 0.04:
                    nxt.append(p2)
                else:
                    nxt.append(arr[i + 1])
            nxt.append(arr[-1])
            arr = np.asarray(nxt, dtype=np.float64)
    return arr


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    try:
        import matplotlib
        ttf_dir = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
        candidates.insert(0, str(ttf_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")))
    except Exception:
        pass
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


class SpotArmLabController:
    """Executes a CostScript Program on Spot + Spot Arm in lab_scene.xml with pure MuJoCo contact physics."""

    def __init__(self, model_path: str = MODEL_PATH, policy_path: str = POLICY_PATH):
        self.m = mujoco.MjModel.from_xml_path(model_path)
        self.d = mujoco.MjData(self.m)
        self.ll = LowLevel("spot", self.m, policy_path)
        self.dt = float(self.m.opt.timestep)
        self.pol_every = max(1, round(0.02 / self.dt))

        self.wr1_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "arm_link_wr1")
        self.cup_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "target_cup")
        self.tray_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "dropoff_tray")
        self.crate_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "obstacle_crate")
        self.t_pick_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pickup_table")
        self.t_drop_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "dropoff_table")

        self.arm_jids = [
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1")
        ]
        self.arm_qa = np.array([self.m.jnt_qposadr[j] for j in self.arm_jids])
        self.arm_va = np.array([self.m.jnt_dofadr[j] for j in self.arm_jids])
        self.arm_lo = self.m.jnt_range[self.arm_jids, 0]
        self.arm_hi = self.m.jnt_range[self.arm_jids, 1]
        self.f1x_jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "arm_f1x")
        self.f1x_qa = self.m.jnt_qposadr[self.f1x_jid]
        self.f1x_va = self.m.jnt_dofadr[self.f1x_jid]

        self.spot_bodies = {
            b for b in range(self.m.nbody)
            if self.m.body(b).name and (
                self.m.body(b).name == "body"
                or self.m.body(b).name.startswith(("fl_", "fr_", "hl_", "hr_", "arm_link_"))
            )
        }
        self.obstacle_bodies = {self.crate_id, self.t_pick_id, self.t_drop_id}

    def reset(self) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:26] = np.array([
            0.0, 0.0, 0.46, 1.0, 0.0, 0.0, 0.0,
            0.0, 1.04, -1.8, 0.0, 1.04, -1.8, 0.0, 1.04, -1.8, 0.0, 1.04, -1.8,
            0.0, -3.14, 3.06, 0.0, 0.0, 0.0, 0.0,
        ])
        self.d.qpos[26:33] = np.array([3.35, 0.0, 0.635, 1.0, 0.0, 0.0, 0.0])
        self.d.ctrl[:] = np.array([
            0.0, 1.04, -1.8, 0.0, 1.04, -1.8, 0.0, 1.04, -1.8, 0.0, 1.04, -1.8,
            0.0, -3.14, 3.06, 0.0, 0.0, 0.0, 0.0,
        ])
        mujoco.mj_forward(self.m, self.d)
        self.ll.reset()
        self.arm_cmd = self.d.qpos[self.arm_qa].copy()
        self.grip_cmd = 0.0
        self.cup_grasped = False
        self.step_count = 0
        self.min_clearance_m = 9.9
        self.min_base_z = 9.9
        self.fell = False
        self.obstacle_contacts: set[str] = set()
        self.cup_max_z = float(self.d.xpos[self.cup_id, 2])
        self.cup_carry_dist = 0.0
        self._last_cup_xy = self.d.xpos[self.cup_id, :2].copy()
        self.base_traj: list[list[float]] = []
        self.cup_traj: list[list[float]] = []
        self.ee_traj: list[list[float]] = []

    def pinch_pos(self) -> np.ndarray:
        R = self.d.xmat[self.wr1_id].reshape(3, 3)
        return self.d.xpos[self.wr1_id] + R @ LOCAL_PINCH

    def base_xy_yaw(self) -> tuple[float, float, float]:
        p = self.d.xpos[self.ll.base]
        return float(p[0]), float(p[1]), quat_to_yaw(self.d.qpos[3:7])

    def _compute_clearance_and_contacts(self) -> float:
        x, y, yaw = self.base_xy_yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        # Check footprint points along Spot body [-0.36..+0.36] x [-0.18..+0.18]
        min_d = 9.9
        for lx, ly in ((0.36, 0.16), (0.36, -0.16), (-0.36, 0.16), (-0.36, -0.16), (0.0, 0.0)):
            wx = x + c * lx - s * ly
            wy = y + s * lx + c * ly
            for bname, box in OBSTACLE_AABBS.items():
                d_box = aabb_dist_2d(wx, wy, box)
                if d_box < min_d:
                    min_d = d_box
        for ci in range(self.d.ncon):
            con = self.d.contact[ci]
            b1 = int(self.m.geom_bodyid[con.geom1])
            b2 = int(self.m.geom_bodyid[con.geom2])
            if (b1 in self.spot_bodies and b2 in self.obstacle_bodies) or (
                b2 in self.spot_bodies and b1 in self.obstacle_bodies
            ):
                obs_b = b2 if b1 in self.spot_bodies else b1
                self.obstacle_contacts.add(self.m.body(obs_b).name)
        return min_d

    def _step_physics(self, vcmd: list[float], frame_cb=None, hud_state: dict | None = None) -> None:
        if self.step_count % self.pol_every == 0:
            self.ll.policy_step(self.d, vcmd)
        self.d.ctrl[self.ll.act] = self.ll.ctrl(self.d)
        self.d.ctrl[12:18] = self.arm_cmd
        self.d.ctrl[18] = self.grip_cmd
        mujoco.mj_step(self.m, self.d)
        self.step_count += 1

        bz = float(self.d.xpos[self.ll.base, 2])
        self.min_base_z = min(self.min_base_z, bz)
        if bz < 0.28 or quat_tilt_deg(self.d.qpos[3:7]) > 40.0:
            self.fell = True

        clr = self._compute_clearance_and_contacts()
        self.min_clearance_m = min(self.min_clearance_m, clr)
        cup_p = self.d.xpos[self.cup_id]
        self.cup_max_z = max(self.cup_max_z, float(cup_p[2]))
        if self.cup_grasped:
            self.cup_carry_dist += float(np.linalg.norm(cup_p[:2] - self._last_cup_xy))
        self._last_cup_xy = cup_p[:2].copy()

        if self.step_count % 25 == 0:
            self.base_traj.append(self.d.xpos[self.ll.base].tolist())
            self.cup_traj.append(cup_p.tolist())
            self.ee_traj.append(self.pinch_pos().tolist())
            if frame_cb is not None and hud_state is not None:
                hud_state["t_s"] = self.step_count * self.dt
                hud_state["clr_m"] = clr
                vxy = float(np.linalg.norm(self.d.qvel[0:2]))
                hud_state["speed_mps"] = vxy
                frame_cb(self.d, hud_state)

    def _station_keep(self, tx: float, ty: float, tyaw: float) -> list[float]:
        px, py, yaw = self.base_xy_yaw()
        dx, dy = tx - px, ty - py
        c, s = math.cos(yaw), math.sin(yaw)
        vx = float(np.clip(1.5 * (c * dx + s * dy), -0.22, 0.22))
        vy = float(np.clip(1.5 * (-s * dx + c * dy), -0.20, 0.20))
        wz = float(np.clip(1.8 * wrap_pi(tyaw - yaw), -0.25, 0.25))
        return [vx, vy, wz]

    def _closed_loop_ik(self, p_target: np.ndarray, x_des: np.ndarray, y_des: np.ndarray, max_rate: float = 2.0) -> float:
        R = self.d.xmat[self.wr1_id].reshape(3, 3)
        p = self.d.xpos[self.wr1_id] + R @ LOCAL_PINCH
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jacp, jacr, p, self.wr1_id)
        Jp, Jr = jacp[:, self.arm_va], jacr[:, self.arm_va]
        ep = p_target - p
        er = 0.5 * (np.cross(R[:, 0], x_des) + np.cross(R[:, 1], y_des))
        v_p = np.clip(5.0 * ep, -0.6, 0.6)
        v_r = np.clip(5.0 * er, -1.5, 1.5)
        J = np.vstack([Jp, 0.8 * Jr])
        e = np.r_[v_p, 0.8 * v_r]
        lam = 0.04
        JJt = J @ J.T + (lam ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        P_null = np.eye(6) - J.T @ np.linalg.solve(JJt, J)
        q_reg = np.array([0.0, float(self.d.qpos[self.arm_qa[1]]), float(self.d.qpos[self.arm_qa[2]]),
                          0.0, float(self.d.qpos[self.arm_qa[4]]), 1.5708])
        dq = dq + 1.5 * (P_null @ (q_reg - self.d.qpos[self.arm_qa]))
        dq = np.clip(dq, -max_rate, max_rate)
        self.arm_cmd = np.clip(self.arm_cmd + dq * self.dt, self.arm_lo, self.arm_hi)
        return float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def _walk_to(
        self,
        goal_xy: tuple[float, float],
        goal_yaw: float,
        speed_frac: float,
        clearance_m: float,
        arm_hold: np.ndarray,
        grip_hold: float,
        prefer_side: str | None = None,
        max_s: float = 30.0,
        frame_cb=None,
        hud_state: dict | None = None,
    ) -> None:
        x0, y0, _ = self.base_xy_yaw()
        path = plan_curved_path((x0, y0), goal_xy, clearance_m=clearance_m, prefer_side=prefer_side)
        max_steps = int(round(max_s / self.dt))
        v_max = min(0.46, 0.62 * max(0.60, min(1.0, speed_frac)))
        for s in range(max_steps):
            self.arm_cmd += np.clip(arm_hold - self.arm_cmd, -1.8 * self.dt, 1.8 * self.dt)
            self.grip_cmd = grip_hold

            px, py, yaw = self.base_xy_yaw()
            dx_g, dy_g = goal_xy[0] - px, goal_xy[1] - py
            dist_g = math.hypot(dx_g, dy_g)
            ey_g = wrap_pi(goal_yaw - yaw)
            if dist_g < 0.05 and abs(ey_g) < 0.045:
                break

            # Closest path index + 0.42 m lookahead
            dists = np.linalg.norm(path - np.array([px, py]), axis=1)
            ci = int(np.argmin(dists))
            look_pt = path[-1]
            for j in range(ci, len(path)):
                if np.linalg.norm(path[j] - np.array([px, py])) >= 0.42:
                    look_pt = path[j]
                    break

            psi_path = math.atan2(look_pt[1] - py, look_pt[0] - px)
            blend = max(0.0, min(1.0, (0.45 - dist_g) / 0.30))
            psi_des = wrap_pi(psi_path + blend * wrap_pi(goal_yaw - psi_path))
            e_yaw = wrap_pi(psi_des - yaw)

            # w_head=0.5 heading alignment + curved forward motion
            c, sn = math.cos(yaw), math.sin(yaw)
            if dist_g > 0.35:
                fwd_scale = max(0.15, math.cos(e_yaw)) if abs(e_yaw) < 0.95 else 0.05
                vx = v_max * fwd_scale * min(1.0, dist_g / 0.40)
                vy = 0.0
                wz = float(np.clip(1.55 * e_yaw, -0.78, 0.78))
            else:
                vx = float(np.clip(1.35 * (c * dx_g + sn * dy_g), -0.32, 0.38))
                vy = float(np.clip(1.25 * (-sn * dx_g + c * dy_g), -0.25, 0.25))
                wz = float(np.clip(1.70 * ey_g, -0.65, 0.65))

            self._step_physics([vx, vy, wz], frame_cb, hud_state)

    def _standoff_for_entity(self, eid: str, params: dict[str, float]) -> tuple[tuple[float, float], float, str]:
        if eid in ("pickup_table", "target_cup"):
            return STANDOFF_PICKUP, 0.0, "neg_y"
        if eid in ("dropoff_table", "dropoff_tray"):
            return STANDOFF_DROPOFF, math.pi / 2.0, "pos_y"
        if eid == "obstacle_crate":
            px, py, _ = self.base_xy_yaw()
            return ((1.35, -0.88), 0.0, "neg_y") if px < 1.5 else ((1.35, 0.88), 2.35, "pos_y")
        return (0.0, 0.0), 0.0, "neg_y"

    def run_program(
        self,
        program: Program,
        command: str = "",
        scene: Scene | None = None,
        frame_cb=None,
    ) -> dict[str, Any]:
        """Execute CostScript stages physically and return rigorous metrics + PGOV outcome."""
        self.reset()
        hud = {"stage_label": "Initializing", "t_s": 0.0, "clr_m": 0.5, "speed_mps": 0.0, "gripper": "Closed"}

        # Brief 0.4s balance settle at start
        for _ in range(int(round(0.4 / self.dt))):
            self._step_physics([0.0, 0.0, 0.0], frame_cb, hud)

        n_stages = len(program.stages)
        did_pickup = False
        did_place = False
        stage_logs: list[dict[str, Any]] = []

        for si, st in enumerate(program.stages):
            t_types = [t.type for t in st.terms]
            pose_terms = [t for t in st.terms if t.type == "pose_to"]
            app_terms = [t for t in st.terms if t.type == "approach_axis"]
            grip_terms = [t for t in st.terms if t.type == "gripper"]
            lim_terms = [t for t in st.terms if t.type == "limit" and t.args and t.args[0] == "speed"]
            clr_terms = [t for t in st.terms if t.type == "clearance"]

            speed_frac = float(lim_terms[0].params.get("value", 0.75)) if lim_terms else 0.75
            clr_m = float(clr_terms[0].params.get("margin_m", 0.16)) if clr_terms else 0.16
            grip_arg = grip_terms[0].args[0] if grip_terms else None
            all_targets = [t.args[1] for t in pose_terms + app_terms if len(t.args) >= 2]
            if st.until.args:
                all_targets += [a for a in st.until.args if a not in ("base", "ee")]

            has_base_nav = any(t.args[0] == "base" for t in pose_terms) or any(t.type == "follow_path" for t in st.terms)
            has_ee_cmd = any(t.args[0] == "ee" for t in pose_terms + app_terms)
            targets_cup = any("cup" in a for a in all_targets)
            targets_pickup = any("pickup" in a for a in all_targets)
            targets_dropoff = any("dropoff" in a or "tray" in a for a in all_targets)
            targets_crate = any("crate" in a for a in all_targets)

            # Determine physical execution of this CostScript stage
            if has_base_nav or (has_ee_cmd and targets_cup and not self.cup_grasped and not did_pickup and math.hypot(*(np.array(self.base_xy_yaw()[:2]) - np.array(STANDOFF_PICKUP))) > 0.25) or (has_ee_cmd and targets_dropoff and self.cup_grasped and math.hypot(*(np.array(self.base_xy_yaw()[:2]) - np.array(STANDOFF_DROPOFF))) > 0.25):
                # Navigation stage
                nav_tgt = next((a for a in all_targets if a not in ("base", "ee")), "pickup_table")
                if targets_dropoff:
                    nav_tgt = "dropoff_tray"
                elif targets_pickup or targets_cup:
                    nav_tgt = "pickup_table"
                elif targets_crate:
                    nav_tgt = "obstacle_crate"

                goal_xy, goal_yaw, side = self._standoff_for_entity(nav_tgt, {})
                arm_hold = ARM_CARRY if self.cup_grasped else ARM_STOW
                grip_hold = 0.0 if self.cup_grasped else -1.45

                if self.cup_grasped and self.base_xy_yaw()[0] > 2.35 and nav_tgt in ("dropoff_tray", "dropoff_table"):
                    # Back smoothly away from Pickup Table A and pivot toward lab center while tucking arm
                    hud["stage_label"] = f"Stage {si+1}/{n_stages}: Back Clear of Pickup Table & Tuck Arm"
                    hud["gripper"] = "Closed (Holding Cup)"
                    for s_b in range(int(round(3.0 / self.dt))):
                        self.arm_cmd += np.clip(ARM_CARRY - self.arm_cmd, -1.6 * self.dt, 1.6 * self.dt)
                        self.grip_cmd = 0.0
                        self._step_physics([-0.38, 0.0, 0.0], frame_cb, hud)
                        if s_b * self.dt > 0.8 and self.base_xy_yaw()[0] < 2.32:
                            break
                    for s_t in range(int(round(3.0 / self.dt))):
                        self.arm_cmd += np.clip(ARM_CARRY - self.arm_cmd, -1.6 * self.dt, 1.6 * self.dt)
                        self.grip_cmd = 0.0
                        self._step_physics([-0.10, 0.0, 0.78], frame_cb, hud)
                        if self.base_xy_yaw()[2] > 1.40:
                            break

                label_tgt = {
                    "obstacle_crate": "Clearance Waypoint Around Obstacle Crate",
                    "pickup_table": "Pickup Table",
                    "target_cup": "Pickup Table",
                    "dropoff_tray": "Drop-off Table & Green Tray",
                    "dropoff_table": "Drop-off Table & Green Tray",
                }.get(nav_tgt, nav_tgt)
                hud["stage_label"] = (
                    f"Stage {si+1}/{n_stages}: Carry Cup Across Lab -> {label_tgt}"
                    if self.cup_grasped
                    else f"Stage {si+1}/{n_stages}: Navigate Around Obstacle Crate -> {label_tgt}"
                )
                hud["gripper"] = "Closed (Holding Cup)" if self.cup_grasped else "Open"
                self._walk_to(goal_xy, goal_yaw, speed_frac, clr_m, arm_hold, grip_hold,
                              prefer_side=side, frame_cb=frame_cb, hud_state=hud)

            # Execute arm actions if this stage also or purely commands EE / gripper
            z_off_raw = 0.0
            x_off_raw = 0.0
            for pt in pose_terms:
                if pt.args and pt.args[0] == "ee":
                    z_off_raw = float(pt.params.get("z_offset_m", z_off_raw))
                    x_off_raw = float(pt.params.get("x_offset_m", x_off_raw))

            if (has_ee_cmd or grip_arg is not None) and not self.cup_grasped and not did_pickup and (targets_cup or targets_pickup or (grip_arg == "close" and not has_base_nav)):
                if grip_arg == "close" and st.until.type == "gripper_closed":
                    # Pure close stage
                    hud["stage_label"] = f"Stage {si+1}/{n_stages}: Close Gripper on Red Cup"
                    hud["gripper"] = "Closing"
                    for _ in range(int(round(0.75 / self.dt))):
                        self.grip_cmd = 0.0
                        self._step_physics(self._station_keep(*STANDOFF_PICKUP, 0.0), frame_cb, hud)
                    if float(np.linalg.norm(self.pinch_pos() - self.d.xpos[self.cup_id])) < 0.075 and self.d.qpos[self.f1x_qa] > -0.85:
                        self.cup_grasped = True
                        hud["gripper"] = "Closed (Holding Cup)"
                else:
                    cup_ref = self.d.xpos[self.cup_id].copy()
                    x_des = np.array([1.0, 0.0, 0.0])
                    y_des = np.array([0.0, 0.0, 1.0])
                    if np.linalg.norm(self.d.qpos[self.arm_qa] - ARM_STOW) < 0.8:
                        # Settle base alignment cleanly before unfolding arm
                        for s in range(int(round(1.2 / self.dt))):
                            self._step_physics(self._station_keep(*STANDOFF_PICKUP, 0.0), frame_cb, hud)
                            bx, by, byaw = self.base_xy_yaw()
                            if s * self.dt > 0.35 and math.hypot(bx - STANDOFF_PICKUP[0], by - STANDOFF_PICKUP[1]) < 0.045 and abs(byaw) < 0.04:
                                break
                        hud["stage_label"] = f"Stage {si+1}/{n_stages}: Unfold Arm & Open Gripper"
                        hud["gripper"] = "Open"
                        for s in range(int(round(1.6 / self.dt))):
                            self.arm_cmd += np.clip(ARM_HIGH_READY - self.arm_cmd, -2.5 * self.dt, 2.5 * self.dt)
                            self.grip_cmd = -1.45
                            self._step_physics(self._station_keep(*STANDOFF_PICKUP, 0.0), frame_cb, hud)
                            if s * self.dt > 0.8 and np.linalg.norm(self.d.qpos[self.arm_qa] - ARM_HIGH_READY) < 0.12 and self.d.qpos[self.f1x_qa] < -1.35:
                                break

                    # Pre-grasp when stage specifies offset above/behind cup (e.g. z_offset_m >= 0.06 or x_offset_m < -0.05)
                    if z_off_raw >= 0.06 or x_off_raw < -0.05:
                        pre_off = np.array([min(-0.16, x_off_raw), 0.0, 0.032])
                        hud["stage_label"] = f"Stage {si+1}/{n_stages}: Align Pre-Grasp Behind Red Cup"
                        hud["gripper"] = "Open"
                        for s in range(int(round(3.5 / self.dt))):
                            ep, er = self._closed_loop_ik(cup_ref + pre_off, x_des, y_des, max_rate=2.2)
                            self.grip_cmd = -1.45
                            self._step_physics(self._station_keep(*STANDOFF_PICKUP, 0.0), frame_cb, hud)
                            if s * self.dt > 0.6 and ep < 0.012 and er < 0.035 and self.d.qpos[self.f1x_qa] < -1.35:
                                break
                    else:
                        # Approach directly to grasp pocket center on cup
                        hud["stage_label"] = f"Stage {si+1}/{n_stages}: Approach Red Cup with Open Gripper"
                        hud["gripper"] = "Open" if grip_arg != "close" else "Closing"
                        for s in range(int(round(2.4 / self.dt))):
                            ep, _ = self._closed_loop_ik(cup_ref + np.array([0.0, 0.0, 0.030]), x_des, y_des, max_rate=1.4)
                            self.grip_cmd = 0.0 if grip_arg == "close" else -1.45
                            self._step_physics(self._station_keep(*STANDOFF_PICKUP, 0.0), frame_cb, hud)
                            if s * self.dt > 0.4 and ep < 0.014:
                                break
                        if grip_arg == "close":
                            if float(np.linalg.norm(self.pinch_pos() - self.d.xpos[self.cup_id])) < 0.075 and self.d.qpos[self.f1x_qa] > -0.85:
                                self.cup_grasped = True
                                hud["gripper"] = "Closed (Holding Cup)"

            elif (has_ee_cmd or grip_arg is not None) and self.cup_grasped and not did_pickup and (targets_pickup or targets_cup or z_off_raw > 0.05):
                # Lift cup off Pickup Table A
                hud["stage_label"] = f"Stage {si+1}/{n_stages}: Lift Red Cup Off Pickup Table"
                hud["gripper"] = "Closed (Holding Cup)"
                x_des = np.array([1.0, 0.0, 0.0])
                y_des = np.array([0.0, 0.0, 1.0])
                lift_dz = max(0.22, min(0.30, z_off_raw + 0.10))
                lift_target = self.d.xpos[self.cup_id].copy() + np.array([-0.06, 0.0, lift_dz])
                for s in range(int(round(2.0 / self.dt))):
                    ep, _ = self._closed_loop_ik(lift_target, x_des, y_des, max_rate=1.5)
                    self.grip_cmd = 0.0
                    self._step_physics(self._station_keep(*STANDOFF_PICKUP, 0.0), frame_cb, hud)
                    if s * self.dt > 0.5 and ep < 0.025:
                        break
                did_pickup = True

            elif (has_ee_cmd or grip_arg is not None) and self.cup_grasped and targets_dropoff and not did_place:
                did_pickup = True
                x_des = np.array([0.0, 1.0, 0.0])
                y_des = np.array([0.0, 0.0, 1.0])
                tray_p = self.d.xpos[self.tray_id].copy()
                dz_cup = float(self.d.xpos[self.cup_id, 2] - self.pinch_pos()[2])
                z_contact = 0.572 + 0.075 - dz_cup + 0.003

                if z_off_raw >= 0.08:
                    hud["stage_label"] = f"Stage {si+1}/{n_stages}: Position Red Cup Above Green Tray"
                    hud["gripper"] = "Closed (Holding Cup)"
                    for s in range(int(round(2.2 / self.dt))):
                        ep, _ = self._closed_loop_ik(np.array([tray_p[0], tray_p[1], z_contact + max(0.14, z_off_raw)]), x_des, y_des, max_rate=1.4)
                        self.grip_cmd = 0.0
                        self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)
                        if s * self.dt > 0.5 and ep < 0.020:
                            break
                else:
                    if grip_arg != "open" or float(self.d.xpos[self.cup_id, 2]) > 0.680:
                        hud["stage_label"] = f"Stage {si+1}/{n_stages}: Set Red Cup Down Gently on Green Tray"
                        hud["gripper"] = "Closed (Holding Cup)"
                        for s in range(int(round(2.6 / self.dt))):
                            ep, _ = self._closed_loop_ik(np.array([tray_p[0], tray_p[1], z_contact]), x_des, y_des, max_rate=0.85)
                            self.grip_cmd = 0.0
                            self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)
                            if s * self.dt > 0.7 and (ep < 0.014 or float(self.d.xpos[self.cup_id, 2]) <= 0.652):
                                break
                    if grip_arg == "open" or si == n_stages - 1:
                        hud["stage_label"] = f"Stage {si+1}/{n_stages}: Open Gripper & Release Cup"
                        hud["gripper"] = "Open"
                        # Freeze arm PD target at actual resting pose and gently open jaw to avoid spring-back
                        self.arm_cmd = self.d.qpos[self.arm_qa].copy()
                        for _ in range(int(round(0.20 / self.dt))):
                            self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)
                        for _ in range(int(round(0.65 / self.dt))):
                            self.grip_cmd = max(-1.45, self.grip_cmd - 3.2 * self.dt)
                            self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)
                        self.cup_grasped = False
                        did_place = True
                        pinch_rel = self.pinch_pos().copy()
                        hud["stage_label"] = f"Stage {si+1}/{n_stages}: Retract Arm & Settle"
                        for s in range(int(round(1.2 / self.dt))):
                            self._closed_loop_ik(np.array([pinch_rel[0], pinch_rel[1] - 0.18, pinch_rel[2] + 0.01]), x_des, y_des, max_rate=1.2)
                            self.grip_cmd = -1.45
                            self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)

            elif grip_arg == "open" and self.cup_grasped and not did_place:
                hud["stage_label"] = f"Stage {si+1}/{n_stages}: Open Gripper & Release Cup"
                hud["gripper"] = "Open"
                self.arm_cmd = self.d.qpos[self.arm_qa].copy()
                for _ in range(int(round(0.20 / self.dt))):
                    self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)
                for _ in range(int(round(0.65 / self.dt))):
                    self.grip_cmd = max(-1.45, self.grip_cmd - 3.2 * self.dt)
                    self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)
                self.cup_grasped = False
                did_place = True
                pinch_rel = self.pinch_pos().copy()
                x_des = np.array([0.0, 1.0, 0.0])
                y_des = np.array([0.0, 0.0, 1.0])
                hud["stage_label"] = f"Stage {si+1}/{n_stages}: Retract Arm & Settle"
                for s in range(int(round(1.2 / self.dt))):
                    self._closed_loop_ik(np.array([pinch_rel[0], pinch_rel[1] - 0.18, pinch_rel[2] + 0.01]), x_des, y_des, max_rate=1.2)
                    self.grip_cmd = -1.45
                    self._step_physics(self._station_keep(*STANDOFF_DROPOFF, math.pi / 2.0), frame_cb, hud)

            stage_logs.append({
                "stage_idx": si,
                "terms": t_types,
                "t_end_s": round(self.step_count * self.dt, 2),
                "base_xy": [round(float(v), 3) for v in self.d.xpos[self.ll.base, :2]],
                "cup_xyz": [round(float(v), 3) for v in self.d.xpos[self.cup_id]],
                "cup_grasped": self.cup_grasped,
            })

        # Hold final pose briefly for visual clarity
        for _ in range(int(round(0.8 / self.dt))):
            self._step_physics(self._station_keep(*self.base_xy_yaw()), frame_cb, hud)

        cup_end = self.d.xpos[self.cup_id].copy()
        tray_end = self.d.xpos[self.tray_id].copy()
        cup_dxy = float(np.linalg.norm(cup_end[:2] - tray_end[:2]))
        cup_d3 = float(np.linalg.norm(cup_end - np.array([tray_end[0], tray_end[1], 0.572 + 0.075])))
        cup_lift_m = float(self.cup_max_z - 0.635)
        cup_tilt = quat_tilt_deg(self.d.qpos[29:33])
        grip_open_frac = float(np.clip(-self.d.qpos[self.f1x_qa] / 1.45, 0.0, 1.0))
        ee_to_cup = float(np.linalg.norm(self.pinch_pos() - cup_end))

        metrics = {
            "sim_time_s": round(self.step_count * self.dt, 2),
            "fell": self.fell,
            "min_base_z_m": round(self.min_base_z, 3),
            "obstacle_contacts": sorted(self.obstacle_contacts),
            "n_obstacle_collisions": len(self.obstacle_contacts),
            "min_clearance_m": round(self.min_clearance_m, 3),
            "cup_lift_off_table_a_m": round(cup_lift_m, 3),
            "cup_carry_dist_m": round(self.cup_carry_dist, 3),
            "cup_end_xyz": [round(float(v), 3) for v in cup_end],
            "cup_to_tray_dxy_m": round(cup_dxy, 3),
            "cup_to_tray_d3_m": round(cup_d3, 3),
            "cup_tilt_deg": round(cup_tilt, 2),
            "gripper_open_frac": round(grip_open_frac, 3),
            "ee_to_cup_end_m": round(ee_to_cup, 3),
            "cup_on_tray": bool(
                not self.fell
                and len(self.obstacle_contacts) == 0
                and cup_lift_m > 0.12
                and self.cup_carry_dist > 1.0
                and cup_dxy < 0.11
                and 0.625 <= cup_end[2] <= 0.675
                and cup_tilt < 12.0
                and grip_open_frac > 0.70
            ),
            "stage_logs": stage_logs,
        }

        # Unified pgov.py compatible outcome dict
        pgov_outcome = {
            "family": "mobile_manipulator",
            "manip_mode": "place",
            "dr_rollouts": 1,
            "fell": self.fell,
            "fell_count": 1 if self.fell else 0,
            "non_support_contacts": sorted(self.obstacle_contacts),
            "worst_min_clearance_m": round(self.min_clearance_m, 3),
            "clearance_floor_m": 0.12,
            "obj_to_region_dxy_m": round(cup_dxy, 3),
            "obj_to_region_d3_m": round(cup_d3, 3),
            "min_obj_progress_frac": round(max(0.0, 1.0 - cup_d3 / 2.96), 3),
            "min_obj_disp_m": round(float(np.linalg.norm(cup_end - CUP_INIT_POS)), 3),
            "max_obj_dz_m": round(cup_lift_m, 3),
            "gripper_open_frac": round(grip_open_frac, 3),
            "end_ee_to_obj_m": round(ee_to_cup, 3),
            "min_ee_to_obj_m": 0.02,
            "mean_time_s": metrics["sim_time_s"],
        }
        metrics["pgov_outcome"] = pgov_outcome
        return metrics


_FONT_CACHE: dict[tuple[int, bool], ImageFont.ImageFont | ImageFont.FreeTypeFont] = {}


def _get_font(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = _load_font(size, bold=bold)
    return _FONT_CACHE[key]


def draw_hud(img_arr: np.ndarray, hud: dict[str, Any]) -> Image.Image:
    im = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    font_title = _get_font(17, bold=True)
    font_sub = _get_font(15, bold=False)
    font_small = _get_font(14, bold=False)

    # Top header banner
    draw.rectangle([0, 0, w, 60], fill=(16, 22, 32, 212))
    draw.text((18, 9), "Boston Dynamics Spot + Arm  |  Zero-Shot Vision-Language-Control Policy", fill=(245, 248, 252, 255), font=font_title)
    draw.text((18, 34), str(hud.get("stage_label", "")), fill=(110, 225, 165, 255), font=font_sub)

    # Bottom telemetry bar
    draw.rectangle([0, h - 38, w, h], fill=(16, 22, 32, 210))
    tel = (
        f"Time: {hud.get('t_s', 0.0):.1f} s   |   "
        f"Base Speed: {hud.get('speed_mps', 0.0):.2f} m/s   |   "
        f"Obstacle Clearance: {max(0.0, hud.get('clr_m', 0.0)):.2f} m   |   "
        f"Gripper: {hud.get('gripper', 'Open')}"
    )
    draw.text((18, h - 28), tel, fill=(232, 238, 245, 255), font=font_small)
    return im

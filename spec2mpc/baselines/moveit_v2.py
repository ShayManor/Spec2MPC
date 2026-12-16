"""moveit_stack baseline on the v2 arm tasks, the arm counterpart of nav_stack (nav_v2.py): an orchestrator plus a stock
MoveIt 2 (ROS 2 Jazzy) move_group plans, and a joint trajectory controller executes the plan in the same closed loop
as the program evals.

The orchestrator reads the public view only. The command names the target and nothing else is taken from it (style
words are ignored): reach picks the scene entity whose label is the command's noun, and when several share it, the
one whose rendered colour (the entity's first geom rgba, as a camera sees it) is nearest the command's colour word;
open_drawer picks the top or bottom drawer the command names and its handle. Goals: reach plans to the ee frame
reach_above_m above the target's top face (the task's reach goal, spec2mpc/tasks/goals.py), keeping the start ee
orientation. open_drawer: open the gripper, plan to a pregrasp pregrasp_m out from the handle along the pull
direction (the drawer frame's -x, the task's opening direction) with the gripper's
approach axis pointing into the drawer and its closing axis vertical (across the handle bar), a straight Cartesian
approach with the drawer and handle removed from the collision world, close, a straight Cartesian pull by the task's
drawer travel (drawer_travel_m), and open. A robot without a gripper cannot open a drawer: a fail with that reason.

MoveIt runs its stock pipeline (scripts/moveit_lane.py, one lane per episode): OMPL RRTConnect from
moveit_configs_utils' default_configs, AddTimeOptimalParameterization, KDL kinematics, MoveGroupInterface's default
planning time, attempts, tolerances and 0.1 velocity and acceleration scaling. Only robot-description fields are set:
URDF and SRDF from the MuJoCo robot model (collision geoms, joint ranges, the joint speed limit as the family's
nominal joint speed x its max_speed_frac floor, as nav_stack's velocity limits; non-arm joints fixed where the
episode's gripper opening leaves them; SRDF collision matrix by the Setup Assistant rules: adjacent, in collision at
the start, or never in collision over srdf_samples random configurations), and the collision scene: the first
perceived scene's object and fixture boxes (nav_v2.obstacle_boxes). The sim pauses while MoveIt plans. A failed
plan is re-sent up to max_plan_tries times; then the robot holds and the episode ends. Execution: ros2_control's
joint_trajectory_controller interpolation (quintic between points with positions, velocities and accelerations)
sampled every control period into the arm's position servos, holding the last point afterwards. Episode rules as
run_episode: same plant, reset, seeds, control period and horizon; when the last phase ends (or planning fails) the
robot settles for settle_s and the episode ends. Output per (card, seed): replay_t24.py files, so check.py scores
them unchanged.

Runs inside a code snapshot (cwd and PYTHONPATH = the snapshot), like nav_v2.py:
  python moveit_v2.py --ids F --split SP --seeds N --out DIR --ros-python CMD [--lane LANE.py] [--domain D]
                      [--scale S]   (S: velocity and acceleration scaling in place of the config's)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

try:
    from spec2mpc.baselines.nav_v2 import Lane, LaneError, _cl, load_cfg as _load, obstacle_boxes
except ImportError:  # code snapshots predate the package copy: nav_v2.py beside this file
    from nav_v2 import Lane, LaneError, _cl, load_cfg as _load, obstacle_boxes

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs" / "v2" / "moveit_stack.yaml"
LANE = ROOT / "scripts" / "moveit_lane.py"
GROUP, EE_LINK = "arm", "ee_link"
COLORS = {"red": (0.85, 0.15, 0.15), "green": (0.2, 0.7, 0.25), "blue": (0.2, 0.35, 0.85),
          "yellow": (0.95, 0.85, 0.2), "orange": (0.95, 0.55, 0.15), "purple": (0.55, 0.25, 0.7),
          "white": (0.92, 0.92, 0.92), "black": (0.12, 0.12, 0.12)}  # colour words (spec2mpc/tasks/scenes.py)
DETERMINERS = {"the", "a", "an", "that", "this", "its"}


def load_cfg(path: Path | None = None) -> dict:
    return _load(Path(path or CFG_PATH))


# ---- frames ----

def quat_wxyz_to_xyzw(q) -> list[float]:
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).reshape(9))
    return q


def quat_to_mat(q_wxyz) -> np.ndarray:
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q_wxyz, np.float64))
    return R.reshape(3, 3)


def rpy(R: np.ndarray) -> tuple[float, float, float]:
    # URDF rpy (fixed axes x, y, z: R = Rz(yaw) Ry(pitch) Rx(roll))
    return (math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1.0, min(1.0, R[2, 0]))), math.atan2(R[1, 0], R[0, 0]))


def origin(pos, q_wxyz) -> str:
    r = rpy(quat_to_mat(q_wxyz))
    return f'<origin xyz="{" ".join(f"{v:.9g}" for v in pos)}" rpy="{" ".join(f"{v:.9g}" for v in r)}"/>'


def align(a_ee: np.ndarray, c_ee: np.ndarray, a_w: np.ndarray, c_w: np.ndarray) -> np.ndarray:
    # rotation (world <- ee) taking the ee-frame axes a_ee -> a_w and c_ee -> c_w (c made orthogonal to a)
    def frame(a, c):
        a = a / np.linalg.norm(a)
        c = c - a * float(a @ c)
        c = c / np.linalg.norm(c)
        return np.c_[a, c, np.cross(a, c)]
    return frame(np.asarray(a_w, float), np.asarray(c_w, float)) @ frame(np.asarray(a_ee, float),
                                                                        np.asarray(c_ee, float)).T


# ---- robot description (URDF / SRDF from the MuJoCo robot model) ----

def stl(verts: np.ndarray, faces: np.ndarray) -> bytes:
    # binary STL of a triangle mesh (verts [n, 3], faces [m, 3])
    tri = verts[faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    return b"\0" * 80 + np.uint32(len(tri)).tobytes() + rec.tobytes()


def _hull(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import ConvexHull
    h = ConvexHull(pts)
    f = h.simplices.copy()
    c = pts.mean(axis=0)
    flip = np.einsum("ij,ij->i", np.cross(pts[f[:, 1]] - pts[f[:, 0]], pts[f[:, 2]] - pts[f[:, 0]]),
                     pts[f[:, 0]] - c) < 0
    f[flip] = f[flip][:, ::-1]  # outward normals
    return pts, f


def _sphere_pts(n: int = 12) -> np.ndarray:
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False))
    return np.unique(np.round(np.c_[(np.sin(th) * np.cos(ph)).ravel(), (np.sin(th) * np.sin(ph)).ravel(),
                                    np.cos(th).ravel()], 9), axis=0)


def geom_shape(m, g: int) -> tuple[str, object]:
    # collision geom g -> ("box" | "sphere" | "cylinder", URDF attrs) or ("mesh", (verts, faces)), geom frame
    import mujoco
    t, s = int(m.geom_type[g]), m.geom_size[g]
    G = mujoco.mjtGeom
    if t == G.mjGEOM_BOX:
        return "box", {"size": " ".join(f"{2 * v:.9g}" for v in s)}
    if t == G.mjGEOM_SPHERE:
        return "sphere", {"radius": f"{s[0]:.9g}"}
    if t == G.mjGEOM_CYLINDER:
        return "cylinder", {"radius": f"{s[0]:.9g}", "length": f"{2 * s[1]:.9g}"}
    if t == G.mjGEOM_CAPSULE:
        p = _sphere_pts() * s[0]
        return "mesh", _hull(np.r_[p + [0, 0, s[1]], p - [0, 0, s[1]]])
    if t == G.mjGEOM_ELLIPSOID:
        return "mesh", _hull(_sphere_pts() * s[:3])
    if t == G.mjGEOM_MESH:
        i = int(m.geom_dataid[g])
        v0, nv, f0, nf = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        return "mesh", (np.asarray(m.mesh_vert[v0:v0 + nv], np.float64), np.asarray(m.mesh_face[f0:f0 + nf]))
    raise ValueError(f"geom type {t} has no URDF shape")


def arm_joints(m, robot) -> list[int]:
    # joints of the non-gripper position servos, in actuator order
    import mujoco
    from spec2mpc.mpc.sampling.stages import gripper_actuators
    grip = set(gripper_actuators(m, robot.actuators))
    return [int(m.actuator_trnid[i, 0]) for i in range(m.nu) if i not in grip
            and int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)]


def _jname(m, j: int) -> str:
    import mujoco
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)


def _bname(m, b: int) -> str:
    import mujoco
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"


def collision_geoms(m) -> dict[int, list[int]]:
    # body -> its collision geoms (contype or conaffinity set), robot bodies only (the robot model)
    out: dict[int, list[int]] = {}
    for g in range(m.ngeom):
        if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] > 0:
            out.setdefault(int(m.geom_bodyid[g]), []).append(g)
    return out


def robot_urdf(m, robot, q: np.ndarray, vmax: float) -> tuple[str, dict[str, str], list[str]]:
    # MuJoCo robot model at joint positions q [nq] -> (URDF, {mesh file: base64 STL}, arm joint names). Arm joints
    # (hinge -> revolute, or continuous when unlimited; slide -> prismatic) keep the body frame as the joint origin;
    # every other body is welded where q leaves it. The ee frame is a fixed link at the robot's ee site or body.
    import mujoco
    from spec2mpc.robots.v2.registry import frame_ref
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    arm = arm_joints(m, robot)
    geoms = collision_geoms(m)
    links, joints, meshes = ['<link name="world"/>'], [], {}
    for b in range(1, m.nbody):
        name, parent = _bname(m, b), int(m.body_parentid[b])
        vis = []
        for g in geoms.get(b, []):
            kind, a = geom_shape(m, g)
            if kind == "mesh":
                fn = f"{name}_g{g}.stl"
                meshes[fn] = base64.b64encode(stl(*a)).decode()
                el = f'<mesh filename="file://MESHDIR/{fn}"/>'
            else:
                el = f"<{kind} " + " ".join(f'{k}="{v}"' for k, v in a.items()) + "/>"
            vis.append(f"<collision>{origin(m.geom_pos[g], m.geom_quat[g])}<geometry>{el}</geometry></collision>")
        links.append(f'<link name="{name}">' + "".join(vis) + "</link>")
        js = [j for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])] if m.body_jntnum[b] else []
        pname = "world" if parent == 0 else _bname(m, parent)
        aj = [j for j in js if j in arm]
        if aj:
            j = aj[0]
            assert len(js) == 1 and np.allclose(m.jnt_pos[j], 0) and m.qpos0[m.jnt_qposadr[j]] == 0, name
            typ = "prismatic" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else (
                "revolute" if m.jnt_limited[j] else "continuous")
            lim = f'<limit effort="100" velocity="{vmax:.9g}"' + (
                f' lower="{m.jnt_range[j, 0]:.9g}" upper="{m.jnt_range[j, 1]:.9g}"/>' if typ != "continuous" else "/>")
            joints.append(f'<joint name="{_jname(m, j)}" type="{typ}"><parent link="{pname}"/><child link="{name}"/>'
                          f'{origin(m.body_pos[b], m.body_quat[b])}<axis xyz="{" ".join(f"{v:.9g}" for v in m.jnt_axis[j])}"/>'
                          f"{lim}</joint>")
        else:  # welded at q: pose relative to the parent body
            Rp = d.xmat[parent].reshape(3, 3)
            pos = Rp.T @ (d.xpos[b] - d.xpos[parent])
            rq = mat_to_quat_wxyz(Rp.T @ d.xmat[b].reshape(3, 3))
            joints.append(f'<joint name="fixed_{name}" type="fixed"><parent link="{pname}"/><child link="{name}"/>'
                          f"{origin(pos, rq)}</joint>")
    kind, ref = frame_ref(robot, "ee")
    obj = {"site": mujoco.mjtObj.mjOBJ_SITE, "body": mujoco.mjtObj.mjOBJ_BODY}[kind]
    i = mujoco.mj_name2id(m, obj, ref)
    eb, ep, eq = (int(m.site_bodyid[i]), m.site_pos[i], m.site_quat[i]) if kind == "site" else (i, np.zeros(3),
                                                                                              np.array([1., 0, 0, 0]))
    links.append(f'<link name="{EE_LINK}"/>')
    joints.append(f'<joint name="fixed_{EE_LINK}" type="fixed"><parent link="{_bname(m, eb)}"/>'
                  f'<child link="{EE_LINK}"/>{origin(ep, eq)}</joint>')
    urdf = f'<?xml version="1.0"?><robot name="{robot.name}">' + "".join(links + joints) + "</robot>"
    return urdf, meshes, [_jname(m, j) for j in arm]


def collision_matrix(m, robot, q: np.ndarray, n_samples: int, seed: int = 0) -> list[tuple[str, str, str]]:
    # Setup Assistant rules over link pairs with collision geoms: Adjacent (parent and child), Default (in collision
    # at q), Never (no contact over n_samples uniform random arm configurations) -> [(link, link, reason)]
    import mujoco
    geoms = collision_geoms(m)
    bodies = sorted(geoms)
    arm = arm_joints(m, robot)
    d = mujoco.MjData(m)

    def touching(qq: np.ndarray) -> set:
        d.qpos[:] = qq
        mujoco.mj_kinematics(m, d)
        hit = set()
        for ia, a in enumerate(bodies):
            for b in bodies[ia + 1:]:
                if any(mujoco.mj_geomDistance(m, d, ga, gb, 0.0, None) < 0 for ga in geoms[a] for gb in geoms[b]):
                    hit.add((a, b))
        return hit

    out = {}
    for a in bodies:
        for b in bodies:
            if a < b and (m.body_parentid[a] == b or m.body_parentid[b] == a):
                out[(a, b)] = "Adjacent"
    for p in touching(q):
        out.setdefault(p, "Default")
    rng = np.random.default_rng(seed)
    ever = set()
    for _ in range(n_samples):
        qq = np.array(q, np.float64)
        for j in arm:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-math.pi, math.pi)
            qq[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        ever |= touching(qq)
    for ia, a in enumerate(bodies):
        for b in bodies[ia + 1:]:
            if (a, b) not in ever:
                out.setdefault((a, b), "Never")
    return [(_bname(m, a), _bname(m, b), r) for (a, b), r in sorted(out.items())]


def robot_srdf(robot, pairs: list[tuple[str, str, str]]) -> str:
    dis = "".join(f'<disable_collisions link1="{a}" link2="{b}" reason="{r}"/>' for a, b, r in pairs)
    return (f'<?xml version="1.0"?><robot name="{robot.name}"><group name="{GROUP}"><chain base_link="world" '
            f'tip_link="{EE_LINK}"/></group>{dis}</robot>')


def move_group_overrides(joint_names: list[str], vmax: float, cfg: dict) -> dict:
    # robot-description parameters (the Setup Assistant's joint_limits.yaml and kinematics.yaml for this robot);
    # Jazzy's time parameterization needs acceleration limits, which the MJCF does not state
    return {"robot_description_planning": {"joint_limits": {
                j: {"has_velocity_limits": True, "max_velocity": float(vmax), "has_acceleration_limits": True,
                    "max_acceleration": float(cfg["max_accel_radps2"])} for j in joint_names}},
            "robot_description_kinematics": {GROUP: dict(cfg["kinematics"])}}


# ---- orchestrator goals (command and perceived scene only) ----

def resolve_target(command: str, scene, color_of) -> tuple[object | None, str]:
    # reach target: the entity whose label is the command's noun (a label after an article or a colour word first, so
    # "as fast as you can" names no can; then the longest label); ties broken by the colour word against the rendered
    # rgba (color_of(entity id) -> rgb or None) -> (entity or None, reason)
    words = re.findall(r"[a-z']+", command.lower())
    cand = [e for e in scene.entities if e.kind in ("object", "fixture", "region") and e.label]
    best, best_key = None, None
    for e in cand:
        lw = e.label.lower().split()
        n = len(lw)
        at = [k for k in range(len(words) - n + 1) if words[k:k + n] == lw]
        key = (any(k > 0 and (words[k - 1] in COLORS or words[k - 1] in DETERMINERS) for k in at), n)
        if at and (best_key is None or key > best_key):
            best, best_key = lw, key
    if best is None:
        return None, "no scene entity named in the command"
    hits = [e for e in cand if e.label.lower().split() == best]
    if len(hits) == 1:
        return hits[0], ""
    col = next((w for w in words if w in COLORS), None)
    if col is None:
        return None, f"{len(hits)} entities labelled {' '.join(best)!r} and no colour word"
    rgb = {e.id: color_of(e.id) for e in hits}
    hits = [e for e in hits if rgb[e.id] is not None]
    if not hits:
        return None, "no rendered colour for the candidates"
    return min(hits, key=lambda e: float(np.linalg.norm(np.asarray(rgb[e.id]) - COLORS[col]))), ""


def reach_goal(target, ee_quat_wxyz, hover_m: float) -> list[float]:
    # ee pose [x, y, z, qx, qy, qz, qw]: hover_m above the target's top face (goals.py _reach), the start ee orientation
    top = float(target.pose[2]) + (float(target.extent[2]) if target.extent is not None else 0.0)
    return [float(target.pose[0]), float(target.pose[1]), top + hover_m, *quat_wxyz_to_xyzw(ee_quat_wxyz)]


def pick_drawer(command: str, scene):
    # the drawer the command names (top = highest, bottom = lowest; else the first) and its handle
    drawers = [e for e in scene.entities if e.label == "drawer" and e.kind == "fixture"]
    if not drawers:
        return None, None
    w = set(re.findall(r"[a-z]+", command.lower()))
    if "bottom" in w or "lowest" in w or "lower" in w:
        dr = min(drawers, key=lambda e: float(e.pose[2]))
    elif "top" in w or "upper" in w or "highest" in w:
        dr = max(drawers, key=lambda e: float(e.pose[2]))
    else:
        dr = drawers[0]
    h = next((e for e in scene.entities if e.id == f"{dr.id}_handle"), None)
    return dr, h


def drawer_goals(drawer, handle, R_grasp: np.ndarray, cfg: dict) -> dict:
    # pregrasp, grasp and pulled ee poses [7] for the handle; the pull runs along the drawer frame's -x (the task's
    # opening direction: goals.py closes a drawer along +x) by the task's drawer travel
    u = -quat_to_mat(drawer.pose[3:7])[:, 0]
    u = np.r_[u[:2] / np.linalg.norm(u[:2]), 0.0]
    hp = np.asarray(handle.pose[:3], float)
    travel = float(cfg["drawer_travel_m"])
    qx = quat_wxyz_to_xyzw(mat_to_quat_wxyz(R_grasp))
    return {"pull_dir": u, "pregrasp": [*(hp + u * float(cfg["pregrasp_m"])), *qx], "grasp": [*hp, *qx],
            "pulled": [*(hp + u * travel), *qx], "travel_m": travel}


def grasp_axes(m, robot, q: np.ndarray, grip: list[int]) -> tuple[np.ndarray, np.ndarray]:
    # ee-frame approach axis (last arm joint anchor -> ee frame) and closing axis (the main direction the finger
    # geoms move between the gripper joints' range ends, across the approach axis)
    import mujoco
    from spec2mpc.robots.v2.registry import frame_pose, frame_ref
    from spec2mpc.mpc.sampling.solver import _actuated_joints
    d = mujoco.MjData(m)
    js = sorted({j for i in grip for j in _actuated_joints(m, i)})

    def at(end: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d.qpos[:] = q
        for j in js if end is not None else []:
            d.qpos[m.jnt_qposadr[j]] = m.jnt_range[j, end]
        mujoco.mj_kinematics(m, d)
        ee = frame_pose(m, d, *frame_ref(robot, "ee"))
        R = quat_to_mat(ee[3:7])
        return ee, R, (d.geom_xpos - ee[:3]) @ R  # geom centres in the ee frame [ngeom, 3]
    ee, R, _ = at(None)
    a = R.T @ (ee[:3] - d.xanchor[arm_joints(m, robot)[-1]])
    a /= np.linalg.norm(a)
    dp = at(1)[2] - at(0)[2]
    dp = dp - np.outer(dp @ a, a)
    c = np.linalg.svd(dp[np.linalg.norm(dp, axis=1) > 1e-6], full_matrices=False)[2][0]
    return a, c


# ---- joint trajectory controller ----

class JTC:
    # ros2_control joint_trajectory_controller sampling: quintic between points (positions, velocities and
    # accelerations), the last point held after the end
    def __init__(self, traj: dict, names: list[str], q_now: np.ndarray | None = None, wrap: np.ndarray | None = None):
        # wrap: continuous joints (angle_wraparound): positions unwrapped along the trajectory from q_now
        idx = [traj["names"].index(n) for n in names]
        self.t = np.asarray(traj["t"], float)
        self.q = np.asarray(traj["q"], float)[:, idx]
        if wrap is not None and np.any(wrap):
            w = np.asarray(wrap, bool)
            q = np.unwrap(self.q[:, w], axis=0)
            q += 2 * np.pi * np.round((np.asarray(q_now, float)[w] - q[0]) / (2 * np.pi))
            self.q[:, w] = q
        self.v = (np.asarray(traj["qd"], float)[:, idx] if traj["qd"] and len(traj["qd"][0]) else np.zeros_like(self.q))
        self.a = (np.asarray(traj["qdd"], float)[:, idx] if traj["qdd"] and len(traj["qdd"][0])
                  else np.zeros_like(self.q))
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
        c3 = (20 * (q1 - q0) - (8 * v1 + 12 * v0) * h - (3 * a0 - a1) * h * h) / (2 * h ** 3)
        c4 = (-30 * (q1 - q0) + (14 * v1 + 16 * v0) * h + (3 * a0 - 2 * a1) * h * h) / (2 * h ** 4)
        c5 = (12 * (q1 - q0) - 6 * (v1 + v0) * h - (a1 - a0) * h * h) / (2 * h ** 5)
        return q0 + v0 * s + 0.5 * a0 * s * s + c3 * s ** 3 + c4 * s ** 4 + c5 * s ** 5


# ---- episode ----

def entity_color(m, eid: str):
    # rendered rgb of a scene entity: its first geom (<id>_g0)
    import mujoco
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{eid}_g0")
    return None if g < 0 else np.asarray(m.geom_rgba[g, :3], float)


def tight_box(e, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # the box (entity axes R) bounding the entity's perceived points -> (centre [1, 3], half-sizes [1, 3]); the
    # pose-centred extent of a table spans its legs above the top too
    loc = (np.asarray(e.points, np.float64)[:, :3] - np.asarray(e.pose[:3], np.float64)) @ R
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    return (np.asarray(e.pose[:3], np.float64) + R @ (0.5 * (lo + hi)))[None], (0.5 * (hi - lo))[None]


def scene_boxes(scene, robot_low_z: float, base_xy: np.ndarray) -> list[dict]:
    # MoveIt collision objects: the perceived scene's obstacle boxes (nav_v2.obstacle_boxes), one per box, id
    # <entity> or <entity>#k; a one-box entity with perceived points gets the box bounding them (tight_box)
    out = []
    for e in scene.entities:
        for pos, mat, ext in obstacle_boxes(scene, robot_low_z, base_xy, only={e.id}):
            if len(pos) == 1 and e.points is not None and len(e.points) >= 4:
                pos, ext = tight_box(e, mat[0])
            for k in range(len(pos)):
                out.append({"id": e.id if len(pos) == 1 else f"{e.id}#{k}", "entity": e.id,
                            "pos": [float(v) for v in pos[k]], "quat": quat_wxyz_to_xyzw(mat_to_quat_wxyz(mat[k])),
                            "size": [float(2 * v) for v in ext[k]]})
    return out


class _Loop:
    # the closed loop under a fixed control vector u (robot actuator order): step, log, horizon
    def __init__(self, env, t_end: float):
        self.env, self.t_end = env, t_end
        self.log = env._log_init()

    def run(self, u_of, dur: float) -> bool:
        # step for dur seconds under u_of(t since start) -> False if the horizon ended it
        env, t0 = self.env, float(self.env.d.time)
        while env.d.time < t0 + dur - 1e-9:
            if env.d.time >= self.t_end - 1e-9:
                return False
            env._apply(u_of(float(env.d.time) - t0))
            env._log(self.log)
        return env.d.time < self.t_end - 1e-9


def moveit_episode(card, seed: int, cfg: dict, ros_python: str, domain: int, lane: Path = LANE):
    # run_episode with MoveIt in place of the program -> (trace, status, info)
    import mujoco
    from spec2mpc.mpc.sampling.adapter import physical_limits
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import gripper_opens_high
    from spec2mpc.mpc.sampling.stages import gripper_actuators, hold_ctrl
    from spec2mpc.oracle.batch import min_clearance
    from spec2mpc.robots.v2.registry import frame_pose, frame_ref
    pub, test = card.public_view(), card.test
    robot = pub.robot
    ctl = _cl()._Direct(robot, seed)
    env = MjSimEnv(robot, seed=seed)
    env.mpc = ctl  # sets the control period (n_sub, perc_every) in reset, as the check's MPC does
    scene = env.reset(pub, seed)
    rm = env.rm
    arm = arm_joints(rm, robot)
    arm_act = [i for i in range(rm.nu) if int(rm.actuator_trnid[i, 0]) in arm
               and int(rm.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)]
    grip = gripper_actuators(rm, robot.actuators)
    qa = lambda: env.qpos()[[rm.jnt_qposadr[j] for j in arm]]  # noqa: E731 perceived arm joints
    wrap = np.array([rm.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not rm.jnt_limited[j] for j in arm])
    dd = mujoco.MjData(rm)

    def servo(q_cmd: np.ndarray) -> np.ndarray:
        # position-interface targets for joint positions q_cmd: offset by the gravity torque / kp at q_cmd
        # (stages.hold_ctrl's servo gravity hold, the programs' stop control), as a real arm's servo holds its position
        dd.qpos[:] = env.qpos()
        dd.qpos[[rm.jnt_qposadr[j] for j in arm]] = q_cmd
        mujoco.mj_forward(rm, dd)
        return hold_ctrl(rm, dd, bool(cfg["servo_gravity_hold"]))[arm_act]
    u = np.zeros(rm.nu)
    u[arm_act] = servo(qa())

    def grip_u(open_: bool):
        for i in grip:
            lo, hi = rm.actuator_ctrlrange[i]
            u[i] = hi if open_ == gripper_opens_high(rm, i) else lo
    loop = _Loop(env, float(env.d.time) + float(test.horizon_s))
    t_begin = float(env.d.time)
    info = {"reason": "", "phases": [], "plans": []}
    status, nav = "running", None
    try:
        if pub.goal == "open_drawer" and not grip:
            status, info["reason"] = "no_gripper", "the robot has no gripper to pull a drawer handle"
            raise StopIteration
        if grip:
            grip_u(True)
            if not loop.run(lambda t: u, float(cfg["gripper_open_s"])):
                raise TimeoutError
            info["phases"].append("open")
        q = env.qpos()
        vmax = physical_limits(robot)["joint_speed_radps"] * float(robot.floors.get("max_speed_frac", 1.0))
        urdf, meshes, jn = robot_urdf(rm, robot, q, vmax)
        srdf = robot_srdf(robot, collision_matrix(rm, robot, q, int(cfg["srdf_samples"]), seed))
        d = mujoco.MjData(rm)
        d.qpos[:] = q
        mujoco.mj_kinematics(rm, d)
        ee0 = frame_pose(rm, d, *frame_ref(robot, "ee"))
        low_z = float(min(e.pose[2] for e in scene.entities if e.kind == "robot_frame"))
        base = next(e for e in scene.entities if e.id == "base")
        boxes = scene_boxes(scene, low_z, np.asarray(base.pose[:2], float))
        if pub.goal == "reach":
            tgt, why = resolve_target(pub.command, scene, lambda i: entity_color(env.m, i))
            if tgt is None:
                status, info["reason"] = "no_target", why
                raise StopIteration
            info["target"] = tgt.id
            goals = [("plan", reach_goal(tgt, ee0[3:7], float(cfg["reach_above_m"])))]
        elif pub.goal == "open_drawer":
            dr, h = pick_drawer(pub.command, scene)
            if h is None:
                status, info["reason"] = "no_target", "no drawer handle in the scene"
                raise StopIteration
            info["target"] = dr.id
            a_e, c_e = grasp_axes(rm, robot, q, grip)
            g0 = drawer_goals(dr, h, np.eye(3), cfg)
            R = align(a_e, c_e, -g0["pull_dir"], np.array([0.0, 0.0, 1.0]))
            g = drawer_goals(dr, h, R, cfg)
            info["travel_m"] = g["travel_m"]
            goals = [("plan", g["pregrasp"]), ("remove", [b["id"] for b in boxes if b["entity"] in (dr.id, h.id)]),
                     ("cart", [g["grasp"]]), ("grip", False), ("cart", [g["pulled"]]), ("grip", True)]
        else:
            raise ValueError(f"goal type {pub.goal!r} has no MoveIt goal")
        init = {"urdf": urdf, "srdf": srdf, "meshes": meshes, "group": GROUP,
                "params": move_group_overrides(jn, vmax, cfg), "startup_timeout_s": float(cfg["startup_timeout_s"])}
        t_wall = time.time()
        nav = Lane(init, ros_python, domain, lane)
        info["startup_s"] = round(time.time() - t_wall, 1)
        r = nav.step({"scene": {"boxes": [{k: b[k] for k in ("id", "pos", "quat", "size")} for b in boxes]}})
        if not r.get("ok"):
            raise LaneError(f"apply_planning_scene failed: {r}")
        for kind, arg in goals:
            if kind == "grip":
                grip_u(arg)
                if not loop.run(lambda t: u, float(cfg["gripper_open_s" if arg else "gripper_close_s"])):
                    raise TimeoutError
                info["phases"].append("open" if arg else "close")
                continue
            if kind == "remove":
                if not nav.step({"scene": {"remove": arg}}).get("ok"):
                    raise LaneError("apply_planning_scene (remove) failed")
                continue
            start = dict(zip(jn, (float(x) for x in qa())))
            kind_goal = "pose" if pub.goal == "open_drawer" else "reach"  # a reach retry is position only
            for k in range(int(cfg["max_plan_tries"])):
                if kind == "plan":
                    req = {"plan": {"start": start, "link": EE_LINK, "pose": arg, "planner_id": cfg["planner_id"],
                                    "planning_time_s": float(cfg["planning_time_s"]),
                                    "attempts": int(cfg["planning_attempts"]), "vel_scale": float(cfg["vel_scale"]),
                                    "acc_scale": float(cfg["acc_scale"]), "pos_tol": float(cfg["pos_tol_m"]),
                                    "rot_tol": float(cfg["rot_tol_rad"]) if k == 0 or kind_goal == "pose" else None}}
                else:
                    req = {"cart": {"start": start, "link": EE_LINK, "waypoints": arg,
                                    "max_step": float(cfg["cart_max_step_m"]),
                                    "jump_threshold": float(cfg["cart_jump_threshold"]), "avoid_collisions": True,
                                    "vel_scale": float(cfg["vel_scale"]), "acc_scale": float(cfg["acc_scale"])}}
                r = nav.step(req)
                info["plans"].append({"kind": kind, "try": k, "code": r.get("code"), "ok": r.get("ok"),
                                      "fraction": r.get("fraction"), "T_s": r["traj"]["t"][-1] if r.get("ok") else None,
                                      "goal": arg, "q": JTC(r["traj"], jn, qa(), wrap).q.round(5).tolist() if r.get("ok") else None})
                if r.get("ok"):
                    break
            if not r.get("ok"):
                status = f"{kind}_failed"
                info["reason"] = (f"{kind} failed {cfg['max_plan_tries']}x at phase {len(info['phases'])} "
                                  f"(MoveItErrorCodes {r.get('code')}, fraction {r.get('fraction')})")
                raise StopIteration
            jtc = JTC(r["traj"], jn, qa(), wrap)

            def u_traj(t, jtc=jtc):
                u[arm_act] = servo(jtc(t))
                return u
            if not loop.run(u_traj, jtc.T + ctl.dt):
                raise TimeoutError
            info["phases"].append(kind)
        status = "done"
    except StopIteration:
        pass
    except TimeoutError:
        status = "timeout"
        info["reason"] = info["reason"] or f"horizon reached in phase {len(info['phases'])}"
    finally:
        if nav is not None:
            nav.close()
    t_stop = None
    if status != "timeout":
        t_stop = float(env.d.time)
        loop.run(lambda t: u, float(env.ecfg["settle_s"]))
    tr = env._log_done(loop.log, {})
    if t_stop is not None:
        tr["settle_from_s"] = np.asarray(t_stop, np.float64)
    if "min_clearance_m" not in tr:
        tr["min_clearance_m"] = min_clearance(tr, robot, env.gt0)
    info.update({"sim_s": float(env.d.time) - t_begin, "t_stop": t_stop, "moveit_status": status})
    return tr, status, info


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, os.getcwd())
    cl = _cl()
    _card, _save, _score = cl._card, cl._save, cl._score
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ros-python", required=True, help="command that runs python with ROS 2 Jazzy + MoveIt 2 sourced")
    ap.add_argument("--lane", default=str(LANE))
    ap.add_argument("--domain", type=int, default=1)
    ap.add_argument("--cfg", default=str(CFG_PATH))
    ap.add_argument("--scale", type=float, default=None, help="velocity and acceleration scaling (default: the config's)")
    a = ap.parse_args(argv)
    cfg = load_cfg(Path(a.cfg))
    if a.scale is not None:
        cfg["vel_scale"] = cfg["acc_scale"] = a.scale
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
                tr, status, info = moveit_episode(card, seed, cfg, a.ros_python, a.domain, Path(a.lane))
                r = {**_score(card, tr, status), **info}
                _save(out, st, seed, tr, {**r, "task_id": st, "seed": seed, "wall_s": time.time() - t0})
            except LaneError:
                raise  # no row: the item is retried
            except Exception as e:  # noqa: BLE001 (logged as an error row: the check counts it as a failure)
                r = {"success": False, "score": 0.0, "status": "error", "error": repr(e)[:300], "task_id": st,
                     "seed": seed, "per_predicate": {}, "min_clearance_m": float("nan")}
                (out / f"{st}_s{seed}.json").write_text(json.dumps(r))
            print(time.strftime("%T"), st, seed, r["status"], r["success"], round(float(r["score"]), 3),
                  f"{time.time() - t0:.0f}s", r.get("reason", ""), r.get("error", ""), flush=True)


if __name__ == "__main__":
    main()

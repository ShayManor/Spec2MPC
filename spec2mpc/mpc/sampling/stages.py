"""Stage bookkeeping: UNTIL conditions on the true MuJoCo state, and the robot facts the costs need."""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import mujoco
import numpy as np

from spec2mpc.core import RobotSpec, Scene, Term
from spec2mpc.mpc.sampling.costs import box_dist, quat_to_mat

GROUND_FAMILIES = frozenset({"mobile_base", "mobile_manipulator", "rover2d", "kart", "quadruped", "humanoid"})
ARM_LIKE = frozenset({"arm", "mobile_manipulator"})
_GRIPPER_WORDS = ("grip", "finger", "hand", "actuator8")  # "grip": stretch
_FOOT_WORDS = ("foot", "fl", "fr", "rl", "rr", "toe", "ankle")
PATH_WINDOW_M = 1.0  # Task 27: path_progress looks this far ahead of the progress made, m
PATH_TOL_M = 0.5  # and counts progress within this distance of the path when the term gives no tol_m, m
PATH_VMAX_MPS = 2.0  # the look-ahead grows at this speed while no progress counts


@dataclass
class Frames:
    # robot frames resolved to MuJoCo bodies, sites, or geoms (Task 3 frame_ref)
    names: list[str]
    kinds: list[str]  # body, site, geom
    ids: list[int]

    def pos(self, d) -> np.ndarray:  # works for mujoco.MjData and mjx.Data; -> [F, 3]
        xp = np if isinstance(d, mujoco.MjData) else jnp
        src = {"body": d.xpos, "site": d.site_xpos, "geom": d.geom_xpos}
        return xp.stack([src[k][i] for k, i in zip(self.kinds, self.ids)])

    def mat(self, d) -> np.ndarray:  # -> [F, 3, 3]
        xp = np if isinstance(d, mujoco.MjData) else jnp
        src = {"body": d.xmat, "site": d.site_xmat, "geom": d.geom_xmat}
        return xp.stack([src[k][i].reshape(3, 3) for k, i in zip(self.kinds, self.ids)])


_OBJ = {"body": mujoco.mjtObj.mjOBJ_BODY, "site": mujoco.mjtObj.mjOBJ_SITE, "geom": mujoco.mjtObj.mjOBJ_GEOM}


def root_body(m: mujoco.MjModel) -> int:
    # the body of the first joint (the floating or mobile base), else the first body
    return int(m.jnt_bodyid[0]) if m.njnt else min(1, m.nbody - 1)


def resolve_frames(m: mujoco.MjModel, robot: RobotSpec) -> Frames:
    # registry frame map first (Task 3); a frame missing there may name a site or body directly
    kinds, ids = [], []
    for n in robot.frames:
        try:
            from spec2mpc.robots.v2 import frame_ref
            kind, ref = frame_ref(robot, n)
        except (ImportError, KeyError):
            kind, ref = next(((k, n) for k in ("site", "body") if mujoco.mj_name2id(m, _OBJ[k], n) >= 0),
                             ("body", n))
        i = mujoco.mj_name2id(m, _OBJ[kind], ref)
        if i < 0:
            raise KeyError(f"frame {n!r} ({kind}:{ref}) is not in the MuJoCo model")
        kinds.append(kind), ids.append(i)
    return Frames(list(robot.frames), kinds, ids)


def gripper_actuators(m: mujoco.MjModel, names: list[str]) -> list[int]:
    out = []
    for i in range(m.nu):
        n = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
        if any(w in n for w in _GRIPPER_WORDS):
            out.append(i)
    return out


def foot_frames(names: list[str]) -> list[int]:
    return [i for i, n in enumerate(names) if any(w in n.lower() for w in _FOOT_WORDS)]


def footprint_radius(robot: RobotSpec) -> float:
    # xy radius about the base frame covering every robot geom that can collide (bounding spheres, qpos0), m
    from spec2mpc.robots.v2.registry import build_model
    m = build_model(robot)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    base = resolve_frames(m, robot).pos(d)[list(robot.frames).index("base")]
    gs = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    return max(float(np.linalg.norm(d.geom_xpos[g, :2] - base[:2]) + m.geom_rbound[g]) for g in gs)


FOOTPRINT_COVER_RATIO = 1.1  # user-approved 2026-11-08 box footprint: cover circles reach at most this x the box half-width


def footprint_box(robot: RobotSpec) -> tuple[np.ndarray, np.ndarray]:
    # box in the base frame covering every robot geom that can collide (geom AABB corners, qpos0): centre [3], half [3], m
    from spec2mpc.robots.v2.registry import build_model
    m = build_model(robot)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    fr = resolve_frames(m, robot)
    j = list(robot.frames).index("base")
    bp, bm = fr.pos(d)[j], fr.mat(d)[j]
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)  # [8, 3]
    pts = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        w = d.geom_xpos[g] + (c + sg * h) @ d.geom_xmat[g].reshape(3, 3).T  # [8, 3] world corners
        pts.append((w - bp) @ bm)  # base frame
    p = np.concatenate(pts)
    lo, hi = p.min(0), p.max(0)
    return (lo + hi) / 2, (hi - lo) / 2


def footprint_circles(robot: RobotSpec) -> tuple[np.ndarray, float]:
    # equal circles on the footprint box's long axis whose union covers its xy rectangle: centres [n, 3] in the base
    # frame (z 0, the base point's height, as the clearance points), radius m; the box distance >= centre distance - r
    c, h = footprint_box(robot)
    ax = 0 if h[0] >= h[1] else 1
    a, b = h[ax], h[1 - ax]
    n = int(np.ceil(a / (b * np.sqrt(FOOTPRINT_COVER_RATIO ** 2 - 1.0))))
    s = -a + (2 * np.arange(n) + 1) * a / n
    ctr = np.zeros((n, 3))
    ctr[:, ax], ctr[:, 1 - ax] = c[ax] + s, c[1 - ax]
    return ctr, float(np.hypot(a / n, b))


def link_points(m: mujoco.MjModel, robot: RobotSpec) -> tuple[Frames, np.ndarray, np.ndarray, np.ndarray] | None:
    # T48d: spheres covering the collidable geoms of the member's clear_links bodies (distal arm links), for the
    # clearance term: the link body frames, and per sphere the body index into them [n], centre in the body frame
    # [n, 3] and radius [n], m; each geom AABB gets equal spheres on its long axis as footprint_circles; None if no
    # clear_links
    from spec2mpc.robots.v2.registry import _member
    try:
        names = _member(robot.family, robot.name).get("clear_links") or []
    except KeyError:
        return None
    bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if not gs:
        return None
    gi, ctr, rad = [], [], []
    for g in gs:
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        ax = int(np.argmax(h))
        round_ = m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER)
        a, b = h[ax], float(np.max(np.delete(h, ax)) if round_ else np.hypot(*np.delete(h, ax)))  # cross-section radius
        n = int(np.ceil(a / (b * np.sqrt(FOOTPRINT_COVER_RATIO ** 2 - 1.0))))
        s = -a + (2 * np.arange(n) + 1) * a / n
        p = np.tile(c, (n, 1))
        p[:, ax] += s
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        gi += [bodies.index(m.geom_bodyid[g])] * n
        ctr.append(m.geom_pos[g] + p @ R.reshape(3, 3).T)  # geom frame -> body frame
        rad += [float(np.hypot(a / n, b))] * n
    return Frames(list(names), ["body"] * len(names), bodies), np.array(gi), np.concatenate(ctr), np.array(rad)


def hold_ctrl(m: mujoco.MjModel, d: mujoco.MjData, servo_gravity: bool = False) -> np.ndarray:
    # the stop command: position actuators hold their length, velocity actuators command 0, motors cancel gravity
    # (least squares over the motor columns of the actuation map); d must be forwarded at the current state
    # servo_gravity: position targets are also offset by force / kp so the servos cancel the gravity left by the motors
    u = np.zeros(m.nu)
    motors, pos = [], []
    for i in range(m.nu):
        bias = m.actuator_biasprm[i]
        is_pos = m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE and bias[1] < 0
        is_vel = m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE and bias[1] == 0 and bias[2] < 0
        if is_pos:  # the current actuator length as ctrl (joint, tendon or site; = qpos for a joint with gear 1)
            u[i] = -bias[1] * d.actuator_length[i] / m.actuator_gainprm[i, 0]
            pos.append(i)
        elif not is_vel and not is_pos:
            motors.append(i)
    if motors:
        cols = np.zeros((m.nv, len(motors)))
        dd = mujoco.MjData(m)
        dd.qpos[:], dd.qvel[:] = d.qpos, 0.0
        for k, i in enumerate(motors):
            dd.ctrl[:] = 0.0
            dd.ctrl[i] = 1.0
            mujoco.mj_forward(m, dd)
            cols[:, k] = dd.qfrc_actuator
        u[motors] = np.linalg.lstsq(cols, _bias_at_rest(m, d), rcond=None)[0]
    if servo_gravity and pos:
        dd = mujoco.MjData(m)
        dd.qpos[:], dd.ctrl[:] = d.qpos, u
        mujoco.mj_forward(m, dd)  # qfrc_actuator: the motors' share; servos at their own length add none
        M = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(M, dd.actuator_moment, dd.moment_rownnz, dd.moment_rowadr, dd.moment_colind)
        f = np.linalg.lstsq(M[pos].T, dd.qfrc_bias - dd.qfrc_actuator, rcond=None)[0]
        u[pos] += f / m.actuator_gainprm[pos, 0]
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    lim = m.actuator_ctrllimited.astype(bool)
    return np.where(lim, np.clip(u, lo, hi), u)


def _bias_at_rest(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    dd = mujoco.MjData(m)
    dd.qpos[:] = d.qpos
    mujoco.mj_forward(m, dd)
    return dd.qfrc_bias.copy()


class Until:
    # an UNTIL condition evaluated on the true state after each control step
    def __init__(self, term: Term, frames: Frames, gripper: list[int], progress: dict | None = None):
        self.term, self.frames, self.gripper = term, frames, gripper
        # path_progress: (pointer, path) -> (arc length followed, m; time it last advanced, s)
        self.progress = {} if progress is None else progress

    def entity_ids(self, scene: Scene) -> list[str]:
        return [a for a in self.term.args if a not in self.frames.names]

    def _pose(self, name: str, d: mujoco.MjData, scene: Scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # -> (pos [3], mat [3, 3], extent [3])
        if name in self.frames.names:
            j = self.frames.names.index(name)
            return self.frames.pos(d)[j], self.frames.mat(d)[j], np.zeros(3)
        e = scene.get(name)
        ext = np.zeros(3) if e.extent is None else np.asarray(e.extent, np.float64)
        return np.asarray(e.pose[:3], np.float64), quat_to_mat(e.pose[3:]), ext

    def fired(self, m: mujoco.MjModel, d: mujoco.MjData, scene: Scene, t_stage_s: float) -> bool:
        t, p = self.term.type, self.term.params
        if t == "timeout":
            return t_stage_s >= p.get("t_s", 0.0) - 1e-9
        if t == "gripper_closed":
            dofs = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in self.gripper
                    if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT]
            return t_stage_s >= 0.3 and bool(np.all(np.abs(d.qvel[dofs]) < 0.02)) if dofs else t_stage_s >= 0.3
        pa, ra, _ = self._pose(self.term.args[0], d, scene)
        if t == "path_progress":
            now = scene.t_s if d is None else float(d.time)
            return self._path_progress(pa, scene, now) >= p.get("s_frac", 1.0) * self._length(scene) - 1e-9
        pb, rb, eb = self._pose(self.term.args[1], d, scene)
        if t == "reached":
            # opt-in (no executor emits it; the RoboLab bench rewrites timeout stages): the stage's pose_to(a, b)
            # target, offsets included, within tol_m after min_s, or the timeout t_s. pose_to(f, f) targets f's
            # pose at stage entry, which is the first call
            if self.term.args[0] == self.term.args[1]:
                self._b0 = pb if getattr(self, "_b0", None) is None else self._b0
                pb = self._b0
            if t_stage_s >= p.get("t_s", 0.0) - 1e-9:
                return True
            off = np.array([p.get("x_offset_m", 0.0), p.get("y_offset_m", 0.0), p.get("z_offset_m", 0.0)])
            return t_stage_s >= p.get("min_s", 0.0) and float(np.linalg.norm(pa - pb - off)) < p.get("tol_m", 0.02)
        if t == "dist_below":
            return float(np.linalg.norm(pa - pb)) < p.get("d", 0.0)
        if t == "contact":
            return float(box_dist(pa, pb, rb, eb)) < 0.01
        if t == "at_pose":
            ok = float(np.linalg.norm(pa - pb)) < p.get("tol_m", 0.02)
            if "tol_rad" in p:
                c = np.clip(0.5 * (np.trace(ra.T @ rb) - 1.0), -1.0, 1.0)
                ok = ok and float(np.arccos(c)) < p["tol_rad"]
            return ok
        raise ValueError(f"unknown UNTIL condition {t!r}")

    def _length(self, scene: Scene) -> float:
        pts = np.asarray(scene.get(self.term.args[1]).points, np.float64)[:, :2]
        return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    def _path_progress(self, pa: np.ndarray, scene: Scene, now: float) -> float:
        # Task 27: arc length followed so far: the nearest xy point within PATH_WINDOW_M ahead of the progress made,
        # counted only while the pointer is within tol_m of it, so a route passing near its own end counts in order.
        # The window widens at PATH_VMAX_MPS while nothing counts (off the route, or another stage moved the robot)
        pts = np.asarray(scene.get(self.term.args[1]).points, np.float64)[:, :2]
        if len(pts) < 2:
            return 0.0
        seg = np.diff(pts, axis=0)  # [N-1, 2]
        ln = np.linalg.norm(seg, axis=1)
        s0 = np.r_[0.0, np.cumsum(ln)[:-1]]  # [N-1] arc length at each segment start
        tol = self.term.params.get("tol_m", PATH_TOL_M)
        key = (self.term.args[0], self.term.args[1])
        u = np.clip(np.sum((pa[:2] - pts[:-1]) * seg, axis=1) / np.maximum(ln * ln, 1e-12), 0.0, 1.0)
        if key not in self.progress:
            # first look at this path: start from its earliest stretch within tol_m of the pointer
            near = (np.linalg.norm(pts[:-1] + u[:, None] * seg - pa[:2], axis=1) <= tol) & (ln > 0)
            self.progress[key] = (float(np.min((s0 + u * ln)[near])) if near.any() else 0.0, now)
        s, t_last = self.progress[key]
        w = PATH_WINDOW_M + PATH_VMAX_MPS * max(0.0, now - t_last)
        # clamp each segment's projection into the window [s, s + w]; segments outside it are skipped
        sp = np.clip(s0 + u * ln, s, s + w)
        ok = (s0 + ln >= s) & (s0 <= s + w) & (ln > 0)
        q = pts[:-1] + ((sp - s0) / np.maximum(ln, 1e-12))[:, None] * seg
        dist = np.where(ok, np.linalg.norm(q - pa[:2], axis=1), np.inf)
        j = int(np.argmin(dist))
        if dist[j] <= tol:
            s, t_last = max(s, float(sp[j])), now
        self.progress[key] = (s, t_last)
        return s

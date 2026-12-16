"""One JAX cost per VOCAB term, evaluated on a rollout's feature sequence.

Objects enter only as targets and clearance geometry (no object dynamics). A feature sequence is a dict of
arrays with a leading time axis of length H + 1 (index 0 is the current state):
  fpos [H+1, F, 3], fmat [H+1, F, 3, 3]   robot frames (RobotSpec.frames order)
  qpos [H+1, nq], qvel [H+1, nv], ctrl [H+1, nu], force [H+1, nu]
  base_pos [H+1, 3], base_mat [H+1, 3, 3], com [H+1, 3], t [H+1]
Each builder returns (fn, dyn): fn(feat, dyn) -> [H] per-step cost; dyn is a pytree of arrays refreshed from the
scene every control step by Ref.dyn, so entity motion between steps needs no recompile.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from spec2mpc.core import Entity, Scene, Term

CostFn = Callable[[dict, Any], jnp.ndarray]  # (feat, dyn) -> [H]
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "-x": (-1, 0, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    # q [4] wxyz -> [3, 3]
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


@dataclass
class Ref:
    # a resolved pointer: a robot frame (frame >= 0, entity None), a static entity, or an entity attached to frame
    name: str
    frame: int  # index into RobotSpec.frames, -1 for a free entity
    entity: str | None
    off_pos: np.ndarray | None = None  # [3] entity position in the frame (attached only)
    off_mat: np.ndarray | None = None  # [3, 3]

    def dyn(self, scene: Scene) -> dict:
        # arrays the jitted cost reads for this pointer; raises KeyError when perception dropped the entity
        if self.entity is None:
            return {}
        e = scene.get(self.entity)
        ext = np.zeros(3) if e.extent is None else np.asarray(e.extent, np.float64)
        d = {"ext": ext}
        if self.frame < 0:
            d["pos"], d["mat"] = np.asarray(e.pose[:3], np.float64), quat_to_mat(e.pose[3:])
        else:
            d["pos"], d["mat"] = self.off_pos, self.off_mat
        return d

    def pos(self, feat: dict, d: dict) -> jnp.ndarray:  # -> [H+1, 3]
        if self.frame < 0:
            return jnp.broadcast_to(d["pos"], feat["fpos"].shape[:1] + (3,))
        p = feat["fpos"][:, self.frame]
        if self.entity is None:
            return p
        return p + jnp.einsum("tij,j->ti", feat["fmat"][:, self.frame], d["pos"])

    def mat(self, feat: dict, d: dict) -> jnp.ndarray:  # -> [H+1, 3, 3]
        if self.frame < 0:
            return jnp.broadcast_to(d["mat"], feat["fmat"].shape[:1] + (3, 3))
        r = feat["fmat"][:, self.frame]
        return r if self.entity is None else jnp.einsum("tij,jk->tik", r, d["mat"])


def resolve(name: str, frames: list[str], scene: Scene, fpos: np.ndarray, fmat: np.ndarray) -> Ref:
    # robot frame names win; an entity whose parent is a robot frame rides on that frame (held objects)
    if name in frames:
        return Ref(name, frames.index(name), None)
    e: Entity = scene.get(name)
    if e.parent is not None and e.parent in frames:
        j = frames.index(e.parent)
        r = fmat[j]
        off = r.T @ (np.asarray(e.pose[:3], np.float64) - fpos[j])
        return Ref(name, j, name, off, r.T @ quat_to_mat(e.pose[3:]))
    return Ref(name, -1, name)


@dataclass
class _Seen(Ref):
    # an entity's perceived pose averaged over the frames of the stage, at most the last tau_s: in the world frame
    # (frame < 0), or in the robot frame it rides on (a held object: frame and entity from one perceived scene, so
    # latency and base bias cancel, and motion in the grip enters every replan)
    ride: str | None = None  # name of that robot frame
    tau_s: float = 1.0
    home: tuple | None = None  # the ride frame's (pos, mat) at stage entry, for a scene without robot frames

    def __post_init__(self):
        self._last, self._t, self._n = None, 0.0, 0

    def dyn(self, scene: Scene) -> dict:
        e = scene.get(self.entity)
        if self._last is None or not np.array_equal(e.pose, self._last):  # a new frame (not a held track)
            p, r = np.asarray(e.pose[:3], np.float64), quat_to_mat(e.pose[3:])
            if self.frame >= 0:
                f = next((x.pose for x in scene.entities if x.id == self.ride and x.kind == "robot_frame"), None)
                fp, fr = self.home if f is None else (np.asarray(f[:3], np.float64), quat_to_mat(f[3:]))
                p, r = fr.T @ (p - fp), fr.T @ r
            self._n += 1
            a = max(1.0 / self._n, 1.0 - float(np.exp(-(scene.t_s - self._t) / self.tau_s)))
            self._last, self._t = np.array(e.pose), scene.t_s
            self.off_pos = p if self._n == 1 else self.off_pos + a * (p - self.off_pos)
            self.off_mat = r
        ext = np.zeros(3) if e.extent is None else np.asarray(e.extent, np.float64)
        return {"ext": ext, "pos": self.off_pos, "mat": self.off_mat}


def _held(name: str, target: Ref, c: "Ctx") -> tuple[Ref, Ref]:
    # pose_to(object, target): the object riding on the ee as perceived, and the target averaged the same way;
    # pose_to(object, robot frame): the object is not held yet, so it stays put and the frame comes to it (the grasp)
    tau, j = float(c.cfg["held_avg_s"]), c.frames.index("ee")
    if target.entity is None:
        return _Seen(name, -1, name, tau_s=tau), target
    b = target if target.frame >= 0 else _Seen(target.name, -1, target.entity, tau_s=tau)
    return _Seen(name, j, name, ride="ee", tau_s=tau, home=(c.fpos[j], c.fmat[j])), b


def box_dist(p: jnp.ndarray, c: jnp.ndarray, r: jnp.ndarray, ext: jnp.ndarray) -> jnp.ndarray:
    # distance from points p [..., 3] to boxes centred c [..., 3], rotation r [..., 3, 3], half-sizes ext [3]
    local = jnp.einsum("...ji,...j->...i", r, p - c)
    q = jnp.abs(local) - ext
    return jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1) + jnp.minimum(jnp.max(q, axis=-1), 0.0)


def _norm(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sqrt(jnp.sum(x * x, axis=-1) + 1e-12)


def _rot_err(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    # [H, 3, 3] x2 -> [H], 0 when aligned, 2 at 180 degrees: (3 - trace(a^T b)) / 2
    return 0.5 * (3.0 - jnp.einsum("tij,tij->t", a, b))


def _speed(feat: dict, dt: float) -> jnp.ndarray:
    # base linear speed by finite differences, [H]
    return _norm(jnp.diff(feat["base_pos"], axis=0)) / dt


# ---- term builders: (term, ctx) -> (fn, dyn) ----

class Ctx:
    # what the builders need: resolved pointers, robot facts, and cost settings
    def __init__(self, frames: list[str], scene: Scene, fpos: np.ndarray, fmat: np.ndarray, cfg: dict,
                 ctrl_dt: float, feet: list[int], planar: bool, nominal_height: float):
        self.frames, self.scene, self.fpos, self.fmat = frames, scene, fpos, fmat
        self.w, self.cfg, self.dt = cfg["weights"], cfg, ctrl_dt
        self.feet, self.planar, self.nominal_height = feet, planar, nominal_height

    def ref(self, name: str) -> Ref:
        return resolve(name, self.frames, self.scene, self.fpos, self.fmat)


def _pose_to(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    a, b = c.ref(t.args[0]), c.ref(t.args[1])
    if a.entity is not None:
        a, b = _held(a.name, b, c)
    off = jnp.array([t.params.get("x_offset_m", 0.0), t.params.get("y_offset_m", 0.0), t.params.get("z_offset_m", 0.0)])
    w = t.params.get("w", 1.0)
    wp, wr = w * t.params.get("w_pos", c.w["pose_pos"]), w * t.params.get("w_rot", c.w["pose_rot"])
    term_w = c.w["terminal"]
    src_b = b
    if b.entity is None and b.frame == a.frame:  # pose_to(f, f): f's pose at stage entry (else the target moves
        # with f and the offset costs the same everywhere)
        with jax.ensure_compile_time_eval():
            src_b = _Const({"pos": np.asarray(c.fpos[b.frame], np.float64), "mat": np.asarray(c.fmat[b.frame], np.float64)})
        b = Ref(b.name, -1, None)

    def fn(feat: dict, d: list) -> jnp.ndarray:
        pa, pb = a.pos(feat, d[0])[1:], b.pos(feat, d[1])[1:] + off  # [H, 3]
        e = wp * _norm(pa - pb) + wr * _rot_err(a.mat(feat, d[0])[1:], b.mat(feat, d[1])[1:])
        return e.at[-1].multiply(1.0 + term_w)
    return fn, [a, src_b]


def _relative_pose(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # hold a fixed relative to b, as it is at stage start
    a, b = c.ref(t.args[0]), c.ref(t.args[1])
    w = t.params.get("w", 1.0)
    wp, wr = w * t.params.get("w_pos", c.w["relative_pos"]), w * t.params.get("w_rot", c.w["relative_rot"])
    if "hold_rot_scale" in c.cfg and t.args[0] == "ee":  # variant B (hold_lever_ref_m)
        wr = wr * c.cfg["hold_rot_scale"]

    def rel(feat: dict, d: list) -> tuple[jnp.ndarray, jnp.ndarray]:
        pa, pb, ra, rb = a.pos(feat, d[0]), b.pos(feat, d[1]), a.mat(feat, d[0]), b.mat(feat, d[1])
        return jnp.einsum("tji,tj->ti", rb, pa - pb), jnp.einsum("tji,tjk->tik", rb, ra)  # a in b's frame

    # the relation at stage entry is a dyn input (not the plan's current state), so drift does not accumulate;
    # computed eagerly even when a caller builds the cost inside a jit trace (the oracle's batched cost)
    with jax.ensure_compile_time_eval():
        p0, r0 = (np.asarray(x[0], np.float64) for x in rel({"fpos": c.fpos[None], "fmat": c.fmat[None]},
                                                            [a.dyn(c.scene), b.dyn(c.scene)]))

    def fn(feat: dict, d: list) -> jnp.ndarray:
        rel_p, rel_r = rel(feat, d)  # [H+1, 3], [H+1, 3, 3]
        want = jnp.broadcast_to(d[2]["r"], rel_r[1:].shape)
        return wp * _norm(rel_p[1:] - d[2]["p"]) + wr * _rot_err(rel_r[1:], want)
    return fn, [a, b, _Const({"p": p0, "r": r0})]


def _approach_axis(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # come at b along the world axis: stay on the line through b and close to the standoff point dist_m before b
    a, b = c.ref(t.args[0]), c.ref(t.args[1])
    ax = jnp.asarray(AXES[t.args[2]], jnp.float32)
    dist, w = t.params.get("dist_m", 0.0), t.params.get("w", 1.0) * c.w["approach"]

    def fn(feat: dict, d: list) -> jnp.ndarray:
        r = a.pos(feat, d[0])[1:] - b.pos(feat, d[1])[1:]  # [H, 3]
        perp = r - (r @ ax)[:, None] * ax
        return w * (_norm(perp) + _norm(r + dist * ax))
    return fn, [a, b]


def _follow_path(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    a = c.ref(t.args[0])
    e = c.scene.get(t.args[1])
    pts = np.asarray(e.points, np.float64)  # [N, 3]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    wc, wl = t.params.get("w_contour", 1.0) * c.w["path_contour"], t.params.get("w_lag", 0.0)
    wpr = t.params.get("w_progress", 1.0) * c.w["path_progress"]
    v_ref = t.params.get("v_ref_frac")
    dims = 2 if c.planar else 3

    def fn(feat: dict, d: list) -> jnp.ndarray:
        p = a.pos(feat, d[0])[:, :dims]  # [H+1, dims]
        q = jnp.asarray(pts[:, :dims])
        if len(pts) < 2:
            dd = _norm(p[:, None, :] - q[None])  # [H+1, 1]
            sk = jnp.zeros(p.shape[0])
        else:
            # project onto segments: contour = distance to nearest segment, progress = continuous arc length
            a0, ab = q[:-1], q[1:] - q[:-1]  # [N-1, dims]
            u = jnp.clip(jnp.sum((p[:, None, :] - a0[None]) * ab[None], -1) / jnp.maximum(jnp.sum(ab * ab, -1), 1e-12), 0.0, 1.0)  # [H+1, N-1]
            dd = _norm(p[:, None, :] - (a0[None] + u[..., None] * ab[None]))  # [H+1, N-1]
            k = jnp.argmin(dd, axis=1)
            sk = jnp.asarray(s[:-1])[k] + jnp.take_along_axis(u, k[:, None], 1)[:, 0] * jnp.asarray(seg)[k]
        # a step whose arc length changes by more than twice its travel is a jump of the nearest segment, not
        # progress: on a closed lap the arc length jumps by the lap length between the last point and the first
        ds = jnp.diff(sk)  # [H]
        ds = jnp.where(jnp.abs(ds) > 2.0 * _norm(jnp.diff(p, axis=0)), 0.0, ds)
        # progress and lag in metres, so a weight means the same on short and long paths; lag: moving backwards
        cost = wc * jnp.min(dd, axis=1)[1:] - wpr * ds + wl * jnp.maximum(-ds, 0.0)
        if v_ref is not None:
            cost = cost + c.w["path_speed"] * (_speed(feat, c.dt) - d[1]["vmax"] * v_ref) ** 2
        # terminal reward on the metres gained over the horizon: no constant that grows with path length
        return cost.at[-1].add(-wpr * jnp.sum(ds))
    return fn, [a, _Const({"vmax": np.asarray(c.cfg.get("vmax", 1.0))})]


def _velocity_to(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # body velocity of frame a in its heading frame (vx forward, vy left, vz up) and yaw rate
    a = c.ref(t.args[0])
    want = jnp.array([t.params.get("vx_mps", 0.0), t.params.get("vy_mps", 0.0), t.params.get("vz_mps", 0.0)])
    wz = t.params.get("wz_radps", 0.0)
    w = t.params.get("w", 1.0) * c.w["velocity"]

    def fn(feat: dict, d: list) -> jnp.ndarray:
        p, r = a.pos(feat, d[0]), a.mat(feat, d[0])
        v = jnp.diff(p, axis=0) / c.dt  # [H, 3] world
        yaw = jnp.arctan2(r[:, 1, 0], r[:, 0, 0])  # [H+1]
        cy, sy = jnp.cos(yaw[1:]), jnp.sin(yaw[1:])
        vb = jnp.stack([cy * v[:, 0] + sy * v[:, 1], -sy * v[:, 0] + cy * v[:, 1], v[:, 2]], -1)
        dyaw = jnp.angle(jnp.exp(1j * jnp.diff(yaw))) / c.dt
        return w * (jnp.sum((vb - want) ** 2, axis=-1) + (dyaw - wz) ** 2)
    return fn, [a]


def _contact(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # reach b's surface; the force target becomes a small push past it (objects have no dynamics here)
    a, b = c.ref(t.args[0]), c.ref(t.args[1])
    w = t.params.get("w", 1.0) * c.w["contact"]
    depth = 1e-4 * t.params.get("force_N", 0.0)

    def fn(feat: dict, d: list) -> jnp.ndarray:
        pa = a.pos(feat, d[0])[1:]
        pb, rb = b.pos(feat, d[1])[1:], b.mat(feat, d[1])[1:]
        ext = d[1].get("ext", jnp.zeros(3))
        return w * jnp.abs(box_dist(pa, pb, rb, ext) + depth)
    return fn, [a, b]


def _gait(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # foot height follows a periodic schedule; pairs alternate for trot and pace, all feet down for stand
    freq = t.params.get("freq_hz", c.cfg["gait"]["default_freq_hz"])
    w, h = t.params.get("w", 1.0) * c.w["gait"], c.cfg["gait"]["step_height_m"]
    n = len(c.feet)
    pattern = t.args[0]
    if pattern == "stand" or n == 0:
        phase = np.zeros(n)
        h = 0.0
    elif pattern == "trot":
        phase = np.array([0.0, 0.5, 0.5, 0.0][:n]) if n == 4 else np.arange(n) * 0.5
    elif pattern == "pace":
        phase = np.array([0.0, 0.5, 0.0, 0.5][:n]) if n == 4 else np.arange(n) * 0.5
    elif pattern == "bound":
        phase = np.array([0.0, 0.0, 0.5, 0.5][:n]) if n == 4 else np.arange(n) * 0.5
    else:  # walk: one foot at a time
        phase = np.arange(n) / max(n, 1)
    feet = np.asarray(c.feet, np.int32)

    def fn(feat: dict, d: list) -> jnp.ndarray:
        if n == 0:
            return jnp.zeros(feat["t"].shape[0] - 1)
        z = feat["fpos"][1:, feet, 2]  # [H, n]
        ph = 2 * jnp.pi * (freq * feat["t"][1:, None] + phase[None])
        target = d[0]["ground"] + h * jnp.maximum(jnp.sin(ph), 0.0)
        return w * jnp.sum((z - target) ** 2, axis=-1)
    ground = float(np.min(c.fpos[feet, 2])) if n else 0.0
    return fn, [_Const({"ground": np.asarray(ground)})]


def _balance(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # centre of mass over the feet, base upright, base near its standing height
    w = t.params.get("w", 1.0)
    margin = t.params.get("margin_m", 0.0)
    feet = np.asarray(c.feet, np.int32)
    wb, wu, wh = w * c.w["balance"], w * c.w["upright"], w * c.w["height"]

    def fn(feat: dict, d: list) -> jnp.ndarray:
        com = feat["com"][1:, :2]
        sup = feat["fpos"][1:][:, feet, :2].mean(axis=1) if len(feet) else feat["base_pos"][1:, :2]
        off = jnp.maximum(_norm(com - sup) - margin, 0.0)
        up = 1.0 - feat["base_mat"][1:, 2, 2]
        dh = jnp.minimum(feat["base_pos"][1:, 2] - d[0]["h"], 0.0)
        return wb * off + wu * up + wh * dh ** 2
    return fn, [_Const({"h": np.asarray(c.nominal_height)})]


# Task 27: the quadruped's payload riding on its back (scenes.py) is part of the robot, not an obstacle, while it is
# carried: its centre higher above the floor than its full height (a box lying on the floor sits at half its height)
CARRIED = ("payload_0",)


def carried(e_id: str, z, ext) -> np.ndarray:
    # entity centre height(s) z -> bool of the same shape: carried at that time
    return np.asarray(z) > 2.0 * float(ext[2]) if e_id in CARRIED else np.zeros(np.shape(z), bool)


def _clearance(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    # soft clearance of the named frames from the named entity boxes (margin already clipped to the floor)
    body, cloud = t.args
    fr = np.arange(len(c.frames)) if body == "robot" else np.array([c.frames.index(body)])
    # the "scene" cloud: walls() fixtures (map geometry) by id, every other object or fixture in one of `slots`
    # slots refilled each replan (nearest first), so an entity first perceived after stage entry still counts;
    # the surfaces the robot stands on at stage entry (the floor) are left out
    slots, skip = 0, set()
    if cloud == "scene":
        low = float(np.min(c.fpos[:, 2]))
        base = c.fpos[c.frames.index("base") if "base" in c.frames else 0, :2]
        skip = {e.id for e in c.scene.entities if e.kind == "fixture" and e.extent is not None
                and (e.pose[2] + e.extent[2] <= low and np.all(np.abs(base - e.pose[:2]) <= e.extent[:2])
                     or e.id == "floor")}  # Task 27: an hfield "floor" box tops out above the feet
        skip |= {e.id for e in c.scene.entities if e.extent is not None and carried(e.id, e.pose[2], e.extent)}
        ents = [e for e in c.scene.entities if wall_boxes(e) is not None]
        slots = max(int(c.cfg["clearance_slots"]), sum(e.kind in ("object", "fixture") and e.id not in skip
                                                       and wall_boxes(e) is None for e in c.scene.entities))
    else:
        ents = [c.scene.get(cloud)]
    ids = [e.id for e in ents]
    margin, w = t.params.get("margin_m", 0.0), t.params.get("w", 1.0) * c.w["clearance"]
    # footprint_pad families (user-approved 2026-11-08): circles covering the footprint box replace the base point
    pts = c.cfg.get("footprint_pts") if body in ("robot", "base") and "base" in c.frames else None
    bi = c.frames.index("base") if pts is not None else 0
    # T48d: the whole robot also keeps its distal links clear (spheres on the clear_links geoms, stages.link_points)
    lk = c.cfg.get("link_pts") if body == "robot" else None

    def fn(feat: dict, d: list) -> jnp.ndarray:
        if not ids and not slots:
            return jnp.zeros(feat["t"].shape[0] - 1)
        p = feat["fpos"][1:][:, fr]  # [H, f, 3]
        if pts is not None:  # [H, n, 3] circle centres, turned with the base
            p = feat["fpos"][1:, bi, None] + jnp.einsum("tij,nj->tni", feat["fmat"][1:, bi], jnp.asarray(pts))
        dist = box_dist(p[:, :, None], d[0]["pos"][None, None], d[0]["mat"][None, None], d[0]["ext"][None, None])
        if lk is not None:  # [H, n, 3] sphere centres; their surface distance joins the frame points'
            gi, ctr, rad = (jnp.asarray(x) for x in lk)
            q = feat["lpos"][1:, gi] + jnp.einsum("tnij,nj->tni", feat["lmat"][1:, gi], ctr)
            dl = box_dist(q[:, :, None], d[0]["pos"][None, None], d[0]["mat"][None, None], d[0]["ext"][None, None])
            dist = jnp.concatenate([dist, dl - rad[None, :, None]], axis=1)
        return w * jnp.sum(d[0]["on"] * jnp.maximum(margin - dist, 0.0) ** 2, axis=(1, 2))
    return fn, [_Boxes(ids, optional=cloud == "scene", scene=c.scene, slots=slots, skip=skip)]


def _smooth(t: Term, c: Ctx) -> tuple[CostFn, list[Ref]]:
    w = t.params.get("w", 1.0) * c.w["smooth"]

    def fn(feat: dict, d: list) -> jnp.ndarray:
        return w * jnp.sum(jnp.diff(feat["ctrl"], axis=0) ** 2, axis=-1)
    return fn, []


class _Const:
    # a dyn source with fixed arrays
    def __init__(self, d: dict):
        self.d, self.entity = d, None

    def dyn(self, scene: Scene) -> dict:
        return self.d


class _Boxes:
    # stacked boxes of several entities: pos [K, 3], mat [K, 3, 3], ext [K, 3], on [K] (1 = perceived now).
    # optional (the "scene" cloud, fixed at stage entry): an entity perception drops later is switched off
    # instead of invalidating the program; K stays fixed, so nothing recompiles
    # a walls() fixture contributes one box per segment (wall_boxes); n, its box count per id, is fixed by the
    # scene at stage entry (no scene: one box each)
    # slots: that many more boxes, filled each call with the other perceived objects and fixtures (not in ids or
    # skip, no walls) nearest the base frame first; on = 0 marks an empty slot
    def __init__(self, ids: list[str], optional: bool = False, scene: Scene | None = None, slots: int = 0,
                 skip: set[str] | frozenset = frozenset()):
        self.ids, self.entity, self.optional = ids, (ids[0] if ids else None), optional
        self.n = [len(_entity_boxes(scene.get(i))[0]) if scene is not None else 1 for i in ids]
        self.slots, self.skip = slots, set(skip)
        self._eb: dict[int, tuple] = {}  # T34: id(entity) -> (entity, its boxes); static entities repeat each replan

    def dyn(self, scene: Scene) -> dict:
        have = {e.id for e in scene.entities} if self.optional else set(self.ids)
        es = [scene.get(i) if i in have else None for i in self.ids]
        if not es and not self.slots:
            return {"pos": np.zeros((0, 3)), "mat": np.zeros((0, 3, 3)), "ext": np.zeros((0, 3)), "on": np.zeros(0)}
        bx = [(np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), np.zeros(n)) if e is None
              else (*_entity_boxes(e), np.ones(n)) for e, n in zip(es, self.n)]
        if self.slots:
            fr = [e for e in scene.entities if e.kind == "robot_frame"]
            p = next((e.pose[:3] for e in fr if e.id == "base"), fr[0].pose[:3] if fr else np.zeros(3))
            eb, self._eb, near = self._eb, {}, []
            for e in scene.entities:  # T34: a BARN world has ~250 cylinders, so the boxes are cached, the sort vectorized
                if e.kind in ("object", "fixture") and e.id not in self.skip and e.id not in self.ids \
                        and wall_boxes(e) is None and not (e.extent is not None and carried(e.id, e.pose[2], e.extent)):
                    c = eb.get(id(e))
                    self._eb[id(e)] = c = c if c is not None and c[0] is e else (e, _entity_boxes(e))  # Task 27: each replan
                    near.append(c[1])
            if near:
                q = np.abs(np.einsum("nji,nj->ni", np.stack([b[1][0] for b in near]),
                                     np.asarray(p, np.float64) - np.stack([b[0][0] for b in near])))
                q -= np.stack([b[2][0] for b in near])  # _box_dist_np for every box at once
                dist = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
                near = [near[i] for i in np.argsort(dist, kind="stable")[:self.slots]]
            k = self.slots - len(near)
            bx += [(b[0], b[1], b[2], np.ones(1)) for b in near]
            bx.append((np.zeros((k, 3)), np.tile(np.eye(3), (k, 1, 1)), np.zeros((k, 3)), np.zeros(k)))
        return {k: np.concatenate([b[j] for b in bx]).astype(np.float64) for j, k in enumerate(("pos", "mat", "ext", "on"))}


def wall_boxes(e: Entity) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    # a scenes.walls() fixture (no extent, polyline vertices in points) -> one box per segment, as its MJCF geoms
    # and the rubric's min_clearance (oracle.batch._wall_clearance): WALL_THICK_M thick, floor to 2 x the entity's
    # z, without the join between concatenated polylines (longer than 3 x the median segment): pos [S, 3],
    # mat [S, 3, 3], ext [S, 3]; None for any other entity
    if e.kind != "fixture" or e.extent is not None or e.points is None or len(e.points) < 2:
        return None
    from spec2mpc.tasks.scenes import WALL_THICK_M
    pts = np.asarray(e.points, np.float64)[:, :2]
    ab = np.diff(pts, axis=0)
    L = np.linalg.norm(ab, axis=1)
    keep = (L > 1e-6) & (L <= 3.0 * np.median(L))
    a, ab, L = pts[:-1][keep], ab[keep], L[keep]
    h, S = 2.0 * float(e.pose[2]), len(L)
    c, s = ab[:, 0] / L, ab[:, 1] / L
    mat = np.zeros((S, 3, 3))
    mat[:, 0, 0], mat[:, 0, 1], mat[:, 1, 0], mat[:, 1, 1], mat[:, 2, 2] = c, -s, s, c, 1.0
    pos = np.c_[a + 0.5 * ab, np.full(S, h / 2)]
    ext = np.c_[L / 2 + WALL_THICK_M / 2, np.full(S, WALL_THICK_M / 2), np.full(S, h / 2)]
    return pos, mat, ext


def _box_dist_np(p: np.ndarray, c: np.ndarray, r: np.ndarray, ext: np.ndarray) -> float:
    # box_dist for one point and one box, in numpy
    q = np.abs(r.T @ (np.asarray(p, np.float64) - c)) - ext
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(np.max(q), 0.0))


def _entity_boxes(e: Entity) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # an entity's clearance boxes: pos [n, 3], mat [n, 3, 3], ext [n, 3]
    w = wall_boxes(e)
    if w is not None:
        return w
    ext = np.zeros(3) if e.extent is None else np.asarray(e.extent, np.float64)
    return np.asarray(e.pose[:3], np.float64)[None], quat_to_mat(e.pose[3:])[None], ext[None]


# gripper and limit act through the solver (fixed actuators, hard limits), not as costs
BUILDERS: dict[str, Callable[[Term, Ctx], tuple[CostFn, list]]] = {
    "pose_to": _pose_to, "relative_pose": _relative_pose, "approach_axis": _approach_axis,
    "follow_path": _follow_path, "velocity_to": _velocity_to, "contact": _contact, "gait": _gait,
    "balance": _balance, "clearance": _clearance, "smooth": _smooth,
}
NON_COST_TERMS = frozenset({"gripper", "limit"})


def entity_ids(src: Any) -> list[str]:
    # scene entity ids a dyn source reads (for the dropped-entity check)
    if isinstance(src, _Boxes):
        return [] if src.optional else list(src.ids)
    return [src.entity] if getattr(src, "entity", None) else []

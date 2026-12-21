"""Sampling MPC for Spot with an arm: body velocity and hand velocity are planned together.

The model is kinematic: the body follows velocity commands with a lag and the hand moves in the body yaw frame inside
its reach. Spot's own controller does the legs and the arm joints. Costs are the CostScript term builders that
SamplingMPC uses, so the program alone says where to go; a hand target out of reach is met by moving the body.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from spec2mpc.core import Entity, Program, RobotSpec, Scene, Stage, Term
from spec2mpc.deploy.spot.interface import (ARM_MAX_M, BODY_HALF, HAND_HOME, REACH_HI, REACH_LO, SHOULDER, WRIST,
                                             SpotCommand, SpotState, rot_z)
from spec2mpc.mpc.sampling.adapter import clip_term, physical_limits, stage_limits
from spec2mpc.mpc.sampling.costs import BUILDERS, NON_COST_TERMS, Ctx, _Boxes, box_dist, entity_ids
from spec2mpc.mpc.sampling.solver import TERMINAL, _interp_matrix, load_cfg
from spec2mpc.mpc.sampling.stages import Until
from spec2mpc.program.validate import validate

HAND_SPEED_MPS = 0.6  # nominal hand speed the limit() fraction refers to
CMD_HI = np.array([1.0, 0.15, 0.6])  # vx, vy, wz before the speed limit; fast combined moves tip the twin
REVERSE_MPS = 0.25
# gripper spheres in the hand frame (x forward) against everything but the handled object
HAND_PTS, HAND_R_M = np.array([[0.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [-0.2, 0.0, 0.0]]), 0.05
# the two sides of the open jaw (it opens along the hand z axis) against the object, so no approach sweeps it away
JAW_PTS, JAW_R_M = np.array([[x, 0.0, z] for x in (0.02, -0.04) for z in (-0.05, 0.06)]), 0.008
FLOOR_W = 2000.0  # weight of the always-on clearance floor
PAD_M = 0.03  # the floor is a cost, so the planner aims this much outside it


def _footprint() -> np.ndarray:
    # points along the body outline, at most 0.14 m apart, in the body frame [n, 3]
    (a, b), out = BODY_HALF, []
    for x in np.linspace(-a, a, 9):
        out += [[x, -b, 0.0], [x, b, 0.0]]
    for y in np.linspace(-b, b, 5)[1:-1]:
        out += [[-a, y, 0.0], [a, y, 0.0]]
    return np.array(out)


def exempt_ids(stage: Stage, scene: Scene) -> set[str]:
    """The object or region this stage's hand terms act on, plus the fixture under it."""
    ids: set[str] = set()
    for t in stage.terms:
        if t.type in ("pose_to", "contact", "approach_axis", "relative_pose") and t.args[0] != "base":
            ids |= {a for a in t.args[:2] if any(e.id == a and e.kind in ("object", "region") for e in scene.entities)}
    ids |= {e.id for e in scene.entities if e.kind == "object" and e.parent == "ee"}
    if any(t.type == "gripper" for t in stage.terms):  # opening or closing on the object at the hand
        ee = next((e for e in scene.entities if e.id == "ee"), None)
        ids |= {e.id for e in scene.entities if ee is not None and e.kind == "object"
                and np.linalg.norm(e.pose[:3] - ee.pose[:3]) < 0.15}
    out = set(ids)
    for i in ids:
        p = scene.get(i).pose[:3]
        for f in scene.entities:
            if f.kind == "fixture" and f.extent is not None:
                loc = rot_z(2 * np.arctan2(f.pose[6], f.pose[3])).T @ (p - f.pose[:3])
                if np.all(np.abs(loc[:2]) <= f.extent[:2]) and loc[2] > 0:
                    out.add(f.id)
    return out


class SpotArmMPC:
    def __init__(self, robot: RobotSpec, seed: int = 0, n_samples: int = 256, horizon_s: float = 2.0,
                 dt_s: float = 0.1, n_knots: int = 4, iters: int = 4):
        self.robot, self.n, self.dt, self.iters = robot, n_samples, dt_s, iters
        self.H = round(horizon_s / dt_s)
        tk = np.linspace(0.0, (self.H - 1) * dt_s, n_knots)
        self.B, self.S = _interp_matrix(np.arange(self.H) * dt_s, tk), _interp_matrix(tk + dt_s, tk)
        self.cfg = dict(load_cfg(robot.family), clearance_slots=16)
        self.phys = physical_limits(robot, self.cfg["nominal_limits"])
        self.key = jax.random.PRNGKey(seed)
        self.program: Program | None = None
        self.stage_index, self.status, self.info = 0, "idle", {}

    def set_program(self, program: Program, scene: Scene) -> None:
        errs = validate(program, self.robot, scene)
        self.program, self.stage_index, self._t0 = program, 0, None
        self.info = {"errors": errs, "floor_clips": 0}
        self.status = "invalid_reference" if errs else "running"
        self._ready, self._nom, self._path = False, None, {}

    # ---- stages ----

    def _clearance(self, frame: int, pts: np.ndarray, r_m: float, skip: set[str], margin: float, w: float, scene: Scene,
                   only: str | None = None):
        # cost on the distance between points riding on a robot frame and the entity boxes
        src = _Boxes([only], scene=scene) if only else _Boxes([], optional=True, scene=scene, skip=skip,
                                                              slots=int(self.cfg["clearance_slots"]))
        P = jnp.asarray(pts, jnp.float32)

        def fn(feat, d):
            p = feat["fpos"][1:, frame, None] + jnp.einsum("tij,nj->tni", feat["fmat"][1:, frame], P)
            dist = box_dist(p[:, :, None], d[0]["pos"][None, None], d[0]["mat"][None, None], d[0]["ext"][None, None])
            return w * jnp.sum(d[0]["on"] * jnp.maximum(margin + r_m - dist, 0.0) ** 2, axis=(1, 2))
        return fn, [src]

    def _enter(self, st: SpotState, scene: Scene) -> None:
        stage = self.program.stages[self.stage_index]
        lims, clipped = stage_limits(stage, self.robot)
        fpos, fmat = self._frames(st)
        ctx = Ctx(["base", "ee"], scene, fpos, fmat, dict(self.cfg, vmax=self.phys["base_speed_mps"]), self.dt, [],
                  True, float(st.base[2]))
        free = exempt_ids(stage, scene)
        floor = float(self.robot.floors["min_clearance_m"])
        foot, built = _footprint(), []
        for t in stage.terms:
            t, c = clip_term(t, self.robot)
            clipped |= c
            if t.type in NON_COST_TERMS:
                continue
            if t.type != "clearance":
                built.append(BUILDERS[t.type](t, ctx))
                continue
            body, cloud = t.args
            m, w = t.params.get("margin_m", floor), t.params.get("w", 1.0) * self.cfg["weights"]["clearance"]
            only = None if cloud == "scene" else cloud
            if body in ("robot", "base"):
                built.append(self._clearance(0, foot, 0.0, set(), m, w / len(foot), scene, only))
            if body in ("robot", "ee") and only not in free:
                built.append(self._clearance(1, HAND_PTS, HAND_R_M, free, m, w / len(HAND_PTS), scene, only))
        # floors hold whether or not the program asks for clearance
        built.append(self._clearance(0, foot, 0.0, set(), floor + PAD_M, FLOOR_W, scene))
        built.append(self._clearance(1, HAND_PTS, HAND_R_M, free, floor + PAD_M, FLOOR_W, scene))
        closing = any(t.type == "gripper" and t.args[0] == "close" for t in stage.terms)
        for i in free:
            e = scene.get(i)
            if e.kind == "object" and e.parent != "ee" and not closing:
                built.append(self._clearance(1, JAW_PTS, JAW_R_M, set(), 0.005, 5 * FLOOR_W, scene, i))
        for i in free:  # the gripper may come close to the support but not into it
            if scene.get(i).kind == "fixture":
                built.append(self._clearance(1, HAND_PTS, HAND_R_M, set(), 0.0, FLOOR_W, scene, i))
        self._srcs = [s for _, s in built]
        self._until = Until(stage.until, SimpleNamespace(names=["base", "ee"], pos=lambda d: d.fpos,
                                                         mat=lambda d: d.fmat), [], self._path)
        g = next((t.args[0] for t in stage.terms if t.type == "gripper"), None)
        self._grip = g if g is not None else "hold"
        self._vmax = lims["speed"] * self.phys["base_speed_mps"]
        v, h = self._vmax, lims["speed"] * HAND_SPEED_MPS
        self._hi = np.r_[np.minimum(CMD_HI, [v, v, np.inf]), h, h, h]
        self.info["floor_clips"] += int(clipped)
        self._plan = self._build([f for f, _ in built], any(t.type in ("pose_to", "follow_path", "approach_axis",
                                                                      "contact") for t in stage.terms))
        self._t0, self._nom, self._ready = st.t_s, None, True

    def _frames(self, st: SpotState) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([st.base[:3], st.hand_pos]), np.stack([rot_z(st.base[3]), st.hand_mat])

    def _fired(self, st: SpotState, scene: Scene) -> bool:
        t = st.t_s - self._t0
        if self._until.term.type == "gripper_closed":
            return t >= 0.5 and abs(st.grip_vel) < 0.02
        fpos, fmat = self._frames(st)
        return self._until.fired(None, SimpleNamespace(fpos=fpos, fmat=fmat, time=st.t_s), scene, t)

    def step(self, st: SpotState, scene: Scene) -> SpotCommand:
        """One control period. scene must hold the robot frames base and ee as entities (execute.with_frames)."""
        if self.program is None or self.status in TERMINAL:
            return SpotCommand()
        try:
            for _ in range(len(self.program.stages) + 1):
                if not self._ready:
                    self._enter(st, scene)
                for i in [i for ss in self._srcs for s in ss for i in entity_ids(s)] + self._until.entity_ids(scene):
                    scene.get(i)
                if not self._fired(st, scene):
                    break
                if self.stage_index == len(self.program.stages) - 1:
                    self.status = "timeout" if self._until.term.type == "timeout" else "done"
                    return SpotCommand()
                self.stage_index, self._ready = self.stage_index + 1, False
        except KeyError as e:  # a referenced entity is gone: stop
            self.status, self.info["errors"] = "invalid_reference", [f"lost entity {e}"]
            return SpotCommand()
        u = self._control(st, scene)
        return SpotCommand(u[:3], u[3:], self._grip)

    # ---- planning ----

    def _control(self, st: SpotState, scene: Scene) -> np.ndarray:
        f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
        R = rot_z(st.base[3])
        h = R.T @ (st.hand_pos - np.r_[st.base[:2], 0.0])
        dyn = [[s.dyn(scene) for s in ss] for ss in self._srcs]
        nom = np.zeros((self.S.shape[0], 6)) if self._nom is None else self.S @ self._nom
        self.key, k = jax.random.split(self.key)
        best, c = self._plan(f32(st.base), f32(st.base_vel), f32(h), f32(R.T @ st.hand_mat), f32(nom), k,
                             jax.tree_util.tree_map(f32, dyn), f32(self._hi), f32(st.t_s))
        self._nom = np.asarray(best, np.float64)
        self.info["cost"] = float(c)
        u = self._nom[0].copy()
        s = np.hypot(u[0], u[1])
        u[:2] *= min(1.0, self._vmax / max(s, 1e-9))
        return u

    def _build(self, fns: list, has_goal: bool):
        H, dt, n, B = self.H, self.dt, self.n, jnp.asarray(self.B, jnp.float32)
        lo_r, hi_r = jnp.asarray(REACH_LO, jnp.float32), jnp.asarray(REACH_HI, jnp.float32)
        ab, ah = min(1.0, dt / 0.25), min(1.0, dt / 0.15)  # velocity lags of the body and the hand
        ang = jnp.linspace(0.0, 2 * jnp.pi, 24, endpoint=False)
        home = jnp.asarray(HAND_HOME[:2], jnp.float32)
        arm0 = jnp.asarray(WRIST - SHOULDER, jnp.float32)
        # half the samples explore, the rest refine: centimetre moves at a goal need commands near zero
        fine = jnp.asarray(np.resize([1.0, 1.0, 0.3, 0.1], n), jnp.float32)[:, None, None]

        def Rz(a):
            c, s, o, z = jnp.cos(a), jnp.sin(a), jnp.ones_like(a), jnp.zeros_like(a)
            return jnp.stack([jnp.stack([c, -s, z], -1), jnp.stack([s, c, z], -1), jnp.stack([z, z, o], -1)], -2)

        def rollout(b0, v0, h0, rel, C, t0):
            def f(s, c):
                p, y, v, h, vh = s
                v, vh = v + ab * (c[:3] - v), vh + ah * (c[3:] - vh)
                p, y = p + dt * (Rz(y)[:2, :2] @ v[:2]), y + dt * v[2]
                # inside the reach box, or no further out than it already is
                h = jnp.clip(h + dt * vh, jnp.minimum(lo_r, h), jnp.maximum(hi_r, h))
                return (p, y, v, h, vh), (p, y, h)
            _, (P, Y, Q) = jax.lax.scan(f, (b0[:2], b0[3], v0, h0, jnp.zeros(3)), C)
            P, Y = jnp.concatenate([b0[None, :2], P]), jnp.concatenate([b0[None, 3], Y])
            Q, R = jnp.concatenate([h0[None], Q]), Rz(Y)
            T = H + 1
            base = jnp.concatenate([P, jnp.full((T, 1), b0[2])], -1)
            hand = jnp.concatenate([P, jnp.zeros((T, 1))], -1) + jnp.einsum("tij,tj->ti", R, Q)
            return {"fpos": jnp.stack([base, hand], 1), "fmat": jnp.stack([R, R @ rel], 1), "base_pos": base,
                    "base_mat": R, "com": base, "qpos": jnp.zeros((T, 1)), "qvel": jnp.zeros((T, 1)),
                    "force": jnp.zeros((T, 1)), "ctrl": jnp.concatenate([C[:1], C]), "t": t0 + dt * jnp.arange(T),
                    "yaw": Y, "h": Q}

        def terms(feat, dyn):
            return sum(jnp.sum(fn(feat, d)) for fn, d in zip(fns, dyn)) if fns else 0.0

        def plan(b0, v0, h0, rel, nom, key, dyn, hi, t0):
            Z, lo = jnp.zeros((H, 6)), (-hi).at[0].max(-REVERSE_MPS)
            # heading: prefer facing the way that lowers the stage cost, by as much as it lowers it
            at = lambda a: terms(rollout(b0.at[3].set(a), jnp.zeros(3), h0, rel, Z, t0), dyn)  # noqa: E731
            cp = jax.vmap(at)(ang)
            j = jnp.argmin(cp)
            wh = jnp.where(has_goal, 0.5 * jnp.maximum(at(b0[3]) - cp[j], 0.0), 0.0)

            def cost(k):
                C = B @ k
                f = rollout(b0, v0, h0, rel, C, t0)
                return (terms(f, dyn) + wh * jnp.mean(1.0 - jnp.cos(f["yaw"] - ang[j]))
                        + FLOOR_W * jnp.sum(jnp.maximum(
                            jnp.linalg.norm(f["h"][1:] + arm0, axis=-1) - ARM_MAX_M + 0.01, 0.0) ** 2)
                        + (0.02 if has_goal else 1.0) * jnp.sum((C / hi) ** 2) + 0.05 * jnp.sum(jnp.diff(C / hi, axis=0) ** 2)
                        + (0.5 if has_goal else 0.0) * jnp.sum((f["h"][1:, :2] - home) ** 2))

            def it(s, key):
                mu, sig, bk, bc = s
                cand = jnp.clip(mu + fine * sig * jax.random.normal(key, (n,) + mu.shape), lo, hi)
                cand = cand.at[0].set(mu).at[1].set(0.0).at[2].set(bk)
                c = jnp.nan_to_num(jax.vmap(cost)(cand), nan=jnp.inf)
                i = jnp.argsort(c)[:max(8, n // 10)]
                el = cand[i]
                return (el.mean(0), jnp.maximum(el.std(0), 0.01 * hi), cand[i[0]], c[i[0]]), None
            (mu, _, bk, bc), _ = jax.lax.scan(it, (nom, jnp.broadcast_to(0.5 * hi, nom.shape), nom, jnp.inf),
                                              jax.random.split(key, self.iters))
            cm = cost(mu)
            return jnp.where(cm < bc, mu, bk), jnp.minimum(cm, bc)
        return jax.jit(plan)

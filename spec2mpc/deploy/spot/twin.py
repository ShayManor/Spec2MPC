"""MuJoCo stand-in for the real Spot: same state and commands, built from the measured scene.

Spot's own controller walks, balances and solves the arm on the robot. Here the body is a planar base that follows the
velocity command with lag and gait sway, with the legs held in a stand, and inverse kinematics follows the hand setpoint.
The twin therefore says nothing about balance. Objects move only through contact.
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from spec2mpc.core import Entity, Scene
from spec2mpc.deploy.spot.interface import HAND_HOME, HAND_MAT, SpotCommand, SpotState, clamp_reach, rot_z
from spec2mpc.robots.v2.registry import menagerie_path

ARM = ("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1")
GRIPPER_BODIES = ("arm_link_wr1", "arm_link_fngr")
PINCH = np.array([0.200, 0.0, 0.0185])  # pinch point in arm_link_wr1
OPEN_RAD = -1.45
STAND_Z = 0.46
LEG = np.tile([0.0, 1.04, -1.8], 4)  # standing leg joints, in fl, fr, hl, hr order
LAG_S = 0.25  # body velocity response
SWAY_M, SWAY_RAD, GAIT_HZ = 0.008, 0.015, 2.0  # body oscillation while stepping


def build_twin(scene: Scene) -> mujoco.MjModel:
    """Spot with its arm, a floor, a box per fixture and a free body per object."""
    spec = mujoco.MjSpec.from_file(str(menagerie_path() / "boston_dynamics_spot" / "spot_arm.xml"))
    for k in list(spec.keys):
        spec.delete(k)
    w = spec.worldbody
    body = spec.body("body")
    for j in list(body.joints):
        spec.delete(j)
    body.pos = [0.0, 0.0, STAND_Z]
    for n, t, ax in (("base_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]), ("base_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                     ("base_yaw", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])):
        body.add_joint(name=n, type=t, axis=ax)
        a = spec.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_velocity(kv=4000.0)
    w.add_light(pos=[0, 0, 5], dir=[0.2, 0.2, -1])
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], rgba=[0.87, 0.89, 0.91, 1],
               friction=[1.0, 0.02, 0.01], condim=4, contype=2, conaffinity=2)  # objects only: the feet do not carry the body
    for e in scene.entities:
        if e.kind not in ("fixture", "object") or e.extent is None:
            continue
        b = w.add_body(name=e.id, pos=e.pose[:3], quat=e.pose[3:])
        if e.kind == "fixture":
            b.add_geom(name=e.id, type=mujoco.mjtGeom.mjGEOM_BOX, size=e.extent, rgba=[0.72, 0.64, 0.52, 1],
                       friction=[0.9, 0.02, 0.01], condim=4, contype=3, conaffinity=3)
        else:
            b.add_freejoint(name=e.id)
            vol = 8 * float(np.prod(e.extent))
            b.add_geom(name=e.id, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[float(np.mean(e.extent[:2])), e.extent[2], 0],
                       mass=float(np.clip(250.0 * vol, 0.05, 0.6)), rgba=[0.85, 0.15, 0.15, 1],
                       friction=[1.2, 0.03, 0.01], condim=4, contype=3, conaffinity=3, solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    return spec.compile()


class TwinBody:
    def __init__(self, scene: Scene, seed: int = 0, base: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 obj_noise_m: float = 0.0):
        self.rng = np.random.default_rng(seed)
        ents = [dataclasses.replace(e, pose=np.r_[e.pose[:2] + self.rng.uniform(-obj_noise_m, obj_noise_m, 2),
                                                  e.pose[2:]]) if e.kind == "object" and obj_noise_m else e
                for e in scene.entities]
        self._scene = Scene(ents, None, 0.0)
        m = self.m = build_twin(self._scene)
        d = self.d = mujoco.MjData(m)
        self.base = m.body("body").id
        self.bq = np.array([m.joint(n).qposadr[0] for n in ("base_x", "base_y", "base_yaw")])
        self.bv = np.array([m.joint(n).dofadr[0] for n in ("base_x", "base_y", "base_yaw")])
        self.ba = np.array([m.actuator(n).id for n in ("base_x", "base_y", "base_yaw")])
        legs = [m.joint(f"{leg}_{k}").id for leg in ("fl", "fr", "hl", "hr") for k in ("hx", "hy", "kn")]
        self.hand = m.body("arm_link_wr1").id
        j = [m.joint(n).id for n in ARM]
        self.qa, self.va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.lo, self.hi = m.jnt_range[j, 0], m.jnt_range[j, 1]
        act = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.aa, self.ga = np.array([act[i] for i in j]), act[m.joint("arm_f1x").id]
        self.gq, self.gv = m.joint("arm_f1x").qposadr[0], m.joint("arm_f1x").dofadr[0]
        d.qpos[self.bq] = base
        d.qpos[m.jnt_qposadr[legs]] = LEG
        d.ctrl[[act[i] for i in legs]] = LEG
        self.set_b, self.grip, self.v = HAND_HOME.copy(), "open", np.zeros(3)
        self.phase = self.rng.uniform(0, 2 * np.pi, 3)
        self._dk = mujoco.MjData(m)
        R = rot_z(base[2])
        d.qpos[self.qa] = self._ik(np.array([0.0, -2.2, 2.0, 0.0, 1.0, 1.57]), np.r_[base[:2], 0.0] + R @ HAND_HOME,
                                   R @ HAND_MAT, 400, 0.1)
        d.qpos[self.gq] = OPEN_RAD
        self.q_cmd = d.qpos[self.qa].copy()
        mujoco.mj_forward(m, d)
        self.every = max(1, round(0.02 / m.opt.timestep))
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == self.base}
        self.fixtures = {m.geom(e.id).id: e.id for e in ents if e.kind == "fixture"}
        self.objects = {e.id: m.body(e.id).id for e in ents if e.kind == "object"}
        self.hits: dict[tuple[str, str], float] = {}  # (robot body, fixture or object) -> largest contact force, N
        self.min_clearance_m = np.inf
        self._links = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.robot_bodies
                       and (m.geom_contype[g] or m.geom_conaffinity[g])
                       and m.body(m.geom_bodyid[g]).name not in GRIPPER_BODIES]
        self.command(SpotCommand(gripper="open"), 1.0)  # settle
        d.time, self.hits, self.min_clearance_m = 0.0, {}, np.inf

    # ---- SpotBody ----

    def state(self) -> SpotState:
        d = self.d
        yaw = self._yaw()
        # the body velocity estimate on Spot is smooth, so the gait sway is left out of it
        return SpotState(float(d.time), np.r_[d.xpos[self.base], yaw], self.v.copy(),
                         self._pinch(), d.xmat[self.hand].reshape(3, 3).copy(), float(d.qpos[self.gq] / OPEN_RAD),
                         float(d.qvel[self.gv] / OPEN_RAD), self._holding())

    def scene(self) -> Scene:
        out = [dataclasses.replace(e, pose=np.r_[self.d.xpos[self.objects[e.id]], self.d.xquat[self.objects[e.id]]])
               if e.id in self.objects else e for e in self._scene.entities]
        return Scene(out, None, float(self.d.time))

    def command(self, cmd: SpotCommand, dt_s: float, frame_cb=None) -> None:
        m, d = self.m, self.d
        if cmd.gripper != "hold":
            self.grip = cmd.gripper
        for k in range(round(dt_s / m.opt.timestep)):
            if k % self.every == 0:
                self._move_body(np.asarray(cmd.base_vel, np.float64), self.every * m.opt.timestep)
                self._move_hand(np.asarray(cmd.hand_vel, np.float64), self.every * m.opt.timestep)
            d.ctrl[self.aa] = self.q_cmd + d.qfrc_bias[self.va] / m.actuator_gainprm[self.aa, 0]  # cancel gravity
            goal = OPEN_RAD if self.grip == "open" else 0.0
            d.ctrl[self.ga] += np.clip(goal - d.ctrl[self.ga], -3.0 * m.opt.timestep, 3.0 * m.opt.timestep)
            mujoco.mj_step(m, d)
            self._watch()
        self._measure_clearance()
        if frame_cb:
            frame_cb(d)

    # ---- inside ----

    def _yaw(self) -> float:
        R = self.d.xmat[self.base].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _pinch(self) -> np.ndarray:
        return self.d.xpos[self.hand] + self.d.xmat[self.hand].reshape(3, 3) @ PINCH

    def _ik(self, q: np.ndarray, p: np.ndarray, R: np.ndarray, iters: int, step: float) -> np.ndarray:
        # arm joints that put the pinch point at p with orientation R, from q, on a copy at the current body pose
        m, d = self.m, self._dk
        d.qpos[:] = self.d.qpos
        q = q.copy()
        for _ in range(iters):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d)
            M = d.xmat[self.hand].reshape(3, 3)
            x = d.xpos[self.hand] + M @ PINCH
            e = np.r_[p - x, 0.5 * sum(np.cross(M[:, i], R[:, i]) for i in range(3))]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, jr, x, self.hand)
            J = np.vstack([jp[:, self.va], jr[:, self.va]])
            W = np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.c_[e, J])
            # with the wrist straight the forearm and wrist rolls cancel out: keep the forearm roll near zero
            rest = 0.2 * np.array([0.0, 0.0, 0.0, -q[3], 0.0, 1.57 - q[5]])
            dq = J.T @ W[:, 0] + rest - J.T @ (W[:, 1:] @ rest)
            q = np.clip(q + np.clip(dq, -step, step), self.lo, self.hi)
        return q

    def _move_body(self, vel: np.ndarray, dt: float) -> None:
        self.v += min(1.0, dt / LAG_S) * (vel - self.v)
        step = min(1.0, float(np.abs(self.v) @ [4.0, 4.0, 2.0]))  # no gait, no sway
        w = 2 * np.pi * GAIT_HZ * np.array([1.0, 1.0, 1.0])
        sway = step * w * np.array([SWAY_M, SWAY_M, SWAY_RAD]) * np.cos(w * self.d.time + self.phase)
        u = self.v + sway
        self.d.ctrl[self.ba] = np.r_[rot_z(self._yaw())[:2, :2] @ u[:2], u[2]]

    def _move_hand(self, vel: np.ndarray, dt: float) -> None:
        # integrate the setpoint in the body yaw frame, at most 8 cm ahead of the hand, and track it with the arm
        R, b = rot_z(self._yaw()), np.r_[self.d.xpos[self.base][:2], 0.0]
        now = R.T @ (self._pinch() - b)
        self.set_b = now + np.clip(clamp_reach(self.set_b + vel * dt) - now, -0.08, 0.08)
        self.q_cmd = self._ik(self.q_cmd, b + R @ self.set_b, R @ HAND_MAT, 3, 0.04)

    def _contacts(self):
        for c in range(self.d.ncon):
            con = self.d.contact[c]
            b1, b2 = int(self.m.geom_bodyid[con.geom1]), int(self.m.geom_bodyid[con.geom2])
            f = np.zeros(6)
            mujoco.mj_contactForce(self.m, self.d, c, f)
            yield b1, b2, int(con.geom1), int(con.geom2), float(np.linalg.norm(f[:3]))

    def _holding(self) -> bool:
        fing, palm = self.m.body("arm_link_fngr").id, self.hand
        for o in self.objects.values():
            t = {b1 if b2 == o else b2 for b1, b2, _, _, f in self._contacts() if o in (b1, b2) and f > 0.5}
            if self.grip == "close" and {fing, palm} <= t:
                return True
        return False

    def _watch(self) -> None:
        for b1, b2, g1, g2, f in self._contacts():
            for r, o, g in ((b1, b2, g2), (b2, b1, g1)):
                if r in self.robot_bodies and (g in self.fixtures or o in self.objects.values()):
                    k = (self.m.body(r).name, self.m.body(o).name)
                    self.hits[k] = max(self.hits.get(k, 0.0), f)

    def _measure_clearance(self) -> None:
        # nearest distance between the body, legs and arm (without the gripper) and any fixture
        for g in self._links:
            for f in self.fixtures:
                self.min_clearance_m = min(self.min_clearance_m,
                                           mujoco.mj_geomDistance(self.m, self.d, g, f, self.min_clearance_m
                                                                  if np.isfinite(self.min_clearance_m) else 2.0, None))

    def collisions(self) -> list[tuple[str, str, float]]:
        """Contacts other than the gripper touching an object."""
        return [(r, o, round(f, 1)) for (r, o), f in self.hits.items()
                if not (r in GRIPPER_BODIES and o in self.objects)]

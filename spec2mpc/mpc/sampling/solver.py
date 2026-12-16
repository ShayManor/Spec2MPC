"""Universal sampling MPC on MJX: predictive sampling (default), MPPI, or CEM over spline-parameterized controls.

Each control step: shift the nominal spline, sample perturbed splines plus the nominal and a hold spline, roll
all of them out in the robot's own MuJoCo model (MJX, batched), score them with the active stage's terms plus
hard-limit penalties, and return the first control of the chosen spline after an execution-time speed filter
on the CPU model. Objects are targets and clearance geometry only; the planning model is the robot alone.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import yaml
from mujoco import mjx

from spec2mpc.core import Entity, Program, RobotSpec, Scene, Stage, Term, load_family_config
from spec2mpc.mpc.sampling.adapter import clip_term, physical_limits, stage_limits
from spec2mpc.mpc.sampling.costs import BUILDERS, NON_COST_TERMS, Ctx, entity_ids
from spec2mpc.mpc.sampling.stages import (ARM_LIKE, GROUND_FAMILIES, Frames, Until, foot_frames, gripper_actuators,
                                          footprint_circles, footprint_radius, hold_ctrl, link_points,
                                          resolve_frames, root_body)

Status = Literal["running", "done", "timeout", "invalid_reference", "floor_clip"]
CFG_PATH = Path(__file__).parent.parent.parent.parent / "configs" / "v2" / "mpc" / "sampling.yaml"
TERMINAL = ("done", "timeout", "invalid_reference")
# legged stop command after the last stage: stand still with every foot down, balanced (Task 16; passive PD to
# the standing pose lets h1 fall, Task 15 defect 4)
HOLD_STAGE = Stage([Term("velocity_to", ["base"], {}), Term("balance", [], {}), Term("gait", ["stand"], {})],
                   Term("timeout", [], {"t_s": 1e9}))
# quadrotor stop command: hover in place (the latched gravity-cancel thrust drops skydio_x2, Task 15 defect 3) at
# the base position of the stop (STOP_POSE), so the final pose a card judges does not drift
STOP_POSE = "_stop_pose"
HOVER_STAGE = Stage([Term("velocity_to", ["base"], {}), Term("pose_to", ["base", STOP_POSE], {})],
                    Term("timeout", [], {"t_s": 1e9}))


def load_cfg(family: str) -> dict:
    raw = yaml.safe_load(CFG_PATH.read_text())
    cfg = {k: v for k, v in raw.items() if k != "families"}
    cfg.update(raw.get("families", {}).get(family, {}))
    return cfg


def with_floor(robot: RobotSpec) -> mujoco.MjModel:
    # the robot model with its randomized params (Task 3 apply_params, as build_model does) on a floor plane
    from spec2mpc.robots.v2 import apply_params
    from spec2mpc.robots.v2.registry import robot_mjspec
    spec = robot_mjspec(robot.mjcf_path)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1])
    return apply_params(spec.compile(), robot.params)


def planning_model(robot: RobotSpec) -> mujoco.MjModel:
    # ground families plan on a floor; arms plan without contacts; legged robots keep only foot and floor contacts
    if robot.family in GROUND_FAMILIES:
        m = with_floor(robot)
    else:
        from spec2mpc.robots.v2 import build_model
        m = build_model(robot)
    cfg = load_cfg(robot.family)
    m.opt.iterations = min(int(m.opt.iterations), int(cfg["plan_iterations"]))  # MJX constraint solver budget
    m.opt.ls_iterations = min(int(m.opt.ls_iterations), int(cfg["plan_ls_iterations"]))
    if robot.family == "arm":
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if robot.family in GROUND_FAMILIES - {"quadruped", "humanoid"}:
        # wheeled robots: robot geoms touch only the floor (no self-contact, and MJX lacks mesh-cylinder pairs)
        for g in range(m.ngeom):
            floor = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
            m.geom_contype[g], m.geom_conaffinity[g] = (1, 1) if floor else (0, 1)
    if robot.family in ("quadruped", "humanoid"):
        fr = resolve_frames(m, robot)
        keep_geoms = {i for k, i, n in zip(fr.kinds, fr.ids, fr.names) if k == "geom" and "foot" in n}
        keep_bodies = {i for k, i, n in zip(fr.kinds, fr.ids, fr.names) if k == "body" and "foot" in n}
        keep_bodies |= {int(m.site_bodyid[i]) for k, i, n in zip(fr.kinds, fr.ids, fr.names)
                        if k == "site" and "foot" in n}  # g1 names its feet by sites
        self_col = bool(cfg.get("plan_self_collision", False))  # limbs collide with each other (bit 2), not floor
        for g in range(m.ngeom):
            floor = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
            foot = g in keep_geoms or m.geom_bodyid[g] in keep_bodies
            limb = (self_col and not floor and (m.geom_contype[g] or m.geom_conaffinity[g])
                    and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CYLINDER  # MJX lacks some cylinder pairs
                    and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH)  # g1's mesh pairs exhaust GPU memory
            if limb:
                m.geom_contype[g], m.geom_conaffinity[g] = (3, 3) if foot else (2, 2)
            elif not (floor or foot):
                m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
    return m


def _interp_matrix(t_query: np.ndarray, t_knots: np.ndarray) -> np.ndarray:
    # linear interpolation weights [Q, K], clamped at both ends
    W = np.zeros((len(t_query), len(t_knots)))
    for q, t in enumerate(np.clip(t_query, t_knots[0], t_knots[-1])):
        k = min(int(np.searchsorted(t_knots, t, side="right")) - 1, len(t_knots) - 2)
        a = (t - t_knots[k]) / max(t_knots[k + 1] - t_knots[k], 1e-12)
        W[q, k], W[q, k + 1] = 1.0 - a, a
    return W


def _actuated_joints(m: mujoco.MjModel, i: int) -> list[int]:
    # joints moved by actuator i: its joint, or the joints a fixed tendon couples (tendon-driven grippers)
    tid = int(m.actuator_trnid[i, 0])
    if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
        a = m.tendon_adr[tid]
        return [int(m.wrap_objid[k]) for k in range(a, a + m.tendon_num[tid])
                if int(m.wrap_type[k]) == int(mujoco.mjtWrap.mjWRAP_JOINT)]
    return [tid] if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT) else []


def gripper_opens_high(m: mujoco.MjModel, i: int) -> bool:
    # does a higher control open gripper actuator i? A servo's target rises with its control; the fingers open at
    # the high end iff they sit farther apart with the joints at the end of their range that raises the target
    # (panda: fingers slide apart; xarm7: the driver joints close the fingers as they rise)
    tid, d = int(m.actuator_trnid[i, 0]), mujoco.MjData(m)
    js = _actuated_joints(m, i)
    tendon = int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON)
    coef = {int(m.wrap_objid[k]): float(m.wrap_prm[k]) for k in range(m.tendon_adr[tid], m.tendon_adr[tid]
                                                                       + m.tendon_num[tid])} if tendon else {}
    bodies = [b for b in range(m.nbody) if any(_in_subtree(m, b, int(m.jnt_bodyid[j])) for j in js)]
    spread = []
    for high in (False, True):
        d.qpos[:] = m.qpos0
        for j in js:
            up = (coef.get(j, 1.0) * float(m.actuator_gear[i, 0]) > 0) == high
            d.qpos[m.jnt_qposadr[j]] = m.jnt_range[j, 1 if up else 0]
        mujoco.mj_kinematics(m, d)
        p = d.xpos[bodies]  # [B, 3]
        spread.append(float(np.max(np.linalg.norm(p[:, None] - p[None], axis=-1), initial=0.0)))
    return spread[1] >= spread[0]  # a tie (one finger body) keeps the high-is-open convention


def _in_subtree(m: mujoco.MjModel, b: int, root: int) -> bool:
    while b > 0 and b != root:
        b = int(m.body_parentid[b])
    return b == root


class SamplingMPC:
    def __init__(self, robot: RobotSpec, horizon_steps: int | None = None, n_samples: int | None = None,
                 method: Literal["ps", "mppi", "cem"] = "ps", *, model: mujoco.MjModel | None = None,
                 seed: int = 0):
        self.cfg = load_cfg(robot.family)
        n_samples = n_samples or int(robot.runtime.get("n_samples", 64))
        self.robot, self.method, self.n_samples = robot, method, max(int(n_samples), 3)
        self.m = model if model is not None else planning_model(robot)
        self.d = mujoco.MjData(self.m)
        self.mx = mjx.put_model(self.m)
        rate = float(robot.runtime.get("control_rate_hz", self.cfg["control_rate_hz"]))
        self.n_sub = max(1, round(1.0 / (rate * self.m.opt.timestep)))
        self.dt = self.n_sub * self.m.opt.timestep  # control period, s
        # legged families (cfg pd): knots are joint position targets and the PD torque runs at the sim rate, so a
        # control step is one sim step and the planner replans once per planning period (_pdt, _psub sim steps)
        self.pd = self.cfg.get("pd")
        self._psub, self._pdt = self.n_sub, self.dt
        if self.pd:
            self.n_sub, self.dt = 1, self.m.opt.timestep
        self.H = int(horizon_steps or max(2, round(robot.runtime.get("horizon_s", self.cfg["horizon_s"]) / self._pdt)))
        self.K = max(2, min(int(self.cfg["n_knots"]), self.H))
        tk = np.linspace(0.0, (self.H - 1) * self._pdt, self.K)
        self._tk = tk
        self.B = _interp_matrix(np.arange(self.H) * self._pdt, tk)  # [H, K]
        self.S = _interp_matrix(tk + self._pdt, tk)  # [K, K] knot shift by one planning period
        lim = self.m.actuator_ctrllimited.astype(bool)
        self.lo = np.where(lim, self.m.actuator_ctrlrange[:, 0], -1.0)
        self.hi = np.where(lim, self.m.actuator_ctrlrange[:, 1], 1.0)
        self.frames: Frames = resolve_frames(self.m, robot)
        # clearance is measured from the base frame point: pad its margin by the body's footprint radius
        self.clear_pad = footprint_radius(robot) if self.cfg.get("footprint_pad") else 0.0
        if self.cfg.get("footprint_pad") and "base" in robot.frames:
            # user-approved 2026-11-08: the clearance cost measures from circles covering the footprint box (turned
            # with the base) instead, so the margin pads by their radius
            pts, self.clear_pad = footprint_circles(robot)
            self.cfg = dict(self.cfg, footprint_pts=pts)
        # T48d: spheres on the distal links (clear_links) that clearance(robot, ...) also keeps clear
        lp = link_points(self.m, robot)
        self.links: Frames | None = lp[0] if lp else None
        if lp:
            self.cfg = dict(self.cfg, link_pts=lp[1:])
        self.feet = foot_frames(robot.frames)
        self.gripper = gripper_actuators(self.m, robot.actuators) if robot.family in ARM_LIKE else []
        self._open_hi = np.array([i not in self.gripper or gripper_opens_high(self.m, i) for i in range(self.m.nu)])
        self.root = root_body(self.m)
        self.phys = physical_limits(robot, self.cfg["nominal_limits"])
        # joints the speed limit covers: actuated hinge and slide joints, not wheels (the base speed covers them)
        act_j = sorted({j for i in range(self.m.nu) for j in _actuated_joints(self.m, i)})
        self.arm_dofs = np.array([self.m.jnt_dofadr[j] for j in act_j
                                  if int(self.m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE),
                                                                 int(mujoco.mjtJoint.mjJNT_SLIDE))
                                  and "wheel" not in (self.m.joint(j).name or "").lower()], np.int32)
        if self.gripper:  # finger joints are not arm joints for the speed limit
            g = {int(self.m.jnt_dofadr[j]) for i in self.gripper for j in _actuated_joints(self.m, i)}
            self.arm_dofs = np.array([i for i in self.arm_dofs if i not in g], np.int32)
        if robot.family in ARM_LIKE and "ee" in robot.frames and (self.cfg.get("hold_lever_ref_m")
                                                                  or self.cfg.get("hold_null_frac")):
            self._hold_setup(robot)
        bias = self.m.actuator_biasprm
        self._pos_act = ((self.m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE) & (bias[:, 1] < 0)
                         & (self.m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))  # [nu] joint position servos
        # position servos without ctrlrange (continuous joints, e.g. kinova_gen3): bound targets by the joint range, else ±2π
        sj = np.where(self.m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT, self.m.actuator_trnid[:, 0], 0)  # rotors: site
        free = self._pos_act & ~lim
        jlim = self.m.jnt_limited[sj].astype(bool)
        self.lo = np.where(free, np.where(jlim, self.m.jnt_range[sj, 0], -2 * np.pi), self.lo)
        self.hi = np.where(free, np.where(jlim, self.m.jnt_range[sj, 1], 2 * np.pi), self.hi)
        # PD actuators: joint torque motors driven toward a joint target, tau = kp (target - q) - kd qdot
        self._pd = ((self.m.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE)
                    & (self.m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & bool(self.pd))  # [nu]
        jid = np.where(self._pd, self.m.actuator_trnid[:, 0], 0)
        self._pd_q, self._pd_v = self.m.jnt_qposadr[jid], self.m.jnt_dofadr[jid]  # [nu] each
        self._tlo, self._thi, self._stand = self.lo, self.hi, np.zeros(self.m.nu)  # target bounds, standing targets
        if self.pd:
            self._kp = np.maximum(np.abs(self.lo), np.abs(self.hi)) / float(self.pd["stiffness_rad"])  # [nu]
            self._kd = self._kp * float(self.pd["damping_s"])
            jl = self._pd & self.m.jnt_limited[jid].astype(bool)
            self._tlo = np.where(jl, self.m.jnt_range[jid, 0], np.where(self._pd, -np.pi, self.lo))
            self._thi = np.where(jl, self.m.jnt_range[jid, 1], np.where(self._pd, np.pi, self.hi))
            q = self.m.key_qpos[0] if self.m.nkey else self.m.qpos0  # nominal standing pose
            # position servos (g1, spot) hold the standing pose too, not joint zero
            self._stand = np.where(self._pd, q[self._pd_q], np.where(self._pos_act, q[self.m.jnt_qposadr[sj]], 0.0))
        self._since = 0  # control steps since the last plan
        self.key = jax.random.PRNGKey(seed)
        self._plans: dict[Any, Any] = {}
        self.program: Program | None = None
        self.stage_index, self.status = 0, "running"
        self.info: dict = {"floor_clips": 0, "errors": []}
        self.t_s = 0.0
        self._nominal: np.ndarray | None = None
        self._stop: np.ndarray | None = None
        self._fixed, self._fixed_val = np.zeros(self.m.nu, bool), np.zeros(self.m.nu)  # gripper pin of the stage

    def _hold_setup(self, robot: RobotSpec) -> None:
        # orientation-hold variants B and C: the arm joints the ee hangs from, the servo driving each, and the lever
        # L from the last of them (its anchor) to the ee frame, fixed by the kinematic chain
        m, d = self.m, mujoco.MjData(self.m)
        mujoco.mj_kinematics(m, d)
        ee = self.frames.ids[list(robot.frames).index("ee")]
        kind = self.frames.kinds[list(robot.frames).index("ee")]
        self._ee_body = int({"site": m.site_bodyid, "geom": m.geom_bodyid}[kind][ee]) if kind != "body" else ee
        self._ee_pos = lambda dd: self.frames.pos(dd)[list(robot.frames).index("ee")]  # noqa: E731
        chain, b = [], self._ee_body
        while b > 0:
            chain += [j for j in range(m.njnt) if m.jnt_bodyid[j] == b and m.jnt_dofadr[j] in self.arm_dofs]
            b = int(m.body_parentid[b])
        acts = [(i, int(m.jnt_dofadr[m.actuator_trnid[i, 0]])) for i in range(m.nu)
                if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[i, 0] in chain]
        self._null_acts = np.array([i for i, _ in acts], np.int32)  # [A] servos of the ee chain
        self._null_dofs = np.array([v for _, v in acts], np.int32)  # [A] their dofs
        self._lever_m = float(np.linalg.norm(self._ee_pos(d) - d.xanchor[chain[0]])) if chain else 0.0
        ref = float(self.cfg.get("hold_lever_ref_m") or 0.0)
        if ref and self._lever_m > ref:  # arms with a shorter lever keep their weight
            self.cfg = dict(self.cfg, hold_rot_scale=min(1.0, (ref / self._lever_m) ** 2))

    def _null_proj(self) -> np.ndarray | None:
        # variant C: [nu, nu] map of a joint-space perturbation onto the null space of the ee rotation Jacobian
        # (moves that translate the ee without turning it), scaled to keep the perturbation size; None when off
        frac = float(self.cfg.get("hold_null_frac") or 0.0)
        if not frac or not getattr(self, "_hold_rot", False) or not len(getattr(self, "_null_acts", ())):
            return None
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, None, jr, self._ee_pos(self.d), self._ee_body)
        J = jr[:, self._null_dofs]  # [3, A]
        n = J.shape[1]
        P = np.eye(n) - np.linalg.pinv(J) @ J  # [A, A] projector onto ker J
        rank = max(n - np.linalg.matrix_rank(J), 1)
        T = np.eye(self.m.nu)
        T[np.ix_(self._null_acts, self._null_acts)] = P * np.sqrt(n / rank)
        return T

    # ---- program and stages ----

    def set_program(self, program: Program, scene: Scene) -> None:
        self.program, self.stage_index, self.status, self.t_s = program, 0, "running", 0.0
        self.info = {"floor_clips": 0, "errors": []}
        self._nominal, self._stop, self._holding = None, None, False
        # the gripper pin carries over from the previous program (hold the last command); reset_gripper() clears it
        self._path_s: dict = {}  # path_progress made in this program, shared across its stages (Task 27)
        try:
            from spec2mpc.program.validate import validate  # Task 1
            errs = validate(program, self.robot, scene)
        except ImportError:
            errs = []
        if errs:
            self.info["errors"] = errs
            self.status = "invalid_reference"
            return
        self._stage_ready = False

    def reset_gripper(self) -> None:
        # a new episode: no gripper command yet, so the gripper is free until a gripper term pins it
        self._fixed, self._fixed_val = np.zeros(self.m.nu, bool), np.zeros(self.m.nu)

    def pad_clearance(self, t: Term) -> Term:
        # a clipped clearance term with its margin widened by clear_pad (footprint_pad families)
        if t.type != "clearance" or not self.clear_pad:
            return t
        return type(t)(t.type, t.args, {**t.params, "margin_m": t.params.get("margin_m", 0.0) + self.clear_pad})

    def _enter_stage(self, scene: Scene, st: Stage | None = None) -> None:
        st = st or self.program.stages[self.stage_index]
        mujoco.mj_kinematics(self.m, self.d)
        fpos, fmat = self.frames.pos(self.d), self.frames.mat(self.d)
        lims, clipped = stage_limits(st, self.robot)
        terms = []
        for t in st.terms:
            t, c = clip_term(t, self.robot)
            clipped |= c
            terms.append(self.pad_clearance(t))
        if clipped:
            self.info["floor_clips"] += 1
            self.status = "floor_clip"
        cfg = dict(self.cfg, vmax=self.phys["base_speed_mps"])
        ctx = Ctx(list(self.robot.frames), scene, fpos, fmat, cfg, self._pdt, self.feet,
                  self.robot.family in GROUND_FAMILIES, float(self.d.xpos[self.root][2]))
        self._fns, self._srcs = [], []
        for t in terms:
            if t.type in NON_COST_TERMS:
                continue
            fn, srcs = BUILDERS[t.type](t, ctx)
            self._fns.append(fn)
            self._srcs.append(srcs)
        self._hold_rot = any(t.type == "relative_pose" and t.args[0] == "ee"  # variant C: an ee orientation hold
                             and t.params.get("w_rot", self.cfg["weights"]["relative_rot"]) > 0 for t in terms)
        self._until = Until(st.until, self.frames, self.gripper, self._path_s)
        self._t_stage0 = self.t_s
        # fixed actuators: a gripper term pins the gripper actuators open or closed; a stage without one keeps the
        # last pin, so the gripper holds its last commanded state
        if any(t.type == "gripper" for t in terms):
            self._fixed = np.zeros(self.m.nu, bool)
            self._fixed_val = np.zeros(self.m.nu)
        for t in terms:
            if t.type == "gripper" and self.gripper:
                v = np.where(self._open_hi == (t.args[0] == "open"), self.hi, self.lo)
                if t.args[0] == "hold":
                    v = np.asarray(self.d.ctrl, np.float64)
                self._fixed[self.gripper] = True
                self._fixed_val[self.gripper] = v[self.gripper]
        # hard limits as absolute values
        mg = self.cfg["safety_margin"]
        speed = lims.get("speed", 1.0)
        self._lim = {"joint_speed": speed * self.phys["joint_speed_radps"],
                     "base_speed": speed * self.phys["base_speed_mps"],
                     "tilt": lims.get("tilt", 10.0) * self.phys["tilt_rad"] if "tilt" in lims else 10.0,
                     "force": lims.get("force", lims.get("effort", 1.0))}
        self._lim_plan = {k: np.float32(v * mg) for k, v in self._lim.items()}
        # motor actuators: the force fraction narrows the control range directly
        frac = min(lims.get("force", 1.0), lims.get("effort", 1.0))
        motor = self.m.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE
        self._lo = np.where(motor, self.lo * frac, self.lo)
        self._hi = np.where(motor, self.hi * frac, self.hi)
        key = (st.until.type, tuple(str(t) for t in terms), tuple(sorted(e.id for e in scene.entities)))
        if key not in self._plans:
            self._plans[key] = self._build_plan(self._fns)
        self._plan = self._plans[key]
        self._stage_ready = True

    def _referenced_ids(self, scene: Scene) -> list[str]:
        ids = [i for srcs in self._srcs for s in srcs for i in entity_ids(s)]
        return ids + self._until.entity_ids(scene)

    # ---- planning ----

    def _features(self, d) -> dict:
        return {"fpos": self.frames.pos(d), "fmat": self.frames.mat(d), "qpos": d.qpos, "qvel": d.qvel,
                "ctrl": d.ctrl, "force": d.actuator_force, "base_pos": d.xpos[self.root],
                "base_mat": d.xmat[self.root].reshape(3, 3), "com": d.subtree_com[self.root], "t": d.time} | (
            {"lpos": self.links.pos(d), "lmat": self.links.mat(d)} if self.links else {})

    def _build_plan(self, fns: list):
        mx, n_sub, B = self.mx, self._psub, jnp.asarray(self.B, jnp.float32)
        dx0 = mjx.make_data(mx)
        w = self.cfg["weights"]
        arm = self.robot.family in ARM_LIKE
        ground = self.robot.family not in ("arm",)
        arm_dofs = jnp.asarray(self.arm_dofs)
        dt = self._pdt
        method, N = self.method, self.n_samples
        temp, iters = float(self.cfg["temperature"]), int(self.cfg["cem_iters"])
        n_elite = max(2, int(self.cfg["cem_elite_frac"] * N))
        n_null = round(float(self.cfg.get("hold_null_frac") or 0.0) * (N - 2))  # variant C samples
        feats = self._features

        pd, kp, kd = jnp.asarray(self._pd), jnp.asarray(getattr(self, "_kp", 0.0)), jnp.asarray(getattr(self, "_kd", 0.0))
        pq, pv = jnp.asarray(self._pd_q), jnp.asarray(self._pd_v)
        tlo, thi = jnp.asarray(self._lo), jnp.asarray(self._hi)  # this stage's torque range (limit terms key the plan)

        def sim_step(d, u):  # PD actuators: u is the joint target and the torque is recomputed every sim step
            if self.pd:
                u = jnp.where(pd, jnp.clip(kp * (u - d.qpos[pq]) - kd * d.qvel[pv], tlo, thi), u)
            return mjx.step(mx, d.replace(ctrl=u))

        def rollout(d, U):  # U [H, nu] -> features [H, ...]
            def ctrl_step(d, u):
                d = jax.lax.fori_loop(0, n_sub, lambda i, d: sim_step(d, u), d)
                return d, feats(d)
            return jax.lax.scan(ctrl_step, d, U)[1]

        pos_act = jnp.asarray(self._pos_act | self._pd)

        def cost(knots, d, f0, dyn, lim, fixed, fixed_val, hold):
            U = jnp.where(fixed, fixed_val, B @ knots)  # [H, nu]
            f = rollout(d, U)
            feat = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b], 0), f0, f)  # [H+1, ...]
            c = sum(jnp.sum(fn(feat, dd)) for fn, dd in zip(fns, dyn)) if fns else 0.0
            c = c + w["effort"] * jnp.sum(jnp.where(pos_act, U - hold, U) ** 2)  # position actuators: vs hold
            viol = 0.0
            if arm and arm_dofs.shape[0]:
                viol += jnp.sum(jnp.maximum(jnp.abs(feat["qvel"][1:, arm_dofs]) - lim["joint_speed"], 0.0))
            if ground:
                sp = jnp.sqrt(jnp.sum(jnp.diff(feat["base_pos"], axis=0) ** 2, -1) + 1e-12) / dt
                viol += jnp.sum(jnp.maximum(sp - lim["base_speed"], 0.0))
                tilt = jnp.arccos(jnp.clip(feat["base_mat"][1:, 2, 2], -1.0, 1.0))
                viol += jnp.sum(jnp.maximum(tilt - lim["tilt"], 0.0))
            return c + w["violation"] * viol

        def plan(qpos, qvel, t, nominal, hold, key, dyn, lim, fixed, fixed_val, lo, hi, sigma, proj=None):
            d = mjx.forward(mx, dx0.replace(qpos=qpos, qvel=qvel, time=t))
            f0 = feats(d)
            # a diverged rollout (NaN state) never wins: argmin would pick a NaN cost
            score = lambda K: jnp.nan_to_num(jax.vmap(lambda k: cost(k, d, f0, dyn, lim, fixed, fixed_val, hold))(K),
                                             nan=jnp.inf)  # noqa: E731

            def sample(key, mean, std, n):
                eps = jax.random.normal(key, (n,) + mean.shape)
                if proj is None:
                    return jnp.clip(mean + std * eps, lo, hi)
                dq = (std * eps).at[:n_null].set(jnp.einsum("uv,nkv->nku", proj, (std * eps)[:n_null]))  # C
                return jnp.clip(mean + dq, lo, hi)

            if method == "cem":
                def body(i, carry):
                    mean, std, key, best, best_c = carry
                    key, k = jax.random.split(key)
                    cand = jnp.concatenate([mean[None], sample(k, mean, std, N - 1)], 0)
                    c = score(cand)
                    idx = jnp.argsort(c)[:n_elite]
                    el = cand[idx]
                    better = c[idx[0]] < best_c
                    return (el.mean(0), el.std(0) + 1e-3 * sigma, key, jnp.where(better, el[0], best),
                            jnp.minimum(best_c, c[idx[0]]))
                init = (nominal, jnp.broadcast_to(sigma, nominal.shape), key, nominal, jnp.inf)
                _, _, _, best, best_c = jax.lax.fori_loop(0, iters, body, init)
                return best, best_c
            cand = jnp.concatenate([nominal[None], jnp.broadcast_to(hold, nominal.shape)[None],
                                    sample(key, nominal, sigma, N - 2)], 0)  # [N, K, nu]
            c = score(cand)
            if method == "mppi":
                cmin = jnp.min(c)
                wts = jax.nn.softmax(-(c - cmin) / (temp * (jnp.std(c) + 1e-9)))
                mean = jnp.einsum("n,nku->ku", wts, cand)
                return mean, cmin
            i = jnp.argmin(c)
            return cand[i], c[i]

        return jax.jit(plan)

    # ---- control ----

    def stop_control(self) -> np.ndarray:
        # latched at the first stop: servos keep the targets of that moment, so the robot comes to rest
        if self.pd:  # PD actuators hold the standing pose
            return self._pd_torque(self.d.qpos, self.d.qvel, self._stand)
        if self._stop is None:
            mujoco.mj_forward(self.m, self.d)
            self._stop = np.where(self._fixed, self._fixed_val,
                                  hold_ctrl(self.m, self.d, bool(self.cfg.get("servo_gravity_hold", False))))
        kv = float(self.cfg.get("base_hold_kv", 0.0))
        if kv:  # T50c: the wheel motors servo the wheels to zero velocity (in place of hold_ctrl's least-squares
            # gravity torque, which pushes a wheeled base), so the base does not creep in the settle
            mujoco.mj_forward(self.m, self.d)
            w = self._wheel_motors()
            u = self._stop.copy()
            u[w] = np.clip(-kv * self.d.actuator_velocity[w], self.lo[w], self.hi[w])
            return u
        return self._stop.copy()

    def _wheel_motors(self) -> np.ndarray:
        # [nu] bool: motor actuators (no bias) whose transmission moves a wheel joint
        wheel = np.zeros(self.m.nv, bool)
        for j in range(self.m.njnt):
            if "wheel" in (self.m.joint(j).name or "").lower():
                wheel[self.m.jnt_dofadr[j]] = True
        M = np.zeros((self.m.nu, self.m.nv))
        mujoco.mju_sparse2dense(M, self.d.actuator_moment, self.d.moment_rownnz, self.d.moment_rowadr,
                                self.d.moment_colind)
        return (self.m.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE) & (np.abs(M[:, wheel]).sum(1) > 0)

    def _pd_torque(self, qpos: np.ndarray, qvel: np.ndarray, target: np.ndarray) -> np.ndarray:
        # [nu] PD torque toward target on PD actuators (clipped to this stage's range); others pass target through
        tau = np.clip(self._kp * (target - qpos[self._pd_q]) - self._kd * qvel[self._pd_v], self._lo, self._hi)
        return np.where(self._pd, tau, target)

    def _speeds(self, d: mujoco.MjData) -> tuple[float, float]:
        # (max joint speed over arm dofs, base linear speed) on the CPU model
        js = float(np.max(np.abs(d.qvel[self.arm_dofs]))) if self.arm_dofs.size else 0.0
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.root, v, 0)
        return js, float(np.linalg.norm(v[3:]))

    def _ok(self, qpos: np.ndarray, qvel: np.ndarray, u: np.ndarray) -> bool:
        d = mujoco.MjData(self.m)
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, u
        arm, ground = self.robot.family in ARM_LIKE, self.robot.family != "arm"
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, d)
            js, bs = self._speeds(d)
            if (arm and js > self._lim["joint_speed"]) or (ground and bs > self._lim["base_speed"]):
                return False
        return True

    def _filter(self, qpos: np.ndarray, qvel: np.ndarray, u: np.ndarray, hold: np.ndarray) -> np.ndarray:
        # largest step from hold toward u that keeps the speed limit over the next control period
        if self._ok(qpos, qvel, u):
            return u
        lo, hi = 0.0, 1.0
        for _ in range(int(self.cfg["filter_iters"])):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self._ok(qpos, qvel, hold + mid * (u - hold)) else (lo, mid)
        return hold + lo * (u - hold)

    def step(self, qpos: np.ndarray, qvel: np.ndarray, scene: Scene) -> np.ndarray:
        # one control step: check stage transitions, plan, return the control [nu] for this control period
        self.d.qpos[:], self.d.qvel[:] = qpos, qvel
        self.d.time = self.t_s
        try:
            return self._step(np.asarray(qpos), np.asarray(qvel), scene)
        finally:
            self.t_s += self.dt

    def _step(self, qpos: np.ndarray, qvel: np.ndarray, scene: Scene) -> np.ndarray:
        if self._plans_hold() and self.program is not None and self.status in ("done", "timeout"):
            return self._hold(qpos, qvel, scene)
        if self.program is None or self.status in TERMINAL:
            return self.stop_control()
        for _ in range(len(self.program.stages) + 1):
            if not self._stage_ready:
                try:
                    self._enter_stage(scene)
                except KeyError:
                    self.status = "invalid_reference"
                    return self.stop_control()
            try:
                for i in self._referenced_ids(scene):
                    scene.get(i)
                mujoco.mj_forward(self.m, self.d)
                fired = self._until.fired(self.m, self.d, scene, self.t_s - self._t_stage0)
            except KeyError:  # perception dropped a referenced entity: stop safely
                self.status = "invalid_reference"
                return self.stop_control()
            if not fired:
                break
            last = self.stage_index == len(self.program.stages) - 1
            if last:
                self.status = "timeout" if self._until.term.type == "timeout" else "done"
                return self._hold(qpos, qvel, scene) if self._plans_hold() else self.stop_control()
            self.stage_index += 1
            self._stage_ready = False
            self._nominal = None
        return self._control(qpos, qvel, scene)

    def _plans_hold(self) -> bool:
        # legged robots and quadrotors plan their stop command; the others latch hold_ctrl
        return bool(self.pd) or self.robot.family == "quadrotor"

    def _hold(self, qpos: np.ndarray, qvel: np.ndarray, scene: Scene) -> np.ndarray:
        # legged (HOLD_STAGE) or quadrotor (HOVER_STAGE) stop command, planned from the first stop on;
        # the program's status stands
        if self.robot.family == "quadrotor":
            if not self._holding:
                mujoco.mj_kinematics(self.m, self.d)
                p = self.frames.pos(self.d)[list(self.robot.frames).index("base")]
                self._stop_pose = Entity(STOP_POSE, STOP_POSE, "region", np.r_[p, 1.0, 0.0, 0.0, 0.0], None, None,
                                         None)
            scene = Scene([*scene.entities, self._stop_pose], scene.image, scene.t_s)
        if not self._holding:
            status, self._holding, self._nominal = self.status, True, None
            self._enter_stage(scene, HOVER_STAGE if self.robot.family == "quadrotor" else HOLD_STAGE)
            self.status = status
        return self._control(qpos, qvel, scene)

    def _control(self, qpos: np.ndarray, qvel: np.ndarray, scene: Scene) -> np.ndarray:
        # the active stage's control: plan, or (PD families, between plans) track the held target
        if self.pd and self._nominal is not None and self._since < self._psub:  # between plans: PD on the target
            self._since += 1
            return self._filter(qpos, qvel, self._pd_torque(qpos, qvel, self._target),
                                self._pd_torque(qpos, qvel, self._stand))
        mujoco.mj_forward(self.m, self.d)
        hold = self._stand if self.pd else hold_ctrl(self.m, self.d)  # legged robots: torque motors only
        hold = np.where(self._fixed, self._fixed_val, hold)
        if self._nominal is None:
            self._nominal = np.broadcast_to(hold, (self.K, self.m.nu)).copy()
        else:
            self._nominal = self.S @ self._nominal
        dyn = [[s.dyn(scene) for s in srcs] for srcs in self._srcs]
        self.key, k = jax.random.split(self.key)
        sigma = self.cfg["noise_frac"] * 0.5 * (self._hi - self._lo)
        # position servos: the target moves by about the speed limit times servo_lead_s per sample, so samples
        # stay near the speed limit and improvements accumulate through the warm-started nominal
        sigma = np.where(self._pos_act, np.minimum(sigma, self._lim["joint_speed"] * float(self.cfg["servo_lead_s"])),
                         sigma)
        lo, hi = np.where(self._pd, self._tlo, self._lo), np.where(self._pd, self._thi, self._hi)  # knot bounds
        if self.pd:
            sigma = np.where(self._pd, float(self.pd["noise_rad"]), sigma)
        f32 = lambda a: jnp.asarray(a, jnp.float32)  # noqa: E731
        self._proj = self._null_proj()
        best, c = self._plan(f32(qpos), f32(qvel), f32(self.t_s), f32(self._nominal), f32(hold), k,
                             jax.tree_util.tree_map(f32, dyn), self._lim_plan, jnp.asarray(self._fixed),
                             f32(self._fixed_val), f32(lo), f32(hi), f32(sigma),
                             *([] if self._proj is None else [f32(self._proj)]))
        self._nominal = np.asarray(best, np.float64)
        self.info["cost"] = float(c)
        u = np.where(self._fixed, self._fixed_val, self.B[0] @ self._nominal)
        u = np.clip(u, lo, hi)
        if self.pd:
            self._target, self._since = u, 1
            return self._filter(qpos, qvel, self._pd_torque(qpos, qvel, u), self._pd_torque(qpos, qvel, hold))
        return self._filter(qpos, qvel, u, hold)


_MJX_OK: dict[tuple, bool] = {}


def mjx_supported(robot: RobotSpec, m: mujoco.MjModel | None = None) -> bool:
    # can MJX hold and trace this planning model? (stretch: put_model mesh error; sawyer: cylinder-box pair
    # missing; vx300s: TypeError while tracing). An abstract trace of one step, no compile; cached per model file
    key = (robot.mjcf_path, robot.family)
    if key not in _MJX_OK:
        try:
            mx = mjx.put_model(m if m is not None else planning_model(robot))
            jax.eval_shape(mjx.step, mx, mjx.make_data(mx))
            _MJX_OK[key] = True
        except (NotImplementedError, IndexError, ValueError, TypeError):
            _MJX_OK[key] = False
    return _MJX_OK[key]


def make_solver(robot: RobotSpec, **kw) -> SamplingMPC | Any:
    # configs/v2/robots/<family>.yaml: solver selects sampling or the v1 kart MPCC
    solver = load_family_config(robot.family).get("solver", "sampling")
    if solver == "kart_mpcc":
        from spec2mpc.mpc.sampling.kart import KartMPCC as K
        return K(robot, **kw)
    if load_cfg(robot.family).get("pd") and load_cfg(robot.family).get("legged_solver", "mpc") == "hier":
        from spec2mpc.mpc.sampling.hier import HierMPC, has_policy  # Task 21 opt-in
        if has_policy(robot):
            return HierMPC(robot, seed=kw.get("seed", 0))
    if kw.get("method", "ps") == "ps" and not load_cfg(robot.family).get("pd") \
            and not mjx_supported(robot, kw.get("model")):
        # robots MJX cannot run: the same predictive-sampling planner with its rollouts on CPU MuJoCo (the
        # oracle's backend, spec2mpc/oracle/batch.py)
        from spec2mpc.oracle.batch import Batcher, OracleMPC
        kw = {k: v for k, v in kw.items() if k not in ("method", "model")}
        return OracleMPC(robot, Batcher(robot, plan_coarse=False, backend="cpu"), **kw)
    return SamplingMPC(robot, **kw)


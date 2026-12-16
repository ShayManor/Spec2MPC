"""Task 21: hierarchical legged solver, opt-in (configs/v2/mpc/sampling.yaml legged_solver: hier).

A pretrained MuJoCo Playground joystick policy walks the robot (50 Hz joint targets, PD every sim step); a
sampling planner chooses its base command (vx, vy, wz) over a kinematic surrogate of the base, scored with the
same stage terms (costs.BUILDERS) as SamplingMPC. Same interface as SamplingMPC (set_program, step, status,
stage_index, info, dt); stage and UNTIL logic are SamplingMPC's. balance and gait terms are dropped: the policy
keeps the robot up and picks its own gait.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from spec2mpc.core import Term
from spec2mpc.mpc.sampling import solver as _solver
from spec2mpc.mpc.sampling.costs import NON_COST_TERMS
from spec2mpc.mpc.sampling.lowlevel import LowLevel
from spec2mpc.mpc.sampling.solver import SamplingMPC, _interp_matrix
from spec2mpc.mpc.sampling.stages import footprint_box

# MuJoCo Playground joystick policies (G1JoystickFlatTerrain, Go1JoystickFlatTerrain ONNX) as npz MLPs; go2 runs the
# go1 policy; h1 (H1JoystickGaitTracking) and spot (SpotFlatTerrainJoystick) were trained in Task 22. Robots without an
# entry keep SamplingMPC (make_solver).
LOCO = Path(__file__).resolve().parents[3] / "configs" / "assets" / "legged_policies"
POLICIES = {"g1": ("g1", "g1_joystick.npz"), "go2": ("go1", "go1_joystick.npz"),
            "h1": ("h1", "h1_joystick.npz"), "spot": ("spot", "spot_joystick.npz")}


def _policy_base(name: str) -> str:
    if name in POLICIES:
        return name
    if name.startswith("tg_quad_"):
        return "go2"
    if name.startswith("tg_hum_g1_"):
        return "g1"
    if name.startswith("tg_hum_h1_"):
        return "h1"
    return name


def has_policy(robot) -> bool:
    name = robot if isinstance(robot, str) else robot.name
    return _policy_base(name) in POLICIES
DROP = {"balance", "gait"}  # the policy's job
CMD_LO = np.array([-1.0, -0.5, -1.0])  # policy command range (vx, vy, wz), inside both training ranges
CMD_HI = np.array([1.0, 0.5, 1.0])
# Measured steady-state body velocity per command axis (track2.py, flat ground, 1-3 s average). The surrogate maps
# commands through these, so the planner knows g1 creeps at a zero command and must brake with a negative vx.
CALIB = {
    "g1": {"vx": ([-1.0, -0.5, -0.2, 0.0, 0.5, 0.8, 1.0], [-0.6, -0.25, -0.01, 0.14, 0.58, 0.82, 0.96]),
           "vy": ([-0.5, 0.0, 0.5], [-0.24, 0.0, 0.15]),
           "wz": ([-1.0, 0.0, 1.0], [-0.5, 0.05, 0.59]), "wz_walk": None, "stop": [-0.2, 0.0, 0.0],
           "lo": [-0.3, -0.3, -1.0], "hi": [1.0, 0.3, 1.0], "w_head": 0.5},  # g1 falls under combined backward + lateral commands
    "go2": {"vx": ([-1.0, 0.0, 1.0], [-0.96, 0.0, 0.96]),
            "vy": ([-0.5, 0.0, 0.5], [-0.41, 0.0, 0.41]),
            "wz": ([-1.0, -0.7, -0.3, 0.0, 0.3, 0.7, 1.0], [-0.5, -0.3, -0.02, 0.0, 0.03, 0.11, 0.72]),
            "wz_walk": 0.77, "stop": [0.0, 0.0, 0.0], "lo": [-1.0, -0.5, -1.0], "hi": [1.0, 0.5, 1.0],
            "w_head": 0.0},
    "h1": {"vx": ([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.0], [-1.04, -0.54, 0.0, 0.0, 0.0, 0.46, 0.68, 0.86]),
           "vy": ([-0.5, -0.25, 0.0, 0.25, 0.5], [-0.45, -0.05, 0.0, 0.29, 0.46]),
           "wz": ([-1.0, -0.5, -0.3, 0.0, 0.3, 0.5, 1.0], [-0.2, -0.15, -0.01, 0.02, 0.05, 0.06, 0.18]),
           "wz_walk": None, "stop": [0.0, 0.0, 0.0], "lo": [-0.3, -0.3, -1.0], "hi": [1.0, 0.3, 1.0],
           "w_head": 0.5, "w_dcmd": 3.0},
    "spot": {"vx": ([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.0], [-0.92, -0.44, -0.06, 0.0, 0.09, 0.43, 0.75, 0.92]),
             "vy": ([-0.5, -0.25, 0.0, 0.25, 0.5], [-0.42, -0.17, 0.0, 0.17, 0.44]),
             "wz": ([-1.0, -0.5, -0.3, 0.0, 0.3, 0.5, 1.0], [-0.83, -0.33, -0.15, 0.0, 0.17, 0.33, 0.82]),
             "wz_walk": 0.85, "stop": [0.0, 0.0, 0.0], "lo": [-0.5, -0.35, -0.80], "hi": [0.95, 0.35, 0.80],
             "w_head": 0.5, "w_dcmd": 2.0},
}

# Register explicit aliases for VLC-v6 parametric quadrupeds and humanoids so external CALIB/POLICIES lookups work
for _i in range(1, 12):
    _qn = f"tg_quad_{_i:02d}"
    POLICIES[_qn] = POLICIES["go2"]
    CALIB[_qn] = CALIB["go2"]
for _i in range(1, 4):
    _g1n, _h1n = f"tg_hum_g1_{_i:02d}", f"tg_hum_h1_{_i:02d}"
    POLICIES[_g1n] = POLICIES["g1"]
    CALIB[_g1n] = CALIB["g1"]
    POLICIES[_h1n] = POLICIES["h1"]
    CALIB[_h1n] = CALIB["h1"]


class _NoPut:
    def __init__(self, mod):
        self._mod = mod

    def put_model(self, m, *a, **k):
        return None

    def __getattr__(self, n):
        return getattr(self._mod, n)


def _rz(a):
    c, s = jnp.cos(a), jnp.sin(a)
    z, o = jnp.zeros_like(a), jnp.ones_like(a)
    return jnp.stack([jnp.stack([c, -s, z], -1), jnp.stack([s, c, z], -1), jnp.stack([z, z, o], -1)], -2)


class HierMPC(SamplingMPC):
    def __init__(self, robot, *, seed: int = 0, n_samples: int = 256, horizon_s: float = 2.0, n_knots: int = 4,
                 plan_dt: float = 0.1, replan_s: float = 0.1, tau_s: float = 0.25, w_cmd: float = 0.01,
                 w_dcmd: float = 0.1, margin_pad_m: float = 0.15, deadband_m: float = 0.3, deadband_frac: float = 0.5,
                 **kw):
        real, _solver.mjx = _solver.mjx, _NoPut(mjx)
        try:
            super().__init__(robot, n_samples=n_samples, method="ps", seed=seed)
        finally:
            _solver.mjx = real
        kind, f = POLICIES[_policy_base(robot.name)]
        self.ll = LowLevel(kind, self.m, str(LOCO / f))
        self.n_sub, self.dt = 1, self.m.opt.timestep  # the policy's PD runs every plant step
        self._pol_every = max(1, round(0.02 / self.dt))
        self._replan_every = max(1, round(replan_s / 0.02))  # in policy steps
        self._pdt = plan_dt  # cost fns read Ctx.dt = this (velocity_to, follow_path)
        self.Hc = max(2, round(horizon_s / plan_dt))
        self.Kc = n_knots
        tk = np.linspace(0.0, (self.Hc - 1) * plan_dt, n_knots)
        self.Bc = _interp_matrix(np.arange(self.Hc) * plan_dt, tk)  # [Hc, Kc]
        self.Sc = _interp_matrix(tk + replan_s, tk)
        self.alpha = min(1.0, plan_dt / tau_s)
        self.w_cmd, self.w_dcmd = w_cmd, CALIB[_policy_base(robot.name)].get("w_dcmd", w_dcmd)  # h1: smoother commands, fewer falls
        self.margin_pad = 0.0 if self.clear_pad else margin_pad_m  # avoid double-padding when footprint_pad is active
        # the planner's cost is flat near the goal and it wanders at ~0.2 m/s: within min(deadband_m, deadband_frac *
        # the goal's smallest xy half-extent) of the stage's pose_to target, send the stop command instead
        self.deadband_m, self.deadband_frac = deadband_m, deadband_frac
        try:
            _, h_box = footprint_box(robot) if "base" in robot.frames else (None, np.ones(3))
            self._footprint_aspect = float(max(h_box[0], h_box[1]) / max(1e-6, min(h_box[0], h_box[1])))
        except Exception:
            self._footprint_aspect = 1.0
        self._is_clearance: list[bool] = []
        self._has_nav_target: bool = False
        self._k = 0  # plant steps since set_program
        self._cmd_nom = None
        self.cmd = np.zeros(3)
        self.cmd_log = []  # [t, stage, cmd (3), measured body velocity (3)] per replan

    def set_program(self, program, scene):
        super().set_program(program, scene)
        self.ll.reset()
        self._k, self._cmd_nom, self.cmd = 0, None, np.zeros(3)

    def _enter_stage(self, scene, st=None):
        st = st or self.program.stages[self.stage_index]
        kept = [t for t in st.terms if t.type not in DROP]
        n_circles = max(1, len(self.cfg.get("footprint_pts", []))) if self.clear_pad else 1
        clr_scale = 1.0 / max(1.0, n_circles * (self.Hc / 10.0))
        terms = []
        first_cl_args = None
        for t in kept:
            if t.type == "clearance":
                if first_cl_args is None:
                    first_cl_args = t.args
                p_new = dict(t.params)
                if self.margin_pad:
                    p_new["margin_m"] = float(p_new.get("margin_m", 0.0)) + self.margin_pad
                p_new["w"] = float(p_new.get("w", 1.0)) * clr_scale
                terms.append(Term(t.type, t.args, p_new))
            else:
                terms.append(t)
        if first_cl_args is not None and self._footprint_aspect > 1.35:
            floor_m = float((self.robot.floors or {}).get("min_clearance_m", 0.04))
            terms.append(Term(
                "clearance",
                first_cl_args,
                {"margin_m": max(0.03, floor_m), "w": 60.0 / max(1.0, n_circles)},
            ))
        self._has_nav_target = any(t.type in ("pose_to", "follow_path") for t in terms)
        self._is_clearance = [t.type == "clearance" for t in terms if t.type not in NON_COST_TERMS]
        super()._enter_stage(scene, type(st)(terms, st.until))
        self._cmd_nom = None if self._cmd_nom is None else self._cmd_nom

    # ---- command planner ----

    def _build_plan(self, fns):
        Bc, H, a, dt = jnp.asarray(self.Bc, jnp.float32), self.Hc, self.alpha, self._pdt
        wc, wd, N = self.w_cmd, self.w_dcmd, self.n_samples
        nq, nv, nu = self.m.nq, self.m.nv, self.m.nu

        cal = CALIB[_policy_base(self.robot.name)]
        cx = [(jnp.asarray(cal[k][0], jnp.float32), jnp.asarray(cal[k][1], jnp.float32)) for k in ("vx", "vy", "wz")]
        ww = cal["wz_walk"]

        def response(c):
            vx, vy, wz = (jnp.interp(c[i], *cx[i]) for i in range(3))
            if ww is not None:  # yaw dead zone only when standing; walking yaw is ~linear
                s = jnp.clip(jnp.abs(c[0]) / 0.3, 0.0, 1.0)
                wz = (1 - s) * wz + s * ww * c[2]
            return jnp.stack([vx, vy, wz])

        def rollout(x0, rel, relm, b_mat0, com_rel, v0, C, t0):
            # x0 [4] (x, y, z, yaw); rel [F, 3] frame offsets from the base in the yaw-free frame; C [H, 3] commands
            def f(s, c):
                p, yaw, v = s
                v = v + a * (response(c) - v)
                R = _rz(yaw)
                p = p + dt * (R[:2, :2] @ v[:2])
                yaw = yaw + dt * v[2]
                return (p, yaw, v), (p, yaw, v)
            _, (P, Y, V) = jax.lax.scan(f, (x0[:2], x0[3], v0), C)
            P = jnp.concatenate([x0[None, :2], P], 0)  # [H+1, 2]
            Y = jnp.concatenate([x0[None, 3], Y], 0)  # [H+1]
            R = _rz(Y)  # [H+1, 3, 3]
            base = jnp.concatenate([P, jnp.full((H + 1, 1), x0[2])], -1)
            fpos = base[:, None] + jnp.einsum("tij,fj->tfi", R, rel)
            fmat = jnp.einsum("tij,fjk->tfik", R, relm)
            T = H + 1
            return {"fpos": fpos, "fmat": fmat, "qpos": jnp.zeros((T, nq)), "qvel": jnp.zeros((T, nv)),
                    "ctrl": jnp.concatenate([v0[None], C], 0), "force": jnp.zeros((T, nu)), "base_pos": base,
                    "base_mat": jnp.einsum("tij,jk->tik", R, b_mat0), "com": base + jnp.einsum("tij,j->ti", R, com_rel),
                    "t": t0 + dt * jnp.arange(T), "yaw": Y}

        has_nav = bool(getattr(self, "_has_nav_target", True))
        wh = float(cal["w_head"]) if has_nav else 0.0
        if has_nav and getattr(self, "_footprint_aspect", 1.0) > 1.35:
            wh = max(wh, 0.5)
        is_clr = tuple(self._is_clearance) if len(self._is_clearance) == len(fns) else (False,) * len(fns)
        ang = jnp.linspace(0.0, 2 * jnp.pi, 16, endpoint=False)

        def stage_cost(feat, dyn):
            return sum(jnp.sum(fn(feat, dd)) for fn, dd in zip(fns, dyn)) if fns else 0.0

        def stage_cost_nav(feat, dyn):
            terms = [jnp.sum(fn(feat, dd)) for fn, dd, ic in zip(fns, dyn, is_clr) if not ic]
            return sum(terms) if terms else 0.0

        def cost(knots, args, dyn, head):
            C = Bc @ knots
            feat = rollout(*args[:6], C, args[6])
            c = stage_cost(feat, dyn) + head[1] * jnp.mean(1.0 - jnp.cos(feat["yaw"] - head[0]))
            return c + wc * jnp.sum(C ** 2) + wd * jnp.sum(jnp.diff(feat["ctrl"], axis=0) ** 2)

        def heading(args, dyn):
            # Face the direction of lower navigation cost (turning elongated bases nose-first into tight gaps).
            Z = jnp.zeros((H, 3))
            v0_z = jnp.zeros(3)
            C_fwd = jnp.zeros((H, 3)).at[:, 0].set(0.5)
            x0 = args[0]
            c0 = stage_cost_nav(rollout(x0, *args[1:5], v0_z, Z, args[6]), dyn)
            cp = jax.vmap(lambda a_: stage_cost_nav(
                rollout(x0.at[3].set(a_), *args[1:5], v0_z, C_fwd, args[6]), dyn
            ))(ang)
            j = jnp.argmin(cp)
            return jnp.stack([ang[j], wh * jnp.maximum(c0 - cp[j], 0.0)])

        K_elite = max(4, int(0.1 * N))

        def plan(args, nominal, key, dyn, sigma, lo, hi):
            head = heading(args, dyn) if wh else jnp.zeros(2)
            cost_ = lambda k: cost(k, args, dyn, head)  # noqa: E731
            Kc = nominal.shape[0]
            fwd = jnp.broadcast_to(jnp.clip(jnp.array([0.75, 0.0, 0.0]), lo, hi), (Kc, 3))
            slow = jnp.broadcast_to(jnp.clip(jnp.array([0.35, 0.0, 0.0]), lo, hi), (Kc, 3))
            l_arc = jnp.broadcast_to(jnp.clip(jnp.array([0.55, 0.0, 0.45]), lo, hi), (Kc, 3))
            r_arc = jnp.broadcast_to(jnp.clip(jnp.array([0.55, 0.0, -0.45]), lo, hi), (Kc, 3))

            key, k0 = jax.random.split(key)
            eps0 = jax.random.normal(k0, (max(1, N - 6), Kc, 3))
            cand0 = jnp.concatenate([
                nominal[None], jnp.zeros_like(nominal)[None],
                fwd[None], slow[None], l_arc[None], r_arc[None],
                jnp.clip(nominal + sigma * eps0, lo, hi),
            ], 0)
            c0 = jnp.nan_to_num(jax.vmap(cost_)(cand0), nan=jnp.inf)
            idx0 = jnp.argsort(c0)[:K_elite]
            elites0 = cand0[idx0]
            mu = jnp.mean(elites0, axis=0)
            sig = jnp.maximum(jnp.std(elites0, axis=0), 0.05 * (hi - lo) / 2.0)

            def step(carry, _):
                mu_s, sig_s, key_s = carry
                key_s, k_s = jax.random.split(key_s)
                eps = jax.random.normal(k_s, (max(1, N - 2),) + mu_s.shape)
                cand = jnp.concatenate([mu_s[None], jnp.zeros_like(mu_s)[None],
                                        jnp.clip(mu_s + sig_s * eps, lo, hi)], 0)
                c = jnp.nan_to_num(jax.vmap(cost_)(cand), nan=jnp.inf)
                idx = jnp.argsort(c)[:K_elite]
                elites = cand[idx]
                mu_new = jnp.mean(elites, axis=0)
                sig_new = jnp.maximum(jnp.std(elites, axis=0), 0.05 * (hi - lo) / 2.0)
                return (mu_new, sig_new, key_s), (cand[idx[0]], c[idx[0]])

            (mu_f, _, _), (bests, cs) = jax.lax.scan(step, (mu, sig, key), None, length=2)
            c_mu = cost_(mu_f)
            all_bests = jnp.concatenate([cand0[idx0[:1]], bests], 0)
            all_cs = jnp.concatenate([c0[idx0[:1]], cs], 0)
            best_i = jnp.argmin(all_cs)
            use_mu = c_mu <= all_cs[best_i]
            return jnp.where(use_mu, mu_f, all_bests[best_i]), jnp.where(use_mu, c_mu, all_cs[best_i])
        return jax.jit(plan)

    def _replan(self, scene):
        mujoco.mj_kinematics(self.m, self.d)
        fpos, fmat = self.frames.pos(self.d), self.frames.mat(self.d)
        b = self.d.xpos[self.root].copy()
        Rb = self.d.xmat[self.root].reshape(3, 3)
        yaw = float(np.arctan2(Rb[1, 0], Rb[0, 0]))
        Rz0 = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        rel = (fpos - b) @ Rz0  # [F, 3] in the yaw frame
        relm = np.einsum("ji,fjk->fik", Rz0, fmat)
        com_rel = Rz0.T @ (self.d.subtree_com[self.root] - b)
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.root, v6, 0)
        vw = v6[3:]
        v0 = np.array([np.cos(yaw) * vw[0] + np.sin(yaw) * vw[1], -np.sin(yaw) * vw[0] + np.cos(yaw) * vw[1], v6[2]])
        lim = self._lim["base_speed"] * self.cfg["safety_margin"]
        cal = CALIB[_policy_base(self.robot.name)]
        hi = np.minimum(cal["hi"], [lim, lim, np.inf])
        lo = np.maximum(cal["lo"], [-lim, -lim, -np.inf])
        if self._cmd_nom is None:
            self._cmd_nom = np.zeros((self.Kc, 3))
        else:
            self._cmd_nom = self.Sc @ self._cmd_nom
        dyn = [[s.dyn(scene) for s in srcs] for srcs in self._srcs]
        f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
        args = (f32(np.r_[b, yaw]), f32(rel), f32(relm), f32(Rz0.T @ Rb), f32(com_rel), f32(v0), f32(self.t_s))
        self.key, k = jax.random.split(self.key)
        sigma = 0.4 * (hi - lo) / 2
        best, c = self._plan(args, f32(self._cmd_nom), k, jax.tree_util.tree_map(f32, dyn), f32(sigma), f32(lo),
                             f32(hi))
        self._cmd_nom = np.clip(np.asarray(best, np.float64), lo, hi)
        self.info["cost"] = float(c)
        self.cmd = self._cmd_nom[0].copy()
        if self._in_deadband(scene, b):
            self.cmd = np.asarray(cal["stop"], np.float64)
        self.cmd_log.append([self.d.time, self.stage_index, *self.cmd, *v0])

    def _in_deadband(self, scene, b) -> bool:
        t = next((t for t in self.program.stages[self.stage_index].terms if t.type == "pose_to"), None)
        e = None if t is None else next((e for e in scene.entities if e.id == t.args[1]), None)
        if e is None or e.extent is None:
            return False
        g = np.asarray(e.pose[:2]) + [t.params.get("x_offset_m", 0.0), t.params.get("y_offset_m", 0.0)]
        r = min(self.deadband_m, self.deadband_frac * float(np.min(np.asarray(e.extent)[:2])))
        return bool(np.linalg.norm(b[:2] - g) < r)

    # ---- control ----

    def _act(self, scene, plan: bool):
        if self._k % self._pol_every == 0:
            if plan and (self._k // self._pol_every) % self._replan_every == 0:
                with jax.default_device(jax.devices("cpu")[0]):  # Task 27: CPU is canonical (GPU numerics differ)
                    self._replan(scene)
            elif not plan:
                self.cmd = np.asarray(CALIB[_policy_base(self.robot.name)]["stop"], np.float64)
            mujoco.mj_forward(self.m, self.d)
            self.ll.policy_step(self.d, self.cmd)
        self._k += 1
        u = np.zeros(self.m.nu)
        u[self.ll.act] = self.ll.ctrl(self.d)  # policy joint order -> robot actuator order (go1: FR first, go2: FL)
        return u

    def _control(self, qpos, qvel, scene):
        return self._act(scene, True)

    def stop_control(self):
        return self._act(None, False)

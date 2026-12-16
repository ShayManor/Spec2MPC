"""Batched episodes for the oracle: many closed loops of one card run in lockstep threads, and every control
step's MJX planning rollouts of all of them go to the GPU as one batch.

The sequential cost of a plan (horizon x substeps MJX steps) is the same for 1 or 64 episodes, so batching E
episodes gives about E times the throughput. Each episode keeps its own plant (MjSimEnv) and its own
SamplingMPC (stage logic, UNTIL, floors, speed filter); only the planning call is replaced. The batched cost
replicates SamplingMPC's cost (stage terms + effort + hard-limit violation) with the term params traced, so
programs that differ only in params share one compiled cost. Predictive sampling ("ps") only.

Speed levers (OracleMPC args; measured in the Task 8 report):
  plan_coarse   plan with the MJX timestep equal to the control period (1 substep per control step)
  replan_every  plan every k control steps and follow the shifted nominal in between
  plan_dt       roll the plans out on a model whose timestep is a multiple of the control period (fewer
                sequential MJX steps per plan; the speed filter and hold still use the control-period model)
  backend       "mjx" (GPU) or "cpu": the same rollouts on CPU MuJoCo (mujoco.rollout, multithreaded), with the
                features read from frame sensors added to the planning model; small robots run faster this way
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx, rollout

from spec2mpc.core import RobotSpec, Term
from spec2mpc.mpc.sampling.adapter import clip_term
from spec2mpc.mpc.sampling.costs import BUILDERS, NON_COST_TERMS, Ctx, _Boxes, carried
from spec2mpc.mpc.sampling.solver import SamplingMPC, _interp_matrix, load_cfg, planning_model
from spec2mpc.mpc.sampling.stages import ARM_LIKE, GROUND_FAMILIES

def _cache_member_lookup() -> None:
    # registry.frame_ref re-parses the family YAML on every call (MjSimEnv calls it per frame per control step,
    # 70% of an episode's wall time); the oracle process caches the read-only member lookup
    import functools
    from spec2mpc.robots.v2 import registry
    if not hasattr(registry._member, "cache_info"):
        registry._member = functools.lru_cache(maxsize=None)(registry._member)


_cache_member_lookup()
CPU = jax.devices("cpu")[0]
ACCEL = jax.devices()[0]  # default backend (GPU when present)
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
_ROLL_CACHE: dict = {}


def oracle_model(robot: RobotSpec, plan_coarse: bool) -> mujoco.MjModel:
    # the Task 2 planning model; plan_coarse sets its timestep to the control period (one MJX step per control)
    m = planning_model(robot)
    if plan_coarse:
        rate = float(robot.runtime.get("control_rate_hz", load_cfg(robot.family)["control_rate_hz"]))
        n_sub = max(1, round(1.0 / (rate * m.opt.timestep)))
        m.opt.timestep = n_sub * m.opt.timestep
    return m


_INIT_LOCK = threading.Lock()


class _NoPutModel:
    # the mjx module with put_model stubbed out (some robots, e.g. stretch meshes, fail in put_model)
    def __init__(self, mod):
        self._mod = mod

    def put_model(self, m, *a, **k):
        return None

    def __getattr__(self, name):
        return getattr(self._mod, name)


class OracleMPC(SamplingMPC):
    # SamplingMPC whose planning call goes to a shared Batcher; everything else is Task 2's code
    def __init__(self, robot: RobotSpec, batcher: "Batcher", *, replan_every: int = 1, seed: int = 0, **kw):
        with _INIT_LOCK:  # the batcher plans, so SamplingMPC's own MJX model is never used: skip put_model
            from spec2mpc.mpc.sampling import solver
            real, solver.mjx = solver.mjx, _NoPutModel(mjx)
            try:
                super().__init__(robot, model=batcher.m, method="ps", seed=seed, **kw)
            finally:
                solver.mjx = real
        self.batcher, self.replan_every = batcher, max(1, int(replan_every))
        self.rng = np.random.default_rng(seed)
        self._k, self._last_c = 0, 0.0

    def step(self, qpos, qvel, scene):
        # host arrays stay on the CPU device, so handing them to the batcher costs no GPU transfers
        with jax.default_device(CPU):
            return super().step(qpos, qvel, scene)

    def _enter_stage(self, scene, st=None) -> None:
        super()._enter_stage(scene, st)
        st = st or self.program.stages[self.stage_index]
        self._terms = [self.pad_clearance(clip_term(t, self.robot)[0]) for t in st.terms if t.type not in NON_COST_TERMS]
        mujoco.mj_kinematics(self.m, self.d)
        cfg = dict(self.cfg, vmax=self.phys["base_speed_mps"])
        self._ctx = Ctx(list(self.robot.frames), scene, self.frames.pos(self.d), self.frames.mat(self.d), cfg,
                        self.batcher.plan_period(self), self.feet, self.robot.family in GROUND_FAMILIES,
                        float(self.d.xpos[self.root][2]))
        self._k = 0

    def _build_plan(self, fns: list):
        def plan(*args):
            self._k += 1
            if (self._k - 1) % self.replan_every:  # between plans: the shifted nominal
                return args[3], self._last_c
            best, c = self.batcher.plan(self, args)
            self._last_c = c
            return best, c
        return plan

    def structure_key(self) -> tuple:
        # what the compiled cost depends on besides params: term types, args, param names, resolved sources
        terms = tuple((t.type, tuple(t.args), tuple(sorted(t.params))) for t in self._terms)
        srcs = tuple((type(s).__name__, getattr(s, "frame", None), getattr(s, "entity", None),
                      (tuple(s.ids), tuple(s.n), s.slots) if isinstance(s, _Boxes) else ()) for ss in self._srcs for s in ss)
        return terms, srcs


EVAL_PLAN_HZ, EVAL_PLAN_DT = 50.0, 0.02  # the r0b4 oracle runs (run_oracle.py --plan_coarse 1 --plan_hz 50)


def eval_solver(robot: RobotSpec, **kw):
    """The planner the oracle searched with, for an episode that builds its own controller (MjSimEnv, Task 18):
    the control-period episode model, a plan every 1/EVAL_PLAN_HZ s, rollouts at EVAL_PLAN_DT s on MJX (robots
    MJX cannot hold: the control period on CPU MuJoCo). Legged (pd), other methods and a given model: make_solver."""
    from spec2mpc.core import load_family_config
    from spec2mpc.mpc.sampling.solver import make_solver
    if kw.get("method", "ps") != "ps" or kw.get("model") is not None or load_cfg(robot.family).get("pd") \
            or load_family_config(robot.family).get("solver", "sampling") != "sampling":
        return make_solver(robot, **kw)
    p = eval_plan(robot)
    batcher = Batcher(robot, plan_coarse=p["plan_coarse"], plan_dt=p["plan_dt"], backend=p["backend"])
    kw = {k: v for k, v in kw.items() if k not in ("method", "model")}
    return OracleMPC(robot, batcher, replan_every=p["replan_every"], **kw)


def eval_plan(robot: RobotSpec) -> dict:
    """eval_solver's planner settings (plan_coarse, plan_dt, backend, replan_every); the oracle search uses them
    for arm and mobile_manipulator (Task 19), so oracle and eval cannot drift apart."""
    from spec2mpc.mpc.sampling.solver import mjx_supported
    mjx_ok = mjx_supported(robot)
    rate = float(robot.runtime.get("control_rate_hz", load_cfg(robot.family)["control_rate_hz"]))
    return {"plan_coarse": True, "plan_dt": EVAL_PLAN_DT if mjx_ok else None, "backend": "mjx" if mjx_ok else "cpu",
            "replan_every": max(1, round(rate / EVAL_PLAN_HZ))}


class Batcher:
    """Lockstep barrier: a plan runs when every registered episode thread is waiting in plan()."""

    def __init__(self, robot: RobotSpec, plan_coarse: bool = True, n_samples: int | None = None,
                 plan_dt: float | None = None, backend: str = "mjx", nthread: int | None = None):
        self.robot = robot
        self.pd = bool(load_cfg(robot.family).get("pd"))
        if self.pd:  # legged: episodes step at the plant timestep (the PD rate); plan_dt only sets the rollout step
            plan_coarse = False
        self.m = oracle_model(robot, plan_coarse or (bool(plan_dt) and not self.pd))  # the episodes' CPU model
        self.k = 1  # control periods per planning rollout step
        mp = self.m
        if plan_dt and self.pd:  # rollouts at a multiple of the plant timestep, the PD law held between substeps
            mp = oracle_model(robot, False)
            mp.opt.timestep = max(1, round(plan_dt / self.m.opt.timestep)) * self.m.opt.timestep
        elif plan_dt:
            self.k = max(1, round(plan_dt / self.m.opt.timestep))
            mp = oracle_model(robot, True)
            mp.opt.timestep = self.k * self.m.opt.timestep
        self.backend, self._mp, self._nthread = backend, mp, nthread or os.cpu_count() or 1
        if backend == "mjx":
            try:
                self.mx = mjx.put_model(mp)
            except (NotImplementedError, IndexError, ValueError):  # MJX cannot hold this model: CPU rollouts
                self.backend = "cpu"
        if self.backend == "cpu":
            self.cpu = _SensorRollout(robot, mp, self._nthread)
        self.n_samples = n_samples
        self.cv = threading.Condition()
        self.active, self.pending = 0, []
        self._roll, self._costs = None, {}
        self.stats = {"plans": 0, "batches": 0, "episodes_per_batch": 0.0, "t_prep": 0.0, "t_roll": 0.0,
                      "t_cost": 0.0, "t_wait": 0.0}  # cumulative seconds: candidates, MJX rollouts, costs

    # ---- thread bookkeeping ----

    def register(self) -> None:
        with self.cv:
            self.active += 1

    def unregister(self) -> None:
        with self.cv:
            self.active -= 1
            self._maybe_run()

    def plan(self, mpc: OracleMPC, args: tuple) -> tuple[np.ndarray, float]:
        slot: dict = {}
        t0 = time.perf_counter()
        with self.cv:
            self.pending.append((mpc, args, slot))
            self._maybe_run()
            while "out" not in slot and "err" not in slot:
                self.cv.wait()
            self.stats["t_wait"] += time.perf_counter() - t0
        if "err" in slot:
            raise RuntimeError(f"batched plan failed: {slot['err']!r}"[:400]) from slot["err"]
        return slot["out"]

    def _maybe_run(self) -> None:
        # called with the lock held; every live thread is blocked here, so running under the lock is safe
        if not self.pending or len(self.pending) < self.active:
            return
        batch, self.pending = self.pending, []
        try:
            outs = self._run(batch)
            for (_, _, slot), o in zip(batch, outs):
                slot["out"] = o
        except Exception as e:  # noqa: BLE001 (every waiting thread gets the error)
            for _, _, slot in batch:
                slot["err"] = e
        self.cv.notify_all()

    # ---- the batched plan ----

    def plan_period(self, mpc: SamplingMPC) -> float:
        return self.k * getattr(mpc, "_pdt", mpc.dt)

    def B_of(self, mpc: SamplingMPC) -> np.ndarray:
        # knots -> controls at the rollout steps, [H_plan, K]; H_plan covers the same horizon as mpc.H
        if self.k == 1:
            return mpc.B.astype(np.float32)
        if getattr(self, "_B", None) is None:
            dt = self.plan_period(mpc)
            hp = max(2, round(mpc.H * mpc.dt / dt))
            self._B = _interp_matrix(np.arange(hp) * dt, mpc._tk).astype(np.float32)
        return self._B

    def _rollout_fn(self, tmpl: OracleMPC):
        n_sub, feats = (tmpl._psub if hasattr(tmpl, "_psub") else tmpl.n_sub) if self.k == 1 else 1, tmpl._features
        if self.pd:  # rollout substeps per planning period at the rollout timestep
            n_sub = max(1, round(tmpl._pdt / self._mp.opt.timestep))
        # legged (cfg pd): u is the joint target and the PD torque is recomputed every sim step, as SamplingMPC
        pd, pq, pv = jnp.asarray(tmpl._pd), jnp.asarray(tmpl._pd_q), jnp.asarray(tmpl._pd_v)
        has_pd = bool(tmpl.pd) and bool(np.any(tmpl._pd))

        def rollout(mx, d, U, p):  # U [H, nu], p [4, nu] (torque lo, hi, kp, kd) -> features [H, ...]
            def sim(i, d, u):
                if has_pd:
                    u = jnp.where(pd, jnp.clip(p[2] * (u - d.qpos[pq]) - p[3] * d.qvel[pv], p[0], p[1]), u)
                return mjx.step(mx, d.replace(ctrl=u))

            def ctrl_step(d, u):
                d = d.replace(ctrl=u)
                d = jax.lax.fori_loop(0, n_sub, lambda i, d: sim(i, d, u), d)
                return d, feats(d)
            return jax.lax.scan(ctrl_step, d, U)[1]

        def roll(mx, qpos, qvel, t, U, P):  # the model is an argument (not baked-in constants); qpos [E, nq],
            # qvel [E, nv], t [E], U [E, N, H, nu], P [E, 4, nu]
            def one(qp, qv, tt, Ue, p):
                d = mjx.forward(mx, mjx.make_data(mx).replace(qpos=qp, qvel=qv, time=tt))
                return feats(d), jax.vmap(lambda u: rollout(mx, d, u, p))(Ue)  # f0 [...], f [N, H, ...]
            return jax.vmap(one)(qpos, qvel, t, U, P)
        return jax.jit(roll)

    def _cost_fn(self, tmpl: OracleMPC):
        # replicates SamplingMPC._build_plan's cost with the stage term params as traced inputs
        w = tmpl.cfg["weights"]
        arm, ground = tmpl.robot.family in ARM_LIKE, tmpl.robot.family not in ("arm",)
        arm_dofs = jnp.asarray(tmpl.arm_dofs)
        pos_act = jnp.asarray(tmpl._pos_act | getattr(tmpl, "_pd", False))
        dt = self.plan_period(tmpl)
        ctx, terms = tmpl._ctx, [(t.type, list(t.args)) for t in tmpl._terms]

        def ep_cost(idx, f0_all, f_all, params, dyn, lim, U, hold):
            f0 = jax.tree_util.tree_map(lambda a: a[idx], f0_all)
            f = jax.tree_util.tree_map(lambda a: a[idx], f_all)  # [N, H, ...]
            fns = [BUILDERS[ty](Term(ty, args, p), ctx)[0] for (ty, args), p in zip(terms, params)]

            def one(fs, u):  # one sample: features [H, ...], controls [H, nu]
                feat = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b], 0), f0, fs)  # [H+1, ...]
                c = sum(jnp.sum(fn(feat, dd)) for fn, dd in zip(fns, dyn)) if fns else 0.0
                c = c + w["effort"] * jnp.sum(jnp.where(pos_act, u - hold, u) ** 2)
                viol = 0.0
                if arm and arm_dofs.shape[0]:
                    viol += jnp.sum(jnp.maximum(jnp.abs(feat["qvel"][1:, arm_dofs]) - lim["joint_speed"], 0.0))
                if ground:
                    sp = jnp.sqrt(jnp.sum(jnp.diff(feat["base_pos"], axis=0) ** 2, -1) + 1e-12) / dt
                    viol += jnp.sum(jnp.maximum(sp - lim["base_speed"], 0.0))
                    tilt = jnp.arccos(jnp.clip(feat["base_mat"][1:, 2, 2], -1.0, 1.0))
                    viol += jnp.sum(jnp.maximum(tilt - lim["tilt"], 0.0))
                return c + w["violation"] * viol
            return jax.vmap(one)(f, U)  # [N]
        return jax.jit(jax.vmap(ep_cost, in_axes=(0, None, None, 0, 0, 0, 0, 0)))

    def _run(self, batch: list) -> list[tuple[np.ndarray, float]]:
        # the calling episode thread sits in OracleMPC.step's CPU-device scope: the batch goes to the accelerator
        with jax.default_device(CPU if self.backend == "cpu" else ACCEL):
            return self._run_batch(batch)

    def _run_batch(self, batch: list) -> list[tuple[np.ndarray, float]]:
        tmpl = batch[0][0]
        t0 = time.perf_counter()
        if self._roll is None:
            if self.backend == "cpu":
                self._roll = self.cpu.features
            else:  # one compiled rollout per robot model structure, shared by every card of that robot
                key = (self.robot.mjcf_path, self.robot.family, self.k, tuple(tmpl.frames.ids),
                       tuple(tmpl.frames.kinds), tmpl.root, tmpl.n_sub, getattr(tmpl, "_psub", None),
                       float(self._mp.opt.timestep))
                if key not in _ROLL_CACHE:
                    _ROLL_CACHE[key] = self._rollout_fn(tmpl)
                self._roll = _ROLL_CACHE[key]
        E = len(batch)
        Eb = next((b for b in BUCKETS if b >= E), E)
        qp, qv, ts, Us, cands, Ps = [], [], [], [], [], []
        for mpc, a, _ in batch:
            qpos, qvel, t, nominal, hold = (np.asarray(x) for x in a[:5])
            fixed, fixed_val, lo, hi, sigma = (np.asarray(x) for x in a[8:13])
            N = mpc.n_samples
            eps = mpc.rng.standard_normal((N - 2,) + nominal.shape).astype(np.float32)
            dq = sigma * eps
            if len(a) > 13:  # variant C (hold_null_frac): the first samples move in the ee rotation null space
                n_null = round(float(mpc.cfg["hold_null_frac"]) * (N - 2))
                dq[:n_null] = np.einsum("uv,nkv->nku", np.asarray(a[13]), dq[:n_null])
            cand = np.concatenate([nominal[None], np.broadcast_to(hold, nominal.shape)[None],
                                   np.clip(nominal + dq, lo, hi)], 0)  # [N, K, nu]
            U = np.where(fixed, fixed_val, np.einsum("hk,nku->nhu", self.B_of(mpc), cand))
            qp.append(qpos), qv.append(qvel), ts.append(t), Us.append(U), cands.append(cand)
            Ps.append(np.stack([mpc._lo, mpc._hi, getattr(mpc, "_kp", np.zeros(mpc.m.nu)),
                                getattr(mpc, "_kd", np.zeros(mpc.m.nu))]))  # PD torque range and gains [4, nu]
        pad = lambda xs: np.stack(xs + [xs[-1]] * (Eb - E)).astype(np.float32)  # noqa: E731
        t1 = time.perf_counter()
        if self.backend == "cpu" and tmpl.pd and np.any(tmpl._pd):
            raise NotImplementedError("PD (legged) planning rollouts run on MJX only")
        if self.backend == "cpu":  # no padding needed; n_sub substeps per control step, as the MJX rollout
            f0, f = self._roll(np.stack(qp), np.stack(qv), np.stack(ts), np.stack(Us),
                               n_sub=getattr(tmpl, "_psub", tmpl.n_sub) if self.k == 1 else 1)
            f0, f = (jax.tree_util.tree_map(lambda a: np.concatenate([a, np.repeat(a[-1:], Eb - E, 0)], 0), x)
                     for x in (f0, f))
        else:
            try:
                f0, f = self._roll(self.mx, pad(qp), pad(qv), pad(ts), pad(Us), pad(Ps))
            except (NotImplementedError, TypeError):  # MJX cannot trace this robot (a collision pair it lacks, or
                # vx300s's indexing error): CPU rollouts from now on
                self.backend, self.cpu = "cpu", _SensorRollout(self.robot, self._mp, self._nthread)
                self._roll = self.cpu.features
                return self._run_batch(batch)
        jax.block_until_ready(f)
        t2 = time.perf_counter()
        costs: list = [None] * E
        groups: dict = {}
        for i, (mpc, _, _) in enumerate(batch):
            groups.setdefault(mpc.structure_key(), []).append(i)
        for key, idx in groups.items():
            m0 = batch[idx[0]][0]
            fn = self._costs.get(key)
            if fn is None:
                fn = self._costs[key] = self._cost_fn(m0)
            G = len(idx)
            Gb = next((b for b in BUCKETS if b >= G), G)
            ii = idx + [idx[-1]] * (Gb - G)
            stack = lambda xs: jax.tree_util.tree_map(lambda *z: np.stack(z), *xs)  # noqa: E731
            params = stack([[{k: np.float32(v) for k, v in t.params.items()} for t in batch[i][0]._terms]
                            for i in ii])
            dyn = stack([jax.tree_util.tree_map(np.asarray, batch[i][1][6]) for i in ii])
            lim = stack([{k: np.float32(v) for k, v in batch[i][1][7].items()} for i in ii])
            U = np.stack([Us[i] for i in ii]).astype(np.float32)
            hold = np.stack([np.asarray(batch[i][1][4]) for i in ii]).astype(np.float32)
            c = np.asarray(fn(np.asarray(ii, np.int32), f0, f, params, dyn, lim, U, hold))  # [Gb, N]
            for j, i in enumerate(idx):
                costs[i] = c[j]
        st = self.stats
        st["t_prep"] += t1 - t0
        st["t_roll"] += t2 - t1
        st["t_cost"] += time.perf_counter() - t2
        out = []
        for i in range(E):
            k = int(np.argmin(np.nan_to_num(costs[i], nan=np.inf)))  # a diverged rollout costs NaN
            out.append((cands[i][k].astype(np.float64), float(costs[i][k])))
        self.stats["plans"] += E
        self.stats["batches"] += 1
        self.stats["episodes_per_batch"] = self.stats["plans"] / self.stats["batches"]
        return out


class _SensorRollout:
    """CPU MuJoCo rollouts of the planning model with sensors for every feature SamplingMPC._features reads.
    Sensors are evaluated inside mj_step before integration, as MJX's features are (one step stale)."""

    def __init__(self, robot: RobotSpec, ref: mujoco.MjModel, nthread: int):
        from spec2mpc.mpc.sampling.stages import link_points, resolve_frames, root_body
        from spec2mpc.robots.v2 import apply_params
        from spec2mpc.robots.v2.registry import robot_mjspec
        spec = robot_mjspec(robot.mjcf_path)
        if robot.family in GROUND_FAMILIES:  # as solver.with_floor
            spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1])
        fr = resolve_frames(ref, robot)
        root = ref.body(root_body(ref)).name
        objt = {"body": mujoco.mjtObj.mjOBJ_XBODY, "site": mujoco.mjtObj.mjOBJ_SITE, "geom": mujoco.mjtObj.mjOBJ_GEOM}
        name = {"body": lambda i: ref.body(i).name, "site": lambda i: ref.site(i).name, "geom": lambda i: ref.geom(i).name}
        targets = [(objt[k], name[k](i)) for k, i in zip(fr.kinds, fr.ids)] + [(mujoco.mjtObj.mjOBJ_XBODY, root)]
        for ot, nm in targets:
            spec.add_sensor(type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=ot, objname=nm)
            spec.add_sensor(type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=ot, objname=nm)
        spec.add_sensor(type=mujoco.mjtSensor.mjSENS_SUBTREECOM, objtype=mujoco.mjtObj.mjOBJ_BODY, objname=root)
        for i in range(ref.nu):
            spec.add_sensor(type=mujoco.mjtSensor.mjSENS_ACTUATORFRC, objtype=mujoco.mjtObj.mjOBJ_ACTUATOR,
                            objname=ref.actuator(i).name)
        lp = link_points(ref, robot)  # T48d: the clear_links body frames (SamplingMPC.links), last
        self.L = len(lp[0].ids) if lp else 0
        for i in lp[0].ids if lp else []:
            spec.add_sensor(type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=ref.body(i).name)
            spec.add_sensor(type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=ref.body(i).name)
        m = apply_params(spec.compile(), robot.params)
        assert m.ngeom == ref.ngeom and m.nu == ref.nu and m.nq == ref.nq, "sensor model differs from the planner's"
        # the planner's settings: solver budget, timestep, contact filtering (solver.planning_model)
        for f in ("timestep", "iterations", "ls_iterations", "disableflags", "integrator", "cone"):
            setattr(m.opt, f, getattr(ref.opt, f))
        m.geom_contype[:], m.geom_conaffinity[:] = ref.geom_contype, ref.geom_conaffinity
        self.m, self.F, self.o0 = m, len(targets) - 1, int(ref.nsensordata)
        assert m.nsensordata == self.o0 + 7 * (self.F + 1) + 3 + m.nu + 7 * self.L, "unexpected sensor data size"
        self.nthread = max(1, int(nthread))
        self.ro = rollout.Rollout(nthread=self.nthread)
        self.datas = [mujoco.MjData(m) for _ in range(self.nthread)]
        self.d0 = mujoco.MjData(m)
        self.spec_full = mujoco.mjtState.mjSTATE_FULLPHYSICS

    def _split(self, sens: np.ndarray, ctrl: np.ndarray, qpos, qvel, t) -> dict:
        # sens [..., ns] -> the SamplingMPC._features dict with the same leading dims
        F, nu = self.F, self.m.nu
        o = self.o0
        pos, quat = [], []
        for _ in range(F + 1):
            pos.append(sens[..., o:o + 3]), quat.append(sens[..., o + 3:o + 7])
            o += 7
        com = sens[..., o:o + 3]
        force = sens[..., o + 3:o + 3 + nu]
        mats = [_quat_mats(q) for q in quat]
        lk = {}
        if self.L:  # sensors after the actuator forces: frame pos + quat per link body
            o += 3 + nu
            lq = [sens[..., o + 7 * k + 3:o + 7 * k + 7] for k in range(self.L)]
            lk = {"lpos": np.stack([sens[..., o + 7 * k:o + 7 * k + 3] for k in range(self.L)], -2),
                  "lmat": np.stack([_quat_mats(q) for q in lq], -3)}
        return {"fpos": np.stack(pos[:F], -2), "fmat": np.stack(mats[:F], -3), "qpos": qpos, "qvel": qvel,
                "ctrl": ctrl, "force": force, "base_pos": pos[F], "base_mat": mats[F], "com": com, "t": t} | lk

    def features(self, qpos, qvel, t, U, n_sub: int = 1):
        # qpos [E, nq], qvel [E, nv], t [E], U [E, N, H, nu] -> (f0 [E, ...], f [E, N, H, ...]) as float32;
        # each control is held for n_sub model steps and the features are read at the end of each control step
        m, d = self.m, self.d0
        E, N, H, nu = U.shape
        nst = mujoco.mj_stateSize(m, self.spec_full)
        x0 = np.zeros((E, nst))
        s0 = np.zeros((E, m.nsensordata))
        for e in range(E):
            d.qpos[:], d.qvel[:], d.time, d.ctrl[:] = qpos[e], qvel[e], float(t[e]), 0.0
            mujoco.mj_forward(m, d)
            s0[e] = d.sensordata
            mujoco.mj_getState(m, d, x0[e], self.spec_full)
        Ur = np.repeat(U.reshape(E * N, H, nu).astype(np.float64), n_sub, axis=1)  # [E N, H n_sub, nu]
        st, sens = self.ro.rollout(m, self.datas, np.repeat(x0, N, 0), Ur)
        st = st[:, n_sub - 1::n_sub].reshape(E, N, H, -1)
        sens = sens[:, n_sub - 1::n_sub].reshape(E, N, H, -1)
        tt, q, v = st[..., 0], st[..., 1:1 + m.nq], st[..., 1 + m.nq:1 + m.nq + m.nv]
        f = self._split(sens, U, q, v, tt)
        ctrl0 = np.zeros((E, nu))
        f0 = self._split(s0, ctrl0, np.asarray(qpos, np.float64), np.asarray(qvel, np.float64), np.asarray(t, np.float64))
        cast = lambda x: {k: np.asarray(a, np.float32) for k, a in x.items()}  # noqa: E731
        return cast(f0), cast(f)


def _quat_mats(q: np.ndarray) -> np.ndarray:
    # q [..., 4] wxyz -> [..., 3, 3]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


# ---- episodes ----

def _stalled_for_good(mpc: OracleMPC, t_end: float, t: float) -> bool:
    # a still robot stays still unless a pending timeout starts another stage before the episode ends
    if not getattr(mpc, "_stage_ready", False):
        return False
    u = mpc._until.term
    if u.type != "timeout" or mpc.stage_index == len(mpc.program.stages) - 1:
        return True
    return mpc._t_stage0 + float(u.params.get("t_s", 0.0)) >= t_end - (t - mpc.t_s)


WHEELED = ("kart", "mobile_base", "rover2d")  # base-only wheeled families: clearance of the body, not the base point


def min_clearance(trace: dict, robot: RobotSpec, gt) -> np.ndarray:
    """[T] minimum distance from any robot frame to any object or fixture box (floor excluded, and a payload while
    carried, costs.carried); for a WHEELED robot whose only frame is the base, from its footprint box instead (box
    user-approved 2026-11-08), so 0 means touching (Task 24). MjSimEnv does not log the min_clearance_m the graded
    "clearance" term reads; the oracle fills it in this way."""
    T = len(trace["t_s"])
    fr = [trace[f"entity_pose/{f}"][:, :3] for f in robot.frames if f"entity_pose/{f}" in trace]
    from spec2mpc.tasks.scenes import RAIL_FIXTURES
    ents = [e for e in gt.entities if e.kind in ("object", "fixture") and e.extent is not None and e.id != "floor"
            and f"entity_pose/{e.id}" in trace and e.id not in RAIL_FIXTURES]
    # scenes.walls() fixtures: static, no extent, world-frame vertices of their polylines in points; and the
    # RAIL_FIXTURES (a hollow corridor), whose points are its wall rails
    walls = [e for e in gt.entities if e.kind == "fixture" and (e.extent is None or e.id in RAIL_FIXTURES)
             and e.points is not None and len(e.points) > 1]
    if not fr or not (ents or walls):
        return np.full(T, 10.0)
    p = np.stack(fr, 1)  # [T, F, 3]
    out = np.full(T, np.inf)
    for e in ents:
        pose = trace[f"entity_pose/{e.id}"]  # [T, 7]
        R = _quat_mats(pose[:, 3:])  # [T, 3, 3]
        local = np.einsum("tji,tfj->tfi", R, p - pose[:, None, :3])
        q = np.abs(local) - np.asarray(e.extent, np.float64)
        d = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)  # [T, F]
        d[carried(e.id, pose[:, 2], e.extent)] = np.inf  # Task 27: a carried payload is no obstacle
        out = np.minimum(out, d.min(1))
    for e in walls:
        out = np.minimum(out, _wall_clearance(p, e).min(1))
    out[np.isinf(out)] = 10.0  # every box excluded at that step, as with none
    if robot.family in WHEELED and list(robot.frames) == ["base"]:
        # user-approved 2026-11-08: the body's footprint box (turned with the base) to each box, not the point
        return _footprint_box_clearance(trace, robot, ents, walls, T)
    return out


def _rect_dist(ca, ra, ha, cb, rb, hb) -> np.ndarray:
    # signed xy distance of oriented rectangles: centres [T, 2], 2x2 rotations [T, 2, 2], half sizes [T, 2]; corners
    # of each to the other when apart (a convex pair's nearest points include a corner), largest SAT gap when they
    # overlap (<= 0)
    sg = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], np.float64)

    def corners_to(c1, r1, h1, c2, r2, h2):
        k = c1[:, None] + np.einsum("tij,tkj->tki", r1, sg * h1[:, None])  # [T, 4, 2] world corners of 1
        q = np.abs(np.einsum("tji,tkj->tki", r2, k - c2[:, None])) - h2[:, None]  # in 2's frame
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1).min(1)
    apart = np.minimum(corners_to(ca, ra, ha, cb, rb, hb), corners_to(cb, rb, hb, ca, ra, ha))
    gap = np.full(len(ca), -np.inf)
    for r in (ra, rb):
        for i in range(2):
            n = r[:, :, i]  # [T, 2] axis
            pa = np.abs(np.einsum("tk,tkj->tj", n, ra)) * ha
            pb = np.abs(np.einsum("tk,tkj->tj", n, rb)) * hb
            gap = np.maximum(gap, np.abs(np.sum((cb - ca) * n, -1)) - pa.sum(-1) - pb.sum(-1))
    return np.where(gap > 0.0, apart, gap)


def _footprint_box_clearance(trace: dict, robot: RobotSpec, ents: list, walls: list, T: int) -> np.ndarray:
    # [T] distance from the robot's footprint box (stages.footprint_box, turned by the base yaw) to every object,
    # fixture and wall box: xy rectangles combined with the z-interval gap; negative when they overlap
    from spec2mpc.mpc.sampling.costs import wall_boxes
    from spec2mpc.mpc.sampling.stages import footprint_box
    bc, bh = footprint_box(robot)
    base = trace["entity_pose/base"]  # [T, 7]
    Rb = _quat_mats(base[:, 3:])
    yaw = np.arctan2(Rb[:, 1, 0], Rb[:, 0, 0])
    rot = lambda a: np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
    ra, ca = rot(yaw), base[:, :3] + np.einsum("tij,j->ti", Rb, bc)
    ha = np.broadcast_to(bh[:2], (T, 2))
    boxes = []  # (centre [T, 3], yaw [T], half [T, 3], excluded [T])
    for e in ents:
        pose = trace[f"entity_pose/{e.id}"]
        R = _quat_mats(pose[:, 3:])
        boxes.append((pose[:, :3], np.arctan2(R[:, 1, 0], R[:, 0, 0]), np.broadcast_to(e.extent, (T, 3)),
                      carried(e.id, pose[:, 2], e.extent)))
    for e in walls:
        pos, mat, ext = wall_boxes(e)
        for s in range(len(pos)):
            boxes.append((np.broadcast_to(pos[s], (T, 3)), np.full(T, np.arctan2(mat[s, 1, 0], mat[s, 0, 0])),
                          np.broadcast_to(ext[s], (T, 3)), np.zeros(T, bool)))
    out = np.full(T, np.inf)
    for c, y, h, skip in boxes:
        dxy = _rect_dist(ca[:, :2], ra, ha, c[:, :2], rot(y), h[:, :2])
        dz = np.abs(ca[:, 2] - c[:, 2]) - bh[2] - h[:, 2]
        d = np.where((dxy > 0) | (dz > 0), np.hypot(np.maximum(dxy, 0.0), np.maximum(dz, 0.0)), np.maximum(dxy, dz))
        d[skip] = np.inf
        out = np.minimum(out, d)
    out[np.isinf(out)] = 10.0
    return out


def _wall_clearance(p: np.ndarray, e) -> np.ndarray:
    # p [T, F, 3] -> [T, F] signed distance to a walls() fixture: a slab of WALL_THICK_M per polyline segment,
    # from the floor to its height (2 x the entity's z). walls() concatenates its polylines into points, so the
    # join from one polyline's last vertex to the next one's first (much longer than a segment) is no wall.
    from spec2mpc.tasks.scenes import WALL_THICK_M
    pts = np.asarray(e.points, np.float64)[:, :2]
    L = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = (L > 1e-6) & (L <= 3.0 * np.median(L))
    xy = p[..., :2]
    dxy = np.full(p.shape[:2], np.inf)
    for a, ab in zip(pts[:-1][keep], np.diff(pts, axis=0)[keep]):
        u = np.clip(((xy - a) @ ab) / (ab @ ab), 0.0, 1.0)  # [T, F]
        dxy = np.minimum(dxy, np.linalg.norm(xy - (a + u[..., None] * ab), axis=-1))
    h = 2.0 * float(e.pose[2])
    q = np.stack([dxy - WALL_THICK_M / 2, np.abs(p[..., 2] - h / 2) - h / 2], -1)  # [T, F, 2]
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)


LEGGED = ("quadruped", "humanoid")


def fall_rule(test, family: str) -> dict | None:
    """The fall test of a legged card: its not_fallen predicate's params (rubric default 0.7 of the first
    height); None for other families. Cards without not_fallen use the rubric default too."""
    if family not in LEGGED:
        return None
    from spec2mpc.rubric.v2.predicates import normalize
    p = next((normalize(d)[2] for d in test.predicates if normalize(d)[0] == "not_fallen"), {})
    return {"frac": 0.7, **{k: float(p[k]) for k in ("min_height_m", "max_tilt_rad") if k in p}}


def _fallen(log: dict, fall: dict) -> bool:
    h = log["h"]
    if h[-1] < fall.get("min_height_m", fall["frac"] * h[0]):
        return True
    if "max_tilt_rad" in fall:
        w, x, y, _ = np.asarray(log["base"][-1][3:7], np.float64)
        return float(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))) > fall["max_tilt_rad"]
    return False


def run_episode(pub, program, seed: int, max_s: float, batcher: Batcher, *, replan_every: int = 1,
                stall_s: float = 1.0, stall_v: float = 0.02, mpc_kw: dict | None = None,
                registered: bool = False, fall: dict | None = None) -> tuple[dict, str, float]:
    """One closed loop, as MjSimEnv.run_program, plus early termination once the whole world is still
    (robot and objects below stall_v for stall_s) and nothing can move it again, so its final state is the
    state the full-horizon episode would end in. -> (trace, status, sim_s). registered: the caller already
    counted this thread in batcher.active. fall (legged, fall_rule): end with status "fell" once the base is
    below fall["min_height_m"] (else fall["frac"] of its first logged height) or tilted past
    fall["max_tilt_rad"]; not_fallen fails from that step on, and a fallen robot does not get up."""
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.solver import TERMINAL
    if not registered:
        batcher.register()
    try:
        env = MjSimEnv(pub.robot, seed=seed)
        env.mpc = OracleMPC(pub.robot, batcher, replan_every=replan_every, seed=seed, **(mpc_kw or {}))
        env.reset(pub, seed)
        scene = env.observe()
        env.mpc.set_program(program, scene)
        log, k, still = env._log_init(), 0, 0.0
        t_end = env.d.time + max_s
        status, t_stop = "running", None
        while True:
            if k % env.perc_every == 0:
                scene = env.observe()
            u = env.mpc.step(env.qpos(), env.qvel(), scene)
            if env.mpc.status in TERMINAL:
                if t_stop is None:  # program ended: settle under the stop control for settle_s (T29)
                    status, t_stop = env.mpc.status, float(env.d.time)
                if status == "invalid_reference":
                    env._apply(u)
                    env._log(log)
                    break
                if env.d.time >= t_stop + float(env.ecfg["settle_s"]) - 1e-9:
                    break
            env._apply(u)
            env._log(log)
            k += 1
            if fall and _fallen(log, fall):
                status = "fell"
                break
            if env.d.time >= t_end - 1e-9:
                status = "timeout" if t_stop is None else status
                break
            still = still + env.mpc.dt if float(np.max(np.abs(env.d.qvel), initial=0.0)) < stall_v else 0.0
            # a robot accelerating from rest is still for a moment: no stall verdict in the first 2 s
            if t_stop is None and stall_s and still >= stall_s and env.d.time - (t_end - max_s) >= 2.0 and \
                    _stalled_for_good(env.mpc, t_end, float(env.d.time)):
                status = "stalled"
                break
        if not log["t_s"]:  # a program that never ran (invalid at set_program): log the start state once
            env._log(log)
        tr = env._log_done(log, env.mpc.info)
        if t_stop is not None and status != "invalid_reference":
            tr["settle_from_s"] = np.asarray(t_stop, np.float64)  # 0-d array: kept by the npz trace dumps
        if "min_clearance_m" not in tr:
            tr["min_clearance_m"] = min_clearance(tr, pub.robot, env.gt0)
        return tr, status, float(env.d.time)
    finally:
        batcher.unregister()


def run_programs(pub, programs: list, seeds: list[int], max_s: float, batcher: Batcher, score_fn,
                 **kw) -> list[dict]:
    """Run every (program, seed) pair as one lockstep batch; score_fn(trace) -> dict is applied in the thread so
    traces are dropped right away. -> one dict per pair: the score dict plus status, sim_s, wall_s."""
    from concurrent.futures import ThreadPoolExecutor
    with batcher.cv:
        batcher.active += len(programs)

    def one(ps):
        t0 = time.perf_counter()
        try:
            trace, status, sim_s = run_episode(pub, ps[0], ps[1], max_s, batcher, registered=True, **kw)
            s = score_fn(trace)
        except Exception as e:  # noqa: BLE001 (a broken program scores zero, the batch goes on)
            s, status, sim_s = {"success": False, "score": 0.0, "error": repr(e)[:300]}, "error", 0.0
        return {**s, "status": status, "sim_s": sim_s, "wall_s": time.perf_counter() - t0}

    with ThreadPoolExecutor(max(1, len(programs))) as ex:
        return list(ex.map(one, list(zip(programs, seeds))))

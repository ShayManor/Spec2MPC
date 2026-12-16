"""MuJoCo SimEnv for the generated suite: Task 5 world + Task 3 robot, executed by the family solver.

The plant is the composed world (objects have dynamics there); the MPC plans on the robot alone. The episode
trace follows the format at the top of spec2mpc/rubric/v2/predicates.py.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Callable

import mujoco
import numpy as np

from spec2mpc.core import Entity, Episode, Program, RobotSpec, Scene, TaskPublic
from spec2mpc.mpc.sampling.solver import TERMINAL, load_cfg, make_solver
from spec2mpc.mpc.sampling.stages import gripper_actuators

# default scene kind per family when the task's goal does not name one
DEFAULT_KIND = {"arm": "tabletop", "mobile_manipulator": "floor_obstacles", "mobile_base": "floor_obstacles",
                "rover2d": "course", "kart": "track", "quadruped": "terrain", "humanoid": "floor_obstacles",
                "quadrotor": "airspace"}
SIM_SOURCES = ("robocasa", "metaworld", "robosuite")  # source cards that need their own simulator
# T19: these families log clearance_m/<entity>, the signed distance (mj_geomDistance) from any collidable robot geom
# to that entity's collidable geoms, capped at CLEARANCE_CAP_M; supports and the floor are not obstacles.
# T33: rover2d too, since one BARN entity is a field of cylinders that a single centroid box misreads
GEOM_CLEARANCE = ("arm", "mobile_manipulator", "rover2d")
CLEARANCE_SUPPORTS = ("floor", "world", "table_0", "counter_0")
CLEARANCE_CAP_M = 0.5
# T51c: sources whose recorded traffic the plant replays (the source module's trajectories(): mocap bodies follow
# their recorded poses over episode time, held at the first and last state); other sources keep traffic frozen at t=0
REPLAY_SOURCES = ("commonroad",)
_OPT_FIELDS = ("timestep", "integrator", "cone", "impratio", "iterations", "ls_iterations", "noslip_iterations")


def scene_kind(task: TaskPublic) -> str:
    if task.goal:
        try:
            from spec2mpc.tasks.goals import GOALS  # Task 5
            g = GOALS[task.goal] if isinstance(GOALS, dict) else next(x for x in GOALS if x.name == task.goal)
            return g.scene_kind(task.scene_seed)
        except (ImportError, KeyError, StopIteration, AttributeError):
            pass
    return DEFAULT_KIND[task.family]


class _Map:
    # index maps from the robot-only model into the composed world model
    def __init__(self, rm: mujoco.MjModel, m: mujoco.MjModel):
        qadr, dadr, bodies = [], [], []
        for b in range(1, rm.nbody):
            cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, rm.body(b).name)
            if cb < 0:
                raise KeyError(f"robot body {rm.body(b).name!r} missing from the composed model")
            bodies.append(cb)
            for k in range(rm.body_jntnum[b]):
                jr, jc = rm.body_jntadr[b] + k, m.body_jntadr[cb] + k
                nq = {0: 7, 1: 4}.get(int(rm.jnt_type[jr]), 1)
                nv = {0: 6, 1: 3}.get(int(rm.jnt_type[jr]), 1)
                qadr += [(rm.jnt_qposadr[jr] + i, m.jnt_qposadr[jc] + i) for i in range(nq)]
                dadr += [(rm.jnt_dofadr[jr] + i, m.jnt_dofadr[jc] + i) for i in range(nv)]
        self.q_r, self.q_c = (np.array(x, np.int64) for x in zip(*qadr)) if qadr else (np.zeros(0, np.int64),) * 2
        self.v_r, self.v_c = (np.array(x, np.int64) for x in zip(*dadr)) if dadr else (np.zeros(0, np.int64),) * 2
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, rm.actuator(i).name)
                             for i in range(rm.nu)], np.int64)
        self.bodies = set(bodies)
        self.nq_r, self.nv_r = rm.nq, rm.nv


def compose(world_xml: str, robot: RobotSpec) -> tuple[mujoco.MjModel, mujoco.MjModel, _Map]:
    # -> (world model with the robot at the origin, robot-only model, index maps); robot params applied to the
    # robot's bodies, geoms, and dofs only (Task 3 apply_params semantics)
    from spec2mpc.robots.v2 import build_model
    rm = build_model(robot)
    w = mujoco.MjSpec.from_string(world_xml)
    from spec2mpc.robots.v2.registry import robot_mjspec
    c = robot_mjspec(robot.mjcf_path)
    w.attach(c, frame=w.worldbody.add_frame(pos=[0, 0, 0]), prefix="")
    m = w.compile()
    for f in _OPT_FIELDS:
        setattr(m.opt, f, getattr(rm.opt, f))
    if robot.family == "arm" and gripper_actuators(rm, robot.actuators):  # grasping: a hard friction cone, or a
        # held object creeps down out of the pads (gripperless arms only push, on the default cone)
        m.opt.impratio, m.opt.cone = max(float(m.opt.impratio), 10.0), mujoco.mjtCone.mjCONE_ELLIPTIC
    mp = _Map(rm, m)
    p = robot.params
    for b in mp.bodies:
        m.body_mass[b] *= p.get("mass_scale", 1.0)
        m.body_inertia[b] *= p.get("mass_scale", 1.0)
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            m.geom_friction[g, 0] *= p.get("friction_scale", 1.0)
    m.dof_damping[mp.v_c] *= p.get("damping_scale", 1.0)
    return m, rm, mp


def base_index(rm: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    # robot-model (qpos, dof) indices of the base pose (localization): 7 and 6 for a free base, 3 and 3 for a
    # planar base (the start_qpos test), none for a fixed base
    none = (np.zeros(0, np.int64),) * 2
    if rm.njnt == 0 or int(rm.body_parentid[rm.jnt_bodyid[0]]) != 0:
        return none
    a, v = int(rm.jnt_qposadr[0]), int(rm.jnt_dofadr[0])
    if int(rm.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
        return np.arange(a, a + 7), np.arange(v, v + 6)
    planar = (rm.njnt >= 3 and all(int(rm.jnt_bodyid[j]) == int(rm.jnt_bodyid[0]) for j in range(3))
              and [int(t) for t in rm.jnt_type[:3]] == [2, 2, 3]
              and np.allclose(rm.jnt_axis[:3], np.eye(3)))
    return (np.arange(a, a + 3), np.arange(v, v + 3)) if planar else none


def start_qpos(rm: mujoco.MjModel, family: str, start: Entity | None) -> np.ndarray:
    # robot-model qpos [nq] at reset: the first keyframe (qpos0 if none), its base moved rigidly to the `start`
    # entity (xy and yaw; spec2mpc/tasks/sources/_nav.py) for a free or planar (slide x, slide y, hinge z) base.
    # A keyframe base below the floor (tiago "home": z = -0.985, wheels 0.99 m under the ground) is replaced by qpos0.
    q = (rm.key_qpos[0] if rm.nkey else rm.qpos0).copy()
    if rm.njnt == 0 or int(rm.body_parentid[rm.jnt_bodyid[0]]) != 0:
        return q  # fixed base
    a = int(rm.jnt_qposadr[0])
    free = int(rm.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    planar = (rm.njnt >= 3 and all(int(rm.jnt_bodyid[j]) == int(rm.jnt_bodyid[0]) for j in range(3))
              and [int(t) for t in rm.jnt_type[:3]] == [2, 2, 3]
              and np.allclose(rm.jnt_axis[:3], np.eye(3)))
    if free and q[a + 2] < 0.0:
        q[a:a + 7] = rm.qpos0[a:a + 7]
    if start is None or not (free or planar):
        return q
    s = np.asarray(start.pose, np.float64)
    yaw = 2.0 * float(np.arctan2(s[6], s[3]))  # start pose is a yaw quaternion
    c, sn = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -sn], [sn, c]])
    q[a:a + 2] = R @ q[a:a + 2] + s[:2]
    if planar:
        q[a + 2] += yaw
        return q
    # start z: the base height for a quadrotor (never below its nominal height), the ground height otherwise
    q[a + 2] = max(q[a + 2], s[2]) if family == "quadrotor" else q[a + 2] + s[2]
    qy, q0 = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), q[a + 3:a + 7].copy()
    mujoco.mju_mulQuat(q[a + 3:a + 7], qy, q0)  # yaw about world z, then the nominal orientation
    return q


class MjSimEnv:
    def __init__(self, robot: RobotSpec, kind: str | None = None, *, mpc_kw: dict | None = None, seed: int = 0):
        self.robot, self.kind, self.mpc_kw = robot, kind, dict(mpc_kw or {})
        self.ecfg = load_cfg(robot.family)["env"]
        self.mpc = None
        self.rng = np.random.default_rng(seed)
        self.task_id = ""

    # ---- setup ----

    def reset(self, task: TaskPublic, seed: int) -> Scene:
        self.robot, self.task_id = task.robot, task.task_id
        xml, self.gt0 = self.world_of(task)
        return self.reset_world(xml, self.gt0, seed, traffic=self.traffic_of(task))

    def traffic_of(self, task: TaskPublic) -> dict[str, np.ndarray]:
        # T51c: entity id -> recorded [T, 4] (t_s, x, y, yaw) of a REPLAY_SOURCES card's moving traffic, else {}
        import importlib
        from spec2mpc.tasks.cards import SOURCE_MODULES
        src = task.task_id.split("/", 1)[0] if "/" in task.task_id else "generated"
        if src not in REPLAY_SOURCES:
            return {}
        return importlib.import_module(f"spec2mpc.tasks.sources.{SOURCE_MODULES[src]}").trajectories(task)

    def world_of(self, task: TaskPublic) -> tuple[str, Scene]:
        # (MJCF world, ground-truth Scene): source cards (task id "<source>/<task>/<seed>") from their source
        # module, generated cards from the Task 5 scene generator
        import importlib
        from spec2mpc.tasks.cards import SOURCE_MODULES  # Task 5b
        src = task.task_id.split("/", 1)[0] if "/" in task.task_id else "generated"
        if src in SIM_SOURCES:
            raise NotImplementedError(f"{src} cards run in their own simulator env (envs/robocasa), not MjSimEnv")
        if src in SOURCE_MODULES:
            return importlib.import_module(f"spec2mpc.tasks.sources.{SOURCE_MODULES[src]}").scene(task)
        from spec2mpc.tasks.scenes import make_scene  # Task 5
        return make_scene(self.kind or scene_kind(task), self.robot, task.scene_seed)

    def reset_world(self, world_xml: str, gt: Scene, seed: int, traffic: dict[str, np.ndarray] | None = None) -> Scene:
        # also used directly by tests and by callers that build their own world; traffic: mocap body id -> recorded
        # [T, 4] (t_s, x, y, yaw) that the plant replays (T51c), none frozen at the world xml pose
        self.gt0 = gt
        self.m, self.rm, self.map = compose(world_xml, self.robot)
        self.d = mujoco.MjData(self.m)
        st = next((e for e in gt.entities if e.id == "start" and e.kind == "region"), None)
        self.d.qpos[self.map.q_c] = start_qpos(self.rm, self.robot.family, st)[self.map.q_r]
        self._replay_init(traffic or {})
        self._replay(float(self.d.time))
        mujoco.mj_forward(self.m, self.d)
        # perception latency (CLAUDE.md 5.9): the scene, the robot frames, and the base pose (localization) come
        # from the world latency_s ago; joint positions and all velocities (encoders, odometry, IMU) are current.
        # latency_compensation: the base pose is forward-predicted to now at the current base velocity
        self._lat = float(self.robot.perception.get("latency_s", 0.0))
        self._comp = bool(self.ecfg["latency_compensation"])
        bq, bv = base_index(self.rm)
        isb = np.isin(self.map.q_r, bq)
        self._qb_r, self._qb_c = self.map.q_r[isb], self.map.q_c[isb]
        self._vb_c = self.map.v_c[np.isin(self.map.v_r, bv)]
        self._hist: deque = deque()
        self._dl, self._dl_t = mujoco.MjData(self.m), None
        self._snap()
        self.rng = np.random.default_rng(seed)
        if self.mpc is None:
            from spec2mpc.oracle.batch import eval_solver  # the oracle's per-family planner (Task 18)
            # the episode seed seeds the planner, as in the oracle's run_episode (Task 20c); mpc_kw["seed"] wins
            self.mpc = eval_solver(self.robot, **{"seed": seed, **self.mpc_kw})
        elif hasattr(self.mpc, "reset_gripper"):  # a new episode forgets the last gripper command
            self.mpc.reset_gripper()
        self.n_sub = max(1, round(self.mpc.dt / self.m.opt.timestep))
        rate = float(self.robot.perception.get("rate_hz", 1.0 / self.mpc.dt))
        self.perc_every = max(1, round(1.0 / (rate * self.mpc.dt)))
        self._last_seen: dict[str, tuple[float, Entity]] = {}
        self._sub_cs: dict | None = None
        # walls() fixtures (no extent, polyline vertices in points) are map geometry too: perception would see the
        # whole wall body as one box around the course, which blinds the clearance cost (Task 24)
        self._static = [e for e in gt.entities if e.kind in ("path", "region")
                        or (e.kind == "fixture" and e.extent is None and e.points is not None and len(e.points) > 1)
                        or self._world_geom_entity(e)]
        self._walls = {e.id for e in self._static if e.kind == "fixture"}
        self._ids = [e.id for e in gt.entities]
        self._body = {e.id: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, e.id) for e in gt.entities}
        self._joint = {e.id: j for e in gt.entities
                       if (j := mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{e.id}_joint")) >= 0}
        self._cl_rg, self._cl_eg = self._clearance_geoms() if self.robot.family in GEOM_CLEARANCE else ([], {})
        self._scene = self.observe()
        return self._scene

    def _replay_init(self, traffic: dict[str, np.ndarray]) -> None:
        # T51c: every track resampled on one uniform time grid, so a substep interpolates all bodies at once:
        # _rp_t0, _rp_dt, _rp_xy [G, M, 2], _rp_yaw [G, M] (unwrapped), _rp_z [M], _rp_mid [M] mocap ids
        mid, tr = [], []
        for eid, a in sorted(traffic.items()):
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, eid)
            if b < 0 or int(self.m.body_mocapid[b]) < 0:
                raise KeyError(f"replayed entity {eid!r} is no mocap body of the world")
            mid.append(int(self.m.body_mocapid[b]))
            tr.append(np.asarray(a, np.float64))
        self._rp_mid = np.array(mid, np.int64)
        if not tr:
            return
        dts = [np.diff(a[:, 0]) for a in tr]
        dt = min([float(np.min(d[d > 1e-9])) for d in dts if np.any(d > 1e-9)], default=1.0)
        t0, t1 = min(float(a[0, 0]) for a in tr), max(float(a[-1, 0]) for a in tr)
        g = t0 + dt * np.arange(int(np.ceil((t1 - t0) / dt - 1e-9)) + 1)
        self._rp_t0, self._rp_dt = t0, dt
        self._rp_xy = np.stack([np.stack([np.interp(g, a[:, 0], a[:, 1]), np.interp(g, a[:, 0], a[:, 2])], -1)
                                for a in tr], 1)
        self._rp_yaw = np.stack([np.interp(g, a[:, 0], np.unwrap(a[:, 3])) for a in tr], 1)
        self._rp_z = self.d.mocap_pos[self._rp_mid, 2].copy()

    def _replay(self, t: float) -> None:
        # T51c: replayed traffic at time t (linear between grid points, held before the first and after the last)
        if not len(self._rp_mid):
            return
        f = float(np.clip((t - self._rp_t0) / self._rp_dt, 0.0, len(self._rp_yaw) - 1))
        i = min(int(f), len(self._rp_yaw) - 2) if len(self._rp_yaw) > 1 else 0
        w = f - i if len(self._rp_yaw) > 1 else 0.0
        j = min(i + 1, len(self._rp_yaw) - 1)
        xy = (1.0 - w) * self._rp_xy[i] + w * self._rp_xy[j]
        yaw = (1.0 - w) * self._rp_yaw[i] + w * self._rp_yaw[j]
        self.d.mocap_pos[self._rp_mid] = np.c_[xy, self._rp_z]
        self.d.mocap_quat[self._rp_mid] = np.c_[np.cos(yaw / 2), np.zeros((len(yaw), 2)), np.sin(yaw / 2)]

    def _world_geom_entity(self, e: Entity) -> bool:
        # T34: a body-less object or fixture that is one world geom of its own name (a BARN cylinder "obstacles:k",
        # a scenarionet parked car) is static map geometry too: perception only builds entities from bodies; supports
        # (a playground terrain named "floor") stay out, as the clearance cost would push the robot off them
        return (e.kind in ("object", "fixture") and e.extent is not None and e.id not in CLEARANCE_SUPPORTS
                and mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, e.id) < 0
                and mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, e.id) >= 0)

    # ---- observation ----

    def qpos(self) -> np.ndarray:
        # robot joint positions in the robot model's layout [nq_robot]
        q = np.zeros(self.map.nq_r)
        q[self.map.q_r] = self.d.qpos[self.map.q_c]
        qd = self._delayed().qpos
        if self._lat > 0 and self._comp:  # constant current base velocity over the measurement's age
            qd, v = qd.copy(), np.zeros(self.m.nv)
            v[self._vb_c] = self.d.qvel[self._vb_c]
            mujoco.mj_integratePos(self.m, qd, v, float(self.d.time) - self._dl_t)
        q[self._qb_r] = qd[self._qb_c]
        return q

    def qvel(self) -> np.ndarray:
        v = np.zeros(self.map.nv_r)
        v[self.map.v_r] = self.d.qvel[self.map.v_c]
        return v

    def robot_frames(self, d: mujoco.MjData | None = None) -> list[Entity]:
        # perceived (latency-delayed) frames; d: the frames in that state instead (the trace logs the true plant)
        from spec2mpc.robots.v2 import frame_pose, frame_ref
        d = self._delayed() if d is None else d
        return [Entity(f, f, "robot_frame", frame_pose(self.m, d, *frame_ref(self.robot, f)), None, None, None)
                for f in self.robot.frames]

    def observe(self) -> Scene:
        # perceived scene: ground truth plus profile noise (Task 7), registry robot frames, the static paths and
        # regions of the world, and a short track hold so a one-frame miss does not drop an entity
        from spec2mpc.perception.v2.ground_truth import perceive_gt
        t = float(self.d.time)
        seen = perceive_gt(self.m, self._delayed(), self.robot, self.robot.perception, self.rng)
        lab = {e.id: e.label for e in self.gt0.entities if e.kind == "object"}  # builder label keeps the color, as regions do
        for e in seen.entities:
            if e.kind != "robot_frame":
                self._last_seen[e.id] = (t, Entity(e.id, lab.get(e.id, e.label), e.kind, e.pose, e.extent, e.points, e.parent))
        hold = float(self.ecfg["track_hold_s"])
        objs = [e for ts, e in self._last_seen.values() if t - ts <= hold + 1e-9 and e.id not in self._walls]
        ids = {e.id for e in objs}
        return Scene(self.robot_frames() + objs + [e for e in self._static if e.id not in ids], None, t)

    # ---- execution ----

    def _apply(self, u: np.ndarray) -> None:
        self.d.ctrl[self.map.act] = u
        self._sub_cs = {}  # T34: (id_a, id_b) -> peak force over the substeps, so a graze between log steps counts
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
            self._replay(float(self.d.time))  # T51c: traffic at the new time, before the latency history records it
            self._snap()
            for a, b, f in self._contacts():
                self._sub_cs[(a, b)] = max(f, self._sub_cs.get((a, b), 0.0))

    def _snap(self) -> None:
        # history of world states, pruned to the newest one at or before d.time - latency_s and everything after it
        if self._lat > 0:
            d = self.d
            self._hist.append((d.time, d.qpos.copy(), d.qvel.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()))
            while len(self._hist) > 1 and self._hist[1][0] <= d.time - self._lat + 1e-9:
                self._hist.popleft()

    def _delayed(self) -> mujoco.MjData:
        # the world latency_s ago (the oldest state before the first latency_s of an episode); self.d at latency 0
        if self._lat <= 0:
            return self.d
        t, q, v, mp, mq = self._hist[0]
        if self._dl_t != t:
            dl = self._dl
            dl.time, dl.qpos[:], dl.qvel[:], dl.mocap_pos[:], dl.mocap_quat[:] = t, q, v, mp, mq
            mujoco.mj_forward(self.m, dl)
            self._dl_t = t
        return self._dl

    def run_program(self, program: Program, max_s: float, stall_s: float = 1.0, stall_v: float = 0.02) -> Episode:
        # ends with status "stalled" once the world is still and nothing can move it again (the oracle's rule,
        # spec2mpc/oracle/batch.py run_episode), so a program ending on a long timeout does not run the whole horizon
        from spec2mpc.oracle.batch import _stalled_for_good
        t0 = time.perf_counter()
        scene = self.observe()
        self.mpc.set_program(program, scene)
        log, k, still = self._log_init(), 0, 0.0
        t_end = self.d.time + max_s
        status, t_stop = "running", None
        while True:
            if k % self.perc_every == 0:
                scene = self.observe()
            u = self.mpc.step(self.qpos(), self.qvel(), scene)
            if self.mpc.status in TERMINAL:
                if t_stop is None:  # program ended: settle under the stop control for settle_s (run_episode)
                    status, t_stop = self.mpc.status, float(self.d.time)
                if status == "invalid_reference":  # stop command for one period so the robot is left at rest
                    self._apply(u)
                    self._log(log)
                    break
                if self.d.time >= t_stop + float(self.ecfg["settle_s"]) - 1e-9:
                    break
            self._apply(u)
            self._log(log)
            k += 1
            if self.d.time >= t_end - 1e-9:
                status = "timeout" if t_stop is None else status
                break
            still = still + self.mpc.dt if float(np.max(np.abs(self.d.qvel), initial=0.0)) < stall_v else 0.0
            if t_stop is None and stall_s and still >= stall_s and self.d.time - (t_end - max_s) >= 2.0 and \
                    _stalled_for_good(self.mpc, t_end, float(self.d.time)):
                status = "stalled"
                break
        self._scene = self.observe()
        info = getattr(self.mpc, "info", {})
        tr = self._log_done(log, info)
        if t_stop is not None and status != "invalid_reference":
            tr["settle_from_s"] = np.asarray(t_stop, np.float64)  # 0-d array: kept by the npz trace dumps
        return Episode(self.task_id, "", [program], tr, status, time.perf_counter() - t0)

    def run_actions(self, policy: Callable[[Scene], np.ndarray], max_s: float) -> Episode:
        t0 = time.perf_counter()
        log, k = self._log_init(), 0
        t_end = self.d.time + max_s
        scene = self.observe()
        while self.d.time < t_end - 1e-9:
            if k % self.perc_every == 0:
                scene = self.observe()
            self._apply(np.asarray(policy(scene), np.float64))
            self._log(log)
            k += 1
        self._scene = self.observe()
        return Episode(self.task_id, "", [], self._log_done(log, {}), "done", time.perf_counter() - t0)

    # ---- trace (spec2mpc/rubric/v2/predicates.py format) ----

    def _log_init(self) -> dict:
        return {"t_s": [], "pose": {i: [] for i in self._ids + list(self.robot.frames)}, "open": {i: [] for i in self._joint},
                "contacts": [], "h": [], "base": [], "energy": [], "e": 0.0, "clear": {e: [] for e in self._cl_eg}}

    def _clearance_geoms(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # (collidable robot geoms, entity -> its collidable geoms), supports and the floor left out
        m, rb = self.m, set(int(b) for b in self.map.bodies)
        col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        eg: dict[str, list[int]] = {}
        for g in col:
            if int(m.geom_bodyid[g]) not in rb and (e := self._entity_of_geom(g)) not in CLEARANCE_SUPPORTS:
                eg.setdefault(e, []).append(g)
        return np.array([g for g in col if int(m.geom_bodyid[g]) in rb], int), {e: np.array(g) for e, g in eg.items()}

    def _clearance(self) -> dict[str, float]:
        # entity -> min signed distance to the robot; bounding spheres skip the pairs farther than the cap
        m, d, rg = self.m, self.d, self._cl_rg
        if not self._cl_eg:
            return {}
        # T34: all entities in one [G, E] filter (a BARN world has ~250 cylinder entities)
        eg = np.concatenate(list(self._cl_eg.values()))
        own = np.repeat(np.arange(len(self._cl_eg)), [len(v) for v in self._cl_eg.values()])
        gap = (np.linalg.norm(d.geom_xpos[rg][:, None] - d.geom_xpos[eg][None], axis=-1)
               - m.geom_rbound[rg][:, None] - m.geom_rbound[eg][None])  # [G, E]
        out: list[list[float]] = [[] for _ in self._cl_eg]
        for i, j in np.argwhere(gap < CLEARANCE_CAP_M):
            out[own[j]].append(mujoco.mj_geomDistance(m, d, int(rg[i]), int(eg[j]), CLEARANCE_CAP_M, None))
        return {e: min(v, default=CLEARANCE_CAP_M) for e, v in zip(self._cl_eg, out)}

    def _entity_of_body(self, b: int) -> str:
        if b in self.map.bodies:
            return f"robot:{self.m.body(b).name}"
        while b > 0:
            name = self.m.body(b).name
            if name in self._body:
                return name
            b = int(self.m.body_parentid[b])
        return "floor" if "floor" in self._body else "world"

    def _entity_of_geom(self, g: int) -> str:
        n = self.m.geom(g).name
        if int(self.m.geom_bodyid[g]) == 0 and n in self._body:  # T34: a world geom that is an entity of its own
            return n
        e = n.split(":")[0]  # world geoms named "<entity>:<k>" belong to that entity
        return e if int(self.m.geom_bodyid[g]) == 0 and e in self._body else self._entity_of_body(int(self.m.geom_bodyid[g]))

    def _contacts(self) -> list[tuple[str, str, float]]:
        # (id_a, id_b, normal force N) of every contact in the current state
        cs, f6 = [], np.zeros(6)
        for c in range(self.d.ncon):
            con = self.d.contact[c]
            mujoco.mj_contactForce(self.m, self.d, c, f6)
            cs.append((self._entity_of_geom(int(con.geom1)), self._entity_of_geom(int(con.geom2)), float(abs(f6[0]))))
        return cs

    def _log(self, log: dict) -> None:
        m, d = self.m, self.d
        log["t_s"].append(float(d.time))
        frames = {e.id: e.pose for e in self.robot_frames(d)}  # T34: true plant pose, not the delayed perception
        static = {e.id: e.pose for e in self.gt0.entities}
        for i in log["pose"]:
            if i in frames:
                log["pose"][i].append(frames[i])
            elif self._body.get(i, -1) >= 0:
                b = self._body[i]
                log["pose"][i].append(np.r_[d.xpos[b], d.xquat[b]])
            else:
                log["pose"][i].append(static[i])
        for i, j in self._joint.items():
            lo, hi = m.jnt_range[j]
            log["open"][i].append(float(np.clip((d.qpos[m.jnt_qposadr[j]] - lo) / max(hi - lo, 1e-9), 0.0, 1.0)))
        # T34: every contact of the substeps since the last log (the current state's when nothing ran since)
        sub, self._sub_cs = self._sub_cs, None
        log["contacts"].append([(a, b, f) for (a, b), f in sub.items()] if sub is not None else self._contacts())
        for e, v in self._clearance().items():
            log["clear"][e].append(v)
        base = frames.get("base", next(iter(frames.values())) if frames else np.r_[0, 0, 0, 1.0, 0, 0, 0])
        log["base"].append(base)
        log["h"].append(float(base[2]))
        dt = self.n_sub * m.opt.timestep
        log["e"] += float(np.sum(np.abs(d.actuator_force[self.map.act] * d.actuator_velocity[self.map.act]))) * dt
        log["energy"].append(log["e"])

    def _log_done(self, log: dict, info: dict) -> dict:
        T = len(log["t_s"])
        tr: dict = {"t_s": np.asarray(log["t_s"], np.float64)}
        for i, ps in log["pose"].items():
            tr[f"entity_pose/{i}"] = np.asarray(ps, np.float64).reshape(T, 7)
        for e in self.gt0.entities:
            if e.extent is not None:
                tr[f"entity_extent/{e.id}"] = np.asarray(e.extent, np.float64)
            if e.kind == "region" and e.points is not None:
                tr[f"entity_points/{e.id}"] = np.asarray(e.points, np.float64)
        for i, v in log["open"].items():
            tr[f"open_frac/{i}"] = np.asarray(v, np.float64)
        contacts = np.empty(T, dtype=object)
        for k, c in enumerate(log["contacts"]):
            contacts[k] = c
        tr["contacts"] = contacts
        tr["robot_base_height"] = np.asarray(log["h"], np.float64)
        tr["robot_base_pose"] = np.asarray(log["base"], np.float64).reshape(T, 7)
        tr["energy_J"] = np.asarray(log["energy"], np.float64)
        tr["floor_clips"] = np.full(T, float(info.get("floor_clips", 0)))
        for e, v in log["clear"].items():
            tr[f"clearance_m/{e}"] = np.asarray(v, np.float64)
        if self.robot.family in GEOM_CLEARANCE:  # T19: robot geoms to every entity but the supports
            per = [tr[f"clearance_m/{e}"] for e in log["clear"]]
            tr["min_clearance_m"] = np.min(np.stack(per), 0) if per else np.full(T, 10.0)
            return tr
        from spec2mpc.oracle.batch import min_clearance  # robot frames to object and fixture boxes, [T]
        tr["min_clearance_m"] = min_clearance(tr, self.robot, self.gt0)
        return tr


def make_env(task: TaskPublic, seed: int = 0, **kw) -> MjSimEnv:
    # eval harness factory (scripts/v2/eval_suite.py --env-factory spec2mpc.mpc.sampling.env:make_env)
    return MjSimEnv(task.robot, kw.pop("kind", None), seed=seed, **kw)

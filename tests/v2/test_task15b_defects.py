"""Task 15b: quadrotor stop command hovers (Task 15 defect 3) and MjSimEnv.run_program stops a still world
(defect 5)."""
from __future__ import annotations

import numpy as np

from spec2mpc.core import Program, Scene, Stage, Term
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.tasks.sources import _nav as N

FLAT = ('<mujoco><worldbody><geom name="floor" type="plane" size="50 50 0.1"/></worldbody></mujoco>')
WAIT = Program([Stage([], Term("timeout", [], {"t_s": 100.0}))])


def _robot(family: str, name: str):
    from spec2mpc.robots.v2 import load_robot
    return load_robot(family, name, 0)


def test_quadrotor_stop_plans_a_hover():
    from spec2mpc.mpc.sampling.solver import HOVER_STAGE, SamplingMPC
    rb = _robot("quadrotor", "skydio_x2")
    mpc = SamplingMPC(rb)  # site-transmission rotors (failed with an IndexError in the servo-bound setup)
    env = MjSimEnv(rb)
    env.mpc = mpc
    sc = env.reset_world(FLAT, Scene([N.start([0.0, 0.0, 1.0], 0.0)], None, 0.0), 0)
    mpc.set_program(WAIT, sc)
    mpc.status = "done"
    entered = []
    mpc._enter_stage = lambda scene, st=None: entered.append(st)
    mpc._control = lambda qpos, qvel, scene: np.full(mpc.m.nu, 7.0)
    u = mpc._step(env.qpos(), env.qvel(), sc)
    assert entered == [HOVER_STAGE] and np.all(u == 7.0) and mpc.status == "done"



def test_quadrotor_hover_holds_the_stop_position():
    from spec2mpc.mpc.sampling.solver import STOP_POSE, SamplingMPC
    rb = _robot("quadrotor", "skydio_x2")
    mpc = SamplingMPC(rb)
    env = MjSimEnv(rb)
    env.mpc = mpc
    sc = env.reset_world(FLAT, Scene([N.start([0.5, -0.3, 1.2], 0.0)], None, 0.0), 0)
    mpc.set_program(WAIT, sc)
    mpc.status = "done"
    seen = []

    def control(qpos, qvel, scene):
        seen.append(scene.get(STOP_POSE).pose[:3].copy())
        return np.zeros(mpc.m.nu)
    mpc._enter_stage = lambda scene, st=None: None
    mpc._control = control
    q0 = env.qpos()
    mpc.step(q0, env.qvel(), sc)
    q1 = q0.copy()
    q1[:3] += 0.4  # the robot drifts: the stop position stays where the stop began
    mpc.step(q1, env.qvel(), sc)
    assert np.allclose(seen[0], seen[1]) and np.allclose(seen[0], [0.5, -0.3, 1.2], atol=0.05)


class _StillMPC:
    # a program on its last stage (a long timeout) that never moves the robot
    dt, status, info = 0.02, "running", {}
    _stage_ready, stage_index, _t_stage0, t_s = True, 0, 0.0, 0.0

    def __init__(self, nu: int):
        self.nu = nu

    def set_program(self, program, scene):
        self.program, self._until = program, SimpleUntil(program.stages[-1].until)

    def step(self, qpos, qvel, scene):
        self.t_s += self.dt
        return np.zeros(self.nu)


class SimpleUntil:
    def __init__(self, term):
        self.term = term


def _still_env() -> MjSimEnv:
    rb = _robot("rover2d", "rover2d")
    env = MjSimEnv(rb)
    env.mpc = _StillMPC(0)
    env.reset_world(FLAT, Scene([], None, 0.0), 0)
    env.mpc.nu = len(env.map.act)
    return env


def test_run_program_stops_a_still_world():
    env = _still_env()
    ep = env.run_program(WAIT, 30.0)
    assert ep.status == "stalled" and 2.0 <= ep.trace["t_s"][-1] < 2.1


def test_run_program_stall_stop_off():
    env = _still_env()
    ep = env.run_program(WAIT, 3.0, stall_s=0.0)
    assert ep.status == "timeout" and ep.trace["t_s"][-1] >= 3.0 - 0.02 - 1e-9


HOLD_XML = """<mujoco><worldbody><body name="a"><joint name="h" type="hinge" axis="0 1 0"/>
<geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/></body>
<body name="s" pos="1 0 0"><joint name="sl" type="slide" axis="1 0 0"/><geom type="box" size="0.05 0.05 0.05"/></body>
</worldbody><tendon><fixed name="t"><joint joint="sl" coef="0.5"/></fixed></tendon><actuator>
<position name="pj" joint="h" kp="50" gear="2"/>
<general name="pt" tendon="t" gainprm="0.01" biastype="affine" biasprm="0 -100 -1" ctrllimited="true" ctrlrange="0 5"/>
</actuator></mujoco>"""


def test_hold_ctrl_position_actuators_hold_their_length():
    # joint (gear 2) and tendon position actuators: the stop command is the ctrl whose target is the current
    # length (zero servo force at rest), clipped to ctrlrange
    import mujoco
    from spec2mpc.mpc.sampling.stages import hold_ctrl
    m = mujoco.MjModel.from_xml_string(HOLD_XML)
    d = mujoco.MjData(m)
    d.qpos[:] = [0.3, 0.04]  # tendon length 0.02 -> ctrl 200, clipped to 5
    mujoco.mj_forward(m, d)
    u = hold_ctrl(m, d)
    assert np.isclose(u[0], 0.6)  # gear 2: length = 2 qpos
    assert np.isclose(u[1], 5.0)
    d.qpos[1] = 0.0004  # length 2e-4 -> ctrl 2, inside the range: no servo force
    mujoco.mj_forward(m, d)
    u = hold_ctrl(m, d)
    d.ctrl[:] = u
    mujoco.mj_forward(m, d)
    assert np.isclose(u[1], 2.0) and abs(d.actuator_force[1]) < 1e-9
    assert abs(d.actuator_force[0] - m.actuator_biasprm[0, 2] * d.actuator_velocity[0]) < 1e-9


def test_hold_ctrl_keeps_panda_gripper_open():
    # the panda gripper (tendon transmission) stays open through the stop command (was commanded closed, 0)
    import mujoco
    from types import SimpleNamespace
    env = MjSimEnv(_robot("arm", "panda"))
    env.mpc = SimpleNamespace(dt=0.02)
    env.reset_world(FLAT, Scene([], None, 0.0), 0)
    from spec2mpc.mpc.sampling.stages import hold_ctrl
    m, d = env.m, env.d
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
    u = hold_ctrl(m, d)
    u[g] = 255.0
    for _ in range(int(1.0 / m.opt.timestep)):  # open
        d.ctrl[:] = u
        mujoco.mj_step(m, d)
    w = d.actuator_length[g]
    u = hold_ctrl(m, d)
    for _ in range(int(1.0 / m.opt.timestep)):  # stop
        d.ctrl[:] = u
        mujoco.mj_step(m, d)
    assert w > 0.03 and abs(d.actuator_length[g] - w) < 1e-3


def test_footprint_pad_covers_the_nav_collision_geoms():
    # clearance is measured from the base frame point: the pad must reach the corners of the collision geoms
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    from spec2mpc.mpc.sampling.stages import footprint_circles, footprint_radius
    for fam, name, half in [("rover2d", "rover2d", (0.25, 0.2)), ("mobile_base", "omni", (0.3, 0.25)),
                            ("mobile_base", "diffdrive", (0.25, 0.0))]:
        rb = _robot(fam, name)
        assert footprint_radius(rb) >= np.hypot(*half)
        mpc = SamplingMPC(rb)
        assert mpc.clear_pad == footprint_circles(rb)[1]  # user-approved 2026-11-08: circles covering the box
        t = mpc.pad_clearance(Term("clearance", ["robot", "scene"], {"margin_m": 0.2}))
        assert np.isclose(t.params["margin_m"], 0.2 + mpc.clear_pad)
        assert mpc.pad_clearance(Term("smooth", [], {})).params == {}
    assert SamplingMPC(_robot("arm", "panda")).clear_pad == 0.0


def test_floor_obstacles_keep_the_goal_reachable():
    # every obstacle leaves room for the footprint plus the clearance floor around the goal and dock slot centres
    from spec2mpc.mpc.sampling.stages import footprint_radius
    from spec2mpc.tasks.scenes import _box_dist_xy, make_scene
    for fam, name in [("rover2d", "rover2d"), ("mobile_base", "omni"), ("mobile_base", "diffdrive")]:
        rb = _robot(fam, name)
        gap = footprint_radius(rb) + rb.floors["min_clearance_m"]
        for seed in range(12):
            sc = make_scene("floor_obstacles", rb, seed)[1]
            tg = [sc.get("goal_0").pose[:2], sc.get("dock_0_slot").pose[:2]]
            for e in sc.entities:
                if e.id.startswith("obstacle_"):
                    q = e.pose[3:7]
                    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                    assert min(_box_dist_xy(t, e.pose[:2], e.extent, yaw) for t in tg) >= gap, (name, seed, e.id)


def test_nav_success_needs_zero_obstacle_contacts(tmp_path):
    import json
    from spec2mpc.executor.sft import oracle_to_sft
    from spec2mpc.oracle.search import obstacle_contact_steps
    tr = {"contacts": [[("robot:base", "floor", 0.0)], [("robot:base", "obstacle_4", 0.0)],
                       [("obstacle_1", "floor", 0.0), ("robot:base", "obstacle_4", 0.0)]]}
    assert obstacle_contact_steps(tr) == 2 and obstacle_contact_steps({"contacts": tr["contacts"][:1]}) == 0
    prog = Program([Stage([], Term("timeout", [], {"t_s": 1.0}))]).to_json()
    pubs = []
    for tid, fam, sc in [("a", "rover2d", {"success": True, "obstacle_contacts": 0}),
                         ("b", "rover2d", {"success": True, "obstacle_contacts": 3}),
                         ("c", "mobile_base", {"success": True}), ("d", "arm", {"success": True})]:
        (tmp_path / f"{tid}.json").write_text(json.dumps({"family": fam, "best": prog, "best_score": sc}))
        pubs.append({"task_id": tid, "command": "go", "robot": {}, "scene": {}})
    assert [r["command"] for r in oracle_to_sft(tmp_path, pubs)] == ["go", "go"]
    kept = {p["task_id"] for p in pubs if oracle_to_sft(tmp_path, [p])}
    assert kept == {"a", "d"}


def test_obstacle_contact_steps_skips_ground_and_payload():
    # Task 27: source-scene ground logs as "world" and the quadruped payload_0 rides on the robot; neither is an obstacle
    from spec2mpc.oracle.search import obstacle_contact_steps
    tr = {"contacts": [[("world", "robot:wheel_l", 1.0)], [("payload_0", "robot:base", 1.0)],
                       [("robot:base", "obstacle_0", 1.0), ("world", "robot:foot", 1.0)]]}
    assert obstacle_contact_steps(tr) == 1

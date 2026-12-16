"""Hold the last gripper command: a stage (or program) without a gripper term keeps the gripper's last pin."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.core import Program, Scene, Stage, Term
from spec2mpc.robots.v2 import load_robot, robot_frames_as_entities

T1 = Term("timeout", [], {"t_s": 1.0})
CLOSE = Stage([Term("gripper", ["close"], {})], T1)
OPEN = Stage([Term("gripper", ["open"], {})], T1)
FREE = Stage([Term("smooth", [], {})], T1)  # no gripper term


@pytest.fixture(scope="module")
def panda():
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    r = load_robot("arm", "panda", 0)
    mpc = SamplingMPC(r, n_samples=4)
    return mpc, Scene(robot_frames_as_entities(r, mpc.m.qpos0), None, 0.0)


def _run_stages(mpc, scene, stages):
    mpc.set_program(Program(stages), scene)
    for st in stages:
        mpc._enter_stage(scene, st)


def test_free_stage_after_close_keeps_the_gripper_closed(panda):
    mpc, scene = panda
    mpc.reset_gripper()
    _run_stages(mpc, scene, [CLOSE, FREE])
    assert mpc._fixed[mpc.gripper].all()
    assert np.allclose(mpc._fixed_val[mpc.gripper], 0.0)  # panda: 0 closes, 255 opens


def test_free_stage_controls_hold_the_closed_gripper(panda):
    # the control the solver returns in the gripper-free stage keeps the closed command
    mpc, scene = panda
    mpc.reset_gripper()
    mpc.set_program(Program([Stage([Term("gripper", ["close"], {})], Term("timeout", [], {"t_s": 0.0})),
                             Stage([Term("smooth", [], {})], Term("timeout", [], {"t_s": 5.0}))]), scene)
    from spec2mpc.mpc.sampling.solver import _actuated_joints
    q, v = mpc.m.qpos0.copy(), np.zeros(mpc.m.nv)
    for j in _actuated_joints(mpc.m, mpc.gripper[0]):  # fingers start open: a free gripper would stay open
        q[mpc.m.jnt_qposadr[j]] = mpc.m.jnt_range[j, 1]
    u = mpc.step(q, v, scene)
    assert mpc.stage_index == 1
    assert np.allclose(u[mpc.gripper], 0.0)


def test_explicit_gripper_term_overrides_the_held_command(panda):
    mpc, scene = panda
    mpc.reset_gripper()
    _run_stages(mpc, scene, [CLOSE, FREE, OPEN])
    assert mpc._fixed[mpc.gripper].all()
    assert np.allclose(mpc._fixed_val[mpc.gripper], 255.0)
    _run_stages(mpc, scene, [OPEN, FREE, CLOSE])
    assert np.allclose(mpc._fixed_val[mpc.gripper], 0.0)


def test_next_program_keeps_the_command_until_reset(panda):
    # the next command's program (no gripper term) still holds the grasp; a new episode forgets it
    mpc, scene = panda
    mpc.reset_gripper()
    _run_stages(mpc, scene, [CLOSE])
    _run_stages(mpc, scene, [FREE])
    assert mpc._fixed[mpc.gripper].all() and np.allclose(mpc._fixed_val[mpc.gripper], 0.0)
    mpc.reset_gripper()
    _run_stages(mpc, scene, [FREE])
    assert not mpc._fixed.any()


def test_free_stage_without_a_prior_command_leaves_the_gripper_free(panda):
    mpc, scene = panda
    mpc.reset_gripper()
    _run_stages(mpc, scene, [FREE, FREE])
    assert not mpc._fixed.any()


def test_bench_episode_start_resets_the_gripper():
    # BenchSimEnv reuses one planner across episodes: its first program of an episode clears the held command
    from spec2mpc.bench.client import BenchSimEnv

    class Ctl:
        status, resets = "done", 0

        def reset_gripper(self):
            self.resets += 1

        def set_program(self, program, scene):
            pass

        def step(self, qpos, qvel, scene):
            return np.zeros(1)

    class Obs:
        qpos, qvel = np.zeros(1), None

    class Bench:
        name, robot, control_dt_s, max_s = "b", None, 0.1, 1.0

        def reset(self, seed):
            return Obs()

        def step(self, u):
            return Obs(), False

    ctl = Ctl()
    env = BenchSimEnv(Bench(), lambda o, r: None, lambda r: ctl)
    env.reset(0)
    env.run_program(Program([FREE]), 1.0)
    env.run_program(Program([FREE]), 1.0)
    assert ctl.resets == 1
    env.reset(1)
    env.run_program(Program([FREE]), 1.0)
    assert ctl.resets == 2

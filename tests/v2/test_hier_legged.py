"""Task 21: opt-in hierarchical legged solver (configs/v2/mpc/sampling.yaml legged_solver: hier)."""
from __future__ import annotations

import numpy as np
import pytest

from spec2mpc.core import Entity, Program, Scene, Stage, Term
from spec2mpc.mpc.sampling import solver as S

FLAT = ('<mujoco model="flat"><worldbody><body name="floor"><geom name="floor_g0" type="plane" size="100 100 0.1"/>'
        '</body></worldbody></mujoco>')


def _robot(family: str, name: str):
    from spec2mpc.robots.v2 import build_model, load_robot
    try:
        r = load_robot(family, name, None)
        build_model(r)
    except Exception as e:  # noqa: BLE001 (menagerie missing on this machine)
        pytest.skip(f"robot {family}/{name} unavailable: {e}")
    return r


@pytest.fixture
def hier_on(monkeypatch):
    real = S.load_cfg
    monkeypatch.setattr(S, "load_cfg", lambda fam: {**real(fam), "legged_solver": "hier"})


def test_default_is_hier_for_policy_robots_only():
    from spec2mpc.mpc.sampling.hier import HierMPC
    assert S.load_cfg("humanoid")["legged_solver"] == "hier"
    assert S.load_cfg("quadruped")["legged_solver"] == "hier"
    assert isinstance(S.make_solver(_robot("quadruped", "go2")), HierMPC)
    assert isinstance(S.make_solver(_robot("humanoid", "h1")), HierMPC)
    assert isinstance(S.make_solver(_robot("quadruped", "spot")), HierMPC)


def test_policy_weights_load():
    from spec2mpc.mpc.sampling.hier import LOCO, POLICIES
    from spec2mpc.mpc.sampling.lowlevel import MLP
    for name, n_obs, n_act in (("g1", 103, 29), ("go2", 48, 12), ("h1", 113, 19), ("spot", 81, 12)):
        pi = MLP(str(LOCO / POLICIES[name][1]))
        a = pi(np.zeros(n_obs))
        assert a.shape == (n_act,) and np.all(np.abs(a) <= 1.0)


def test_flag_routes_only_robots_with_policies(hier_on):
    from spec2mpc.mpc.sampling.hier import HierMPC, has_policy
    assert isinstance(S.make_solver(_robot("humanoid", "g1")), HierMPC)
    assert not has_policy(_robot("quadruped", "anymal_c"))  # no weights: make_solver keeps SamplingMPC


@pytest.mark.slow
@pytest.mark.parametrize("family,name", [("humanoid", "g1"), ("quadruped", "go2"), ("humanoid", "h1"),
                                         ("quadruped", "spot")])
def test_hier_walks_to_goal(hier_on, family, name):
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.hier import HierMPC
    env = MjSimEnv(_robot(family, name))
    start = env.reset_world(FLAT, Scene([], None, 0.0), 0).get("base").pose[:3]
    goal = Entity("goal", "goal", "region", np.r_[start + [1.5, 0.0, 0.0], 1.0, 0.0, 0.0, 0.0], np.full(3, 0.3), None,
                  None)
    env.reset_world(FLAT, Scene([goal], None, 0.0), 0)
    assert isinstance(env.mpc, HierMPC)
    prog = Program([Stage([Term("pose_to", ["base", "goal"], {}), Term("balance", [], {}), Term("gait", ["walk"], {})],
                          Term("dist_below", ["base", "goal"], {"d": 0.3}))])
    ep = env.run_program(prog, 10.0)
    z = ep.trace["entity_pose/base"][:, 2]
    assert z.min() > 0.6 * start[2], f"{name} fell"
    assert ep.status == "done", f"{name}: {np.linalg.norm(ep.trace['entity_pose/base'][-1, :3] - goal.pose[:3]):.2f} m"


def _region(name, xy, half):
    return Entity(name, name, "region", np.r_[xy, 0.79, 1.0, 0.0, 0.0, 0.0], np.r_[half, half, 0.5], None, None)


def test_deadband_scales_with_goal_region(hier_on):
    mpc = S.make_solver(_robot("humanoid", "g1"))
    mpc.program, mpc.stage_index = Program([Stage([Term("pose_to", ["base", "goal"], {})],
                                                  Term("timeout", [], {"t_s": 1.0}))]), 0
    b = np.zeros(3)
    # small goal near the start (locomujoco onesteplong): r = 0.5 * 0.12 = 0.06 m, so the robot still walks to it
    small = Scene([_region("goal", [0.31, 0.0], 0.12)], None, 0.0)
    assert not mpc._in_deadband(small, b)
    assert mpc._in_deadband(small, np.array([0.26, 0.0, 0.0]))
    # large goal: r = min(0.3, 0.5 * 1.0) = 0.3 m
    big = Scene([_region("goal", [0.0, 0.0], 1.0)], None, 0.0)
    assert mpc._in_deadband(big, np.array([0.29, 0.0, 0.0])) and not mpc._in_deadband(big, np.array([0.31, 0.0, 0.0]))


@pytest.mark.slow
def test_hier_stop_command_inside_deadband(hier_on):
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.hier import CALIB
    env = MjSimEnv(_robot("humanoid", "g1"))
    start = env.reset_world(FLAT, Scene([], None, 0.0), 0).get("base").pose[:3]
    env.reset_world(FLAT, Scene([_region("goal", start[:2], 0.5)], None, 0.0), 0)
    prog = Program([Stage([Term("pose_to", ["base", "goal"], {})], Term("timeout", [], {"t_s": 2.0}))])
    env.run_program(prog, 2.5)
    cmds = np.array(env.mpc.cmd_log)[:, 2:5]
    assert np.allclose(cmds, CALIB["g1"]["stop"])


@pytest.mark.slow
def test_hier_walks_to_small_goal_near_start(hier_on):
    from spec2mpc.mpc.sampling.env import MjSimEnv
    env = MjSimEnv(_robot("humanoid", "g1"))
    start = env.reset_world(FLAT, Scene([], None, 0.0), 0).get("base").pose[:3]
    env.reset_world(FLAT, Scene([_region("goal", start[:2] + [0.31, 0.0], 0.12)], None, 0.0), 0)
    prog = Program([Stage([Term("pose_to", ["base", "goal"], {})], Term("dist_below", ["base", "goal"], {"d": 0.12}))])
    ep = env.run_program(prog, 8.0)
    assert ep.status == "done", f"{np.linalg.norm(ep.trace['entity_pose/base'][-1, :2] - start[:2] - [0.31, 0.0]):.2f} m"


def test_hier_replan_pinned_to_cpu(hier_on, monkeypatch):
    # Task 27: CPU is the canonical platform for HierMPC (GPU and CPU replays of one program split); every replan
    # runs with the CPU as JAX default device, so a host with CUDA reproduces the CPU search and replays
    import jax
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.mpc.sampling.hier import HierMPC
    seen, real = [], HierMPC._replan
    monkeypatch.setattr(HierMPC, "_replan", lambda self, sc: (seen.append(jax.config.jax_default_device), real(self, sc)))
    env = MjSimEnv(_robot("humanoid", "g1"))
    start = env.reset_world(FLAT, Scene([], None, 0.0), 0).get("base").pose[:3]
    env.reset_world(FLAT, Scene([_region("goal", start[:2] + [1.0, 0.0], 0.3)], None, 0.0), 0)
    env.run_program(Program([Stage([Term("pose_to", ["base", "goal"], {})], Term("timeout", [], {"t_s": 0.3}))]), 0.3)
    assert seen and all(d is not None and d.platform == "cpu" for d in seen)
    assert {d.platform for d in env.mpc.key.devices()} == {"cpu"}

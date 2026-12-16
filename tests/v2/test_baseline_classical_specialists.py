"""Unit and offline closed-loop rollout tests for classical specialist baselines."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.baselines.classical_specialists import (
    CFG_PATH,
    EVAL_SEEDS,
    MT10_TASKS,
    PLAN_SEEDS,
    STANDARD_EPISODE_KEYS,
    Arm6DOFKinematics,
    BARNTunedDWABaseline,
    CommonRoadReactivePlannerBaseline,
    Costmap2DGrid,
    IDMMOBILBaseline,
    MetaWorldScriptedClassicalBaseline,
    MoveItStyleArmBaseline,
    Nav2MPPIBaseline,
    NumpyOBBCollisionChecker,
    NumpyQuarticTrajectory,
    NumpyQuinticTrajectory,
    NumpyRectOBB,
    NumpyTimeVariantCollisionObject,
    ObstacleTracker,
    QuinticJTC,
    load_classical_config,
)
from spec2mpc.core import Entity, Scene

REPO = Path(__file__).resolve().parents[2]


def _assert_standard_episode(ep: dict, expected_baseline: str, expected_seed: int) -> None:
    assert set(ep.keys()) == set(STANDARD_EPISODE_KEYS)
    assert ep["baseline"] == expected_baseline
    assert ep["seed"] == expected_seed
    assert isinstance(ep["success"], bool)
    assert ep["final_success"] is None or isinstance(ep["final_success"], bool)
    assert isinstance(ep["score"], float)
    assert isinstance(ep["collisions"], int)
    assert ep["min_clearance_m"] is None or isinstance(ep["min_clearance_m"], float)
    assert isinstance(ep["wall_s"], float) and ep["wall_s"] >= 0.0
    assert ep["api_cost_usd"] == 0.0
    assert ep["tokens_in"] == 0
    assert ep["tokens_out"] == 0
    assert isinstance(ep["metadata"], dict)
    assert "controller_description" in ep["metadata"]


def _make_synthetic_barn_scene(robot_name: str = "rover2d") -> Scene:
    route_pts = np.array([[0.0, 0.0, 0.0], [2.5, 0.45, 0.0], [5.0, -0.45, 0.0], [7.5, 0.2, 0.0], [9.5, 0.0, 0.0]])
    obs_pts = [(2.2, -0.55), (2.8, 1.35), (4.7, 0.55), (5.3, -1.35), (7.2, -0.75), (7.8, 1.15)]
    entities = [
        Entity("base", robot_name, "robot_frame", np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), None, None, None),
        Entity("route", "route", "path", np.zeros(7), None, route_pts, None),
        Entity("goal", "goal", "region", np.array([9.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), None, None, None),
    ]
    for idx, (ox, oy) in enumerate(obs_pts):
        entities.append(
            Entity(
                f"obstacles:cyl_{idx}",
                "obstacle",
                "object",
                np.array([ox, oy, 0.25, 1.0, 0.0, 0.0, 0.0]),
                np.array([0.075, 0.075, 0.25]),
                None,
                None,
            )
        )
    return Scene(entities=entities, image=None, t_s=0.0)


def test_zero_leakage_and_lazy_optional_imports():
    target_py = REPO / "spec2mpc" / "baselines" / "classical_specialists.py"
    src = target_py.read_text()
    tree = ast.parse(src)

    forbidden_prefixes = ("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle")
    optional_pkgs = {"mujoco", "metaworld", "commonroad_rp", "commonroad_dc", "openpi", "lerobot", "tdmpc2", "robosuite"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(forbidden_prefixes), f"Forbidden import: {mod}"

    # Top-level statements must never import optional packages
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert alias.name.split(".")[0] not in optional_pkgs
        elif isinstance(stmt, ast.ImportFrom):
            mod = (stmt.module or "").split(".")[0]
            assert mod not in optional_pkgs

    forbidden_str = "cards/" + "test"
    for p in (target_py, CFG_PATH, Path(__file__)):
        assert forbidden_str not in p.read_text()

    assert EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert PLAN_SEEDS == (100, 101)
    assert set(EVAL_SEEDS).isdisjoint(set(PLAN_SEEDS))


def test_config_loads_and_matches_seed_contract():
    cfg = load_classical_config()
    assert tuple(cfg["seeds"]["eval_seeds"]) == EVAL_SEEDS
    assert tuple(cfg["seeds"]["plan_seeds"]) == PLAN_SEEDS
    assert set(cfg["robots"].keys()) == {"rover2d", "omni", "spot"}


@pytest.mark.parametrize("robot_name", ["rover2d", "omni", "spot"])
@pytest.mark.parametrize("mode", ["dwa_tuned", "appld"])
def test_barn_tuned_dwa_5seed_rollouts_and_nav2_bridge(robot_name: str, mode: str):
    scene = _make_synthetic_barn_scene(robot_name)
    ctrl = BARNTunedDWABaseline(robot_name=robot_name, mode=mode)
    ctrl.reset(scene, seed=0)
    cmd = ctrl.step((0.0, 0.0, 0.0, 0.2, 0.0, 0.0))
    assert cmd.shape == (3,)
    assert np.all(np.isfinite(cmd))

    bridge = ctrl.to_nav2_bridge_spec(scene, goal_type="go_to")
    assert "legs" in bridge and "static_map" in bridge and "scan_ranges" in bridge and "nav2_params" in bridge
    expected_mm = "Omni" if robot_name in ("omni", "spot") else "DiffDrive"
    assert bridge["nav2_params"]["controller_server"]["ros__parameters"]["FollowPath"]["motion_model"] == expected_mm

    if mode == "dwa_tuned":
        results = ctrl.run_5_seeds(scene, episode_id=f"barn_{robot_name}_s", max_steps=350)
        assert len(results) == 5
        for seed, ep in zip(EVAL_SEEDS, results):
            _assert_standard_episode(ep, "barn_tuned_dwa", seed)
            assert ep["success"] is True, f"DWA failed on {robot_name} seed={seed}: {ep}"
            assert ep["collisions"] == 0


@pytest.mark.parametrize("robot_name", ["rover2d", "omni", "spot"])
def test_nav2_mppi_5seed_rollouts(robot_name: str):
    scene = _make_synthetic_barn_scene(robot_name)
    variant = "fast" if robot_name == "rover2d" else "official"
    ctrl = Nav2MPPIBaseline(robot_name=robot_name, variant=variant, batch_size=350)
    results = ctrl.run_5_seeds(scene, episode_id=f"mppi_{robot_name}", max_steps=700)
    assert len(results) == 5
    for seed, ep in zip(EVAL_SEEDS, results):
        _assert_standard_episode(ep, "nav2_mppi", seed)
        assert ep["success"] is True, f"Nav2 MPPI failed on {robot_name} seed={seed}: {ep}"
        assert ep["collisions"] == 0


def test_costmap2d_grid_box_and_cylinder_clearance():
    grid = Costmap2DGrid(
        obs_xy=np.array([[2.0, 0.0]]),
        box_obstacles=[(4.0, 1.0, 0.5, 0.2, math.pi / 4.0)],
    )
    assert grid.point_clearance(0.0, 0.0) > 1.0
    assert grid.point_clearance(2.0, 0.0) < 0.0
    assert grid.point_clearance(4.0, 1.0) < 0.0


def test_frenet_polynomials_sat_obb_and_causal_tracker():
    q5 = NumpyQuinticTrajectory(0.0, 2.0, np.array([1.0, 0.2, 0.0]), np.array([3.0, 0.0, 0.0]))
    assert q5.calc_position(0.0, 0.0, 0.0, 0.0, 0.0) == pytest.approx(1.0)
    assert q5.calc_position(2.0, 4.0, 8.0, 16.0, 32.0) == pytest.approx(3.0)
    assert q5.calc_velocity(2.0, 4.0, 8.0, 16.0) == pytest.approx(0.0)

    q4 = NumpyQuarticTrajectory(0.0, 2.0, np.array([0.0, 2.0, 0.0]), np.array([10.0, 0.0]))
    assert q4.calc_velocity(2.0, 4.0, 8.0, 16.0) == pytest.approx(10.0)

    cc = NumpyOBBCollisionChecker()
    tv_obs = NumpyTimeVariantCollisionObject(0)
    tv_obs.append_obstacle(NumpyRectOBB(1.0, 0.5, 0.0, 5.0, 0.0))
    tv_obs.append_obstacle(NumpyRectOBB(1.0, 0.5, 0.0, 6.0, 0.0))
    cc.add_collision_object(tv_obs)

    tv_ego_hit = NumpyTimeVariantCollisionObject(0)
    tv_ego_hit.append_obstacle(NumpyRectOBB(1.0, 0.5, 0.0, 5.2, 0.2))
    tv_ego_hit.append_obstacle(NumpyRectOBB(1.0, 0.5, 0.0, 6.0, 0.0))
    assert cc.collide(tv_ego_hit) is True

    tv_ego_clear = NumpyTimeVariantCollisionObject(0)
    tv_ego_clear.append_obstacle(NumpyRectOBB(1.0, 0.5, 0.0, 5.2, 3.0))
    tv_ego_clear.append_obstacle(NumpyRectOBB(1.0, 0.5, 0.0, 6.0, 3.0))
    assert cc.collide(tv_ego_clear) is False

    # Causal obstacle velocity estimation (zero future leakage)
    tracker = ObstacleTracker()
    sc0 = Scene([Entity("car1", "car", "object", np.array([10.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), np.array([2.0, 0.9, 0.7]), None, None)], None, 0.0)
    sc1 = Scene([Entity("car1", "car", "object", np.array([10.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), np.array([2.0, 0.9, 0.7]), None, None)], None, 0.1)
    out0 = tracker.update(sc0)
    assert np.allclose(out0[0]["vel"], [0.0, 0.0])
    out1 = tracker.update(sc1)
    assert out1[0]["vel"][0] > 2.0


def test_commonroad_reactive_planner_5seed_rollouts():
    planner = CommonRoadReactivePlannerBaseline(use_official_if_available=True)
    results = planner.run_5_seeds(episode_id="cr_rp_synthetic", max_steps=280, dt=0.05)
    assert len(results) == 5
    for seed, ep in zip(EVAL_SEEDS, results):
        _assert_standard_episode(ep, "commonroad_reactive_planner", seed)
        assert ep["collisions"] == 0
        assert ep["success"] is True, f"CommonRoad RP failed on seed={seed}: {ep}"


def test_idm_mobil_5seed_rollouts():
    idm = IDMMOBILBaseline()
    # Verify IDM braking behavior when close to a slow leader vs free road
    a_free = idm._idm_accel(v=10.0, gap=100.0, dv=0.0, v0=12.0)
    a_close = idm._idm_accel(v=10.0, gap=4.0, dv=8.0, v0=12.0)
    assert a_free > 0.0 and a_close < -2.0

    results = idm.run_5_seeds(episode_id="idm_mobil_synthetic", max_steps=280, dt=0.05)
    assert len(results) == 5
    for seed, ep in zip(EVAL_SEEDS, results):
        _assert_standard_episode(ep, "idm_mobil", seed)
        assert ep["collisions"] == 0
        assert ep["success"] is True, f"IDM+MOBIL failed on seed={seed}: {ep}"


def test_moveit_style_arm_ik_rrt_bridge_and_5seed_rollouts():
    kin = Arm6DOFKinematics()
    q0 = np.array([0.0, 0.25, 0.35, -0.25, 0.0, 0.0])
    target = np.array([0.45, 0.22, 0.58])
    q_sol, ok = kin.solve_ik(target, q0)
    assert ok is True
    assert np.linalg.norm(kin.fk(q_sol) - target) < 0.01

    jtc = QuinticJTC(np.vstack([q0, q_sol]), duration_s=1.0)
    assert np.allclose(jtc(0.0), q0)
    assert np.allclose(jtc(1.5), q_sol)

    # Bridge to spec2mpc.baselines.moveit_v2 for reach & open_drawer
    arm = MoveItStyleArmBaseline()
    reach_sc = Scene(
        entities=[
            Entity("mug_0", "mug", "object", np.array([0.42, 0.18, 0.44, 1.0, 0.0, 0.0, 0.0]), np.array([0.04, 0.04, 0.05]), None, None),
            Entity("pillar_0", "pillar", "fixture", np.array([0.42, 0.0, 0.50, 1.0, 0.0, 0.0, 0.0]), np.array([0.04, 0.04, 0.14]), None, None),
        ],
        image=None,
        t_s=0.0,
    )
    bridge_reach = arm.build_moveit_bridge_plan("Reach above the red mug", reach_sc, goal_type="reach")
    assert bridge_reach["ok"] is True
    assert bridge_reach["target_id"] == "mug_0"
    assert bridge_reach["goals"][0][1][2] == pytest.approx(0.44 + 0.05 + 0.10)

    drawer_sc = Scene(
        entities=[
            Entity("drawer_0", "drawer", "fixture", np.array([0.6, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]), np.array([0.2, 0.15, 0.05]), None, None),
            Entity("drawer_0_handle", "handle", "fixture", np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]), np.array([0.02, 0.05, 0.02]), None, "drawer_0"),
        ],
        image=None,
        t_s=0.0,
    )
    bridge_dr = arm.build_moveit_bridge_plan("Open the drawer", drawer_sc, goal_type="open_drawer")
    assert bridge_dr["ok"] is True
    assert len(bridge_dr["goals"]) == 3

    results = arm.run_5_seeds(episode_id="moveit_arm_synthetic", max_steps=220, dt=0.02)
    assert len(results) == 5
    for seed, ep in zip(EVAL_SEEDS, results):
        _assert_standard_episode(ep, "moveit_style_arm", seed)
        assert ep["collisions"] == 0
        assert ep["success"] is True, f"MoveIt-style arm failed on seed={seed}: {ep}"


@pytest.mark.parametrize("task_name", ["reach-v3", "push-v3", "pick-place-v3", "drawer-open-v3", "button-press-topdown-v3"])
def test_metaworld_scripted_classical_5seed_rollouts(task_name: str):
    mw = MetaWorldScriptedClassicalBaseline(task_name=task_name)
    mw.reset(task_name, seed=0)
    act = mw.step({"ee_pos": [0.0, 0.6, 0.25], "obj_pos": [0.05, 0.72, 0.05], "goal_pos": [-0.08, 0.85, 0.12]})
    assert act.shape == (4,) and np.all(np.abs(act) <= 1.0 + 1e-9)

    results = mw.run_5_seeds()
    assert len(results) == 5
    for seed, ep in zip(EVAL_SEEDS, results):
        _assert_standard_episode(ep, "metaworld_scripted_classical", seed)
        assert ep["success"] is True, f"MetaWorld scripted failed on {task_name} seed={seed}: {ep}"


def test_metaworld_all_mt10_tasks_step_valid():
    for task in MT10_TASKS:
        mw = MetaWorldScriptedClassicalBaseline(task_name=task)
        mw.reset(task, seed=0)
        act = mw.step(np.zeros(39, dtype=np.float64))
        assert act.shape == (4,)
        assert np.all(np.isfinite(act))

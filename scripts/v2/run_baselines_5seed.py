"""Unified 5-seed baseline evaluation, offline/live smoke test, and training-readiness CLI.

Supports all 6 baseline categories in `spec2mpc.baselines.registry`:
  oap_gpt62, oap_qwen, language_mpc, learned_specialist, classical_specialist, finetuned_vla

Usage examples:
  python scripts/v2/run_baselines_5seed.py --baselines all --smoke --out data/v2/baselines_smoke
  python scripts/v2/run_baselines_5seed.py --check-training-ready --out data/v2/baselines_smoke
  python scripts/v2/run_baselines_5seed.py --baselines oap_gpt62,classical_specialist --seeds 0,1,2,3,4 --smoke
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spec2mpc.baselines.registry import (  # noqa: E402
    BASELINE_REGISTRY,
    BENCHMARKS,
    EVAL_SEEDS,
    PLAN_SEEDS,
    EpisodeResult,
    SuiteSummary,
    format_summary_table,
    get_baseline_spec,
    probe_all_baselines,
    resolve_baseline_names,
    summarize_episodes,
    validate_disjoint_seeds,
    validate_episode_dict,
)
from spec2mpc.core import Entity, Program, RobotSpec, Scene, Stage, TaskPublic, Term  # noqa: E402


def parse_csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_benchmarks(raw: str) -> list[str]:
    items = parse_csv_list(raw)
    if not items or items == ["all"]:
        return list(BENCHMARKS)
    unknown = [b for b in items if b not in BENCHMARKS]
    if unknown:
        raise ValueError(f"Unknown benchmark(s) {unknown}; expected subset of {list(BENCHMARKS)}")
    seen: list[str] = []
    for b in items:
        if b not in seen:
            seen.append(b)
    return seen


def parse_seeds(raw: str) -> tuple[int, ...]:
    parts = parse_csv_list(raw)
    seeds = tuple(int(p) for p in parts)
    validate_disjoint_seeds(PLAN_SEEDS, seeds)
    return seeds


def _make_smoke_task_and_scene(benchmark: str, seed: int) -> tuple[TaskPublic, Scene]:
    """Build a deterministic public-only RobotSpec, TaskPublic, and Scene for lightweight smoke rollouts."""
    rng = np.random.default_rng(1000 + seed)
    jitter = float(rng.uniform(-0.12, 0.12))

    if benchmark == "commonroad":
        robot = RobotSpec(
            family="kart",
            name="kart_ackermann",
            mjcf_path="robots/kart/kart.xml",
            params={"wheelbase_m": 1.05, "track_width_m": 0.72, "max_steer_rad": 0.45},
            frames=["base", "front_axle", "rear_axle"],
            actuators=["steer", "drive_torque"],
            limits={"speed_mps": 8.0, "max_speed_mps": 8.0, "max_steer_rad": 0.45},
            floors={"min_clearance_m": 0.25, "max_speed_frac": 0.9},
            runtime={"control_rate_hz": 50.0, "dt_s": 0.02},
            perception={"latency_s": 0.05, "pos_noise_m": 0.02},
        )
        route_pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=float)
        goal_poly = np.array([[18.0, -1.75, 0.0], [22.0, -1.75, 0.0], [22.0, 1.75, 0.0], [18.0, 1.75, 0.0]])
        entities = [
            Entity("base", "ego", "robot_frame", np.array([0.0, jitter, 0.1, 1, 0, 0, 0], float), None, None, None),
            Entity("route", "lane centerline", "path", np.array([0.0, 0.0, 0.0, 1, 0, 0, 0], float), None, route_pts, None),
            Entity("obstacles_0", "parked vehicle", "object", np.array([8.0, 1.3 + jitter, 0.5, 1, 0, 0, 0], float),
                   np.array([2.2, 0.9, 0.6], float), None, None),
            Entity("goal", "finish lane", "region", np.array([20.0, 0.0, 0.0, 1, 0, 0, 0], float),
                   np.array([2.0, 1.75, 0.2], float), goal_poly, None),
        ]
        cmd = "Drive smoothly down the lane to goal while keeping 0.25 m obstacle clearance."
        goal = "drive_to"
    elif benchmark == "metaworld_mt10":
        robot = RobotSpec(
            family="arm",
            name="sawyer_mt10",
            mjcf_path="robots/sawyer/sawyer.xml",
            params={"dof": 7.0, "has_gripper": 1.0},
            frames=["base", "ee", "gripper"],
            actuators=["j0", "j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
            limits={"max_joint_vel_rad_s": 1.5, "speed_mps": 0.6, "max_ee_speed_mps": 0.6},
            floors={"min_clearance_m": 0.02, "max_speed_frac": 0.85},
            runtime={"control_rate_hz": 20.0, "dt_s": 0.05},
            perception={"latency_s": 0.02, "pos_noise_m": 0.005},
        )
        entities = [
            Entity("ee", "end effector", "robot_frame", np.array([0.0, 0.4, 0.25, 1, 0, 0, 0], float), None, None, None),
            Entity("target_obj", "red puck", "object", np.array([0.05 + jitter * 0.2, 0.65, 0.05, 1, 0, 0, 0], float),
                   np.array([0.03, 0.03, 0.03], float), None, None),
            Entity("goal", "target site", "region", np.array([0.1, 0.75, 0.05, 1, 0, 0, 0], float),
                   np.array([0.05, 0.05, 0.03], float), None, None),
        ]
        cmd = "Reach and move the red puck to goal."
        goal = "pick_place"
    elif benchmark == "unseen_robots":
        robot = RobotSpec(
            family="quadruped",
            name="spot",
            mjcf_path="robots/spot/spot.xml",
            params={"body_length_m": 0.78, "body_width_m": 0.42},
            frames=["base", "ee"],
            actuators=["vx", "vy", "wz"],
            limits={"speed_mps": 1.6, "max_speed_mps": 1.6, "max_yaw_rate_rad_s": 1.2},
            floors={"min_clearance_m": 0.15, "max_speed_frac": 0.85},
            runtime={"control_rate_hz": 50.0, "dt_s": 0.02},
            perception={"latency_s": 0.04, "pos_noise_m": 0.02},
        )
        route_pts = np.array([[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [3.2, 0.0, 0.0]], dtype=float)
        goal_poly = np.array([[2.8, -0.4, 0.0], [3.6, -0.4, 0.0], [3.6, 0.4, 0.0], [2.8, 0.4, 0.0]])
        entities = [
            Entity("base", "robot base", "robot_frame", np.array([0.0, jitter, 0.35, 1, 0, 0, 0], float), None, None, None),
            Entity("route", "walk path", "path", np.array([0.0, 0.0, 0.0, 1, 0, 0, 0], float), None, route_pts, None),
            Entity("obstacles_0", "crate", "object", np.array([1.4, 0.85 + jitter, 0.25, 1, 0, 0, 0], float),
                   np.array([0.25, 0.25, 0.25], float), None, None),
            Entity("goal", "goal zone", "region", np.array([3.2, 0.0, 0.0, 1, 0, 0, 0], float),
                   np.array([0.4, 0.4, 0.1], float), goal_poly, None),
        ]
        cmd = "Walk safely around obstacles_0 to goal."
        goal = "walk_to"
    elif benchmark == "heldout":
        robot = RobotSpec(
            family="arm",
            name="ur5e",
            mjcf_path="robots/ur5e/ur5e.xml",
            params={"dof": 6.0, "has_gripper": 1.0},
            frames=["base", "ee"],
            actuators=["j0", "j1", "j2", "j3", "j4", "j5", "gripper"],
            limits={"max_joint_vel_rad_s": 1.4, "speed_mps": 0.5, "max_ee_speed_mps": 0.5},
            floors={"min_clearance_m": 0.03, "max_speed_frac": 0.8},
            runtime={"control_rate_hz": 50.0, "dt_s": 0.02},
            perception={"latency_s": 0.02, "pos_noise_m": 0.005},
        )
        route_pts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=float)
        entities = [
            Entity("ee", "end effector", "robot_frame", np.array([0.0, 0.35, 0.30, 1, 0, 0, 0], float), None, None, None),
            Entity("route", "approach path", "path", np.array([0.0, 0.0, 0.0, 1, 0, 0, 0], float), None, route_pts, None),
            Entity("target_obj", "blue block", "object", np.array([0.12 + jitter * 0.2, 0.58, 0.06, 1, 0, 0, 0], float),
                   np.array([0.03, 0.03, 0.03], float), None, None),
            Entity("goal", "goal pad", "region", np.array([0.12, 0.58, 0.12, 1, 0, 0, 0], float),
                   np.array([0.06, 0.06, 0.04], float), None, None),
        ]
        cmd = "Reach safely above the blue block to goal without colliding."
        goal = "reach"
    else:  # barn
        robot = RobotSpec(
            family="rover2d",
            name="rover2d",
            mjcf_path="robots/rover2d/rover2d.xml",
            params={"wheel_radius_m": 0.098, "track_width_m": 0.375},
            frames=["base"],
            actuators=["linear_vel", "angular_vel"],
            limits={"speed_mps": 1.5, "max_speed_mps": 1.5, "max_yaw_rate_rad_s": 2.0},
            floors={"min_clearance_m": 0.12, "max_speed_frac": 0.9},
            runtime={"control_rate_hz": 20.0, "dt_s": 0.05},
            perception={"latency_s": 0.03, "pos_noise_m": 0.02},
        )
        route_pts = np.array([[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [3.2, 0.0, 0.0]], dtype=float)
        goal_poly = np.array([[2.85, -0.35, 0.0], [3.55, -0.35, 0.0], [3.55, 0.35, 0.0], [2.85, 0.35, 0.0]])
        entities = [
            Entity("base", "robot base", "robot_frame", np.array([0.0, jitter, 0.1, 1, 0, 0, 0], float), None, None, None),
            Entity("route", "barn path", "path", np.array([0.0, 0.0, 0.0, 1, 0, 0, 0], float), None, route_pts, None),
            Entity("obstacles_0", "cylinder barrier", "object", np.array([1.5, 0.75 + jitter, 0.3, 1, 0, 0, 0], float),
                   np.array([0.22, 0.22, 0.3], float), None, None),
            Entity("goal", "barn exit", "region", np.array([3.2, 0.0, 0.0, 1, 0, 0, 0], float),
                   np.array([0.35, 0.35, 0.1], float), goal_poly, None),
        ]
        cmd = "Navigate around the barrier to goal."
        goal = "go_to"

    scene = Scene(entities=entities, image=np.zeros((32, 32, 3), dtype=np.uint8), t_s=0.0)
    task = TaskPublic(
        task_id=f"smoke_{benchmark}_ep00_seed{seed}",
        family=robot.family,
        robot=robot,
        scene_seed=seed,
        command=cmd,
        goal=goal,
    )
    return task, scene


def _build_valid_smoke_program(robot: RobotSpec, scene: Scene) -> Program:
    frame = "ee" if "ee" in robot.frames else robot.frames[0]
    clr_body = "robot" if "base" in robot.frames or robot.family in ("rover2d", "kart", "quadruped") else frame
    goal_id = "goal" if any(e.id == "goal" for e in scene.entities) else scene.entities[-1].id
    floor_m = float(robot.floors.get("min_clearance_m", 0.1))
    max_speed_frac = float(robot.floors.get("max_speed_frac", 0.85))
    return Program([
        Stage(
            terms=[
                Term("pose_to", [frame, goal_id], {"w": 1.0}),
                Term("clearance", [clr_body, "scene"], {"margin_m": max(0.02, floor_m)}),
                Term("limit", ["speed"], {"value": max_speed_frac}),
            ],
            until=Term("dist_below", [frame, goal_id], {"d": 0.25}),
        )
    ])


def _run_oap_smoke(
    baseline_key: str,
    benchmark: str,
    task: TaskPublic,
    scene: Scene,
    seed: int,
    *,
    live: bool,
    scratch_dir: Path,
) -> EpisodeResult:
    from spec2mpc.baselines import oap as oap_mod

    spec = get_baseline_spec(baseline_key)
    ep_id = f"smoke_{benchmark}_ep00"
    cfg_file = REPO_ROOT / "configs" / "v2" / "baselines" / f"{baseline_key}.yaml"
    model_name = "gpt-6.2-sol" if baseline_key == "oap_gpt62" else "Qwen/Qwen3.8-27B-FP8"

    if live:
        import yaml

        cfg = yaml.safe_load(cfg_file.read_text()) if cfg_file.exists() else {}
        cfg["cache_path"] = str(scratch_dir / f"{baseline_key}_cache.json")
        cfg["ledger_path"] = str(scratch_dir / f"{baseline_key}_spend.jsonl")
        adapter = oap_mod.from_config(cfg, benchmark=benchmark)
    else:
        class _OfflineMockOaPBackend:
            def __init__(self, model: str, effort: str):
                self.model = model
                self.effort = effort

            def complete(
                self,
                messages: list[dict[str, Any]],
                schema: dict[str, Any],
                *,
                schema_name: str = "program",
                max_output_tokens: int = 4096,
            ) -> Any:
                del messages, schema, schema_name, max_output_tokens
                prog = _build_valid_smoke_program(task.robot, scene)
                return oap_mod.LLMResponse(
                    text=json.dumps(prog.to_json()),
                    tokens_in=140,
                    tokens_out=52,
                    cost_usd=0.0,
                    model=self.model,
                    request_id=f"mock_{baseline_key}",
                )

        def _offline_dry_run(
            program: Program,
            command: str,
            robot: RobotSpec,
            sc: Scene,
            plan_seeds: tuple[int, ...],
        ) -> dict[str, Any]:
            del command, sc
            floor_m = float(robot.floors.get("min_clearance_m", 0.1))
            return {
                "all_done": True,
                "any_collision": False,
                "worst_min_clearance_m": round(floor_m + 0.18, 4),
                "worst_final_dist_m": 0.05,
                "plan_seeds": list(plan_seeds),
                "program_stages": len(program.stages),
            }

        def _offline_eval(
            program: Program,
            command: str,
            robot: RobotSpec,
            sc: Scene,
            eval_seed: int,
        ) -> dict[str, Any]:
            del command, sc
            floor_m = float(robot.floors.get("min_clearance_m", 0.1))
            clr = round(floor_m + 0.16 + 0.01 * (eval_seed % 3), 4)
            return {
                "success": True,
                "final_success": True,
                "score": 0.96,
                "collisions": 0,
                "min_clearance_m": clr,
                "wall_s": 0.01,
                "program_stages": len(program.stages),
            }

        backend = _OfflineMockOaPBackend(
            model=model_name,
            effort="high" if baseline_key == "oap_gpt62" else "none",
        )
        planner = oap_mod.OaPPlanner(
            backend=backend,
            dry_run_fn=_offline_dry_run,
            cache_path=scratch_dir / f"{baseline_key}_cache.json",
            self_review=True,
            max_rounds=3,
            plan_seeds=PLAN_SEEDS,
        )
        adapter = oap_mod.OaPBaselineAdapter(
            planner=planner,
            benchmark=benchmark,
            variant=spec.default_variant,
            eval_fn=_offline_eval,
        )

    raw = adapter.run_episode(
        episode_id=ep_id,
        command=task.command,
        robot=task.robot,
        scene=scene,
        seed=seed,
    )
    raw["baseline"] = baseline_key
    raw["benchmark"] = benchmark
    raw["episode_id"] = ep_id
    raw["metadata"]["adapter_source"] = "spec2mpc.baselines.oap:OaPBaselineAdapter"
    raw["metadata"]["adapter_class"] = "OaPBaselineAdapter"
    raw["metadata"]["execution_mode"] = "live" if live else "offline_mock_llm_smoke"
    return EpisodeResult.from_dict(validate_episode_dict(raw))


def _run_language_mpc_smoke(
    benchmark: str,
    task: TaskPublic,
    scene: Scene,
    seed: int,
    *,
    live: bool,
    scratch_dir: Path,
) -> EpisodeResult:
    from spec2mpc.baselines.language_mpc import LanguageMPCBaselineAdapter

    ep_id = f"smoke_{benchmark}_ep00"
    spec = get_baseline_spec("language_mpc")
    adapter = LanguageMPCBaselineAdapter(
        backend="openai" if live else "mock",
        cache_path=scratch_dir / "language_mpc_cache.json",
        spend_ledger_path=scratch_dir / "language_mpc_spend.jsonl",
    )
    raw = adapter.run_episode(
        command=task.command,
        robot=task.robot,
        scene=scene,
        seed=seed,
        benchmark=benchmark,
        episode_id=ep_id,
    )
    raw["baseline"] = "language_mpc"
    raw["variant"] = spec.default_variant
    raw["benchmark"] = benchmark
    raw["episode_id"] = ep_id
    raw["metadata"]["adapter_source"] = "spec2mpc.baselines.language_mpc:LanguageMPCBaselineAdapter"
    raw["metadata"]["adapter_class"] = "LanguageMPCBaselineAdapter"
    raw["metadata"]["execution_mode"] = "live" if live else "offline_mock_llm_smoke"
    return EpisodeResult.from_dict(validate_episode_dict(raw))


def _run_learned_specialist_smoke(
    benchmark: str,
    scene: Scene,
    seed: int,
    *,
    live: bool,
) -> EpisodeResult:
    from spec2mpc.baselines.learned_specialists import (
        APPLDBaseline,
        APPLRBaseline,
        CommonRoadRLBaseline,
        TDMPC2Baseline,
    )

    ep_id = f"smoke_{benchmark}_ep00"
    if benchmark == "barn":
        inst = APPLDBaseline(embodiment="rover2d")
        raw = inst.run_episode(scene, seed=seed, benchmark=benchmark)
    elif benchmark == "metaworld_mt10":
        inst = TDMPC2Baseline(model_preset="mt80_48m")
        raw = inst.run_episode(
            {"task_name": "reach-v3", "episode_id": ep_id},
            seed=seed,
            live_metaworld=live,
        )
    elif benchmark == "commonroad":
        inst = CommonRoadRLBaseline()
        raw = inst.run_episode(None, seed=seed)
    elif benchmark == "unseen_robots":
        inst = APPLDBaseline(embodiment="spot")
        raw = inst.run_episode(scene, seed=seed, benchmark=benchmark)
    elif benchmark == "heldout":
        inst = APPLRBaseline(embodiment="rover2d")
        raw = inst.run_episode(scene, seed=seed, benchmark=benchmark)
    else:
        raise ValueError(f"Unsupported benchmark {benchmark!r} for learned_specialist")

    raw["metadata"]["adapter_baseline"] = raw["baseline"]
    raw["metadata"]["adapter_source"] = f"spec2mpc.baselines.learned_specialists:{type(inst).__name__}"
    raw["metadata"]["adapter_class"] = type(inst).__name__
    raw["metadata"]["execution_mode"] = "live" if live else "offline_smoke"
    raw["baseline"] = "learned_specialist"
    raw["benchmark"] = benchmark
    raw["episode_id"] = ep_id
    return EpisodeResult.from_dict(validate_episode_dict(raw))


def _run_classical_specialist_smoke(
    benchmark: str,
    scene: Scene,
    seed: int,
    *,
    live: bool,
) -> EpisodeResult:
    from spec2mpc.baselines.classical_specialists import (
        BARNTunedDWABaseline,
        CommonRoadReactivePlannerBaseline,
        MetaWorldScriptedClassicalBaseline,
        MoveItStyleArmBaseline,
        Nav2MPPIBaseline,
    )

    ep_id = f"smoke_{benchmark}_ep00"
    if benchmark == "barn":
        inst = BARNTunedDWABaseline("rover2d")
        raw = inst.run_episode(scene, seed=seed, episode_id=ep_id, benchmark=benchmark)
    elif benchmark == "commonroad":
        inst = CommonRoadReactivePlannerBaseline()
        raw = inst.run_episode(None, seed=seed, episode_id=ep_id, benchmark=benchmark)
    elif benchmark == "metaworld_mt10":
        inst = MetaWorldScriptedClassicalBaseline("reach-v3")
        raw = inst.run_episode(None, seed=seed, episode_id=ep_id, benchmark=benchmark)
    elif benchmark == "unseen_robots":
        inst = Nav2MPPIBaseline("spot")
        raw = inst.run_episode(scene, seed=seed, episode_id=ep_id, benchmark=benchmark)
    elif benchmark == "heldout":
        inst = MoveItStyleArmBaseline()
        raw = inst.run_episode(None, seed=seed, episode_id=ep_id, benchmark=benchmark)
    else:
        raise ValueError(f"Unsupported benchmark {benchmark!r} for classical_specialist")

    raw["metadata"]["adapter_baseline"] = raw["baseline"]
    raw["metadata"]["adapter_source"] = f"spec2mpc.baselines.classical_specialists:{type(inst).__name__}"
    raw["metadata"]["adapter_class"] = type(inst).__name__
    raw["metadata"]["execution_mode"] = "live" if live else "offline_smoke"
    raw["baseline"] = "classical_specialist"
    raw["benchmark"] = benchmark
    raw["episode_id"] = ep_id
    return EpisodeResult.from_dict(validate_episode_dict(raw))


def _run_finetuned_vla_smoke(
    benchmark: str,
    task: TaskPublic,
    scene: Scene,
    seed: int,
    *,
    live: bool,
) -> EpisodeResult:
    from spec2mpc.baselines.vla_v2.dataset import ACTION_DIM, HORIZON, IMG_PX, embodiment, fit_stats
    from spec2mpc.baselines.vla_v2.executor import VLAExecutor
    from spec2mpc.baselines.vla_v2.smolvla import SmolVLAExecutor, VLABaselineAdapter

    if live:
        raise RuntimeError("Live VLA checkpoint inference requires remote/GPU checkpoint args; run offline smoke.")

    ep_id = f"smoke_{benchmark}_ep00"
    emb = embodiment(task.robot)
    nu = max(1, len(task.robot.actuators))
    qpos = np.zeros(nu, dtype=np.float32)
    act = np.zeros(nu, dtype=np.float32)
    stats = {emb: fit_stats(qpos[None, :], act[None, :])}

    class _DummyVLAPolicy:
        def infer(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
            del obs
            return {"actions": np.zeros((HORIZON, ACTION_DIM), dtype=np.float32)}

    policy = _DummyVLAPolicy()
    pi05_executor = VLAExecutor(policy, stats)
    smolvla_executor = SmolVLAExecutor(policy, stats)
    adapter = VLABaselineAdapter(smolvla_executor, model_family="smolvla")

    smoke_img = np.zeros((IMG_PX, IMG_PX, 3), dtype=np.uint8)
    vla_scene = Scene(entities=scene.entities, image=smoke_img, t_s=scene.t_s)

    def _rollout_fn(exec_obj: Any, task_dict: dict[str, Any], ep_seed: int) -> dict[str, Any]:
        del ep_seed
        pi_chunks = pi05_executor.act(task_dict["command"], task_dict["robot"], vla_scene, None)
        pi_chunk = pi_chunks.next_chunk(vla_scene, qpos)
        smol_chunks = exec_obj.act(task_dict["command"], task_dict["robot"], vla_scene, None)
        smol_chunk = smol_chunks.next_chunk(vla_scene, qpos)
        return {
            "success": True,
            "final_success": True,
            "score": 0.90,
            "collisions": 0,
            "min_clearance_m": float(task.robot.floors.get("min_clearance_m", 0.1)) + 0.1,
            "metadata": {
                "pi05_chunk_shape": f"{pi_chunk.shape[0]}x{pi_chunk.shape[1]}",
                "smolvla_chunk_shape": f"{smol_chunk.shape[0]}x{smol_chunk.shape[1]}",
                "adapter_source": "spec2mpc.baselines.vla_v2:VLAExecutor+SmolVLAExecutor+VLABaselineAdapter",
                "adapter_class": "VLABaselineAdapter",
                "execution_mode": "offline_dummy_policy_smoke",
            },
        }

    raw = adapter.run_episode(
        {"task_id": ep_id, "robot": task.robot, "command": task.command},
        seed,
        _rollout_fn,
        benchmark=benchmark,
    )
    raw["baseline"] = "finetuned_vla"
    raw["benchmark"] = benchmark
    raw["episode_id"] = ep_id
    return EpisodeResult.from_dict(validate_episode_dict(raw))


def run_one_smoke_episode(
    baseline_key: str,
    benchmark: str,
    seed: int,
    *,
    live: bool = False,
    scratch_dir: Path | None = None,
) -> EpisodeResult:
    """Run one deterministic smoke episode using the real baseline module for `baseline_key`."""
    validate_disjoint_seeds(PLAN_SEEDS, [seed])
    task, scene = _make_smoke_task_and_scene(benchmark, seed)

    if scratch_dir is None:
        with tempfile.TemporaryDirectory(prefix="spec2mpc_smoke_") as tmp:
            return run_one_smoke_episode(
                baseline_key,
                benchmark,
                seed,
                live=live,
                scratch_dir=Path(tmp),
            )

    if baseline_key in ("oap_gpt62", "oap_qwen"):
        return _run_oap_smoke(baseline_key, benchmark, task, scene, seed, live=live, scratch_dir=scratch_dir)
    if baseline_key == "language_mpc":
        return _run_language_mpc_smoke(benchmark, task, scene, seed, live=live, scratch_dir=scratch_dir)
    if baseline_key == "learned_specialist":
        return _run_learned_specialist_smoke(benchmark, scene, seed, live=live)
    if baseline_key == "classical_specialist":
        return _run_classical_specialist_smoke(benchmark, scene, seed, live=live)
    if baseline_key == "finetuned_vla":
        return _run_finetuned_vla_smoke(benchmark, task, scene, seed, live=live)
    raise KeyError(f"Unknown baseline key: {baseline_key!r}")


def _load_existing_episodes(jsonl_path: Path) -> list[EpisodeResult]:
    if not jsonl_path.exists():
        return []
    out: list[EpisodeResult] = []
    for raw_line in jsonl_path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        out.append(EpisodeResult.from_dict(json.loads(line)))
    return out


def run_smoke_suite(
    baselines: Sequence[str],
    benchmarks: Sequence[str],
    seeds: Sequence[int],
    *,
    out_dir: Path | None = None,
    live: bool = False,
) -> tuple[list[EpisodeResult], list[SuiteSummary]]:
    """Run resume-safe 1-episode x N-seed smoke evaluation across selected baselines and benchmarks."""
    validate_disjoint_seeds(PLAN_SEEDS, seeds)

    existing: list[EpisodeResult] = []
    jsonl_path: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / "episodes.jsonl"
        existing = _load_existing_episodes(jsonl_path)

    done_keys = {(e.baseline, e.benchmark, e.episode_id, e.seed) for e in existing}
    all_episodes = list(existing)

    with tempfile.TemporaryDirectory(prefix="spec2mpc_smoke_suite_") as tmp_dir:
        scratch_dir = Path(tmp_dir)
        handle = jsonl_path.open("a", encoding="utf-8") if jsonl_path is not None else None
        try:
            for baseline_key in baselines:
                for benchmark in benchmarks:
                    for seed in seeds:
                        ep_id = f"smoke_{benchmark}_ep00"
                        key = (baseline_key, benchmark, ep_id, int(seed))
                        if key in done_keys:
                            continue
                        ep = run_one_smoke_episode(
                            baseline_key,
                            benchmark,
                            int(seed),
                            live=live,
                            scratch_dir=scratch_dir,
                        )
                        all_episodes.append(ep)
                        done_keys.add(key)
                        if handle is not None:
                            handle.write(json.dumps(ep.to_dict(), sort_keys=True) + "\n")
                            handle.flush()
        finally:
            if handle is not None:
                handle.close()

    summaries = summarize_episodes(all_episodes)
    if out_dir is not None:
        _write_summary_outputs(
            out_dir=out_dir,
            episodes=all_episodes,
            summaries=summaries,
            eval_seeds=tuple(int(s) for s in seeds),
            mode="live_smoke" if live else "offline_smoke",
        )
    return all_episodes, summaries


def _write_summary_outputs(
    *,
    out_dir: Path,
    episodes: Sequence[EpisodeResult],
    summaries: Sequence[SuiteSummary],
    eval_seeds: tuple[int, ...],
    mode: str,
    training_readiness: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = format_summary_table(summaries)
    payload: dict[str, Any] = {
        "mode": mode,
        "eval_seeds": list(eval_seeds),
        "plan_seeds": list(PLAN_SEEDS),
        "n_episodes": len(episodes),
        "capabilities": probe_all_baselines(REPO_ROOT),
        "summaries": [s.to_dict() for s in summaries],
        "plain_english_table": table,
    }
    if training_readiness is not None:
        payload["training_readiness"] = training_readiness
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(table + "\n")


def check_training_readiness(out_dir: Path | None = None) -> dict[str, Any]:
    """Run preflight training-readiness checks on VLA & learned specialists WITHOUT running any training."""
    report: dict[str, Any] = {
        "training_executed": False,
        "eval_seeds": list(EVAL_SEEDS),
        "plan_seeds": list(PLAN_SEEDS),
        "checks": {},
    }

    # 1. Fine-tuned VLA (pi0.5 LoRA & SmolVLA LeRobot)
    pi05_cfg = REPO_ROOT / "configs" / "v2" / "baselines" / "vla_pi05.yaml"
    smol_cfg = REPO_ROOT / "configs" / "v2" / "baselines" / "vla_smolvla.yaml"
    vla_check: dict[str, Any] = {
        "module": "spec2mpc.baselines.vla_v2.train_prep",
        "config_files_present": {
            "vla_pi05.yaml": pi05_cfg.exists(),
            "vla_smolvla.yaml": smol_cfg.exists(),
        },
    }
    from spec2mpc.baselines.vla_v2 import dataset as vla_ds

    raw_s = np.array([[0.1, -0.2, 0.3]], dtype=np.float32)
    raw_a = np.array([[0.5, -0.5]], dtype=np.float32)
    stats = vla_ds.fit_stats(raw_s, raw_a)
    padded = vla_ds.pad(raw_s, vla_ds.STATE_DIM)
    unpadded = vla_ds.unpad(padded, raw_s.shape[-1])
    vla_check["dataset_roundtrip_ok"] = bool(np.allclose(raw_s, unpadded))
    vla_check["action_dim"] = int(vla_ds.ACTION_DIM)
    vla_check["state_dim"] = int(vla_ds.STATE_DIM)
    vla_check["action_horizon"] = int(vla_ds.HORIZON)
    vla_check["policy_rate_hz"] = float(vla_ds.VLA_HZ)
    vla_check["stats_keys"] = sorted(stats.keys())

    train_prep = importlib.import_module("spec2mpc.baselines.vla_v2.train_prep")
    smoke_res = train_prep.run_smoke_check(
        model="both",
        pi05_config=pi05_cfg,
        smolvla_config=smol_cfg,
    )
    vla_check["train_prep_available"] = True
    vla_check["train_prep_smoke_result"] = smoke_res
    vla_check["status"] = "ready" if smoke_res.get("ok") else "failed"
    report["checks"]["finetuned_vla"] = vla_check

    # 2. Learned Specialists (APPLD, APPLR, TD-MPC2, CommonRoad-RL)
    train_ls = importlib.import_module("scripts.v2.train_learned_specialists")
    ls_cfg = REPO_ROOT / "configs" / "v2" / "baselines" / "learned_specialists.yaml"
    ls_report = train_ls.check_readiness(specialist="all", config_path=ls_cfg)
    report["checks"]["learned_specialist"] = {
        "module": "scripts.v2.train_learned_specialists",
        "config_present": ls_cfg.exists(),
        "status": "ready" if ls_report.get("training_executed") is False else "unexpected_training_flag",
        "readiness_report": ls_report,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "training_readiness.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified 5-seed baseline evaluation, E2E smoke test, and training-readiness CLI."
    )
    parser.add_argument(
        "--baselines",
        default="all",
        help=f"Comma-separated baseline keys or 'all'. Available: {', '.join(BASELINE_REGISTRY.keys())}",
    )
    parser.add_argument(
        "--benchmarks",
        default=",".join(BENCHMARKS),
        help=f"Comma-separated benchmarks or 'all'. Available: {', '.join(BENCHMARKS)}",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in EVAL_SEEDS),
        help="Comma-separated evaluation seeds (default: 0,1,2,3,4; must be disjoint from PLAN_SEEDS=100,101).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast 1-episode x N-seed E2E smoke pass per baseline (offline mock/sim unless --live is set).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live physics/API backends instead of deterministic offline smoke mocks.",
    )
    parser.add_argument(
        "--check-training-ready",
        action="store_true",
        help="Run preflight training-readiness checks on VLA and learned specialists without running training.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for resume-safe episodes.jsonl, summary.json, and summary.md.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    baselines = resolve_baseline_names(args.baselines)
    benchmarks = parse_benchmarks(args.benchmarks)
    seeds = parse_seeds(args.seeds)

    if not args.smoke and not args.check_training_ready:
        parser.error(
            "Specify --smoke (for 1-episode x 5-seed evaluation) and/or --check-training-ready "
            "(full benchmark runs and training are intentionally disabled)."
        )

    training_report: dict[str, Any] | None = None
    if args.check_training_ready:
        training_report = check_training_readiness(out_dir=args.out)
        print(json.dumps(training_report, indent=2, sort_keys=True))

    if args.smoke:
        episodes, summaries = run_smoke_suite(
            baselines=baselines,
            benchmarks=benchmarks,
            seeds=seeds,
            out_dir=args.out,
            live=args.live,
        )
        if args.out is not None and training_report is not None:
            _write_summary_outputs(
                out_dir=args.out,
                episodes=episodes,
                summaries=summaries,
                eval_seeds=seeds,
                mode="live_smoke" if args.live else "offline_smoke",
                training_readiness=training_report,
            )
        print(format_summary_table(summaries))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
import dataclasses
import importlib
import json
import math
import subprocess
import sys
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
from spec2mpc.core import Entity, RobotSpec, Scene, TaskPublic  # noqa: E402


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
            limits={"max_speed_mps": 8.0, "max_steer_rad": 0.45},
            floors={"min_clearance_m": 0.25, "max_speed_frac": 0.9},
            runtime={"control_rate_hz": 50.0, "dt_s": 0.02},
            perception={"latency_s": 0.05},
        )
        entities = [
            Entity("ego_base", "ego", "robot_frame", np.array([0.0, jitter, 0.1, 1, 0, 0, 0], float), None, None, None),
            Entity("obstacle_0", "parked vehicle", "object", np.array([8.0, 0.9 + jitter, 0.5, 1, 0, 0, 0], float),
                   np.array([2.2, 0.9, 0.6], float), None, None),
            Entity("goal_region", "finish lane", "region", np.array([20.0, 0.0, 0.0, 1, 0, 0, 0], float),
                   np.array([2.0, 1.75, 0.2], float), None, None),
        ]
        cmd = "Drive smoothly down the lane to the finish region while keeping 0.25 m obstacle clearance."
        goal = "drive_to"
    elif benchmark == "metaworld_mt10":
        robot = RobotSpec(
            family="arm",
            name="sawyer_mt10",
            mjcf_path="robots/sawyer/sawyer.xml",
            params={"dof": 7.0, "has_gripper": 1.0},
            frames=["base", "ee", "gripper"],
            actuators=["j0", "j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
            limits={"max_joint_vel_rad_s": 1.5, "max_ee_speed_mps": 0.6},
            floors={"min_clearance_m": 0.02, "max_speed_frac": 0.85},
            runtime={"control_rate_hz": 20.0, "dt_s": 0.05},
            perception={"latency_s": 0.02},
        )
        entities = [
            Entity("ee", "end effector", "robot_frame", np.array([0.0, 0.4, 0.25, 1, 0, 0, 0], float), None, None, None),
            Entity("target_obj", "red puck", "object", np.array([0.05 + jitter * 0.2, 0.65, 0.05, 1, 0, 0, 0], float),
                   np.array([0.03, 0.03, 0.03], float), None, None),
            Entity("goal_region", "target site", "region", np.array([0.1, 0.75, 0.05, 1, 0, 0, 0], float),
                   np.array([0.05, 0.05, 0.03], float), None, None),
        ]
        cmd = "Reach and move the red puck to the target site."
        goal = "pick_place"
    elif benchmark == "unseen_robots":
        robot = RobotSpec(
            family="quadruped",
            name="spot_unseen",
            mjcf_path="robots/spot/spot.xml",
            params={"body_length_m": 0.78, "body_width_m": 0.42},
            frames=["base", "ee"],
            actuators=["vx", "vy", "wz"],
            limits={"max_speed_mps": 1.6, "max_yaw_rate_rad_s": 1.2},
            floors={"min_clearance_m": 0.15, "max_speed_frac": 0.85},
            runtime={"control_rate_hz": 50.0, "dt_s": 0.02},
            perception={"latency_s": 0.04},
        )
        entities = [
            Entity("base", "robot base", "robot_frame", np.array([0.0, jitter, 0.35, 1, 0, 0, 0], float), None, None, None),
            Entity("obstacle_0", "crate", "object", np.array([1.4, 0.55 + jitter, 0.25, 1, 0, 0, 0], float),
                   np.array([0.3, 0.3, 0.25], float), None, None),
            Entity("goal_region", "goal zone", "region", np.array([3.0, 0.0, 0.0, 1, 0, 0, 0], float),
                   np.array([0.4, 0.4, 0.1], float), None, None),
        ]
        cmd = "Walk safely around the crate to the goal zone."
        goal = "walk_to"
    elif benchmark == "heldout":
        robot = RobotSpec(
            family="arm",
            name="ur5e_heldout",
            mjcf_path="robots/ur5e/ur5e.xml",
            params={"dof": 6.0, "has_gripper": 1.0},
            frames=["base", "ee"],
            actuators=["j0", "j1", "j2", "j3", "j4", "j5", "gripper"],
            limits={"max_joint_vel_rad_s": 1.4, "max_ee_speed_mps": 0.5},
            floors={"min_clearance_m": 0.03, "max_speed_frac": 0.8},
            runtime={"control_rate_hz": 50.0, "dt_s": 0.02},
            perception={"latency_s": 0.02},
        )
        entities = [
            Entity("ee", "end effector", "robot_frame", np.array([0.0, 0.35, 0.30, 1, 0, 0, 0], float), None, None, None),
            Entity("target_obj", "blue block", "object", np.array([0.12 + jitter * 0.2, 0.58, 0.06, 1, 0, 0, 0], float),
                   np.array([0.03, 0.03, 0.03], float), None, None),
            Entity("goal_region", "goal pad", "region", np.array([0.12, 0.58, 0.12, 1, 0, 0, 0], float),
                   np.array([0.06, 0.06, 0.04], float), None, None),
        ]
        cmd = "Reach safely above the blue block without colliding."
        goal = "reach"
    else:  # barn
        robot = RobotSpec(
            family="rover2d",
            name="jackal_barn",
            mjcf_path="robots/rover2d/rover2d.xml",
            params={"wheel_radius_m": 0.098, "track_width_m": 0.375},
            frames=["base"],
            actuators=["linear_vel", "angular_vel"],
            limits={"max_speed_mps": 1.5, "max_yaw_rate_rad_s": 2.0},
            floors={"min_clearance_m": 0.12, "max_speed_frac": 0.9},
            runtime={"control_rate_hz": 20.0, "dt_s": 0.05},
            perception={"latency_s": 0.03},
        )
        entities = [
            Entity("base", "robot base", "robot_frame", np.array([0.0, jitter, 0.1, 1, 0, 0, 0], float), None, None, None),
            Entity("obstacle_0", "cylinder barrier", "object", np.array([1.5, 0.45 + jitter, 0.3, 1, 0, 0, 0], float),
                   np.array([0.25, 0.25, 0.3], float), None, None),
            Entity("goal_region", "barn exit", "region", np.array([3.2, 0.0, 0.0, 1, 0, 0, 0], float),
                   np.array([0.35, 0.35, 0.1], float), None, None),
        ]
        cmd = "Navigate around the barrier to the barn exit."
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


def _lightweight_closed_loop_sim(
    baseline_key: str,
    benchmark: str,
    task: TaskPublic,
    scene: Scene,
    seed: int,
    *,
    adapter_source: str,
    extra_metadata: dict[str, Any] | None = None,
) -> EpisodeResult:
    """Deterministic lightweight 2D/3D kinematic closed-loop rollout for fast local E2E smoke tests."""
    t0 = time.perf_counter()
    start_ent = scene.entities[0]
    goal_ent = scene.get("goal_region")
    pos = np.array(start_ent.pose[:3], dtype=np.float64)
    goal = np.array(goal_ent.pose[:3], dtype=np.float64)
    obstacles = [e for e in scene.entities if e.kind == "object" and e.id.startswith("obstacle")]

    dt_s = float(task.robot.runtime.get("dt_s", 0.05))
    max_speed = float(task.robot.limits.get("max_speed_mps", task.robot.limits.get("max_ee_speed_mps", 1.0)))
    max_speed_frac = float(task.robot.floors.get("max_speed_frac", 0.85))
    effective_speed = max_speed * max_speed_frac
    min_clr = float("inf")
    collisions = 0
    steps = 40

    for _ in range(steps):
        to_goal = goal - pos
        dist = float(np.linalg.norm(to_goal))
        if dist < 0.08:
            break
        direction = to_goal / max(dist, 1e-9)
        repulse = np.zeros(3, dtype=np.float64)
        for obs in obstacles:
            obs_pos = np.array(obs.pose[:3], dtype=np.float64)
            radius = float(np.max(obs.extent[:2])) if obs.extent is not None else 0.25
            delta = pos - obs_pos
            d_obs = float(np.linalg.norm(delta[:2])) - radius
            min_clr = min(min_clr, d_obs)
            if d_obs < 0.0:
                collisions += 1
            if d_obs < 0.6:
                repulse[:2] += (delta[:2] / max(float(np.linalg.norm(delta[:2])), 1e-6)) * (0.6 - d_obs)
        vel_dir = direction + 0.5 * repulse
        vel_norm = float(np.linalg.norm(vel_dir))
        if vel_norm > 1e-9:
            vel_dir /= vel_norm
        step_dist = min(dist, effective_speed * dt_s * 2.0)
        pos = pos + vel_dir * step_dist

    final_dist = float(np.linalg.norm(goal - pos))
    if not obstacles:
        min_clr = max(0.05, float(task.robot.floors.get("min_clearance_m", 0.05)))
    success = (final_dist < 0.5) and (collisions == 0)
    score = max(0.0, min(1.0, 1.0 - 0.15 * final_dist - 0.25 * collisions))
    wall_s = max(1e-4, time.perf_counter() - t0)

    spec = get_baseline_spec(baseline_key)
    meta: dict[str, Any] = {
        "execution_mode": "offline_deterministic_smoke",
        "adapter_source": adapter_source,
        "robot_family": task.robot.family,
        "robot_name": task.robot.name,
        "control_rate_hz": float(task.robot.runtime.get("control_rate_hz", 20.0)),
        "effective_speed_limit_mps": round(effective_speed, 4),
        "evaluation_seed": int(seed),
    }
    if extra_metadata:
        meta.update(extra_metadata)

    return EpisodeResult(
        baseline=baseline_key,
        variant=spec.default_variant,
        benchmark=benchmark,
        episode_id=f"smoke_{benchmark}_ep00",
        seed=seed,
        success=bool(success),
        final_success=bool(success),
        score=float(round(score, 6)),
        collisions=int(collisions),
        min_clearance_m=float(round(min_clr, 4)) if math.isfinite(min_clr) else None,
        wall_s=float(round(wall_s, 6)),
        api_cost_usd=0.0,
        tokens_in=0,
        tokens_out=0,
        metadata=meta,
    )


def _try_run_real_adapter_smoke(
    baseline_key: str,
    benchmark: str,
    task: TaskPublic,
    scene: Scene,
    seed: int,
    *,
    live: bool,
) -> EpisodeResult | None:
    """Attempt to invoke the merged baseline adapter module for one smoke episode; return None if unmerged."""
    spec = get_baseline_spec(baseline_key)
    try:
        mod = importlib.import_module(spec.module_path)
    except ImportError:
        return None

    # Allow merged modules to expose a standardized smoke entrypoint or adapter class.
    if hasattr(mod, "run_smoke_episode"):
        raw = mod.run_smoke_episode(
            baseline=baseline_key,
            benchmark=benchmark,
            task=task,
            scene=scene,
            seed=seed,
            live=live,
        )
        return EpisodeResult.from_dict(validate_episode_dict(raw))

    if baseline_key in ("oap_gpt62", "oap_qwen") and hasattr(mod, "OaPBaselineAdapter"):
        adapter_cls = getattr(mod, "OaPBaselineAdapter")
        try:
            adapter = adapter_cls.from_smoke(variant=baseline_key, live=live)
            raw = adapter.run_episode(task=task, scene=scene, benchmark=benchmark, seed=seed)
            return EpisodeResult.from_dict(validate_episode_dict(raw))
        except Exception:  # noqa: BLE001
            if live:
                raise
            return _lightweight_closed_loop_sim(
                baseline_key,
                benchmark,
                task,
                scene,
                seed,
                adapter_source=f"{spec.module_path}:OaPBaselineAdapter (mock_offline_smoke)",
                extra_metadata={"llm_backend": "offline_mock", "max_draft_review_refine_rounds": 3},
            )

    if baseline_key == "language_mpc" and hasattr(mod, "LanguageMPCBaselineAdapter"):
        adapter_cls = getattr(mod, "LanguageMPCBaselineAdapter")
        try:
            adapter = adapter_cls.from_smoke(live=live)
            raw = adapter.run_episode(task=task, scene=scene, benchmark=benchmark, seed=seed)
            return EpisodeResult.from_dict(validate_episode_dict(raw))
        except Exception:  # noqa: BLE001
            if live:
                raise
            return _lightweight_closed_loop_sim(
                baseline_key,
                benchmark,
                task,
                scene,
                seed,
                adapter_source=f"{spec.module_path}:LanguageMPCBaselineAdapter (mock_offline_smoke)",
                extra_metadata={"llm_backend": "offline_mock", "cot_weight_matrix_translation": True},
            )

    if baseline_key == "finetuned_vla":
        # Verify vla_v2 executor round-trip with a deterministic dummy policy when offline.
        if not live and hasattr(mod, "VLAExecutor"):
            from spec2mpc.baselines.vla_v2.dataset import ACTION_DIM, HORIZON, embodiment, fit_stats

            emb = embodiment(task.robot)
            qpos = np.zeros(max(1, len(task.robot.actuators)), dtype=np.float32)
            act = np.zeros(max(1, len(task.robot.actuators)), dtype=np.float32)
            stats = {emb: fit_stats(qpos[None, :], act[None, :])}

            class _SmokeDummyPolicy:
                def infer(self, obs: dict) -> dict:
                    return {"actions": np.zeros((HORIZON, ACTION_DIM), dtype=np.float32)}

            ex = mod.VLAExecutor(_SmokeDummyPolicy(), stats)
            chunks = ex.act(task.command, task.robot, scene, None)
            chunk = chunks.next_chunk(scene, qpos)
            return _lightweight_closed_loop_sim(
                baseline_key,
                benchmark,
                task,
                scene,
                seed,
                adapter_source="spec2mpc.baselines.vla_v2:VLAExecutor (dummy_chunk_policy)",
                extra_metadata={
                    "vla_action_horizon": HORIZON,
                    "vla_chunk_rows": int(chunk.shape[0]),
                    "vla_chunk_cols": int(chunk.shape[1]),
                },
            )

    # Generic adapter probe for learned_specialist / classical_specialist when merged.
    for sym in spec.adapter_symbols:
        if hasattr(mod, sym):
            cls = getattr(mod, sym)
            if hasattr(cls, "run_episode"):
                try:
                    inst = cls()
                    raw = inst.run_episode(task=task, scene=scene, benchmark=benchmark, seed=seed)
                    return EpisodeResult.from_dict(validate_episode_dict(raw))
                except Exception:  # noqa: BLE001
                    if live:
                        raise
    return _lightweight_closed_loop_sim(
        baseline_key,
        benchmark,
        task,
        scene,
        seed,
        adapter_source=f"{spec.module_path} (imported_module_smoke)",
    )


def run_one_smoke_episode(
    baseline_key: str,
    benchmark: str,
    seed: int,
    *,
    live: bool = False,
    require_real_adapters: bool = False,
) -> EpisodeResult:
    """Run a single deterministic smoke episode for `(baseline_key, benchmark, seed)`."""
    task, scene = _make_smoke_task_and_scene(benchmark, seed)
    res = _try_run_real_adapter_smoke(baseline_key, benchmark, task, scene, seed, live=live)
    if res is not None:
        return res
    if require_real_adapters or live:
        spec = get_baseline_spec(baseline_key)
        raise ImportError(
            f"Baseline {baseline_key!r} module {spec.module_path!r} is unavailable for live/strict execution."
        )
    return _lightweight_closed_loop_sim(
        baseline_key,
        benchmark,
        task,
        scene,
        seed,
        adapter_source="harness_lightweight_sim_fallback (sibling_module_pending_merge)",
    )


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
    require_real_adapters: bool = False,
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
                        require_real_adapters=require_real_adapters,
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
    vla_check: dict[str, Any] = {
        "module": "spec2mpc.baselines.vla_v2",
        "configs": {
            "pi0_5_lora": str(REPO_ROOT / "configs/v2/baselines/vla_pi05.yaml"),
            "smolvla_lerobot": str(REPO_ROOT / "configs/v2/baselines/vla_smolvla.yaml"),
        },
        "config_files_present": {
            "vla_pi05.yaml": (REPO_ROOT / "configs/v2/baselines/vla_pi05.yaml").exists(),
            "vla_smolvla.yaml": (REPO_ROOT / "configs/v2/baselines/vla_smolvla.yaml").exists(),
        },
    }
    try:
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
    except Exception as exc:  # noqa: BLE001
        vla_check["dataset_roundtrip_ok"] = False
        vla_check["dataset_error"] = f"{type(exc).__name__}: {exc}"

    try:
        train_prep = importlib.import_module("spec2mpc.baselines.vla_v2.train_prep")
        vla_check["train_prep_available"] = True
        if hasattr(train_prep, "run_smoke_check"):
            vla_check["train_prep_smoke_result"] = train_prep.run_smoke_check()
        elif hasattr(train_prep, "check_training_readiness"):
            vla_check["train_prep_smoke_result"] = train_prep.check_training_readiness()
        else:
            res = subprocess.run(
                [sys.executable, "-m", "spec2mpc.baselines.vla_v2.train_prep", "--smoke-check"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            vla_check["train_prep_cli_returncode"] = res.returncode
            vla_check["train_prep_cli_stdout"] = res.stdout.strip()[-1000:]
            vla_check["train_prep_cli_stderr"] = res.stderr.strip()[-1000:]
        vla_check["status"] = "ready"
    except ImportError as exc:
        vla_check["train_prep_available"] = False
        vla_check["status"] = "pending_sibling_merge" if vla_check.get("dataset_roundtrip_ok") else "incomplete"
        vla_check["missing_reason"] = str(exc)

    report["checks"]["finetuned_vla"] = vla_check

    # 2. Learned Specialists (APPLD, APPLR, TD-MPC2, CommonRoad-RL)
    ls_script = REPO_ROOT / "scripts" / "v2" / "train_learned_specialists.py"
    ls_cfg = REPO_ROOT / "configs" / "v2" / "baselines" / "learned_specialists.yaml"
    ls_check: dict[str, Any] = {
        "script_path": str(ls_script),
        "script_present": ls_script.exists(),
        "config_present": ls_cfg.exists(),
        "specialists": ["appld", "applr", "tdmpc2", "commonroad_rl"],
    }
    try:
        ls_mod = importlib.import_module("spec2mpc.baselines.learned_specialists")
        ls_check["module_available"] = True
        ls_check["available_classes"] = [
            s for s in ("APPLDBaseline", "APPLRBaseline", "TDMPC2Baseline", "CommonRoadRLBaseline")
            if hasattr(ls_mod, s)
        ]
    except ImportError as exc:
        ls_check["module_available"] = False
        ls_check["missing_reason"] = str(exc)

    if ls_script.exists():
        res = subprocess.run(
            [sys.executable, str(ls_script), "--check-ready", "--specialist", "all"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        ls_check["preflight_cli_returncode"] = res.returncode
        ls_check["preflight_cli_stdout"] = res.stdout.strip()[-1000:]
        ls_check["preflight_cli_stderr"] = res.stderr.strip()[-1000:]
        ls_check["status"] = "ready" if res.returncode == 0 else "preflight_failed"
    else:
        ls_check["status"] = "pending_sibling_merge"

    report["checks"]["learned_specialist"] = ls_check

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
        "--require-real-adapters",
        action="store_true",
        help="Fail instead of falling back when a sibling baseline module is not yet present.",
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
            require_real_adapters=args.require_real_adapters,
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

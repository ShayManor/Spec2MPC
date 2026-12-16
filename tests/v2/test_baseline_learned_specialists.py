"""Tests for learned specialist baseline adapters, training-readiness CLI, and zero-leakage invariants."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.baselines.learned_specialists import (
    APPLDBaseline,
    APPLR_PARAM_ORDER,
    APPLR_RANGE_DICT,
    APPLRBaseline,
    CommonRoadRLBaseline,
    EVAL_SEEDS,
    MT10_TO_TDMPC2_TASK,
    PLAN_SEEDS,
    STANDARD_EPISODE_KEYS,
    TDMPC2Baseline,
    TDMPC2_MT80_TASKS,
    _build_pure_torch_tdmpc2,
    _tdmpc2_preset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_DOCS = Path("/Users/shay/PycharmProjects/Spec2MPC/docs/papers/learned_specialists")


def _upstream_applr_dir() -> Path:
    local = REPO_ROOT / "docs" / "papers" / "learned_specialists" / "upstream" / "APPLR"
    return local if local.exists() else MAIN_DOCS / "upstream" / "APPLR"


def _synthetic_barn_episode(embodiment: str = "rover2d") -> dict:
    return {
        "episode_id": f"barn_synth_{embodiment}",
        "embodiment": embodiment,
        "route_xy": [[0.0, 0.0], [0.0, 4.0], [0.5, 7.0], [0.0, 10.0]],
        "goal_xy": [0.0, 10.0],
        "start_pose": [0.0, 0.0, np.pi / 2.0],
        "obstacles_xyr": [
            [-1.1, 3.0, 0.075],
            [1.1, 3.0, 0.075],
            [-0.9, 5.5, 0.075],
            [1.4, 5.5, 0.075],
            [-1.0, 8.0, 0.075],
            [1.1, 8.0, 0.075],
        ],
        "horizon_s": 35.0,
        "goal_radius_m": 1.0,
        "max_speed_frac": 0.9 if embodiment == "rover2d" else 0.8,
    }


def _synthetic_commonroad_episode() -> dict:
    return {
        "episode_id": "commonroad_synth_lane0",
        "embodiment": "kart",
        "route_xy": [[0.0, 0.0], [20.0, 0.0], [40.0, 0.5], [60.0, 0.0]],
        "goal_xy": [60.0, 0.0],
        "start_pose": [0.0, 0.0, 0.0],
        "obstacles_xyr": [[25.0, 2.8, 1.0], [45.0, -2.8, 1.0]],
        "horizon_s": 25.0,
        "goal_radius_m": 2.5,
    }


def _assert_standardized_episode(res: dict, expected_seed: int, expected_benchmark: str) -> None:
    assert tuple(res.keys()) == STANDARD_EPISODE_KEYS
    assert res["baseline"] == "learned_specialist"
    assert isinstance(res["variant"], str) and len(res["variant"]) > 10
    assert res["benchmark"] == expected_benchmark
    assert res["seed"] == expected_seed
    assert isinstance(res["success"], bool)
    assert res["final_success"] is None or isinstance(res["final_success"], bool)
    assert isinstance(res["score"], float)
    assert isinstance(res["collisions"], int)
    assert res["min_clearance_m"] is None or isinstance(res["min_clearance_m"], float)
    assert isinstance(res["wall_s"], float) and res["wall_s"] >= 0.0
    assert res["api_cost_usd"] == 0.0
    assert res["tokens_in"] == 0 and res["tokens_out"] == 0
    assert isinstance(res["metadata"], dict) and len(res["metadata"]) >= 3


# ==============================================================================
# 1. Zero Leakage, Seed Disjointness, and Lazy Imports
# ==============================================================================

def test_zero_rubric_leakage_ast_and_literals():
    src_path = REPO_ROOT / "spec2mpc" / "baselines" / "learned_specialists.py"
    source = src_path.read_text()
    tree = ast.parse(source)
    forbidden_prefixes = ("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(forbidden_prefixes), f"Forbidden from-import {mod}"

    forbidden_lit = "cards/" + "test"
    for rel in (
        "spec2mpc/baselines/learned_specialists.py",
        "scripts/v2/train_learned_specialists.py",
        "configs/v2/baselines/learned_specialists.yaml",
        "tests/v2/test_baseline_learned_specialists.py",
    ):
        txt = (REPO_ROOT / rel).read_text()
        assert forbidden_lit not in txt, f"Found forbidden literal in {rel}"


def test_lazy_imports_without_optional_packages():
    code = (
        "import sys; "
        "import spec2mpc.baselines.learned_specialists as ls; "
        "loaded = [m for m in ('mujoco','metaworld','commonroad_rp','commonroad_dc',"
        "'openpi','lerobot','tdmpc2','robosuite','torch') if m in sys.modules]; "
        "assert not loaded, f'Unexpected top-level imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_eval_seeds_disjoint_from_plan_seeds():
    assert EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert PLAN_SEEDS == (100, 101)
    assert not (set(EVAL_SEEDS) & set(PLAN_SEEDS))
    adapters = [
        APPLDBaseline(use_classifier_checkpoint=False),
        APPLRBaseline(checkpoint_path="/nonexistent/actor.pth"),
        TDMPC2Baseline(model_preset="mt80_5m"),
        CommonRoadRLBaseline(),
    ]
    for ad in adapters:
        for bad_seed in PLAN_SEEDS:
            with pytest.raises(ValueError, match="overlaps planning seeds"):
                ad.reset(seed=bad_seed)


# ==============================================================================
# 2. APPLDBaseline (Official APPLD.pickle + 5-Context Fallback + Multi-Embodiment)
# ==============================================================================

def test_appld_checkpoint_and_5seed_multi_embodiment():
    ckpt = _upstream_applr_dir() / "jackal_navi_envs" / "APPLX" / "APPLD.pickle"
    assert ckpt.exists(), f"Missing official APPLD.pickle at {ckpt}"

    # 1. Official Conv1D classifier checkpoint + 5-context fallback on BARN (rover2d)
    appld_rover = APPLDBaseline(checkpoint_path=ckpt, use_classifier_checkpoint=True, embodiment="rover2d")
    assert appld_rover._classifier is not None
    open_scan = np.full(720, 5.0, dtype=np.float32)
    narrow_scan = np.full(720, 0.35, dtype=np.float32)
    assert appld_rover._classifier.predict(open_scan) in ("curve", "open_space")
    assert appld_rover._classifier.predict(narrow_scan) in ("curve", "open_space")

    ep_rover = _synthetic_barn_episode("rover2d")
    results_rover = [appld_rover.run_episode(ep_rover, seed=sd) for sd in EVAL_SEEDS]
    for sd, res in zip(EVAL_SEEDS, results_rover):
        _assert_standardized_episode(res, sd, "barn")
        assert res["metadata"]["classifier_checkpoint_loaded"] is True
        assert res["success"] is True

    # 2. 5-context fallback (no checkpoint) across Omni BARN and Spot BARN
    for emb, bench in (("omni", "omni_barn"), ("spot", "spot_barn")):
        adapter = APPLDBaseline(use_classifier_checkpoint=False, embodiment=emb)
        ep = _synthetic_barn_episode(emb)
        for sd in EVAL_SEEDS:
            res = adapter.run_episode(ep, seed=sd)
            _assert_standardized_episode(res, sd, bench)
            assert res["metadata"]["embodiment"] == emb
            assert res["collisions"] == 0


# ==============================================================================
# 3. APPLRBaseline (Official TD3 actor.pth & SAC policy.pth + 5-Seed Eval)
# ==============================================================================

def test_applr_official_td3_and_sac_checkpoints_and_5seed():
    td3_ckpt = _upstream_applr_dir() / "actor.pth"
    sac_ckpt = _upstream_applr_dir() / "continuous" / "policy.pth"
    assert td3_ckpt.exists() and sac_ckpt.exists()

    for algo, ckpt in (("td3", td3_ckpt), ("sac", sac_ckpt)):
        adapter = APPLRBaseline(algorithm=algo, checkpoint_path=ckpt, embodiment="rover2d")
        assert adapter._checkpoint_loaded is True, f"Failed loading {algo}: {adapter._load_error}"
        obs_vec = adapter.build_observation(np.full(720, 1.5, dtype=np.float32), local_goal_angle_rad=0.1)
        assert obs_vec.shape == (721,)
        assert np.all(obs_vec >= -1.0) and np.all(obs_vec <= 1.0)
        dwa_params = adapter.predict_dwa_params(obs_vec)
        for p_name in APPLR_PARAM_ORDER:
            lo, hi = APPLR_RANGE_DICT[p_name]
            assert lo <= dwa_params[p_name] <= hi

    # 5-seed closed-loop evaluation with official TD3 checkpoint & fallback
    td3_adapter = APPLRBaseline(algorithm="td3", checkpoint_path=td3_ckpt, embodiment="rover2d")
    ep_barn = _synthetic_barn_episode("rover2d")
    for sd in EVAL_SEEDS:
        res = td3_adapter.run_episode(ep_barn, seed=sd)
        _assert_standardized_episode(res, sd, "barn")
        assert res["metadata"]["checkpoint_loaded"] is True

    fallback_omni = APPLRBaseline(algorithm="sac", checkpoint_path="/nonexistent/policy.pth", embodiment="omni")
    assert fallback_omni._checkpoint_loaded is False
    res_omni = fallback_omni.run_episode(_synthetic_barn_episode("omni"), seed=0)
    _assert_standardized_episode(res_omni, 0, "omni_barn")
    assert res_omni["success"] is True


# ==============================================================================
# 4. TDMPC2Baseline (MT80-48M / MT80-5M / Single-Task-5M + 5-Seed Eval)
# ==============================================================================

def test_tdmpc2_presets_checkpoint_roundtrip_and_5seed(tmp_path: Path):
    import torch

    # Verify MT10 -> MT80 index alignment
    assert len(TDMPC2_MT80_TASKS) == 80
    for mt10_task, td_task in MT10_TO_TDMPC2_TASK.items():
        assert td_task in TDMPC2_MT80_TASKS
        ad = TDMPC2Baseline(model_preset="mt80_48m")
        idx = ad.resolve_task_idx(mt10_task)
        assert idx == TDMPC2_MT80_TASKS.index(td_task)

    # Save synthetic MT80-5M checkpoint (including vectorized _Qs.params format) and reload
    cfg_5m = _tdmpc2_preset("mt80_5m")
    wm = _build_pure_torch_tdmpc2(cfg_5m)
    sd = wm.state_dict()
    # Emulate official TD-MPC2 vectorized _Qs.params.* storage
    vec_sd = {k: v for k, v in sd.items() if not k.startswith("_Qs.")}
    for key_suffix in ("0.weight", "0.bias", "0.ln.weight", "0.ln.bias",
                       "1.weight", "1.bias", "1.ln.weight", "1.ln.bias", "2.weight", "2.bias"):
        vec_sd[f"_Qs.params.{key_suffix}"] = torch.stack([sd[f"_Qs.{i}.{key_suffix}"] for i in range(cfg_5m["num_q"])], dim=0)
    ckpt_p = tmp_path / "mt80-5M-synth.pt"
    torch.save({"model": vec_sd}, ckpt_p)

    ad_loaded = TDMPC2Baseline(model_preset="mt80_5m", checkpoint_path=ckpt_p, iterations=2, num_samples=32, num_elites=8, num_pi_trajs=4)
    ad_loaded.reset(seed=0, task_name="pick-place-v3")
    assert ad_loaded._checkpoint_loaded is True
    act = ad_loaded.step({"obs": np.zeros(39, dtype=np.float32)})
    assert act.shape == (4,)
    assert np.all(act >= -1.0) and np.all(act <= 1.0)

    # 5-seed closed-loop evaluation (single_task_5m + mt80_48m metadata check)
    ad_eval = TDMPC2Baseline(model_preset="single_task_5m", iterations=2, num_samples=32, num_elites=8, num_pi_trajs=4)
    for sd_idx in EVAL_SEEDS:
        res = ad_eval.run_episode({"task_name": "reach-v3", "episode_id": f"mw_reach_s{sd_idx}", "max_steps": 25}, seed=sd_idx)
        _assert_standardized_episode(res, sd_idx, "metaworld_mt10")
        assert res["success"] is True
        assert res["metadata"]["model_size_millions"] == 5


# ==============================================================================
# 5. CommonRoadRLBaseline (Obs Extraction + Kart Rates + 5-Seed Eval)
# ==============================================================================

def test_commonroad_rl_obs_kart_rates_and_5seed():
    adapter = CommonRoadRLBaseline(lidar_num_beams=20, lidar_range_m=60.0)
    ep = _synthetic_commonroad_episode()
    adapter.reset(scene=ep, seed=0)

    obs_vec = adapter.extract_observation({"x": 5.0, "y": 0.1, "yaw": 0.02, "v": 4.0, "steer": 0.0, "t_s": 1.0})
    assert obs_vec.shape == (9 + 20,)
    act = adapter.step({"x": 5.0, "y": 0.1, "yaw": 0.02, "v": 4.0, "steer": 0.0, "t_s": 1.0})
    assert act.shape == (2,)
    assert np.all(act >= -1.0) and np.all(act <= 1.0)

    # Verify Spec2MPC kart rate conversion
    x_kart = np.array([5.0, 0.1, 0.02, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rates = adapter.action_to_kart_rates(x_kart, act)
    assert rates.shape == (2,)
    assert np.all(np.isfinite(rates))

    for sd in EVAL_SEEDS:
        res = adapter.run_episode(ep, seed=sd)
        _assert_standardized_episode(res, sd, "commonroad_kart")
        assert res["success"] is True
        assert res["collisions"] == 0


# ==============================================================================
# 6. Training-Readiness & Preflight CLI (`--check-ready`)
# ==============================================================================

def test_train_learned_specialists_check_ready_cli():
    script = REPO_ROOT / "scripts" / "v2" / "train_learned_specialists.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--check-ready", "--specialist", "all", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    report = json.loads(proc.stdout)
    assert report["check_ready_passed"] is True
    assert report["training_executed"] is False
    assert report["seeds_disjoint"] is True
    assert report["eval_seeds"] == [0, 1, 2, 3, 4]
    assert report["plan_seeds"] == [100, 101]
    assert set(report["specialists"]) == {"appld", "applr", "tdmpc2", "commonroad_rl"}
    for name, info in report["specialists"].items():
        assert info["config_valid"] is True
        assert info["code_and_upstream_ready"] is True, f"{name} upstream not ready: {info}"
        assert "scholar_slurm" in info["commands"] and "scholar_pool.py submit" in info["commands"]["scholar_slurm"]
        assert "local" in info["commands"] and len(info["commands"]["local"]) > 10

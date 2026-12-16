"""End-to-end integration tests for the unified 5-seed baseline registry, CLI runner, Wilson CI, and leakage guards."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.v2 import run_baselines_5seed as runner
from spec2mpc.baselines.registry import (
    BASELINE_REGISTRY,
    BENCHMARKS,
    EVAL_SEEDS,
    PLAN_SEEDS,
    STANDARD_EPISODE_KEYS,
    EpisodeResult,
    format_summary_table,
    get_baseline_spec,
    list_baselines,
    probe_all_baselines,
    resolve_baseline_names,
    summarize_episodes,
    validate_disjoint_seeds,
    validate_episode_dict,
    wilson_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

LEGACY_BASELINE_RELPATHS = {
    "spec2mpc/baselines/__init__.py",
    "spec2mpc/baselines/applv_lang.py",
    "spec2mpc/baselines/controllers.py",
    "spec2mpc/baselines/llm.py",
    "spec2mpc/baselines/llm_program.py",
    "spec2mpc/baselines/moveit_v2.py",
    "spec2mpc/baselines/nav_stack.py",
    "spec2mpc/baselines/nav_v2.py",
    "spec2mpc/baselines/oracle_bo.py",
    "spec2mpc/baselines/oracle_reader.py",
    "spec2mpc/baselines/simple.py",
    "spec2mpc/baselines/vla.py",
    "spec2mpc/baselines/vla_v2/__init__.py",
    "spec2mpc/baselines/vla_v2/closed_loop.py",
    "spec2mpc/baselines/vla_v2/dataset.py",
    "spec2mpc/baselines/vla_v2/executor.py",
    "spec2mpc/baselines/vla_v2/modal_train.py",
    "spec2mpc/baselines/vla_v2/npz_train.py",
    "spec2mpc/baselines/vla_v2/record.py",
}

FORBIDDEN_IMPORT_PREFIXES = ("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle")


def _ast_forbidden_imports(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(FORBIDDEN_IMPORT_PREFIXES):
                    hits.append(f"{py_path}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith(FORBIDDEN_IMPORT_PREFIXES):
                hits.append(f"{py_path}:{node.lineno}: from {mod} import ...")
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.startswith(FORBIDDEN_IMPORT_PREFIXES)
            ):
                hits.append(f"{py_path}:{node.lineno}: import_module({node.args[0].value!r})")
    return hits


def test_registry_covers_all_six_baseline_categories():
    expected = {
        "oap_gpt62": "spec2mpc.baselines.oap",
        "oap_qwen": "spec2mpc.baselines.oap",
        "language_mpc": "spec2mpc.baselines.language_mpc",
        "learned_specialist": "spec2mpc.baselines.learned_specialists",
        "classical_specialist": "spec2mpc.baselines.classical_specialists",
        "finetuned_vla": "spec2mpc.baselines.vla_v2",
    }
    assert set(list_baselines()) == set(expected)
    for key, module_path in expected.items():
        spec = get_baseline_spec(key)
        assert spec.module_path == module_path
        assert set(BENCHMARKS).issubset(set(spec.supported_benchmarks))

    assert resolve_baseline_names("all") == list_baselines()
    assert resolve_baseline_names("oap_gpt62, classical_specialist") == [
        "oap_gpt62",
        "classical_specialist",
    ]
    with pytest.raises(KeyError):
        get_baseline_spec("unknown_baseline")
    with pytest.raises(KeyError):
        resolve_baseline_names("oap_gpt62,not_real")


def test_registry_probe_all_six_baselines_and_symbols_resolved():
    caps = probe_all_baselines(REPO_ROOT)
    assert set(caps) == set(BASELINE_REGISTRY)
    for key, info in caps.items():
        spec = get_baseline_spec(key)
        assert info["key"] == key
        assert info["available"] is True, f"{key} unavailable: {info['errors']}"
        assert not info["missing_modules"], f"{key} missing modules: {info['missing_modules']}"
        assert set(spec.adapter_symbols).issubset(set(info["available_adapters"])), (
            f"{key} missing adapters: {set(spec.adapter_symbols) - set(info['available_adapters'])}"
        )
        assert info["existing_configs"] == info["expected_configs"], (
            f"{key} missing configs: {info['expected_configs']}"
        )
        for sym in spec.adapter_symbols:
            assert spec.resolve_adapter(sym) is not None


def test_seed_constants_and_disjointness_validation():
    assert EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert PLAN_SEEDS == (100, 101)
    assert validate_disjoint_seeds(PLAN_SEEDS, EVAL_SEEDS) is True

    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_seeds(PLAN_SEEDS, (0, 1, 100))
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_seeds(PLAN_SEEDS, (101,))
    with pytest.raises(ValueError, match="empty"):
        validate_disjoint_seeds(PLAN_SEEDS, ())
    with pytest.raises(ValueError, match="boolean"):
        validate_disjoint_seeds(PLAN_SEEDS, (True,))


def test_wilson_ci_and_suite_summary_plain_english():
    lo_all, hi_all = wilson_ci(5, 5)
    assert 0.5 <= lo_all < hi_all <= 1.0
    assert hi_all == pytest.approx(1.0)

    lo_none, hi_none = wilson_ci(0, 5)
    assert lo_none == pytest.approx(0.0)
    assert 0.0 < hi_none < 0.6

    lo_mid, hi_mid = wilson_ci(3, 5)
    assert 0.0 < lo_mid < 0.6 < hi_mid < 1.0

    assert wilson_ci(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_ci(6, 5)

    episodes = [
        EpisodeResult(
            baseline="oap_gpt62",
            variant="OpenAI GPT-6.2 Sol, max 3 draft-review-refine rounds",
            benchmark="barn",
            episode_id="barn_ep00",
            seed=s,
            success=(s != 2),
            final_success=(s != 2),
            score=0.9 if s != 2 else 0.3,
            collisions=0 if s != 2 else 1,
            min_clearance_m=0.25 if s != 2 else 0.0,
            wall_s=0.12 + 0.01 * s,
            api_cost_usd=0.005,
            tokens_in=500,
            tokens_out=200,
            metadata={"max_rounds": 3, "reasoning_effort": "high", "evaluation_seed": s},
        )
        for s in EVAL_SEEDS
    ]
    summaries = summarize_episodes(episodes)
    assert len(summaries) == 1
    s = summaries[0]
    assert s.n_episodes == 5
    assert s.n_tasks == 1
    assert s.n_seeds == 5
    assert s.seeds == EVAL_SEEDS
    assert s.success_count == 4
    assert s.success_rate == pytest.approx(0.8)
    assert s.success_ci_low < 0.8 < s.success_ci_high
    assert s.final_success_rate == pytest.approx(0.8)
    assert s.total_api_cost_usd == pytest.approx(0.025)
    assert s.total_tokens_in == 2500
    assert s.total_tokens_out == 1000
    assert "max rounds=3" in s.parameter_summary
    assert "reasoning effort=high" in s.parameter_summary
    assert "evaluation seed" not in s.parameter_summary

    table = format_summary_table(summaries)
    assert "oap_gpt62" in table
    assert "4/5" in table
    assert "80.0%" in table
    assert "0,1,2,3,4" in table


def test_real_merged_adapter_execution_across_all_six_baselines(tmp_path: Path):
    expected_prefixes = {
        "oap_gpt62": "spec2mpc.baselines.oap:OaPBaselineAdapter",
        "oap_qwen": "spec2mpc.baselines.oap:OaPBaselineAdapter",
        "language_mpc": "spec2mpc.baselines.language_mpc:LanguageMPCBaselineAdapter",
        "learned_specialist": "spec2mpc.baselines.learned_specialists:",
        "classical_specialist": "spec2mpc.baselines.classical_specialists:",
        "finetuned_vla": "spec2mpc.baselines.vla_v2:",
    }
    for key, prefix in expected_prefixes.items():
        ep = runner.run_one_smoke_episode(key, "barn", 3, live=False, scratch_dir=tmp_path)
        assert ep.baseline == key
        assert ep.seed == 3
        src = str(ep.metadata.get("adapter_source", ""))
        assert src.startswith(prefix), f"{key} did not invoke real adapter: {src!r}"
        assert "mock_offline_smoke" not in src
        assert "imported_module_smoke" not in src
        assert "harness_lightweight_sim_fallback" not in src


def test_cli_smoke_five_seeds_and_resume_safety(tmp_path: Path):
    out_dir = tmp_path / "smoke_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "v2" / "run_baselines_5seed.py"),
        "--baselines",
        "all",
        "--benchmarks",
        ",".join(BENCHMARKS),
        "--seeds",
        "0,1,2,3,4",
        "--smoke",
        "--out",
        str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    jsonl_path = out_dir / "episodes.jsonl"
    summary_path = out_dir / "summary.json"
    md_path = out_dir / "summary.md"
    assert jsonl_path.exists()
    assert summary_path.exists()
    assert md_path.exists()

    lines = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    expected_count = len(BASELINE_REGISTRY) * len(BENCHMARKS) * len(EVAL_SEEDS)
    assert len(lines) == expected_count  # 6 * 5 * 5 = 150

    seen_keys = set()
    for row in lines:
        norm = validate_episode_dict(row)
        assert set(norm.keys()) == set(STANDARD_EPISODE_KEYS)
        assert norm["seed"] in EVAL_SEEDS
        assert norm["seed"] not in PLAN_SEEDS
        src = str(norm["metadata"].get("adapter_source", ""))
        assert src.startswith("spec2mpc.baselines."), f"Unexpected adapter_source: {src!r}"
        assert "fallback" not in src
        assert "mock_offline_smoke" not in src
        assert "imported_module_smoke" not in src
        seen_keys.add((norm["baseline"], norm["benchmark"], norm["episode_id"], norm["seed"]))
    assert len(seen_keys) == expected_count

    summary = json.loads(summary_path.read_text())
    assert summary["eval_seeds"] == [0, 1, 2, 3, 4]
    assert summary["plan_seeds"] == [100, 101]
    assert summary["n_episodes"] == expected_count
    assert len(summary["summaries"]) == len(BASELINE_REGISTRY) * len(BENCHMARKS)
    for group in summary["summaries"]:
        assert group["seeds"] == [0, 1, 2, 3, 4]
        assert group["n_episodes"] == 5
        assert 0.0 <= group["success_ci_low"] <= group["success_rate"] <= group["success_ci_high"] <= 1.0

    # Re-running with the same --out must resume without duplicating episodes.
    res_resume = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res_resume.returncode == 0, res_resume.stderr
    lines_after = [line for line in jsonl_path.read_text().splitlines() if line.strip()]
    assert len(lines_after) == expected_count


def test_cli_rejects_overlapping_plan_seeds(tmp_path: Path):
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "v2" / "run_baselines_5seed.py"),
        "--baselines",
        "oap_gpt62",
        "--benchmarks",
        "barn",
        "--seeds",
        "0,1,100",
        "--smoke",
        "--out",
        str(tmp_path / "bad_seeds"),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode != 0
    assert "overlap" in (res.stderr + res.stdout).lower()


def test_cli_check_training_ready_does_not_train(tmp_path: Path):
    out_dir = tmp_path / "ready_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "v2" / "run_baselines_5seed.py"),
        "--check-training-ready",
        "--out",
        str(out_dir),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Training readiness failed:\n{res.stderr}"

    report_path = out_dir / "training_readiness.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text())
    assert report["training_executed"] is False
    assert report["eval_seeds"] == [0, 1, 2, 3, 4]
    assert report["plan_seeds"] == [100, 101]
    assert report["checks"]["finetuned_vla"]["dataset_roundtrip_ok"] is True
    assert report["checks"]["finetuned_vla"]["status"] == "ready"
    assert report["checks"]["finetuned_vla"]["train_prep_smoke_result"]["ok"] is True
    assert report["checks"]["learned_specialist"]["status"] == "ready"
    assert report["checks"]["learned_specialist"]["readiness_report"]["training_executed"] is False


def test_ast_zero_rubric_leakage_and_no_test_cards_reference():
    baselines_dir = REPO_ROOT / "spec2mpc" / "baselines"
    new_baseline_files = [
        p
        for p in sorted(baselines_dir.rglob("*.py"))
        if p.relative_to(REPO_ROOT).as_posix() not in LEGACY_BASELINE_RELPATHS
    ]
    expected_new = {
        "spec2mpc/baselines/registry.py",
        "spec2mpc/baselines/oap.py",
        "spec2mpc/baselines/language_mpc.py",
        "spec2mpc/baselines/learned_specialists.py",
        "spec2mpc/baselines/classical_specialists.py",
        "spec2mpc/baselines/vla_v2/smolvla.py",
        "spec2mpc/baselines/vla_v2/train_prep.py",
    }
    assert expected_new.issubset({p.relative_to(REPO_ROOT).as_posix() for p in new_baseline_files})

    violations: list[str] = []
    for py_path in new_baseline_files:
        violations.extend(_ast_forbidden_imports(py_path))
    assert not violations, f"Forbidden rubric/eval/oracle imports in new baseline files: {violations}"

    forbidden_cards_token = "cards" + "/" + "test"
    files_to_scan = [
        *new_baseline_files,
        REPO_ROOT / "scripts" / "v2" / "run_baselines_5seed.py",
        REPO_ROOT / "scripts" / "v2" / "train_learned_specialists.py",
        Path(__file__).resolve(),
    ]
    literal_hits = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in files_to_scan
        if forbidden_cards_token in p.read_text(encoding="utf-8")
    ]
    assert not literal_hits, f"Forbidden literal found in: {literal_hits}"

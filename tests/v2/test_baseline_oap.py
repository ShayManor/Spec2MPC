"""Offline unit and smoke tests for the Objectives as Policies (OaP) baseline."""
from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spec2mpc.baselines import oap  # noqa: E402
from spec2mpc.baselines.llm_program import openai_schema  # noqa: E402
from spec2mpc.baselines.oap import (  # noqa: E402
    ASTRA_GPT62_MODEL,
    DEFAULT_GPT62_MODEL,
    DEFAULT_QWEN_MODEL,
    EVAL_SEEDS,
    PLAN_SEEDS,
    BudgetExceededError,
    OaPBaselineAdapter,
    OaPPlanner,
    OpenAIResponsesBackend,
    SpendLedger,
    VLLMQwenBackend,
    from_config,
    make_cache_key,
    subsample_snapshots,
)
from spec2mpc.core import Entity, Executor, ExecutorError, Program, RobotSpec, Scene, Stage, Term  # noqa: E402
from spec2mpc.program import json_schema, validate  # noqa: E402

REQUIRED_EPISODE_KEYS = frozenset({
    "baseline",
    "variant",
    "benchmark",
    "episode_id",
    "seed",
    "success",
    "final_success",
    "score",
    "collisions",
    "min_clearance_m",
    "wall_s",
    "api_cost_usd",
    "tokens_in",
    "tokens_out",
    "metadata",
})


def _robot(name: str = "rover_0") -> RobotSpec:
    return RobotSpec(
        family="rover2d",
        name=name,
        mjcf_path="rover2d.xml",
        params={"mass_kg": 25.0},
        frames=["base"],
        actuators=["left_wheel", "right_wheel"],
        limits={"speed_mps": 2.0},
        floors={"min_clearance_m": 0.20, "max_speed_frac": 0.9},
        runtime={"control_hz": 20.0},
        perception={"pos_noise_m": 0.03},
    )


def _scene(image: np.ndarray | None = None, goal_x: float = 5.0) -> Scene:
    goal_poly = np.array([
        [goal_x - 0.5, -0.5, 0.0],
        [goal_x + 0.5, -0.5, 0.0],
        [goal_x + 0.5, 0.5, 0.0],
        [goal_x - 0.5, 0.5, 0.0],
    ])
    return Scene(
        entities=[
            Entity("goal_0", "goal", "region", np.array([goal_x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                   np.array([0.5, 0.5, 0.1]), goal_poly, None),
            Entity("cone_0", "orange cone", "object", np.array([2.5, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0]),
                   np.array([0.15, 0.15, 0.25]), None, None),
        ],
        image=image,
        t_s=0.0,
    )


def _prog(speed: float = 0.5, clearance: float = 0.25) -> Program:
    return Program([
        Stage(
            terms=[
                Term("pose_to", ["base", "goal_0"], {}),
                Term("clearance", ["robot", "scene"], {"margin_m": clearance}),
                Term("limit", ["speed"], {"value": speed}),
            ],
            until=Term("dist_below", ["base", "goal_0"], {"d": 0.2}),
        )
    ])


def _trace(*, end_x: float, min_clr: float, contacts: list | None = None, k: int = 20) -> dict[str, Any]:
    t = np.linspace(0.0, 5.0, k)
    base = np.zeros((k, 7))
    base[:, 0] = np.linspace(0.0, end_x, k)
    base[:, 3] = 1.0
    c_str = json.dumps(contacts if contacts is not None else [[] for _ in range(k)])
    return {
        "t_s": t,
        "min_clearance_m": np.full(k, min_clr),
        "robot_base_pose": base,
        "energy_J": np.linspace(0.0, 12.0, k),
        "entity_pose/base": base,
        "contacts_json": c_str,
    }


class FakeResponsesClient:
    def __init__(self, texts: list[str], *, tokens_in: int = 500, cached: int = 100, tokens_out: int = 200):
        self.texts = texts
        self.calls: list[dict[str, Any]] = []
        self.tokens_in = tokens_in
        self.cached = cached
        self.tokens_out = tokens_out
        self.responses = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self.texts) - 1)
        return SimpleNamespace(
            id=f"resp_{len(self.calls)}",
            model=kwargs["model"],
            status="completed",
            output_text=self.texts[idx],
            usage=SimpleNamespace(
                input_tokens=self.tokens_in,
                output_tokens=self.tokens_out,
                input_tokens_details=SimpleNamespace(cached_tokens=self.cached),
                output_tokens_details=SimpleNamespace(reasoning_tokens=50),
            ),
        )


class FakeVLLMClient:
    def __init__(self, texts: list[str], *, prompt_tokens: int = 400, completion_tokens: int = 150):
        self.texts = texts
        self.calls: list[dict[str, Any]] = []
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self.texts) - 1)
        return SimpleNamespace(
            id=f"chatcmpl_{len(self.calls)}",
            model=kwargs["model"],
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.texts[idx]))],
            usage=SimpleNamespace(prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens),
        )


def test_zero_rubric_leakage_and_seed_disjointness():
    src = inspect.getsource(oap)
    tree = ast.parse(src)
    forbidden_modules = ("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for mod in forbidden_modules:
                    assert not alias.name.startswith(mod), f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            for mod in forbidden_modules:
                assert not mod_name.startswith(mod), f"Forbidden import-from {mod_name}"

    forbidden_ref = "cards/" + "test"
    for rel in (
        "spec2mpc/baselines/oap.py",
        "configs/v2/baselines/oap_gpt62.yaml",
        "configs/v2/baselines/oap_qwen.yaml",
    ):
        assert forbidden_ref not in (ROOT / rel).read_text(encoding="utf-8")

    assert EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert PLAN_SEEDS == (100, 101)
    assert set(EVAL_SEEDS).isdisjoint(PLAN_SEEDS)


def test_gpt62_and_qwen_configs_and_backends(tmp_path):
    gpt_cfg = yaml.safe_load((ROOT / "configs/v2/baselines/oap_gpt62.yaml").read_text(encoding="utf-8"))
    assert gpt_cfg["model"] == DEFAULT_GPT62_MODEL == "gpt-6.2-sol"
    gpt_cfg["cache_path"] = str(tmp_path / "gpt_cache.json")
    gpt_cfg["ledger_path"] = str(tmp_path / "gpt_cost.jsonl")

    p_txt = json.dumps(_prog().to_json())
    # Include nullable optional params to test from_openai roundtrip
    nullable_json = json.dumps({
        "stages": [{
            "terms": [{"type": "pose_to", "args": ["base", "goal_0"], "params": {"w": 2.0, "x_offset_m": None}}],
            "until": {"type": "dist_below", "args": ["base", "goal_0"], "params": {"d": 0.2}},
        }]
    })
    fake_gpt = FakeResponsesClient([nullable_json, p_txt])
    adapter_gpt = from_config(gpt_cfg, client=fake_gpt, benchmark="barn")
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    ep_gpt = adapter_gpt.run_episode("ep_0", "drive to goal_0", _robot(), _scene(img), seed=0)

    assert len(fake_gpt.calls) == 2  # draft + self-review
    call0 = fake_gpt.calls[0]
    assert call0["model"] == "gpt-6.2-sol"
    assert call0["reasoning"] == {"effort": "high"}
    assert call0["text"]["format"]["strict"] is True
    assert call0["text"]["format"]["schema"] == openai_schema(json_schema(_robot(), _scene(img)))
    assert [part["type"] for part in call0["input"][0]["content"]] == ["input_image", "input_text"]
    assert ep_gpt["api_cost_usd"] > 0.0
    assert ep_gpt["tokens_in"] == 1000
    assert ep_gpt["tokens_out"] == 400

    # Configurable gpt-6.2-astra
    astra_cfg = dict(gpt_cfg, model=ASTRA_GPT62_MODEL, cache_path=str(tmp_path / "astra_cache.json"))
    fake_astra = FakeResponsesClient([p_txt])
    adapter_astra = from_config(astra_cfg, client=fake_astra)
    ep_astra = adapter_astra.run_episode("ep_a", "drive to goal_0", _robot(), _scene(), seed=1)
    assert fake_astra.calls[0]["model"] == "gpt-6.2-astra"
    assert ep_astra["api_cost_usd"] > ep_gpt["api_cost_usd"]

    # Local Qwen3.8-27B-FP8 via vLLM guided JSON ($0.00 API cost)
    qwen_cfg = yaml.safe_load((ROOT / "configs/v2/baselines/oap_qwen.yaml").read_text(encoding="utf-8"))
    assert qwen_cfg["model"] == DEFAULT_QWEN_MODEL == "Qwen/Qwen3.8-27B-FP8"
    qwen_cfg["cache_path"] = str(tmp_path / "qwen_cache.json")
    fake_vllm = FakeVLLMClient([f"<think>plan carefully</think>\n{p_txt}"])
    adapter_qwen = from_config(qwen_cfg, client=fake_vllm, benchmark="commonroad")
    ep_qwen = adapter_qwen.run_episode("ep_q", "drive to goal_0", _robot(), _scene(img), seed=2)

    assert fake_vllm.calls[0]["model"] == "Qwen/Qwen3.8-27B-FP8"
    assert fake_vllm.calls[0]["extra_body"] == {"guided_json": json_schema(_robot(), _scene(img))}
    assert ep_qwen["api_cost_usd"] == 0.0
    assert ep_qwen["tokens_in"] == 800
    assert ep_qwen["tokens_out"] == 300


def test_draft_review_refine_early_stop_and_snapshot_subsampling(tmp_path):
    draft = _prog(speed=0.9, clearance=0.10)
    reviewed = _prog(speed=0.7, clearance=0.15)
    refined = _prog(speed=0.4, clearance=0.30)

    fake_gpt = FakeResponsesClient([
        json.dumps(draft.to_json()),
        json.dumps(reviewed.to_json()),
        json.dumps(refined.to_json()),
    ])
    backend = OpenAIResponsesBackend(client=fake_gpt, ledger_path=tmp_path / "ledger.jsonl")

    seen_plan_seeds: list[tuple[int, ...]] = []
    goal_poly = np.array([[4.5, -0.5], [5.5, -0.5], [5.5, 0.5], [4.5, 0.5]])

    def dry_run_fn(prog: Program, cmd: str, robot: RobotSpec, scene: Scene, seeds: tuple[int, ...]) -> dict[str, Any]:
        del cmd, robot, scene
        seen_plan_seeds.append(seeds)
        clr = prog.stages[0].terms[1].params["margin_m"]
        if clr < 0.25:
            # Round 0 fails PGOV is_confident_pass (low clearance + short of goal) and injects forbidden key to test stripping
            return {
                "traces": [_trace(end_x=2.0, min_clr=0.05, contacts=[[["robot:base", "cone_0", 12.0]]]),
                           _trace(end_x=2.2, min_clr=0.06)],
                "reg_map": {"goal": goal_poly},
                "success": False,
                "oracle": "MUST_NOT_LEAK",
            }
        return {
            "traces": [_trace(end_x=5.0, min_clr=0.30), _trace(end_x=5.0, min_clr=0.28)],
            "reg_map": {"goal": goal_poly},
        }

    planner = OaPPlanner(
        backend=backend,
        dry_run_fn=dry_run_fn,
        cache_path=tmp_path / "cache.json",
        self_review=True,
        max_rounds=2,
        early_stop_on_clean_pass=True,
        n_snapshots=6,
    )
    res = planner.plan("drive to goal_0", _robot(), _scene())

    assert seen_plan_seeds == [PLAN_SEEDS, PLAN_SEEDS]
    assert res.self_review_changed is True
    assert res.rounds_used == 1
    assert res.early_stopped is True
    assert res.clean_dry_run_pass is True
    assert res.program == refined
    assert len(res.programs_by_round) == 2
    assert len(fake_gpt.calls) == 3  # draft + self-review + 1 feedback round (early stopped before round 2)

    # Verify feedback prompt sent on round 1 contains PGOV cues & 6 subsampled snapshots, zero forbidden keys
    fb_call_text = fake_gpt.calls[2]["input"][0]["content"][0]["text"]
    assert "CONTACT_COLLISION" in fb_call_text or "GOAL_STALL_SHORT" in fb_call_text
    assert "MUST_NOT_LEAK" not in fb_call_text
    assert len(res.dry_run_outcomes[0]["snapshots"]) == 6
    assert res.dry_run_outcomes[0]["snapshots"][0]["step"] == 0
    assert res.dry_run_outcomes[0]["snapshots"][-1]["step"] == 19

    # Direct subsample_snapshots check
    assert len(subsample_snapshots([{"step": i} for i in range(15)], 6)) == 6


def test_max_rounds_and_unchanged_revision_handling(tmp_path):
    p0 = _prog(speed=0.8)
    # Review returns identical program -> self_review_changed=False; feedback r1 returns p1; r2 returns p1 unchanged -> stops
    p1 = _prog(speed=0.5)
    fake_vllm = FakeVLLMClient([
        json.dumps(p0.to_json()),
        json.dumps(p0.to_json()),  # unchanged self-review
        json.dumps(p1.to_json()),  # feedback r1
        json.dumps(p1.to_json()),  # unchanged feedback r2 -> stops cleanly
    ])
    backend = VLLMQwenBackend(client=fake_vllm)
    goal_poly = np.array([[4.5, -0.5], [5.5, -0.5], [5.5, 0.5], [4.5, 0.5]])

    dry_calls = 0

    def failing_dry_run(prog, cmd, robot, scene, seeds):
        nonlocal dry_calls
        dry_calls += 1
        return {"traces": [_trace(end_x=1.5, min_clr=0.25)], "reg_map": {"goal": goal_poly}}

    planner = OaPPlanner(backend=backend, dry_run_fn=failing_dry_run, max_rounds=2, cache_path=tmp_path / "c.json")
    res = planner.plan("drive to goal_0", _robot(), _scene())
    assert res.self_review_changed is False
    assert res.rounds_used == 1  # r2 was unchanged so stopped without incrementing rounds_used to 2
    assert res.early_stopped is False
    assert res.clean_dry_run_pass is False
    assert dry_calls == 2  # initial + after r1


def test_schema_validation_format_repair_and_error(tmp_path):
    bad_prog = Program([Stage([Term("pose_to", ["base", "missing_entity"], {})], Term("timeout", [], {"t_s": 2.0}))])
    assert validate(bad_prog, _robot(), _scene())
    good_txt = json.dumps(_prog().to_json())

    # Invalid once -> format repair succeeds
    fake1 = FakeResponsesClient([json.dumps(bad_prog.to_json()), good_txt])
    planner1 = OaPPlanner(
        backend=OpenAIResponsesBackend(client=fake1),
        dry_run_fn=None,
        self_review=False,
        cache_path=tmp_path / "c1.json",
    )
    prog1 = planner1.act("drive to goal_0", _robot(), _scene())
    assert prog1 == _prog()
    assert len(fake1.calls) == 2
    assert isinstance(planner1, Executor)

    # Invalid twice -> raises ExecutorError("invalid_program"), nothing cached
    fake2 = FakeResponsesClient(['{"stages": [{"terms":', json.dumps(bad_prog.to_json())])
    cache2 = tmp_path / "c2.json"
    planner2 = OaPPlanner(
        backend=OpenAIResponsesBackend(client=fake2),
        dry_run_fn=None,
        self_review=False,
        cache_path=cache2,
    )
    with pytest.raises(ExecutorError) as exc:
        planner2.act("drive to goal_0", _robot(), _scene())
    assert exc.value.code == "invalid_program"
    assert len(fake2.calls) == 2
    assert not cache2.exists() or json.loads(cache2.read_text()) == {}


def test_disk_cache_hits_and_key_dimensions(tmp_path):
    p_txt = json.dumps(_prog().to_json())
    fake = FakeResponsesClient([p_txt, p_txt])
    cache_path = tmp_path / "cache.json"
    planner = OaPPlanner(
        backend=OpenAIResponsesBackend(client=fake),
        self_review=True,
        cache_path=cache_path,
    )
    res1 = planner.plan("drive to goal_0", _robot(), _scene())
    assert res1.llm_calls == 2 and res1.cache_hits == 0

    # Same inputs hit disk cache (0 LLM calls, $0.00 cost)
    res2 = planner.plan("drive to goal_0", _robot(), _scene())
    assert res2.llm_calls == 0 and res2.cache_hits == 2 and res2.api_cost_usd == 0.0
    assert res2.program == res1.program

    # Fresh planner instance on same cache file also hits
    fake_unused = FakeResponsesClient(["unused"])
    planner2 = OaPPlanner(
        backend=OpenAIResponsesBackend(client=fake_unused),
        self_review=True,
        cache_path=cache_path,
    )
    res3 = planner2.plan("drive to goal_0", _robot(), _scene())
    assert res3.llm_calls == 0 and res3.cache_hits == 2 and fake_unused.calls == []

    # Cache key changes when any of (model, command, robot, scene_hash, round, feedback) changes
    r_a, s_a = _robot("rover_0"), _scene()
    k0 = make_cache_key("gpt-6.2-sol", "cmd", r_a, s_a, "draft", None, effort="high")
    assert make_cache_key("gpt-6.2-astra", "cmd", r_a, s_a, "draft", None, effort="high") != k0
    assert make_cache_key("gpt-6.2-sol", "other", r_a, s_a, "draft", None, effort="high") != k0
    assert make_cache_key("gpt-6.2-sol", "cmd", _robot("rover_1"), s_a, "draft", None, effort="high") != k0
    assert make_cache_key("gpt-6.2-sol", "cmd", r_a, _scene(goal_x=8.0), "draft", None, effort="high") != k0
    assert make_cache_key("gpt-6.2-sol", "cmd", r_a, s_a, "self_review", None, effort="high") != k0
    assert make_cache_key("gpt-6.2-sol", "cmd", r_a, s_a, "draft", "collided", effort="high") != k0


def test_spend_ledger_persistence_and_budget_cap(tmp_path):
    ledger_path = tmp_path / "spend.jsonl"
    p_txt = json.dumps(_prog().to_json())
    fake = FakeResponsesClient([p_txt], tokens_in=1000, cached=200, tokens_out=500)
    # Cost per call = (800 * 2e-6) + (200 * 0.1e-6) + (500 * 10e-6) = 0.0016 + 0.00002 + 0.005 = 0.00662
    ledger = SpendLedger(ledger_path, cap_usd=1.0)
    backend = OpenAIResponsesBackend(client=fake, ledger=ledger, max_output_tokens=16000)
    planner = OaPPlanner(backend=backend, self_review=False, cache_path=tmp_path / "c.json")
    res = planner.plan("drive to goal_0", _robot(), _scene())
    assert res.api_cost_usd == pytest.approx(0.00662)

    # Reload ledger from disk
    reloaded = SpendLedger(ledger_path, cap_usd=1.0)
    assert reloaded.spent_usd == pytest.approx(0.00662)

    # Budget cap blocks request BEFORE calling client
    tight_ledger = SpendLedger(tmp_path / "tight.jsonl", cap_usd=0.01)
    fake_blocked = FakeResponsesClient([p_txt])
    blocked_backend = OpenAIResponsesBackend(client=fake_blocked, ledger=tight_ledger, max_output_tokens=16000)
    blocked_planner = OaPPlanner(backend=blocked_backend, self_review=False, cache_path=tmp_path / "cb.json")
    with pytest.raises(BudgetExceededError) as exc:
        blocked_planner.plan("drive to goal_0", _robot(), _scene())
    assert exc.value.code == "budget_exceeded"
    assert fake_blocked.calls == []


def test_five_seed_evaluation_and_standardized_episode_dict(tmp_path):
    p_txt = json.dumps(_prog().to_json())
    fake_vllm = FakeVLLMClient([p_txt])
    goal_poly = np.array([[4.5, -0.5], [5.5, -0.5], [5.5, 0.5], [4.5, 0.5]])

    def clean_dry_run(prog, cmd, robot, scene, seeds):
        return {"traces": [_trace(end_x=5.0, min_clr=0.28)], "reg_map": {"goal": goal_poly}}

    def eval_fn(prog: Program, cmd: str, robot: RobotSpec, scene: Scene, seed: int) -> dict[str, Any]:
        assert seed in EVAL_SEEDS
        assert seed not in PLAN_SEEDS
        return {
            "success": True,
            "final_success": True,
            "score": 0.95,
            "collisions": 0,
            "min_clearance_m": 0.27,
            "wall_s": 0.42,
        }

    planner = OaPPlanner(
        backend=VLLMQwenBackend(client=fake_vllm),
        dry_run_fn=clean_dry_run,
        cache_path=tmp_path / "c5.json",
    )
    adapter = OaPBaselineAdapter(planner, benchmark="barn", eval_fn=eval_fn)

    # Disjointness guards
    with pytest.raises(ValueError):
        OaPPlanner(backend=VLLMQwenBackend(client=fake_vllm), plan_seeds=(0, 100))
    with pytest.raises(ValueError):
        adapter.reset(100)

    episodes = adapter.run_5_seeds("barn_t01", "drive to goal_0", _robot(), _scene())
    assert len(episodes) == 5
    assert [ep["seed"] for ep in episodes] == list(EVAL_SEEDS)
    for ep in episodes:
        assert set(ep.keys()) == REQUIRED_EPISODE_KEYS
        assert ep["baseline"] == "oap"
        assert ep["benchmark"] == "barn"
        assert ep["success"] is True
        assert ep["final_success"] is True
        assert ep["collisions"] == 0
        assert ep["min_clearance_m"] == pytest.approx(0.27)
        assert ep["api_cost_usd"] == 0.0
        assert isinstance(ep["metadata"], dict)
        assert ep["metadata"]["plan_seeds"] == [100, 101]
        assert ep["metadata"]["model"] == DEFAULT_QWEN_MODEL

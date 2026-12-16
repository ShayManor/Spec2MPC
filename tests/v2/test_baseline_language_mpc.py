import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spec2mpc.core import Entity, ExecutorError, Program, RobotSpec, Scene
from spec2mpc.program import validate


def _kart_robot() -> RobotSpec:
    return RobotSpec(
        family="kart",
        name="kart",
        mjcf_path="generated:kart.xml",
        params={"mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 1.0},
        frames=["base"],
        actuators=["steer", "throttle"],
        limits={"speed_mps": 17.5, "a_lat_max_mps2": 6.0},
        floors={"min_clearance_m": 0.2, "max_speed_frac": 1.0, "max_force_frac": 1.0},
        runtime={"control_rate_hz": 20.0, "solver_iters": 10},
        perception={"range_m": 30.0, "loc_noise_std_m": 0.05},
    )


def _rover_robot() -> RobotSpec:
    return RobotSpec(
        family="rover2d",
        name="rover2d",
        mjcf_path="generated:rover2d.xml",
        params={"mass_scale": 1.0},
        frames=["base"],
        actuators=["vx", "vy", "wz"],
        limits={"speed_mps": 2.0},
        floors={"min_clearance_m": 0.2, "max_speed_frac": 0.9, "max_force_frac": 0.9},
        runtime={"control_rate_hz": 20.0, "horizon_s": 2.0},
        perception={"range_m": 12.0, "loc_noise_std_m": 0.02},
    )


def _arm_robot() -> RobotSpec:
    return RobotSpec(
        family="arm",
        name="panda",
        mjcf_path="menagerie:franka_emika_panda/panda.xml",
        params={"mass_scale": 1.0},
        frames=["base", "ee"],
        actuators=[f"actuator{i}" for i in range(1, 9)],
        limits={"speed_mps": 1.0},
        floors={"min_clearance_m": 0.02, "max_speed_frac": 0.5, "max_force_frac": 0.5},
        runtime={"control_rate_hz": 100.0, "horizon_s": 1.0},
        perception={"range_m": 2.0, "loc_noise_std_m": 0.005},
    )


def _driving_scene() -> Scene:
    pts = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 1.0, 0.0], [15.0, 1.5, 0.0]])
    return Scene(
        entities=[
            Entity("base", "base", "robot_frame", np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]), None, None, None),
            Entity("route", "lane_center", "path", np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), None, pts, None),
            Entity("goal_0", "intersection exit", "region", np.array([15.0, 1.5, 0.0, 1.0, 0.0, 0.0, 0.0]), np.array([1.5, 1.5, 0.2]), None, None),
            Entity("vehicle_17", "slow lead car", "object", np.array([4.0, 0.1, 0.5, 1.0, 0.0, 0.0, 0.0]), np.array([1.8, 0.9, 0.7]), None, None),
            Entity("vehicle_32", "yielding opposing car", "object", np.array([12.0, -5.0, 0.5, 1.0, 0.0, 0.0, 0.0]), np.array([1.8, 0.9, 0.7]), None, None),
        ],
        image=None,
        t_s=0.0,
    )


def _rover_scene() -> Scene:
    return Scene(
        entities=[
            Entity("base", "base", "robot_frame", np.array([0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]), None, None, None),
            Entity("goal_0", "target dock", "region", np.array([6.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.1]), None, None),
            Entity("barrel_0", "obstacle barrel", "object", np.array([3.0, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]), np.array([0.3, 0.3, 0.4]), None, None),
            Entity("barrel_1", "side barrel", "object", np.array([3.0, 4.5, 0.3, 1.0, 0.0, 0.0, 0.0]), np.array([0.3, 0.3, 0.4]), None, None),
        ],
        image=None,
        t_s=0.0,
    )


def _arm_scene() -> Scene:
    return Scene(
        entities=[
            Entity("base", "base", "robot_frame", np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), None, None, None),
            Entity("ee", "ee", "robot_frame", np.array([0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]), None, None, None),
            Entity("mug_0", "red mug", "object", np.array([0.5, 0.1, 0.1, 1.0, 0.0, 0.0, 0.0]), np.array([0.04, 0.04, 0.06]), None, None),
            Entity("mug_0_grasp", "mug grasp", "grasp", np.array([0.5, 0.1, 0.12, 1.0, 0.0, 0.0, 0.0]), None, None, "mug_0"),
            Entity("bottle_0", "obstacle bottle", "object", np.array([0.45, -0.15, 0.1, 1.0, 0.0, 0.0, 0.0]), np.array([0.04, 0.04, 0.09]), None, None),
        ],
        image=None,
        t_s=0.0,
    )


def _sample_decision_json(
    action: str = "yield_and_follow",
    regime: str = "safety_priority",
    attn: dict[str, float] | None = None,
    target_entity: str = "goal_0",
    selected_path: str = "route",
) -> str:
    return json.dumps({
        "reasoning": "vehicle_17 is directly ahead and slow; vehicle_32 is yielding off-axis and masked out.",
        "high_level_action": action,
        "attention_weights": attn if attn is not None else {"vehicle_17": 0.95, "vehicle_32": 0.05},
        "mpc_weights": {
            "weight_regime": regime,
            "w_tracking": 0.8,
            "w_action": 2.0,
            "w_smooth": 1.5,
            "w_safety": 4.2,
        },
        "guidance_targets": {
            "v_ref_frac": 0.45,
            "lane_offset_m": 0.0,
            "braking_guidance": 0.3,
            "clearance_margin_m": 0.4,
            "target_entity": target_entity,
            "selected_path": selected_path,
        },
    })


def test_scene_serialization_and_prompt_text():
    from spec2mpc.baselines.language_mpc import format_scene_text, serialize_scene

    sc = _driving_scene()
    robot = _kart_robot()
    summary = serialize_scene("Follow the road safely and yield if needed", robot, sc, style_hint="conservative")
    assert summary["robot"]["family"] == "kart"
    assert summary["participant_ids"] == ["vehicle_17", "vehicle_32"]
    assert summary["path_ids"] == ["route"]
    assert summary["goal_ids"] == ["goal_0"]
    assert len(summary["candidate_bezier_paths"]) == 3

    text = format_scene_text(summary)
    assert "vehicle_17" in text and "vehicle_32" in text
    assert "Candidate Bezier reference trajectories" in text
    assert "conservative" in text
    assert "rubric" not in text.lower()


def test_cot_schema_and_decision_parsing():
    from spec2mpc.baselines.language_mpc import decision_json_schema, parse_decision

    sc = _driving_scene()
    schema = decision_json_schema(sc, strict_openai=True)

    # Verify OpenAI strict mode invariant recursively
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert set(node.get("required", [])) == set(node.get("properties", {}))
                assert node.get("additionalProperties") is False
            for val in node.values():
                walk(val)
        elif isinstance(node, list):
            for val in node:
                walk(val)

    walk(schema)
    assert set(schema["properties"]["attention_weights"]["properties"]) == {"vehicle_17", "vehicle_32"}

    # Supports <think>...</think> and code fences
    raw_wrapped = "<think>reasoning internally</think>\n```json\n" + _sample_decision_json() + "\n```"
    dec = parse_decision(raw_wrapped, sc)
    assert dec.high_level_action == "yield_and_follow"
    assert dec.attention_weights == {"vehicle_17": 0.95, "vehicle_32": 0.05}
    assert dec.mpc_weights["weight_regime"] == "safety_priority"

    with pytest.raises(ExecutorError) as exc:
        parse_decision('{"reasoning": "x"}', sc)
    assert exc.value.code == "invalid_decision"


def test_translation_to_driving_params_and_programs_across_families():
    from spec2mpc.baselines.language_mpc import (
        parse_decision,
        translate_to_driving_params,
        translate_to_program,
    )

    # 1. Kart driving scenario + CommonRoad/driving MPC params
    kart = _kart_robot()
    d_scene = _driving_scene()
    dec_kart = parse_decision(_sample_decision_json(), d_scene)
    drv = translate_to_driving_params(dec_kart, kart, d_scene)
    for k in ("w_progress", "w_contour", "w_clearance", "v_ref", "lane_offset", "braking_guidance"):
        assert k in drv and isinstance(drv[k], float)
    assert drv["attention_mask"] == {"vehicle_17": 1, "vehicle_32": 0}
    assert 0.0 <= drv["v_ref"] <= kart.floors["max_speed_frac"]

    prog_kart = translate_to_program(dec_kart, kart, d_scene)
    assert isinstance(prog_kart, Program)
    assert validate(prog_kart, kart, d_scene) == []
    clr_targets = [t.args[1] for t in prog_kart.stages[0].terms if t.type == "clearance"]
    assert "vehicle_17" in clr_targets and "vehicle_32" not in clr_targets

    # Stop override check
    dec_stop = parse_decision(_sample_decision_json(action="stop_and_wait", regime="action_override"), d_scene)
    drv_stop = translate_to_driving_params(dec_stop, kart, d_scene)
    assert drv_stop["v_ref"] == 0.0 and drv_stop["braking_guidance"] >= 0.9
    assert validate(translate_to_program(dec_stop, kart, d_scene), kart, d_scene) == []

    # 2. Rover2D navigation scenario
    rover = _rover_robot()
    r_scene = _rover_scene()
    dec_rover = parse_decision(
        _sample_decision_json(action="overtake_left", regime="tracking_priority", attn={"barrel_0": 0.9, "barrel_1": 0.1}, selected_path=""),
        r_scene,
    )
    prog_rover = translate_to_program(dec_rover, rover, r_scene)
    assert validate(prog_rover, rover, r_scene) == []

    # 3. Arm manipulation scenario (no velocity_to, valid multi-stage grasp_and_move)
    arm = _arm_robot()
    a_scene = _arm_scene()
    dec_arm = parse_decision(
        _sample_decision_json(
            action="grasp_and_move",
            regime="tracking_priority",
            attn={"bottle_0": 0.85, "mug_0": 0.2},
            target_entity="mug_0_grasp",
            selected_path="",
        ),
        a_scene,
    )
    prog_arm = translate_to_program(dec_arm, arm, a_scene)
    assert len(prog_arm.stages) == 2
    assert validate(prog_arm, arm, a_scene) == []
    assert all(t.type != "velocity_to" for st in prog_arm.stages for t in st.terms)


def test_openai_gpt62_and_qwen_vllm_backends_cache_and_spend(tmp_path):
    from spec2mpc.baselines.language_mpc import LanguageMPCBaselineAdapter

    sc = _driving_scene()
    kart = _kart_robot()
    calls = []

    class FakeOpenAIResponses:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                status="completed",
                output_text=_sample_decision_json(),
                usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
            )

    fake_openai_client = SimpleNamespace(responses=FakeOpenAIResponses())
    cache_file = tmp_path / "lmpc_cache.json"
    ledger_file = tmp_path / "lmpc_spend.jsonl"

    adapter = LanguageMPCBaselineAdapter(
        backend="openai",
        client=fake_openai_client,
        model="gpt-6.2",
        cache_path=cache_file,
        spend_ledger_path=ledger_file,
        spend_cap_usd=1.0,
    )
    ep1 = adapter.run_episode("Navigate safely through intersection", kart, sc, seed=0, episode_id="ep_gpt")
    assert len(calls) == 1
    assert calls[0]["model"] == "gpt-6.2"
    assert calls[0]["text"]["format"]["strict"] is True
    assert ep1["tokens_in"] == 1000 and ep1["tokens_out"] == 200
    assert ep1["api_cost_usd"] > 0.0
    assert ledger_file.exists()

    # Cache hit on fresh adapter instance -> 0 new API calls
    adapter2 = LanguageMPCBaselineAdapter(
        backend="openai",
        client=fake_openai_client,
        model="gpt-6.2",
        cache_path=cache_file,
        spend_ledger_path=ledger_file,
        spend_cap_usd=1.0,
    )
    ep2 = adapter2.run_episode("Navigate safely through intersection", kart, sc, seed=1, episode_id="ep_gpt_cached")
    assert len(calls) == 1
    assert ep2["metadata"]["Cache hit"] is True

    # Spend cap enforcement on new scene/command
    adapter_capped = LanguageMPCBaselineAdapter(
        backend="openai",
        client=fake_openai_client,
        model="gpt-6.2",
        cache_path=cache_file,
        spend_ledger_path=ledger_file,
        spend_cap_usd=0.0001,
    )
    with pytest.raises(ExecutorError) as cap_exc:
        adapter_capped.run_episode("Different command forcing cache miss", kart, sc, seed=0)
    assert cap_exc.value.code == "spend_cap_exceeded"

    # Local Qwen vLLM backend wiring (in-process .generate mock)
    vllm_calls = []

    class FakeVLLM:
        def generate(self, prompts, sampling_params, use_tqdm=False):
            vllm_calls.append((prompts, sampling_params))
            out = SimpleNamespace(text=_sample_decision_json(), token_ids=[1, 2, 3, 4])
            return [SimpleNamespace(outputs=[out], prompt_token_ids=[1] * 20)]

    qwen_adapter = LanguageMPCBaselineAdapter(
        backend="qwen_vllm",
        llm=FakeVLLM(),
        cache_path=tmp_path / "qwen_cache.json",
        spend_ledger_path=tmp_path / "qwen_spend.jsonl",
    )
    ep_q = qwen_adapter.run_episode("Navigate safely through intersection", kart, sc, seed=0)
    assert len(vllm_calls) == 1
    assert ep_q["variant"] == "Qwen/Qwen3.8-27B"
    assert ep_q["tokens_in"] == 20 and ep_q["tokens_out"] == 4
    assert ep_q["api_cost_usd"] == 0.0

    # GPT-6.1-sol + retry on malformed JSON
    retry_responses = ["not-valid-json", _sample_decision_json()]
    retry_calls = []

    class RetryOpenAIResponses:
        def create(self, **kwargs):
            idx = len(retry_calls)
            retry_calls.append(kwargs)
            return SimpleNamespace(
                status="completed",
                output_text=retry_responses[min(idx, len(retry_responses) - 1)],
                usage=SimpleNamespace(input_tokens=500, output_tokens=150),
            )

    gpt61_adapter = LanguageMPCBaselineAdapter(
        backend="openai",
        client=SimpleNamespace(responses=RetryOpenAIResponses()),
        model="gpt-6.1-sol",
        cache_path=tmp_path / "gpt61_cache.json",
        spend_ledger_path=tmp_path / "gpt61_spend.jsonl",
    )
    ep_61 = gpt61_adapter.run_episode("Yield to oncoming traffic", kart, sc, seed=0)
    assert len(retry_calls) == 2
    assert retry_calls[0]["model"] == "gpt-6.1-sol"
    assert ep_61["variant"] == "gpt-6.1-sol"

    # Qwen HTTP OpenAI-compatible vLLM server client wiring
    http_calls = []

    class FakeChatCompletions:
        def create(self, **kwargs):
            http_calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=_sample_decision_json()))],
                usage=SimpleNamespace(prompt_tokens=300, completion_tokens=80),
            )

    qwen_http_adapter = LanguageMPCBaselineAdapter(
        backend="qwen_vllm",
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeChatCompletions())),
        cache_path=tmp_path / "qwen_http_cache.json",
        spend_ledger_path=tmp_path / "qwen_http_spend.jsonl",
    )
    ep_qh = qwen_http_adapter.run_episode("Drive carefully", kart, sc, seed=0)
    assert len(http_calls) == 1
    assert ep_qh["tokens_in"] == 300 and ep_qh["tokens_out"] == 80


def test_config_yaml_and_sim_env_act_integration(tmp_path):
    from spec2mpc.baselines.language_mpc import LanguageMPCBaselineAdapter, load_config

    cfg = load_config()
    assert cfg["name"] == "language_mpc"
    assert cfg["seeds"]["eval_seeds"] == [0, 1, 2, 3, 4]
    assert cfg["seeds"]["plan_seeds"] == [100, 101]
    assert cfg["backend"]["openai"]["model"] == "gpt-6.2"
    assert cfg["backend"]["qwen_vllm"]["model_id"] == "Qwen/Qwen3.8-27B"

    kart = _kart_robot()
    sc = _driving_scene()
    adapter = LanguageMPCBaselineAdapter(
        backend="mock",
        cache_path=tmp_path / "act_cache.json",
        spend_ledger_path=tmp_path / "act_spend.jsonl",
    )
    prog = adapter.act("Follow the lane smoothly", kart, sc)
    assert validate(prog, kart, sc) == []

    seen_programs = []

    class FakeSimEnv:
        def run_program(self, program, max_s):
            seen_programs.append((program, max_s))
            return SimpleNamespace(status="done", trace={"min_clearance_m": np.array([0.8, 0.7]), "contacts": [[], []]})

    ep = adapter.run_episode("Follow the lane smoothly", kart, sc, seed=0, sim_env=FakeSimEnv(), max_s=12.0)
    assert len(seen_programs) == 1
    assert ep["success"] is True and ep["collisions"] == 0 and ep["min_clearance_m"] == 0.7


def test_5seed_determinism_and_standardized_episode_schema(tmp_path):
    from spec2mpc.baselines.language_mpc import EVAL_SEEDS, PLAN_SEEDS, LanguageMPCBaselineAdapter

    assert EVAL_SEEDS == (0, 1, 2, 3, 4)
    assert set(EVAL_SEEDS).isdisjoint(PLAN_SEEDS)

    adapter = LanguageMPCBaselineAdapter(
        backend="mock",
        cache_path=tmp_path / "mock_cache.json",
        spend_ledger_path=tmp_path / "mock_spend.jsonl",
    )
    kart = _kart_robot()
    sc = _driving_scene()

    run_a = adapter.run_5seed("Drive safely along the route", kart, sc, benchmark="commonroad", episode_id_prefix="cr_0")
    run_b = adapter.run_5seed("Drive safely along the route", kart, sc, benchmark="commonroad", episode_id_prefix="cr_0")

    required_keys = {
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
    }
    assert len(run_a) == 5
    assert [r["seed"] for r in run_a] == [0, 1, 2, 3, 4]
    for a, b in zip(run_a, run_b):
        assert required_keys.issubset(a.keys())
        assert a["baseline"] == "language_mpc"
        assert isinstance(a["success"], bool)
        assert isinstance(a["score"], float)
        assert isinstance(a["collisions"], int)
        assert a["success"] == b["success"] and a["score"] == b["score"]
        assert a["metadata"]["High-level maneuver"] == b["metadata"]["High-level maneuver"]
        # Plain-English metadata keys (no cryptic single-token codes)
        assert "Reference speed fraction" in a["metadata"]
        assert "Evaluation seed" in a["metadata"]

    with pytest.raises(ValueError):
        adapter.run_5seed("Drive safely", kart, sc, seeds=(100,))


def test_zero_rubric_leakage():
    root = Path(__file__).resolve().parents[2]
    src_path = root / "spec2mpc" / "baselines" / "language_mpc.py"
    cfg_path = root / "configs" / "v2" / "baselines" / "language_mpc.yaml"

    src = src_path.read_text()
    tree = ast.parse(src)
    forbidden = ("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(f) for f in forbidden), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(mod.startswith(f) for f in forbidden), f"Forbidden import from: {mod}"

    forbidden_card_dir = "cards/" + "test"
    for p in (src_path, cfg_path, Path(__file__)):
        assert forbidden_card_dir not in p.read_text(), f"Forbidden card path reference in {p}"

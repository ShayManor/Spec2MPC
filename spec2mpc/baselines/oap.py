"""Objectives as Policies (OaP) baseline adapted from Lu et al. (2026, arXiv:2611.18298) / ZihaoLu001/OaP.

Adapts OaP's iterative Draft -> Self-Review -> Digital-Twin Dry-Run Feedback Refinement loop to Spec2MPC's
``Program`` / ``RobotSpec`` / ``Scene`` representation, ``json_schema`` / ``validate``, and rubric-free PGOV
diagnostics on ``PLAN_SEEDS = (100, 101)`` (strictly disjoint from ``EVAL_SEEDS = (0, 1, 2, 3, 4)``).

Supports:
- GPT-6.2 via the OpenAI Responses API (``gpt-6.2-sol`` default, ``gpt-6.2-astra`` configurable), strict
  ``openai_schema`` structured outputs, reasoning effort, disk cache, and USD spend ledger with budget cap.
- Local Qwen via an OpenAI-compatible vLLM endpoint (``Qwen/Qwen3.8-27B-FP8``) with guided JSON schema
  decoding and $0.00 API cost.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np


def _ensure_executor_submodules() -> None:
    """Allow importing executor.{prompt,decode} and llm_program in minimal envs without flask."""
    if "spec2mpc.executor" in sys.modules:
        return
    try:
        import flask  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    pkg = types.ModuleType("spec2mpc.executor")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "executor")]
    pkg.__package__ = "spec2mpc.executor"
    sys.modules["spec2mpc.executor"] = pkg


_ensure_executor_submodules()

from spec2mpc.baselines.llm_program import (  # noqa: E402
    from_openai,
    openai_schema,
    scene_hash,
    to_responses_input,
)
from spec2mpc.core import ExecutorError, Program, RobotSpec, Scene  # noqa: E402
from spec2mpc.executor.decode import parse_program, split_output  # noqa: E402
from spec2mpc.executor.prompt import build_prompt  # noqa: E402
from spec2mpc.orchestrator.agent import image_url  # noqa: E402
from spec2mpc.program import json_schema, validate  # noqa: E402
from spec2mpc.search import pgov  # noqa: E402

PLAN_SEEDS: tuple[int, ...] = (100, 101)
EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

DEFAULT_GPT62_MODEL = "gpt-6.2-sol"
ASTRA_GPT62_MODEL = "gpt-6.2-astra"
DEFAULT_QWEN_MODEL = "Qwen/Qwen3.8-27B-FP8"
DEFAULT_QWEN_BASE_URL = "http://localhost:8000/v1"

DEFAULT_EFFORT = "high"
DEFAULT_MAX_OUTPUT_TOKENS = 16000
DEFAULT_QWEN_MAX_TOKENS = 4096
DEFAULT_MAX_ROUNDS = 2
DEFAULT_FORMAT_REPAIRS = 1
DEFAULT_N_SNAPSHOTS = 6
DEFAULT_BUDGET_CAP_USD = 25.0

# USD per token: (input, cached_input, output_including_reasoning)
MODEL_PRICING_USD: dict[str, tuple[float, float, float]] = {
    "gpt-6.2-sol": (2.0e-6, 0.10e-6, 10.0e-6),
    "gpt-6.2-astra": (4.0e-6, 0.20e-6, 20.0e-6),
    "gpt-6.1-sol": (2.0e-6, 0.10e-6, 10.0e-6),
}

# Evaluation-only fields must never enter any VLM prompt (mirrors oap_pipeline/evidence.py).
FORBIDDEN_EVAL_KEYS: frozenset[str] = frozenset({
    "success",
    "passed",
    "outcome",
    "grade",
    "grader",
    "oracle",
    "primary",
    "tolerance",
    "threshold",
    "recommended_fix",
    "status",
})

OAP_OBJECTIVE_DESIGN_RULES = """OBJECTIVE DESIGN RULES (OaP generation, self-review, and execution feedback):
1. A stage's `until` condition states the measurable physical condition required to advance; `terms` guide MPC motion toward it. Predicted satisfaction alone never advances a stage.
2. Choose valid vocabulary terms, entity references, frames, and parameter bounds matching the robot family and safety floors. Preserve the command's target and acceptance requirements.
3. For manipulation, pair gripper/contact objectives with dense geometric approach terms (`pose_to`, `approach_axis`) and maintain clearance for fingers/links before closing or releasing.
4. For navigation, driving, and locomotion, ensure `clearance(robot, scene)` margins and speed limits (`limit(speed)` / `follow_path`) match the robot's safety floors and requested style.
5. Check stage-to-stage entry compatibility: every stage must be reachable from the preceding stage's `until` state without conflicting terms or premature release/retraction.
6. During feedback revision, preserve stages that already work and localize edits to the observed physical failure mode; do not alter the original task goal or invent unobserved state."""

OAP_DRAFT_PROMPT = (
    "Generate one complete multi-stage MPC program for the command and scene following the objective design rules. "
    "Ensure every stage has dense guiding terms and a measurable `until` condition. "
    "Return ONLY the JSON program matching the schema."
)

OAP_REVIEW_PROMPT = """This is a SELF-REVIEW of the draft MPC program you produced below. Do not discard working stages; audit stage by stage:
1. Sampler guidance: does every stage include a continuous running term whose residual decreases toward `until`?
2. Terminal tightness: is any `until` tolerance so tight that sampling MPC cannot reliably satisfy it?
3. Terminal minimality: does `until` capture only completion, leaving steering terms in `terms`?
4. Body-relative geometry: do targets reference the right scene entity IDs, offsets, and robot frames?
5. Actuator/gripper pricing: for manipulation, are gripper actions and approach clearances properly staged?
6. Stage entry compatibility: can each stage start cleanly from the preceding stage's `until` state?
7. Tolerance & weight balance: do running weights/limits support `until` without starving safety or gripper terms?
8. Reachability without unintended collision/release: can the robot reach each `until` state safely?
9. Term necessity: remove redundant or conflicting terms while keeping dense guidance.
10. Weight competition: could a high-weight pose term overpower `clearance`, `balance`, or `limit`?
11. Physical contact check: could the robot hit obstacles, walls, or bystanders along the way?
12. Safety floor respect: are `clearance` and speed limits compatible with the robot's safety floors?

CURRENT DRAFT PROGRAM:
__PROGRAM__

If any stage has a problem, output the corrected complete JSON program matching the schema. If nothing needs fixing, output the same JSON program unchanged."""

OAP_FEEDBACK_PROMPT = """The robot executed the current MPC program in a rubric-free planning dry-run on planning seeds.
Revise the program using ONLY the recorded physical diagnostics below and the original command/scene.

CURRENT PROGRAM:
__PROGRAM__

PHYSICAL DRY-RUN DIAGNOSTICS:
__DIAGNOSTICS__

Diagnose the failure mode (stall, collision/low clearance, fall, overshoot, heading misalignment, or incomplete grasp/manipulation).
Localize edits to the observed blocker while preserving stages and targets that already align with the command.
Keep the original task goal unchanged. Return ONLY the complete revised JSON program matching the schema."""


class BudgetExceededError(ExecutorError):
    """Raised before issuing an API call when the USD spend ledger cap would be exceeded."""

    def __init__(self, msg: str = "USD spend cap reached"):
        super().__init__("budget_exceeded", msg)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by any ``LLMBackend``."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    request_id: str = ""
    raw: Any = None


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol implemented by GPT-6.2 Responses API and local vLLM Qwen backends."""

    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        schema_name: str = "program",
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> LLMResponse: ...


@runtime_checkable
class DryRunFn(Protocol):
    """Pluggable rubric-free planning-model dry-run evaluator on ``PLAN_SEEDS``."""

    def __call__(
        self,
        program: Program,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        plan_seeds: tuple[int, ...],
    ) -> dict[str, Any]: ...


def compute_usage_cost_usd(
    model: str,
    tokens_in: int,
    tokens_out: int,
    cached_tokens: int = 0,
    pricing: dict[str, tuple[float, float, float]] | None = None,
) -> float:
    """Compute API cost in USD from token counts (local Qwen models cost $0.00)."""
    low = model.lower()
    if "qwen" in low or low.startswith("local/"):
        return 0.0
    table = pricing or MODEL_PRICING_USD
    if model in table:
        usd_in, usd_cached, usd_out = table[model]
    elif "astra" in low:
        usd_in, usd_cached, usd_out = table.get(ASTRA_GPT62_MODEL, (4.0e-6, 0.20e-6, 20.0e-6))
    else:
        usd_in, usd_cached, usd_out = table.get(DEFAULT_GPT62_MODEL, (2.0e-6, 0.10e-6, 10.0e-6))
    billable_in = max(0, int(tokens_in) - int(cached_tokens))
    return float(billable_in * usd_in + max(0, int(cached_tokens)) * usd_cached + max(0, int(tokens_out)) * usd_out)


class SpendLedger:
    """Thread-safe JSONL USD spend ledger with pre-request worst-case reservations."""

    def __init__(self, path: str | Path | None = None, cap_usd: float = DEFAULT_BUDGET_CAP_USD):
        self.path = Path(path) if path is not None else None
        self.cap_usd = float(cap_usd)
        self.reserved_usd = 0.0
        self._lock = threading.Lock()
        self.spent_usd = 0.0
        if self.path is not None and self.path.exists():
            self.spent_usd = sum(
                float(json.loads(line)["usd"])
                for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(0.0, self.cap_usd - self.spent_usd - self.reserved_usd)

    def reserve(self, estimated_usd: float) -> bool:
        est = max(0.0, float(estimated_usd))
        with self._lock:
            if self.spent_usd + self.reserved_usd + est > self.cap_usd + 1e-12:
                return False
            self.reserved_usd += est
            return True

    def settle(self, reserved_usd: float, actual_usd: float, row: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - max(0.0, float(reserved_usd)))
            if row is not None:
                usd = float(actual_usd)
                self.spent_usd += usd
                out_row = dict(row, usd=round(usd, 8), total_usd=round(self.spent_usd, 8))
                if self.path is not None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(out_row) + "\n")


def make_cache_key(
    model: str,
    command: str,
    robot: RobotSpec,
    scene: Scene,
    round_tag: str,
    feedback: str | None,
    *,
    effort: str = "",
) -> str:
    """Deterministic SHA-256 disk-cache key over (model, command, robot, scene_hash, round, feedback)."""
    payload = [model, effort, command, robot.name, scene_hash(scene), round_tag, feedback or ""]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class OaPDiskCache:
    """Thread-safe atomic JSON disk cache keyed by (model, command, robot, scene_hash, round, feedback)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            raw = self.path.read_text(encoding="utf-8").strip()
            if raw:
                self._data = json.loads(raw)

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._data.get(key)
            return dict(entry) if entry is not None else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._data[key] = dict(value)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(self._data, indent=1), encoding="utf-8")
                tmp.replace(self.path)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _extract_usage_fields(usage: Any) -> tuple[int, int, int, int]:
    """Safely read (tokens_in, tokens_out, cached_tokens, reasoning_tokens) from SDK or mock objects."""
    if usage is None:
        return 0, 0, 0, 0
    if isinstance(usage, dict):
        t_in = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        t_out = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
        in_det = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
        out_det = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        cached = int((in_det.get("cached_tokens", 0) if isinstance(in_det, dict) else getattr(in_det, "cached_tokens", 0)) or 0)
        reasoning = int((out_det.get("reasoning_tokens", 0) if isinstance(out_det, dict) else getattr(out_det, "reasoning_tokens", 0)) or 0)
        return t_in, t_out, cached, reasoning
    t_in = int(getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", 0)) or 0)
    t_out = int(getattr(usage, "output_tokens", getattr(usage, "completion_tokens", 0)) or 0)
    in_det = getattr(usage, "input_tokens_details", None) or getattr(usage, "prompt_tokens_details", None)
    out_det = getattr(usage, "output_tokens_details", None) or getattr(usage, "completion_tokens_details", None)
    cached = int(getattr(in_det, "cached_tokens", 0) or 0) if in_det is not None else 0
    reasoning = int(getattr(out_det, "reasoning_tokens", 0) or 0) if out_det is not None else 0
    return t_in, t_out, cached, reasoning


def _message_char_count(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                    total += len(str(part.get("text", "")))
    return total


class OpenAIResponsesBackend:
    """OaP backend for GPT-6.2 via OpenAI Responses API with strict schema, reasoning effort, and USD spend cap."""

    def __init__(
        self,
        client: Any = None,
        model: str = DEFAULT_GPT62_MODEL,
        effort: str = DEFAULT_EFFORT,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        ledger: SpendLedger | None = None,
        budget_cap_usd: float = DEFAULT_BUDGET_CAP_USD,
        ledger_path: str | Path | None = None,
        pricing: dict[str, tuple[float, float, float]] | None = None,
        timeout_s: float = 180.0,
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(timeout=timeout_s)
        self.client = client
        self.model = model
        self.effort = effort
        self.max_output_tokens = int(max_output_tokens)
        self.pricing = pricing
        self.ledger = ledger if ledger is not None else SpendLedger(ledger_path, cap_usd=budget_cap_usd)

    def complete(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        schema_name: str = "program",
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        out_cap = int(max_output_tokens or self.max_output_tokens)
        instructions, inp = to_responses_input(messages)
        fmt = {
            "type": "json_schema",
            "name": schema_name,
            "schema": openai_schema(schema),
            "strict": True,
        }
        est_in_tokens = max(1, _message_char_count(messages) // 3)
        worst_usd = compute_usage_cost_usd(self.model, est_in_tokens, out_cap, pricing=self.pricing)
        if not self.ledger.reserve(worst_usd):
            raise BudgetExceededError(
                f"model={self.model} spent={self.ledger.spent_usd:.4f} "
                f"reserved={self.ledger.reserved_usd:.4f} est={worst_usd:.4f} cap={self.ledger.cap_usd:.4f}"
            )
        settled = False
        try:
            resp = self.client.responses.create(
                model=self.model,
                max_output_tokens=out_cap,
                instructions=instructions,
                input=inp,
                reasoning={"effort": self.effort},
                text={"format": fmt},
            )
            usage = getattr(resp, "usage", None)
            t_in, t_out, cached, reasoning = _extract_usage_fields(usage)
            text = getattr(resp, "output_text", "") or ""
            status = getattr(resp, "status", "completed")
            if status != "completed":
                text = ""
            actual_usd = compute_usage_cost_usd(self.model, t_in, t_out, cached, pricing=self.pricing)
            self.ledger.settle(
                worst_usd,
                actual_usd,
                {
                    "ts": time.time(),
                    "model": getattr(resp, "model", self.model) or self.model,
                    "effort": self.effort,
                    "request_id": getattr(resp, "id", ""),
                    "tokens_in": t_in,
                    "tokens_out": t_out,
                    "cached_tokens": cached,
                    "reasoning_tokens": reasoning,
                },
            )
            settled = True
            return LLMResponse(
                text=text,
                tokens_in=t_in,
                tokens_out=t_out,
                cached_tokens=cached,
                reasoning_tokens=reasoning,
                cost_usd=actual_usd,
                model=str(getattr(resp, "model", self.model) or self.model),
                request_id=str(getattr(resp, "id", "") or ""),
                raw=resp,
            )
        finally:
            if not settled:
                self.ledger.settle(worst_usd, 0.0, None)


def _to_chat_completions_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Spec2MPC prompt messages into OpenAI-compatible chat.completions messages."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        parts = msg["content"]
        if role == "system" and isinstance(parts, list) and all(p.get("type") == "text" for p in parts):
            out.append({"role": role, "content": "\n\n".join(p["text"] for p in parts)})
            continue
        if isinstance(parts, str):
            out.append({"role": role, "content": parts})
            continue
        converted: list[dict[str, Any]] = []
        for p in parts:
            if p.get("type") == "image":
                converted.append({"type": "image_url", "image_url": {"url": image_url(np.asarray(p["image"]))}})
            else:
                converted.append({"type": "text", "text": p["text"]})
        out.append({"role": role, "content": converted})
    return out


class VLLMQwenBackend:
    """OaP backend for local Qwen3.8-27B-FP8 via OpenAI-compatible vLLM with guided JSON decoding ($0.00)."""

    def __init__(
        self,
        client: Any = None,
        model: str = DEFAULT_QWEN_MODEL,
        base_url: str = DEFAULT_QWEN_BASE_URL,
        api_key: str = "EMPTY",
        temperature: float = 0.2,
        max_tokens: int = DEFAULT_QWEN_MAX_TOKENS,
        guided_json: bool = True,
        timeout_s: float = 180.0,
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)
        self.client = client
        self.model = model
        self.base_url = base_url
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.guided_json = bool(guided_json)

    def complete(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        *,
        schema_name: str = "program",
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        del schema_name
        cap = int(max_output_tokens or self.max_tokens)
        chat_msgs = _to_chat_completions_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat_msgs,
            "temperature": self.temperature,
            "max_tokens": cap,
        }
        if self.guided_json:
            kwargs["extra_body"] = {"guided_json": schema}
        resp = self.client.chat.completions.create(**kwargs)
        choices = getattr(resp, "choices", None) or []
        text = ""
        if choices:
            msg = getattr(choices[0], "message", None)
            text = (getattr(msg, "content", None) or "") if msg is not None else ""
        t_in, t_out, cached, reasoning = _extract_usage_fields(getattr(resp, "usage", None))
        return LLMResponse(
            text=text,
            tokens_in=t_in,
            tokens_out=t_out,
            cached_tokens=cached,
            reasoning_tokens=reasoning,
            cost_usd=0.0,
            model=str(getattr(resp, "model", self.model) or self.model),
            request_id=str(getattr(resp, "id", "") or ""),
            raw=resp,
        )


def _append_system(messages: list[dict[str, Any]], addon: str) -> list[dict[str, Any]]:
    out = [{"role": m["role"], "content": [dict(p) for p in m["content"]]} for m in messages]
    if out and out[0]["role"] == "system":
        for part in reversed(out[0]["content"]):
            if part.get("type") == "text":
                part["text"] = f"{part['text']}\n\n{addon}"
                return out
        out[0]["content"].append({"type": "text", "text": addon})
    else:
        out.insert(0, {"role": "system", "content": [{"type": "text", "text": addon}]})
    return out


def _append_user_text(messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    out = [{"role": m["role"], "content": [dict(p) for p in m["content"]]} for m in messages]
    for m in reversed(out):
        if m["role"] == "user":
            for part in reversed(m["content"]):
                if part.get("type") == "text":
                    part["text"] = f"{part['text']}\n\n{text}"
                    return out
            m["content"].append({"type": "text", "text": text})
            return out
    out.append({"role": "user", "content": [{"type": "text", "text": text}]})
    return out


def build_oap_draft_messages(
    command: str,
    robot: RobotSpec,
    scene: Scene,
    external_feedback: str | None = None,
    *,
    compact: bool = True,
) -> list[dict[str, Any]]:
    """Build OaP draft messages from Spec2MPC's public prompt + OaP objective design rules."""
    msgs = build_prompt(command, robot, scene, external_feedback, docs=True, n_examples=0, compact=compact)
    msgs = _append_system(msgs, OAP_OBJECTIVE_DESIGN_RULES)
    return _append_user_text(msgs, OAP_DRAFT_PROMPT)


def build_oap_review_messages(
    command: str,
    robot: RobotSpec,
    scene: Scene,
    draft_program: Program,
    *,
    compact: bool = True,
) -> list[dict[str, Any]]:
    """Build OaP stage-by-stage self-review messages."""
    msgs = build_prompt(command, robot, scene, None, docs=True, n_examples=0, compact=compact)
    msgs = _append_system(msgs, OAP_OBJECTIVE_DESIGN_RULES)
    review_block = OAP_REVIEW_PROMPT.replace("__PROGRAM__", json.dumps(draft_program.to_json(), indent=1))
    return _append_user_text(msgs, review_block)


def build_oap_feedback_messages(
    command: str,
    robot: RobotSpec,
    scene: Scene,
    current_program: Program,
    diagnostics_text: str,
    *,
    compact: bool = True,
) -> list[dict[str, Any]]:
    """Build OaP feedback-revision messages from rubric-free dry-run diagnostics."""
    msgs = build_prompt(command, robot, scene, None, docs=True, n_examples=0, compact=compact)
    msgs = _append_system(msgs, OAP_OBJECTIVE_DESIGN_RULES)
    fb_block = (
        OAP_FEEDBACK_PROMPT.replace("__PROGRAM__", json.dumps(current_program.to_json(), indent=1))
        .replace("__DIAGNOSTICS__", diagnostics_text)
    )
    return _append_user_text(msgs, fb_block)


def _decode_program_text(raw_text: str) -> Program | None:
    """Parse Spec2MPC Program from raw model output, supporting <think>, code fences, and envelope wrappers."""
    gen = split_output(raw_text)
    candidate = gen.text if gen.text else raw_text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`").removeprefix("json").strip()
    # Fast path using Spec2MPC's parse_program
    parsed = parse_program(candidate)
    if parsed is not None:
        return parsed
    # Search for first JSON object (handles {"program": {...}} or trailing commentary)
    dec = json.JSONDecoder()
    for idx, ch in enumerate(candidate):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(candidate[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            inner = obj["program"] if isinstance(obj.get("program"), dict) else obj
            cleaned = from_openai(inner)
            try:
                return Program.from_json(cleaned)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return None


def _parse_and_validate(raw_text: str, robot: RobotSpec, scene: Scene) -> tuple[Program | None, list[str]]:
    """Decode and validate a Spec2MPC Program; returns (program, errors)."""
    gen = split_output(raw_text)
    candidate = gen.text if gen.text else raw_text.strip()
    # Apply from_openai to drop nullable optional params if emitted by strict OpenAI schema
    if candidate.startswith("```"):
        candidate = candidate.strip("`").removeprefix("json").strip()
    try:
        loaded = json.loads(candidate)
        if isinstance(loaded, dict):
            inner = loaded["program"] if isinstance(loaded.get("program"), dict) else loaded
            prog = Program.from_json(from_openai(inner))
        else:
            prog = None
    except (ValueError, KeyError, TypeError, AttributeError):
        prog = _decode_program_text(raw_text)
    if prog is None:
        return None, ["unparseable"]
    errs = validate(prog, robot, scene)
    return (prog, []) if not errs else (None, errs)


def _sanitize_feedback_value(val: Any) -> Any:
    """Recursively strip any evaluation-only fields before formatting VLM feedback."""
    if isinstance(val, dict):
        return {k: _sanitize_feedback_value(v) for k, v in val.items() if k not in FORBIDDEN_EVAL_KEYS}
    if isinstance(val, list):
        return [_sanitize_feedback_value(v) for v in val]
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def subsample_snapshots(records: list[dict[str, Any]], max_snapshots: int = DEFAULT_N_SNAPSHOTS) -> list[dict[str, Any]]:
    """Uniformly subsample up to ``max_snapshots`` (default 6) records including first and last (OaP Sec. III-E)."""
    if not records or max_snapshots <= 0:
        return []
    if len(records) <= max_snapshots:
        return [_sanitize_feedback_value(r) for r in records]
    if max_snapshots == 1:
        return [_sanitize_feedback_value(records[-1])]
    indices = sorted({round(i * (len(records) - 1) / (max_snapshots - 1)) for i in range(max_snapshots)})
    return [_sanitize_feedback_value(records[i]) for i in indices]


def normalize_dry_run_outcome(
    raw_outcome: dict[str, Any],
    robot: RobotSpec,
    plan_seeds: tuple[int, ...] = PLAN_SEEDS,
    n_snapshots: int = DEFAULT_N_SNAPSHOTS,
) -> dict[str, Any]:
    """Normalize a rubric-free dry-run result into a PGOV-compatible summary with subsampled snapshots."""
    floor_m = float(robot.floors.get("min_clearance_m", pgov.DEFAULT_FLOORS.get(robot.family, 0.10)))
    if "traces" in raw_outcome and isinstance(raw_outcome["traces"], list):
        reg_map = raw_outcome.get("reg_map")
        pts_map = raw_outcome.get("pts_map")
        per_seed = [
            pgov.summarize_rollout(tr, robot.family, floor_m=floor_m, reg_map=reg_map, pts_map=pts_map)
            for tr in raw_outcome["traces"]
        ]
        agg = pgov.aggregate_dr_rollouts(per_seed, floor_m=floor_m)
    elif "per_seed" in raw_outcome and isinstance(raw_outcome["per_seed"], list):
        agg = pgov.aggregate_dr_rollouts(raw_outcome["per_seed"], floor_m=floor_m)
    else:
        agg = dict(_sanitize_feedback_value(raw_outcome))
        agg.setdefault("family", robot.family)
        agg.setdefault("clearance_floor_m", floor_m)
        agg.setdefault("dr_rollouts", len(plan_seeds))

    snapshots: list[dict[str, Any]] = []
    if isinstance(raw_outcome.get("snapshots"), list):
        snapshots = subsample_snapshots(raw_outcome["snapshots"], max_snapshots=n_snapshots)
    elif isinstance(raw_outcome.get("traces"), list) and raw_outcome["traces"]:
        tr0 = raw_outcome["traces"][0]
        if isinstance(tr0, dict) and "t_s" in tr0:
            t_arr = np.asarray(tr0["t_s"], dtype=np.float64)
            mc_arr = np.asarray(tr0["min_clearance_m"], dtype=np.float64) if "min_clearance_m" in tr0 else None
            bp_arr = np.asarray(tr0["robot_base_pose"], dtype=np.float64) if "robot_base_pose" in tr0 else None
            recs = []
            for idx in range(len(t_arr)):
                rec: dict[str, Any] = {"step": idx, "t_s": round(float(t_arr[idx]), 3)}
                if mc_arr is not None and idx < len(mc_arr):
                    rec["min_clearance_m"] = round(float(mc_arr[idx]), 3)
                if bp_arr is not None and idx < len(bp_arr):
                    rec["base_xyz"] = [round(float(v), 3) for v in bp_arr[idx, :3]]
                recs.append(rec)
            snapshots = subsample_snapshots(recs, max_snapshots=n_snapshots)

    if snapshots:
        agg["snapshots"] = snapshots
    if "stage_history" in raw_outcome:
        agg["stage_history"] = _sanitize_feedback_value(raw_outcome["stage_history"])
    return agg


def format_oap_feedback_diagnostics(
    program: Program,
    outcome: dict[str, Any],
    command: str,
    robot: RobotSpec,
    round_idx: int,
) -> str:
    """Format rubric-free PGOV diagnostics + subsampled snapshots for OaP feedback revision."""
    pgov_line = pgov.format_pgov_repair_feedback(
        best_prog=program.to_json(),
        best_outcome=outcome,
        command=command,
        family=robot.family,
    )
    sanitized = _sanitize_feedback_value(outcome)
    payload: dict[str, Any] = {
        "round": round_idx,
        "pgov_summary": pgov_line,
        "dr_rollouts": sanitized.get("dr_rollouts"),
        "fell_count": sanitized.get("fell_count"),
        "worst_min_clearance_m": sanitized.get("worst_min_clearance_m", sanitized.get("min_clr")),
        "clearance_floor_m": sanitized.get("clearance_floor_m"),
        "non_support_contacts": sanitized.get("non_support_contacts", sanitized.get("contacts")),
        "max_end_speed_mps": sanitized.get("max_end_speed_mps", sanitized.get("end_v")),
        "mean_time_s": sanitized.get("mean_time_s", sanitized.get("sim_time_s")),
    }
    for optional_key in (
        "goal_regions",
        "routes",
        "min_moved_entities_m",
        "ee_near_worst",
        "manip_mode",
        "min_obj_disp_m",
        "worst_obj_dist_to_goal_m",
        "worst_ee_dist_to_goal_m",
        "end_obj_dz_m",
        "obj_to_region_dxy_m",
        "obj_to_region_d3_m",
        "gripper_open_frac",
        "stage_history",
        "snapshots",
    ):
        if optional_key in sanitized and sanitized[optional_key] not in (None, {}, []):
            payload[optional_key] = sanitized[optional_key]
    return json.dumps({k: v for k, v in payload.items() if v is not None}, indent=1)


@dataclass
class OaPRunResult:
    """Full trace and resource accounting from one OaP planning run."""

    program: Program
    programs_by_round: list[Program] = field(default_factory=list)
    dry_run_outcomes: list[dict[str, Any]] = field(default_factory=list)
    rounds_used: int = 0
    early_stopped: bool = False
    clean_dry_run_pass: bool = False
    self_review_changed: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    api_cost_usd: float = 0.0
    wall_s: float = 0.0
    cache_hits: int = 0
    llm_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class OaPPlanner:
    """Iterative OaP planner (Draft -> Self-Review -> Dry-Run Feedback Refine) implementing ``Executor``."""

    def __init__(
        self,
        backend: LLMBackend,
        dry_run_fn: DryRunFn | None = None,
        *,
        cache_path: str | Path | None = None,
        self_review: bool = True,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        format_repairs: int = DEFAULT_FORMAT_REPAIRS,
        early_stop_on_clean_pass: bool = True,
        n_snapshots: int = DEFAULT_N_SNAPSHOTS,
        plan_seeds: tuple[int, ...] = PLAN_SEEDS,
        compact_scene: bool = True,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        name: str = "oap",
    ):
        overlap = set(plan_seeds) & set(EVAL_SEEDS)
        if overlap:
            raise ValueError(f"plan_seeds must be strictly disjoint from EVAL_SEEDS; overlap={sorted(overlap)}")
        if max_rounds < 0:
            raise ValueError(f"max_rounds must be >= 0, got {max_rounds}")
        self.backend = backend
        self.dry_run_fn = dry_run_fn
        self.cache = OaPDiskCache(cache_path)
        self.self_review = bool(self_review)
        self.max_rounds = int(max_rounds)
        self.format_repairs = int(format_repairs)
        self.early_stop_on_clean_pass = bool(early_stop_on_clean_pass)
        self.n_snapshots = int(n_snapshots)
        self.plan_seeds = tuple(int(s) for s in plan_seeds)
        self.compact_scene = bool(compact_scene)
        self.max_output_tokens = int(max_output_tokens)
        self.name = name

    def _backend_effort(self) -> str:
        return str(getattr(self.backend, "effort", ""))

    def _call_with_cache_and_repair(
        self,
        messages: list[dict[str, Any]],
        robot: RobotSpec,
        scene: Scene,
        *,
        command: str,
        round_tag: str,
        feedback_key: str | None,
        allow_repair: bool,
    ) -> tuple[Program | None, int, int, float, int, int, list[str]]:
        """Invoke backend or disk cache with bounded format repair; returns (prog, tin, tout, usd, hits, calls, errs)."""
        key = make_cache_key(
            self.backend.model,
            command,
            robot,
            scene,
            round_tag,
            feedback_key,
            effort=self._backend_effort(),
        )
        hit = self.cache.get(key)
        if hit is not None:
            prog = Program.from_json(hit["program"])
            if not validate(prog, robot, scene):
                return prog, 0, 0, 0.0, 1, 0, []

        schema = json_schema(robot, scene)
        total_in = 0
        total_out = 0
        total_usd = 0.0
        calls = 0
        last_errs: list[str] = []
        cur_messages = messages
        max_attempts = 1 + (self.format_repairs if allow_repair else 0)

        for attempt in range(max_attempts):
            resp = self.backend.complete(
                cur_messages,
                schema,
                schema_name="program",
                max_output_tokens=self.max_output_tokens,
            )
            calls += 1
            total_in += int(resp.tokens_in)
            total_out += int(resp.tokens_out)
            total_usd += float(resp.cost_usd)
            prog, errs = _parse_and_validate(resp.text, robot, scene)
            if prog is not None:
                self.cache.put(
                    key,
                    {
                        "model": self.backend.model,
                        "round_tag": round_tag,
                        "command": command,
                        "robot": robot.name,
                        "program": prog.to_json(),
                    },
                )
                return prog, total_in, total_out, total_usd, 0, calls, []
            last_errs = errs
            if attempt + 1 < max_attempts:
                repair_msg = (
                    "Your previous JSON program was rejected by the Spec2MPC validator. "
                    "Fix ONLY the reported validation errors and preserve the stages and task goals.\n"
                    f"Validator errors: {'; '.join(errs[:6])}\n"
                    f"Previous response:\n{resp.text}"
                )
                cur_messages = _append_user_text(messages, repair_msg)

        return None, total_in, total_out, total_usd, 0, calls, last_errs

    def plan(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        external_feedback: str | None = None,
    ) -> OaPRunResult:
        """Run OaP Draft -> Self-Review -> Iterative Dry-Run Refinement and return ``OaPRunResult``."""
        t0 = time.perf_counter()
        tokens_in = 0
        tokens_out = 0
        api_cost_usd = 0.0
        cache_hits = 0
        llm_calls = 0

        # Phase 1: Draft (with bounded format repair)
        draft_msgs = build_oap_draft_messages(command, robot, scene, external_feedback, compact=self.compact_scene)
        draft, tin, tout, usd, hits, calls, errs = self._call_with_cache_and_repair(
            draft_msgs,
            robot,
            scene,
            command=command,
            round_tag="draft",
            feedback_key=external_feedback,
            allow_repair=True,
        )
        tokens_in += tin
        tokens_out += tout
        api_cost_usd += usd
        cache_hits += hits
        llm_calls += calls
        if draft is None:
            raise ExecutorError("invalid_program", ",".join(sorted(set(errs))))

        current = draft
        self_review_changed = False

        # Phase 2: Self-Review (no format repair; invalid or unchanged review retains draft per OaP)
        if self.self_review:
            review_msgs = build_oap_review_messages(command, robot, scene, draft, compact=self.compact_scene)
            reviewed, tin, tout, usd, hits, calls, _ = self._call_with_cache_and_repair(
                review_msgs,
                robot,
                scene,
                command=command,
                round_tag="self_review",
                feedback_key=json.dumps(draft.to_json(), sort_keys=True),
                allow_repair=False,
            )
            tokens_in += tin
            tokens_out += tout
            api_cost_usd += usd
            cache_hits += hits
            llm_calls += calls
            if reviewed is not None and reviewed.to_json() != draft.to_json():
                current = reviewed
                self_review_changed = True

        programs_by_round = [current]
        dry_run_outcomes: list[dict[str, Any]] = []
        early_stopped = False
        clean_pass = False
        rounds_used = 0
        floor_m = float(robot.floors.get("min_clearance_m", pgov.DEFAULT_FLOORS.get(robot.family, 0.10)))

        # Phase 3: Dry-run & Iterative Feedback Refinement
        if self.dry_run_fn is not None:
            for r in range(self.max_rounds + 1):
                raw_out = self.dry_run_fn(current, command, robot, scene, self.plan_seeds)
                outcome = normalize_dry_run_outcome(
                    raw_out, robot, plan_seeds=self.plan_seeds, n_snapshots=self.n_snapshots
                )
                dry_run_outcomes.append(outcome)
                clean_pass = pgov.is_confident_pass(
                    outcome, command=command, floor_m=floor_m, family=robot.family
                )
                if clean_pass and self.early_stop_on_clean_pass:
                    early_stopped = True
                    break
                if r >= self.max_rounds:
                    break

                diag_text = format_oap_feedback_diagnostics(current, outcome, command, robot, round_idx=r + 1)
                fb_msgs = build_oap_feedback_messages(
                    command, robot, scene, current, diag_text, compact=self.compact_scene
                )
                revised, tin, tout, usd, hits, calls, _ = self._call_with_cache_and_repair(
                    fb_msgs,
                    robot,
                    scene,
                    command=command,
                    round_tag=f"feedback_r{r + 1}",
                    feedback_key=diag_text,
                    allow_repair=True,
                )
                tokens_in += tin
                tokens_out += tout
                api_cost_usd += usd
                cache_hits += hits
                llm_calls += calls
                if revised is None or revised.to_json() == current.to_json():
                    # Invalid or unchanged revision keeps preceding program and stops (OaP generation.py)
                    break
                current = revised
                programs_by_round.append(current)
                rounds_used = r + 1

        wall_s = time.perf_counter() - t0
        meta = {
            "model": self.backend.model,
            "reasoning_effort": self._backend_effort() or "none",
            "self_review_enabled": self.self_review,
            "self_review_changed": self_review_changed,
            "max_feedback_rounds": self.max_rounds,
            "feedback_rounds_executed": rounds_used,
            "early_stopped_on_clean_dry_run": early_stopped,
            "clean_dry_run_pass": clean_pass,
            "plan_seeds": list(self.plan_seeds),
            "snapshots_per_feedback": self.n_snapshots,
            "llm_calls": llm_calls,
            "cache_hits": cache_hits,
        }
        return OaPRunResult(
            program=current,
            programs_by_round=programs_by_round,
            dry_run_outcomes=dry_run_outcomes,
            rounds_used=rounds_used,
            early_stopped=early_stopped,
            clean_dry_run_pass=clean_pass,
            self_review_changed=self_review_changed,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            api_cost_usd=api_cost_usd,
            wall_s=wall_s,
            cache_hits=cache_hits,
            llm_calls=llm_calls,
            metadata=meta,
        )

    def act(self, command: str, robot: RobotSpec, scene: Scene, feedback: str | None = None) -> Program:
        """Spec2MPC ``Executor`` protocol entry point returning the final ``Program``."""
        return self.plan(command, robot, scene, external_feedback=feedback).program


EvalFn = Callable[[Program, str, RobotSpec, Scene, int], dict[str, Any]]


class OaPBaselineAdapter:
    """Unified Spec2MPC baseline adapter emitting standardized episode dicts across ``EVAL_SEEDS``."""

    baseline = "oap"

    def __init__(
        self,
        planner: OaPPlanner,
        *,
        benchmark: str = "default",
        variant: str | None = None,
        eval_fn: EvalFn | None = None,
    ):
        self.planner = planner
        self.benchmark = benchmark
        self.variant = variant or (
            f"{planner.backend.model} (self-review={planner.self_review}, "
            f"max feedback rounds={planner.max_rounds})"
        )
        self.eval_fn = eval_fn
        self._current_seed: int | None = None
        self._last_result: OaPRunResult | None = None

    def reset(self, seed: int) -> None:
        s = int(seed)
        if s in PLAN_SEEDS:
            raise ValueError(f"Evaluation seed {s} cannot overlap PLAN_SEEDS={PLAN_SEEDS}")
        self._current_seed = s
        self._last_result = None

    def step(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        feedback: str | None = None,
    ) -> Program:
        res = self.planner.plan(command, robot, scene, external_feedback=feedback)
        self._last_result = res
        return res.program

    def run_episode(
        self,
        episode_id: str,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        *,
        seed: int = 0,
        eval_fn: EvalFn | None = None,
        metadata_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.reset(seed)
        t0 = time.perf_counter()
        res = self.planner.plan(command, robot, scene)
        self._last_result = res
        fn = eval_fn if eval_fn is not None else self.eval_fn
        ev: dict[str, Any] = fn(res.program, command, robot, scene, int(seed)) if fn is not None else {}
        wall_s = float(ev.get("wall_s", time.perf_counter() - t0))

        success = bool(ev.get("success", res.clean_dry_run_pass))
        final_success = ev["final_success"] if "final_success" in ev else None
        if final_success is not None:
            final_success = bool(final_success)
        min_clr = ev.get("min_clearance_m")
        if min_clr is None and res.dry_run_outcomes:
            min_clr = res.dry_run_outcomes[-1].get("worst_min_clearance_m")

        meta = dict(res.metadata)
        meta["evaluation_seed"] = int(seed)
        meta["program_stage_count"] = len(res.program.stages)
        if metadata_extra:
            meta.update(metadata_extra)

        return {
            "baseline": self.baseline,
            "variant": self.variant,
            "benchmark": self.benchmark,
            "episode_id": episode_id,
            "seed": int(seed),
            "success": success,
            "final_success": final_success,
            "score": float(ev.get("score", 1.0 if success else 0.0)),
            "collisions": int(ev.get("collisions", 0)),
            "min_clearance_m": None if min_clr is None else float(min_clr),
            "wall_s": round(wall_s, 4),
            "api_cost_usd": round(float(res.api_cost_usd), 8),
            "tokens_in": int(res.tokens_in),
            "tokens_out": int(res.tokens_out),
            "metadata": meta,
        }

    def run_5_seeds(
        self,
        episode_id_prefix: str,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        *,
        seeds: tuple[int, ...] = EVAL_SEEDS,
        eval_fn: EvalFn | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate across the 5 disjoint evaluation seeds ``EVAL_SEEDS = (0, 1, 2, 3, 4)``."""
        return [
            self.run_episode(
                f"{episode_id_prefix}_seed{int(s)}",
                command,
                robot,
                scene,
                seed=int(s),
                eval_fn=eval_fn,
            )
            for s in seeds
        ]


def from_config(
    cfg: dict[str, Any],
    *,
    client: Any = None,
    dry_run_fn: DryRunFn | None = None,
    eval_fn: EvalFn | None = None,
    benchmark: str = "default",
) -> OaPBaselineAdapter:
    """Construct ``OaPBaselineAdapter`` from a YAML config dict (``oap_gpt62.yaml`` or ``oap_qwen.yaml``)."""
    kind = str(cfg.get("backend", "openai_responses"))
    if kind == "openai_responses":
        backend: LLMBackend = OpenAIResponsesBackend(
            client=client,
            model=str(cfg.get("model", DEFAULT_GPT62_MODEL)),
            effort=str(cfg.get("reasoning_effort", DEFAULT_EFFORT)),
            max_output_tokens=int(cfg.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS)),
            budget_cap_usd=float(cfg.get("budget_cap_usd", DEFAULT_BUDGET_CAP_USD)),
            ledger_path=cfg.get("ledger_path"),
            pricing=cfg.get("pricing_usd_per_token"),
        )
    elif kind == "vllm_qwen":
        backend = VLLMQwenBackend(
            client=client,
            model=str(cfg.get("model", DEFAULT_QWEN_MODEL)),
            base_url=str(cfg.get("base_url", DEFAULT_QWEN_BASE_URL)),
            api_key=str(cfg.get("api_key", "EMPTY")),
            temperature=float(cfg.get("temperature", 0.2)),
            max_tokens=int(cfg.get("max_tokens", DEFAULT_QWEN_MAX_TOKENS)),
            guided_json=bool(cfg.get("guided_json", True)),
        )
    else:
        raise ValueError(f"Unknown OaP backend {kind!r}; expected 'openai_responses' or 'vllm_qwen'")

    planner = OaPPlanner(
        backend=backend,
        dry_run_fn=dry_run_fn,
        cache_path=cfg.get("cache_path"),
        self_review=bool(cfg.get("self_review", True)),
        max_rounds=int(cfg.get("max_rounds", DEFAULT_MAX_ROUNDS)),
        format_repairs=int(cfg.get("format_repairs", DEFAULT_FORMAT_REPAIRS)),
        early_stop_on_clean_pass=bool(cfg.get("early_stop_on_clean_pass", True)),
        n_snapshots=int(cfg.get("n_snapshots", DEFAULT_N_SNAPSHOTS)),
        plan_seeds=tuple(int(s) for s in cfg.get("plan_seeds", PLAN_SEEDS)),
        compact_scene=bool(cfg.get("compact_scene", True)),
        max_output_tokens=int(cfg.get("max_output_tokens", cfg.get("max_tokens", DEFAULT_MAX_OUTPUT_TOKENS))),
    )
    return OaPBaselineAdapter(
        planner,
        benchmark=benchmark,
        variant=cfg.get("variant"),
        eval_fn=eval_fn,
    )

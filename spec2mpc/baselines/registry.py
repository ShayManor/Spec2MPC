"""Unified baseline registry, seed-disjointness guards, standardized episode records, and 95% Wilson CI reporting.

All optional packages and sibling baseline modules are imported lazily so Mac `.venv` tests pass without GPU/sim
dependencies and before/after branch merges. Never imports `spec2mpc.rubric`, `spec2mpc.eval`, or `spec2mpc.oracle`.
"""
from __future__ import annotations

import importlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
PLAN_SEEDS: tuple[int, ...] = (100, 101)

BENCHMARKS: tuple[str, ...] = (
    "barn",
    "commonroad",
    "metaworld_mt10",
    "unseen_robots",
    "heldout",
)

STANDARD_EPISODE_KEYS: tuple[str, ...] = (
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
)

_WILSON_Z_95 = 1.959963984540054


def _coerce_seed(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Seed must be an integer, got boolean {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Seed must be an integer, got {value!r}") from exc


def validate_disjoint_seeds(
    plan_seeds: Sequence[int],
    eval_seeds: Sequence[int],
) -> bool:
    """Validate that planning seeds and evaluation seeds are strictly disjoint and non-empty.

    Raises ValueError if `eval_seeds` is empty, contains non-integers, or shares any seed with `plan_seeds`.
    """
    plan_set = {_coerce_seed(s) for s in plan_seeds}
    eval_list = [_coerce_seed(s) for s in eval_seeds]
    if not eval_list:
        raise ValueError("Evaluation seed list must not be empty.")
    overlap = sorted(plan_set & set(eval_list))
    if overlap:
        raise ValueError(
            f"Evaluation seeds {eval_list} overlap with planning seeds {sorted(plan_set)} on {overlap}."
        )
    return True


def wilson_ci(
    successes: int,
    total: int,
    z: float = _WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval `(low, high)` for a binomial proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid counts for Wilson CI: successes={successes}, total={total}")
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total)) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def format_plain_parameters(metadata: Mapping[str, Any]) -> str:
    """Render exact parameter names and numeric/text values in plain English without cryptic codes."""
    if not metadata:
        return "nominal parameters"
    parts: list[str] = []
    for key in sorted(metadata.keys()):
        val = metadata[key]
        if isinstance(val, (dict, list, tuple)):
            continue
        label = str(key).replace("_", " ")
        if isinstance(val, bool):
            parts.append(f"{label}={'yes' if val else 'no'}")
        elif isinstance(val, float):
            parts.append(f"{label}={val:.4g}")
        else:
            parts.append(f"{label}={val}")
    return ", ".join(parts) if parts else "nominal parameters"


def validate_episode_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a standardized 15-key episode dictionary."""
    missing = [k for k in STANDARD_EPISODE_KEYS if k not in raw]
    if missing:
        raise ValueError(f"Episode record missing required standardized keys: {missing}")
    seed = _coerce_seed(raw["seed"])
    if not isinstance(raw["success"], bool):
        raise ValueError(f"Episode 'success' must be bool, got {type(raw['success']).__name__}")
    final_success = raw["final_success"]
    if final_success is not None and not isinstance(final_success, bool):
        raise ValueError(f"Episode 'final_success' must be bool or None, got {type(final_success).__name__}")
    collisions = int(raw["collisions"])
    if collisions < 0:
        raise ValueError(f"Episode 'collisions' must be >= 0, got {collisions}")
    tokens_in = int(raw["tokens_in"])
    tokens_out = int(raw["tokens_out"])
    if tokens_in < 0 or tokens_out < 0:
        raise ValueError(f"Token counts must be >= 0, got tokens_in={tokens_in}, tokens_out={tokens_out}")
    min_clr = raw["min_clearance_m"]
    metadata = raw["metadata"]
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Episode 'metadata' must be a mapping, got {type(metadata).__name__}")
    return {
        "baseline": str(raw["baseline"]),
        "variant": str(raw["variant"]),
        "benchmark": str(raw["benchmark"]),
        "episode_id": str(raw["episode_id"]),
        "seed": seed,
        "success": raw["success"],
        "final_success": final_success,
        "score": float(raw["score"]),
        "collisions": collisions,
        "min_clearance_m": None if min_clr is None else float(min_clr),
        "wall_s": float(raw["wall_s"]),
        "api_cost_usd": float(raw["api_cost_usd"]),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "metadata": dict(metadata),
    }


@dataclass(frozen=True)
class BaselineSpec:
    """Registry entry describing one of the 6 baseline categories and its lazy module targets."""

    key: str
    category: str
    display_name: str
    module_path: str
    default_variant: str
    supported_benchmarks: tuple[str, ...]
    adapter_symbols: tuple[str, ...] = ()
    submodules: tuple[str, ...] = ()
    config_paths: tuple[str, ...] = ()
    training_ready_module: str | None = None
    requires_training: bool = False
    description: str = ""

    def load_module(self) -> Any:
        """Lazily import and return the primary module for this baseline."""
        return importlib.import_module(self.module_path)

    def probe_capability(self, repo_root: Path | None = None) -> dict[str, Any]:
        """Probe whether this baseline module, expected adapters, and configs are available without failing."""
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        available_adapters: list[str] = []
        missing_modules: list[str] = []
        errors: list[str] = []
        loaded_modules: list[Any] = []

        for mod_name in (self.module_path, *self.submodules):
            try:
                loaded_modules.append(importlib.import_module(mod_name))
            except Exception as exc:  # noqa: BLE001
                missing_modules.append(mod_name)
                errors.append(f"{mod_name}: {type(exc).__name__}: {exc}")

        for sym in self.adapter_symbols:
            if any(hasattr(mod, sym) for mod in loaded_modules):
                available_adapters.append(sym)

        existing_configs = [p for p in self.config_paths if (root / p).exists()]
        primary_available = self.module_path not in missing_modules
        return {
            "key": self.key,
            "category": self.category,
            "display_name": self.display_name,
            "module_path": self.module_path,
            "available": primary_available,
            "available_adapters": available_adapters,
            "missing_modules": missing_modules,
            "errors": errors,
            "existing_configs": existing_configs,
            "expected_configs": list(self.config_paths),
            "requires_training": self.requires_training,
            "training_ready_module": self.training_ready_module,
        }

    def resolve_adapter(self, symbol: str | None = None) -> Any:
        """Lazily resolve a specific or first available adapter symbol on this baseline's module(s)."""
        candidates = (symbol,) if symbol else self.adapter_symbols
        modules: list[Any] = []
        last_err: Exception | None = None
        for mod_name in (self.module_path, *self.submodules):
            try:
                modules.append(importlib.import_module(mod_name))
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        for name in candidates:
            if not name:
                continue
            for mod in modules:
                if hasattr(mod, name):
                    return getattr(mod, name)
        if not modules and last_err is not None:
            raise ImportError(f"Could not import {self.module_path}: {last_err}") from last_err
        raise AttributeError(
            f"None of adapter symbols {candidates} found in {self.module_path} or {self.submodules}"
        )


@dataclass(frozen=True)
class EpisodeResult:
    """Standardized 15-field evaluation result for one baseline episode."""

    baseline: str
    variant: str
    benchmark: str
    episode_id: str
    seed: int
    success: bool
    final_success: bool | None = None
    score: float = 0.0
    collisions: int = 0
    min_clearance_m: float | None = None
    wall_s: float = 0.0
    api_cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized = validate_episode_dict(asdict(self))
        object.__setattr__(self, "seed", normalized["seed"])
        object.__setattr__(self, "score", normalized["score"])
        object.__setattr__(self, "collisions", normalized["collisions"])
        object.__setattr__(self, "min_clearance_m", normalized["min_clearance_m"])
        object.__setattr__(self, "wall_s", normalized["wall_s"])
        object.__setattr__(self, "api_cost_usd", normalized["api_cost_usd"])
        object.__setattr__(self, "tokens_in", normalized["tokens_in"])
        object.__setattr__(self, "tokens_out", normalized["tokens_out"])
        object.__setattr__(self, "metadata", normalized["metadata"])

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the standardized 15-key dictionary."""
        return validate_episode_dict(asdict(self))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EpisodeResult:
        """Construct an EpisodeResult from a dictionary, validating all standardized keys."""
        norm = validate_episode_dict(raw)
        return cls(**norm)


@dataclass(frozen=True)
class SuiteSummary:
    """Aggregated multi-seed metrics with 95% Wilson CI and plain-English parameter descriptions."""

    baseline: str
    variant: str
    benchmark: str
    n_episodes: int
    n_tasks: int
    n_seeds: int
    seeds: tuple[int, ...]
    success_count: int
    success_rate: float
    success_ci_low: float
    success_ci_high: float
    final_success_rate: float | None
    mean_score: float
    mean_collisions: float
    mean_min_clearance_m: float | None
    total_wall_s: float
    mean_wall_s: float
    total_api_cost_usd: float
    total_tokens_in: int
    total_tokens_out: int
    parameter_summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-friendly dictionary."""
        d = asdict(self)
        d["seeds"] = list(self.seeds)
        return d


def summarize_episodes(
    episodes: Sequence[EpisodeResult | Mapping[str, Any]],
) -> list[SuiteSummary]:
    """Aggregate standardized episode rows into SuiteSummary objects grouped by (baseline, variant, benchmark)."""
    grouped: dict[tuple[str, str, str], list[EpisodeResult]] = {}
    for row in episodes:
        ep = row if isinstance(row, EpisodeResult) else EpisodeResult.from_dict(row)
        grouped.setdefault((ep.baseline, ep.variant, ep.benchmark), []).append(ep)

    summaries: list[SuiteSummary] = []
    for (baseline, variant, benchmark), rows in grouped.items():
        n = len(rows)
        success_count = sum(1 for r in rows if r.success)
        rate = success_count / n if n else 0.0
        ci_lo, ci_hi = wilson_ci(success_count, n)
        final_vals = [1.0 if r.final_success else 0.0 for r in rows if r.final_success is not None]
        final_rate = sum(final_vals) / len(final_vals) if final_vals else None
        clearances = [r.min_clearance_m for r in rows if r.min_clearance_m is not None]
        mean_clr = sum(clearances) / len(clearances) if clearances else None
        seeds = tuple(sorted({r.seed for r in rows}))
        tasks = {r.episode_id for r in rows}
        total_wall = sum(r.wall_s for r in rows)
        merged_meta: dict[str, Any] = {}
        varying_keys: set[str] = set()
        for r in rows:
            for k, v in r.metadata.items():
                if not isinstance(v, (str, int, float, bool)):
                    continue
                if k in varying_keys:
                    continue
                if k not in merged_meta:
                    merged_meta[k] = v
                elif merged_meta[k] != v:
                    varying_keys.add(k)
                    merged_meta.pop(k, None)
        summaries.append(
            SuiteSummary(
                baseline=baseline,
                variant=variant,
                benchmark=benchmark,
                n_episodes=n,
                n_tasks=len(tasks),
                n_seeds=len(seeds),
                seeds=seeds,
                success_count=success_count,
                success_rate=rate,
                success_ci_low=ci_lo,
                success_ci_high=ci_hi,
                final_success_rate=final_rate,
                mean_score=sum(r.score for r in rows) / n if n else 0.0,
                mean_collisions=sum(r.collisions for r in rows) / n if n else 0.0,
                mean_min_clearance_m=mean_clr,
                total_wall_s=total_wall,
                mean_wall_s=total_wall / n if n else 0.0,
                total_api_cost_usd=sum(r.api_cost_usd for r in rows),
                total_tokens_in=sum(r.tokens_in for r in rows),
                total_tokens_out=sum(r.tokens_out for r in rows),
                parameter_summary=format_plain_parameters(merged_meta),
            )
        )
    return summaries


def format_summary_table(summaries: Sequence[SuiteSummary]) -> str:
    """Format SuiteSummary rows into a plain-English markdown table with exact parameters and 95% Wilson CIs."""
    headers = [
        "Baseline",
        "Exact Variant Parameters",
        "Benchmark",
        "Episodes",
        "Seeds",
        "Success Rate (95% Wilson CI)",
        "Final Success",
        "Mean Score",
        "Mean Collisions",
        "Mean Wall (s)",
        "API Cost (USD)",
    ]
    if not summaries:
        return "No baseline evaluation summaries recorded."

    rows_str: list[list[str]] = []
    for s in summaries:
        ci_txt = f"{s.success_rate * 100:.1f}% [{s.success_ci_low * 100:.1f}%, {s.success_ci_high * 100:.1f}%]"
        final_txt = "n/a" if s.final_success_rate is None else f"{s.final_success_rate * 100:.1f}%"
        seeds_txt = ",".join(str(x) for x in s.seeds)
        variant_txt = f"{s.variant} ({s.parameter_summary})" if s.parameter_summary else s.variant
        rows_str.append([
            s.baseline,
            variant_txt,
            s.benchmark,
            f"{s.success_count}/{s.n_episodes}",
            seeds_txt,
            ci_txt,
            final_txt,
            f"{s.mean_score:.3f}",
            f"{s.mean_collisions:.2f}",
            f"{s.mean_wall_s:.3f}",
            f"${s.total_api_cost_usd:.4f}",
        ])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows_str:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


BASELINE_REGISTRY: dict[str, BaselineSpec] = {
    "oap_gpt62": BaselineSpec(
        key="oap_gpt62",
        category="Objectives as Policies (OpenAI Responses API)",
        display_name="Objectives as Policies with OpenAI GPT-6.2 Sol (iterative draft-review-refine)",
        module_path="spec2mpc.baselines.oap",
        default_variant="OpenAI GPT-6.2 Sol, reasoning effort high, max 3 draft-review-refine rounds, rubric-free dry-run",
        supported_benchmarks=BENCHMARKS,
        adapter_symbols=("OaPBaselineAdapter", "OaPPlanner", "OpenAIResponsesBackend", "VLLMQwenBackend"),
        config_paths=("configs/v2/baselines/oap_gpt62.yaml", "configs/v2/baselines/oap_qwen.yaml"),
        requires_training=False,
        description="Iterative draft-review-refine MPC program synthesis adapted from Lu et al. (2026) using OpenAI Responses API.",
    ),
    "oap_qwen": BaselineSpec(
        key="oap_qwen",
        category="Objectives as Policies (Local vLLM Qwen)",
        display_name="Objectives as Policies with Qwen3.8-27B-FP8 (local vLLM guided JSON schema)",
        module_path="spec2mpc.baselines.oap",
        default_variant="Qwen/Qwen3.8-27B-FP8 local vLLM, guided JSON schema, max 3 draft-review-refine rounds, $0.00 API cost",
        supported_benchmarks=BENCHMARKS,
        adapter_symbols=("OaPBaselineAdapter", "OaPPlanner", "OpenAIResponsesBackend", "VLLMQwenBackend"),
        config_paths=("configs/v2/baselines/oap_gpt62.yaml", "configs/v2/baselines/oap_qwen.yaml"),
        requires_training=False,
        description="Iterative draft-review-refine MPC program synthesis using local Qwen3.8-27B-FP8 vLLM guided decoding.",
    ),
    "language_mpc": BaselineSpec(
        key="language_mpc",
        category="LanguageMPC (Chain-of-Thought + Weight Matrix Translation)",
        display_name="LanguageMPC Two-Stage Decision & Weight-Matrix Translator",
        module_path="spec2mpc.baselines.language_mpc",
        default_variant="Chain-of-Thought JSON decision + attention/weight matrix W translation to CostScript MPC",
        supported_benchmarks=BENCHMARKS,
        adapter_symbols=(
            "LanguageMPCBaselineAdapter",
            "LanguageMPCDecisionMaker",
            "OpenAIResponsesBackend",
            "QwenVLLMBackend",
        ),
        config_paths=("configs/v2/baselines/language_mpc.yaml",),
        requires_training=False,
        description="Scene-to-text perception serializer, LLM CoT weight matrix predictor, and MPC parameter translator (Sha et al., 2023).",
    ),
    "learned_specialist": BaselineSpec(
        key="learned_specialist",
        category="Learned Domain Specialists (APPLD, APPLR, TD-MPC2, CommonRoad-RL)",
        display_name="Learned Navigation, Driving, and Manipulation Specialists",
        module_path="spec2mpc.baselines.learned_specialists",
        default_variant="APPLD/APPLR (BARN), CommonRoad-RL PPO (CommonRoad), TD-MPC2 MT80-48M (Meta-World MT10)",
        supported_benchmarks=("barn", "commonroad", "metaworld_mt10", "unseen_robots", "heldout"),
        adapter_symbols=("APPLDBaseline", "APPLRBaseline", "TDMPC2Baseline", "CommonRoadRLBaseline"),
        config_paths=("configs/v2/baselines/learned_specialists.yaml",),
        training_ready_module="scripts.v2.train_learned_specialists",
        requires_training=True,
        description="Domain-specific learned policies: APPLD, APPLR, TD-MPC2, and CommonRoad-RL.",
    ),
    "classical_specialist": BaselineSpec(
        key="classical_specialist",
        category="Classical Navigation, Driving, and Manipulation Planners",
        display_name="Classical Robotics Planners (DWA, Nav2-MPPI, Frenet RP, IDM/MOBIL, MoveIt/Scripted OSC)",
        module_path="spec2mpc.baselines.classical_specialists",
        default_variant="BARN tuned DWA & Nav2-MPPI, CommonRoad Frenet RP & IDM/MOBIL, MoveIt-style & Meta-World scripted OSC",
        supported_benchmarks=("barn", "commonroad", "metaworld_mt10", "unseen_robots", "heldout"),
        adapter_symbols=(
            "BARNTunedDWABaseline",
            "Nav2MPPIBaseline",
            "CommonRoadReactivePlannerBaseline",
            "IDMMOBILBaseline",
            "MoveItStyleArmBaseline",
            "MetaWorldScriptedClassicalBaseline",
        ),
        config_paths=("configs/v2/baselines/classical_specialists.yaml",),
        requires_training=False,
        description="Tuned classical motion planning baselines without LLM program synthesis.",
    ),
    "finetuned_vla": BaselineSpec(
        key="finetuned_vla",
        category="Fine-Tuned Vision-Language-Action Models (pi0.5 and SmolVLA)",
        display_name="Fine-Tuned Multi-Embodiment VLA Baselines (pi0.5 LoRA and SmolVLA)",
        module_path="spec2mpc.baselines.vla_v2",
        default_variant="pi0.5 LoRA (action horizon 10, 20 Hz control) and SmolVLA (LeRobot action chunks)",
        supported_benchmarks=("barn", "commonroad", "metaworld_mt10", "unseen_robots", "heldout"),
        adapter_symbols=("VLAExecutor", "SmolVLAExecutor", "VLABaselineAdapter"),
        submodules=(
            "spec2mpc.baselines.vla_v2.executor",
            "spec2mpc.baselines.vla_v2.smolvla",
        ),
        config_paths=("configs/v2/baselines/vla_pi05.yaml", "configs/v2/baselines/vla_smolvla.yaml"),
        training_ready_module="spec2mpc.baselines.vla_v2.train_prep",
        requires_training=True,
        description="End-to-end action-chunk VLA baselines fine-tuned on approved oracle demonstrations.",
    ),
}


def list_baselines() -> list[str]:
    """Return all registered baseline keys in canonical order."""
    return list(BASELINE_REGISTRY.keys())


def get_baseline_spec(name: str) -> BaselineSpec:
    """Return the BaselineSpec for a registered baseline key."""
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline {name!r}; expected one of {list_baselines()}")
    return BASELINE_REGISTRY[name]


def resolve_baseline_names(spec: str | Sequence[str]) -> list[str]:
    """Parse `'all'`, a comma-separated string, or a sequence into validated canonical baseline keys."""
    if isinstance(spec, str):
        raw = [part.strip() for part in spec.split(",") if part.strip()]
    else:
        raw = [str(part).strip() for part in spec if str(part).strip()]
    if not raw or raw == ["all"]:
        return list_baselines()
    if "all" in raw:
        return list_baselines()
    seen: list[str] = []
    for key in raw:
        get_baseline_spec(key)
        if key not in seen:
            seen.append(key)
    return seen


def probe_all_baselines(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Lazily probe module/adapter/config availability across all 6 baseline categories."""
    return {key: spec.probe_capability(repo_root=repo_root) for key, spec in BASELINE_REGISTRY.items()}


def build_baseline_adapter(key: str, *, symbol: str | None = None, **kwargs: Any) -> Any:
    """Lazily import a baseline module and instantiate its requested (or default) adapter."""
    spec = get_baseline_spec(key)
    cls_or_fn = spec.resolve_adapter(symbol=symbol)
    return cls_or_fn(**kwargs) if kwargs else cls_or_fn()

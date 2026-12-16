"""LanguageMPC baseline (Sha et al., arXiv:2310.03026): two-stage Chain-of-Thought LLM decision maker
with scenario encoding, attention allocation M_t, action bias guidance A_hat, weight matrix W
adaptation, and translation into both Spec2MPC CostScript Programs and CommonRoad/driving MPC parameters.

Strictly rubric-free: reads only public Scene, RobotSpec, command, and optional execution feedback.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from spec2mpc.core import Entity, ExecutorError, Program, RobotSpec, Scene, Stage, Term, to_jsonable
from spec2mpc.program import validate
from spec2mpc.program.vocab import ARM_LIKE, LEGGED, MOBILE

EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
PLAN_SEEDS: tuple[int, ...] = (100, 101)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG_PATH = ROOT / "configs" / "v2" / "baselines" / "language_mpc.yaml"

HIGH_LEVEL_ACTIONS: tuple[str, ...] = (
    "proceed",
    "follow_lane",
    "yield_and_follow",
    "slow_down",
    "stop_and_wait",
    "overtake_left",
    "overtake_right",
    "emergency_avoid",
    "approach_target",
    "grasp_and_move",
    "execute_goal",
)

WEIGHT_REGIMES: tuple[str, ...] = (
    "balanced",
    "tracking_priority",
    "safety_priority",
    "action_override",
    "smooth_cruise",
)

WEIGHT_POOL: dict[str, dict[str, float]] = {
    "balanced": {"w_tracking": 1.0, "w_action": 1.0, "w_smooth": 1.0, "w_safety": 1.0},
    "tracking_priority": {"w_tracking": 2.5, "w_action": 0.6, "w_smooth": 1.0, "w_safety": 1.2},
    "safety_priority": {"w_tracking": 0.7, "w_action": 1.8, "w_smooth": 1.5, "w_safety": 4.0},
    "action_override": {"w_tracking": 0.4, "w_action": 4.5, "w_smooth": 1.8, "w_safety": 3.0},
    "smooth_cruise": {"w_tracking": 1.2, "w_action": 0.8, "w_smooth": 3.0, "w_safety": 1.5},
}

DEFAULT_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-6.2": {"input": 2.50, "output": 10.00},
    "gpt-6.1-sol": {"input": 2.00, "output": 8.00},
    "Qwen/Qwen3.8-27B": {"input": 0.00, "output": 0.00},
}

SYSTEM_PROMPT = (
    "You are LanguageMPC, a human-like high-level decision maker paired with a real-time Model Predictive "
    "Controller (MPC). Follow three sequential reasoning steps:\n"
    "1) Scenario Encoding: inspect ego kinematics, candidate reference trajectories (Bezier curves along routes "
    "or goal vectors), and surrounding participants/obstacles. Assign an attention weight in [0, 1] to each "
    "participant/obstacle (values >= 0.5 enter the binary attention mask M_t; irrelevant participants are masked to 0).\n"
    "2) Action Guidance: choose one high-level maneuver and discretized guidance targets (reference speed fraction, "
    "lateral lane offset, braking guidance, clearance margin, target entity, selected path) representing action bias A_hat.\n"
    "3) Weight Adjustment: choose a weight regime and four non-negative multipliers (w_tracking, w_action, w_smooth, "
    "w_safety) balancing tracking cost C_trk, action bias cost C_act, smoothness cost, and safety cost C_saf.\n"
    "Output ONLY strict JSON matching the provided schema."
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_CFG_PATH
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}


def validate_disjoint_seeds(plan_seeds: Sequence[int] = PLAN_SEEDS, eval_seeds: Sequence[int] = EVAL_SEEDS) -> None:
    overlap = sorted(set(int(s) for s in plan_seeds) & set(int(s) for s in eval_seeds))
    if overlap:
        raise ValueError(f"Evaluation seeds must be disjoint from planning seeds; overlap={overlap}")


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, float(v))))


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = (float(c) for c in np.asarray(q, dtype=np.float64)[:4])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _scene_hash(scene: Scene) -> str:
    payload = to_jsonable(Scene(scene.entities, None, scene.t_s))
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    if scene.image is not None:
        arr = np.ascontiguousarray(scene.image)
        h.update(str(arr.shape).encode("utf-8") + arr.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# (a) Scene-to-text perception serializer (public Scene + RobotSpec only)
# ---------------------------------------------------------------------------


def _ego_pose(robot: RobotSpec, scene: Scene) -> tuple[np.ndarray, float]:
    preferred = ["base", "ee"] if robot.family not in ARM_LIKE else ["ee", "base"]
    preferred.extend(robot.frames)
    for fname in preferred:
        for e in scene.entities:
            if e.kind == "robot_frame" and e.id == fname:
                return np.asarray(e.pose[:3], dtype=np.float64), _quat_yaw(e.pose[3:])
    return np.zeros(3, dtype=np.float64), 0.0


def _bezier_curve_points(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_samples: int = 5) -> list[list[float]]:
    """Quadratic Bezier/Bessel reference curve B_ref(gamma) per Eq. (6) of LanguageMPC."""
    pts: list[list[float]] = []
    for gamma in np.linspace(0.0, 1.0, n_samples):
        g = float(gamma)
        b = ((1.0 - g) ** 2) * p0 + 2.0 * g * (1.0 - g) * p1 + (g ** 2) * p2
        pts.append([round(float(b[0]), 2), round(float(b[1]), 2)])
    return pts


def _path_metrics(points: np.ndarray) -> tuple[float, float, float]:
    pts = np.asarray(points, dtype=np.float64)[:, :2]
    if len(pts) < 2:
        return 0.0, 0.0, 0.0
    diffs = np.diff(pts, axis=0)
    segs = np.hypot(diffs[:, 0], diffs[:, 1])
    length_m = float(segs.sum())
    if len(pts) < 3:
        return length_m, 0.0, 0.0
    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    dpsi = np.diff(np.unwrap(headings))
    ds = np.maximum(0.5 * (segs[:-1] + segs[1:]), 1e-3)
    curv = np.abs(dpsi) / ds
    return length_m, float(curv.mean()), float(curv.max())


def serialize_scene(
    command: str,
    robot: RobotSpec,
    scene: Scene,
    feedback: str | None = None,
    *,
    style_hint: str | None = None,
) -> dict[str, Any]:
    """Serialize public Scene + RobotSpec into structured LanguageMPC scenario state (zero rubric access)."""
    ego_pos, ego_yaw = _ego_pose(robot, scene)
    paths: list[dict[str, Any]] = []
    goals: list[dict[str, Any]] = []
    obstacles: list[dict[str, Any]] = []
    grasps: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []

    for e in scene.entities:
        pos = np.asarray(e.pose[:3], dtype=np.float64)
        rel = pos - ego_pos
        dist_m = float(np.linalg.norm(rel))
        bearing_rad = _wrap_angle(math.atan2(float(rel[1]), float(rel[0])) - ego_yaw) if dist_m > 1e-6 else 0.0
        ext = None if e.extent is None else [round(float(v), 3) for v in np.asarray(e.extent).ravel()]
        entry: dict[str, Any] = {
            "id": e.id,
            "kind": e.kind,
            "label": e.label,
            "position_m": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)],
            "distance_m": round(dist_m, 3),
            "bearing_rad": round(bearing_rad, 3),
            "half_extent_m": ext,
            "parent": e.parent,
        }
        if e.kind == "robot_frame":
            frames.append(entry)
        elif e.kind == "grasp":
            grasps.append(entry)
        elif e.kind == "path":
            pts = np.asarray(e.points, dtype=np.float64) if e.points is not None and len(e.points) else pos[None, :]
            length_m, mean_curv, max_curv = _path_metrics(pts)
            entry["length_m"] = round(length_m, 3)
            entry["mean_curvature_inv_m"] = round(mean_curv, 4)
            entry["max_curvature_inv_m"] = round(max_curv, 4)
            entry["start_xy"] = [round(float(pts[0, 0]), 2), round(float(pts[0, 1]), 2)]
            entry["end_xy"] = [round(float(pts[-1, 0]), 2), round(float(pts[-1, 1]), 2)]
            paths.append(entry)
        elif e.kind == "region" or e.id.startswith(("goal", "target", "finish", "dock")):
            goals.append(entry)
        else:
            obstacles.append(entry)

    # Generate candidate Bezier reference curves (left, center, right) per Eq. (6)
    candidate_curves: list[dict[str, Any]] = []
    if paths:
        p_ref = scene.get(paths[0]["id"])
        pts = np.asarray(p_ref.points, dtype=np.float64)[:, :2] if p_ref.points is not None and len(p_ref.points) >= 2 else np.vstack([ego_pos[:2], ego_pos[:2] + np.array([math.cos(ego_yaw), math.sin(ego_yaw)]) * 5.0])
        p0 = pts[0]
        p1 = pts[len(pts) // 2]
        p2 = pts[-1]
        tangent = p2 - p0
        norm = max(float(np.linalg.norm(tangent)), 1e-6)
        left_normal = np.array([-tangent[1] / norm, tangent[0] / norm])
        for label, lat_m in (("left_lane", 2.0), ("center_lane", 0.0), ("right_lane", -2.0)):
            shift = lat_m * left_normal
            candidate_curves.append({"name": label, "lane_offset_m": lat_m, "control_waypoints": _bezier_curve_points(p0 + shift, p1 + shift, p2 + shift)})
    elif goals:
        g_pos = np.asarray(goals[0]["position_m"][:2], dtype=np.float64)
        mid = 0.5 * (ego_pos[:2] + g_pos)
        tangent = g_pos - ego_pos[:2]
        norm = max(float(np.linalg.norm(tangent)), 1e-6)
        left_normal = np.array([-tangent[1] / norm, tangent[0] / norm])
        for label, lat_m in (("left_arc", 1.2), ("direct_path", 0.0), ("right_arc", -1.2)):
            candidate_curves.append({"name": label, "lane_offset_m": lat_m, "control_waypoints": _bezier_curve_points(ego_pos[:2], mid + lat_m * left_normal, g_pos)})

    return {
        "t_s": round(float(scene.t_s), 3),
        "command": command,
        "style_hint": style_hint,
        "feedback": feedback,
        "robot": {
            "name": robot.name,
            "family": robot.family,
            "frames": list(robot.frames),
            "actuators": list(robot.actuators),
            "limits": dict(robot.limits),
            "floors": dict(robot.floors),
            "runtime": dict(robot.runtime),
            "perception": dict(robot.perception),
        },
        "ego_pose": {"xyz_m": [round(float(v), 3) for v in ego_pos], "yaw_rad": round(float(ego_yaw), 3)},
        "paths": paths,
        "goals": goals,
        "obstacles": obstacles,
        "grasps": grasps,
        "candidate_bezier_paths": candidate_curves,
        "participant_ids": [o["id"] for o in obstacles],
        "path_ids": [p["id"] for p in paths],
        "goal_ids": [g["id"] for g in goals],
    }


def format_scene_text(summary: dict[str, Any]) -> str:
    """Format serialized scene dictionary into LanguageMPC prompt text."""
    r = summary["robot"]
    ego = summary["ego_pose"]
    lines = [
        f"Task command: {summary['command']}",
        f"Time: {summary['t_s']:.2f} s",
    ]
    if summary.get("style_hint"):
        lines.append(f"User driving/control style guidance: {summary['style_hint']}")
    if summary.get("feedback"):
        lines.append(f"Previous execution feedback: {summary['feedback']}")
    lines.extend([
        f"Robot: {r['name']} (family={r['family']}, frames={r['frames']}, actuators={r['actuators']})",
        f"Kinematics & limits: {json.dumps(r['limits'])}",
        f"Safety floors (hard enforced by controller): {json.dumps(r['floors'])}",
        f"Ego pose: xyz={ego['xyz_m']} m, yaw={ego['yaw_rad']:.3f} rad",
    ])
    if summary["paths"]:
        lines.append("Static route / paths (O_t^st):")
        for p in summary["paths"]:
            lines.append(
                f"  - {p['id']} (label={p['label']!r}): length={p['length_m']} m, "
                f"mean_curv={p['mean_curvature_inv_m']} 1/m, max_curv={p['max_curvature_inv_m']} 1/m, "
                f"start={p['start_xy']}, end={p['end_xy']}"
            )
    if summary["candidate_bezier_paths"]:
        lines.append("Candidate Bezier reference trajectories:")
        for c in summary["candidate_bezier_paths"]:
            lines.append(f"  - {c['name']} (lane_offset_m={c['lane_offset_m']}): waypoints={c['control_waypoints']}")
    if summary["goals"]:
        lines.append("Goals / regions:")
        for g in summary["goals"]:
            lines.append(
                f"  - {g['id']} (kind={g['kind']}, label={g['label']!r}): pos={g['position_m']}, "
                f"dist={g['distance_m']} m, bearing={g['bearing_rad']} rad, half_extent={g['half_extent_m']}"
            )
    if summary["obstacles"]:
        lines.append("Surrounding obstacles / traffic participants (O_t^dy):")
        for o in summary["obstacles"]:
            lines.append(
                f"  - {o['id']} (kind={o['kind']}, label={o['label']!r}): pos={o['position_m']}, "
                f"dist={o['distance_m']} m, bearing={o['bearing_rad']} rad, half_extent={o['half_extent_m']}, "
                f"parent={o['parent']}"
            )
    else:
        lines.append("Surrounding obstacles / traffic participants (O_t^dy): none")
    if summary["grasps"]:
        lines.append("Grasp points:")
        for gr in summary["grasps"]:
            lines.append(f"  - {gr['id']} (parent={gr['parent']}): pos={gr['position_m']}, dist={gr['distance_m']} m")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# (b) CoT high-level decision maker, schemas, cache, spend ledger, backends
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LanguageMPCDecision:
    reasoning: str
    high_level_action: str
    attention_weights: dict[str, float]
    mpc_weights: dict[str, Any]
    guidance_targets: dict[str, Any]
    raw_json: dict[str, Any]
    tokens_in: int = 0
    tokens_out: int = 0
    api_cost_usd: float = 0.0
    cached: bool = False


def decision_json_schema(scene: Scene | None = None, *, strict_openai: bool = True) -> dict[str, Any]:
    """Strict JSON schema for LanguageMPC's Chain-of-Thought output."""
    if scene is not None:
        participant_ids = [
            e.id for e in scene.entities
            if e.kind not in ("robot_frame", "path", "region", "grasp")
            and not e.id.startswith(("goal", "target", "finish", "dock"))
        ]
        attn_schema: dict[str, Any] = {
            "type": "object",
            "properties": {eid: {"type": "number", "minimum": 0.0, "maximum": 1.0} for eid in participant_ids},
            "required": participant_ids,
            "additionalProperties": False,
        }
    elif strict_openai:
        attn_schema = {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }
    else:
        attn_schema = {
            "type": "object",
            "additionalProperties": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        }

    mpc_weights_schema = {
        "type": "object",
        "properties": {
            "weight_regime": {"type": "string", "enum": list(WEIGHT_REGIMES)},
            "w_tracking": {"type": "number", "minimum": 0.05, "maximum": 20.0},
            "w_action": {"type": "number", "minimum": 0.05, "maximum": 20.0},
            "w_smooth": {"type": "number", "minimum": 0.05, "maximum": 20.0},
            "w_safety": {"type": "number", "minimum": 0.05, "maximum": 20.0},
        },
        "required": ["weight_regime", "w_tracking", "w_action", "w_smooth", "w_safety"],
        "additionalProperties": False,
    }

    guidance_schema = {
        "type": "object",
        "properties": {
            "v_ref_frac": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "lane_offset_m": {"type": "number", "minimum": -3.0, "maximum": 3.0},
            "braking_guidance": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "clearance_margin_m": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "target_entity": {"type": "string"},
            "selected_path": {"type": "string"},
        },
        "required": [
            "v_ref_frac",
            "lane_offset_m",
            "braking_guidance",
            "clearance_margin_m",
            "target_entity",
            "selected_path",
        ],
        "additionalProperties": False,
    }

    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "high_level_action": {"type": "string", "enum": list(HIGH_LEVEL_ACTIONS)},
            "attention_weights": attn_schema,
            "mpc_weights": mpc_weights_schema,
            "guidance_targets": guidance_schema,
        },
        "required": ["reasoning", "high_level_action", "attention_weights", "mpc_weights", "guidance_targets"],
        "additionalProperties": False,
    }


def _strip_json_wrappers(text: str) -> str:
    t = text.strip()
    if "</think>" in t:
        _, _, t = t.partition("</think>")
        t = t.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
        t = t.strip()
    return t


def parse_decision(
    raw: str | dict[str, Any],
    scene: Scene | None = None,
    *,
    tokens_in: int = 0,
    tokens_out: int = 0,
    api_cost_usd: float = 0.0,
    cached: bool = False,
) -> LanguageMPCDecision:
    """Parse and validate LanguageMPC JSON output into LanguageMPCDecision."""
    if isinstance(raw, str):
        cleaned = _strip_json_wrappers(raw)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ExecutorError("invalid_decision", f"malformed JSON: {exc}") from exc
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        raise ExecutorError("invalid_decision", f"expected str or dict, got {type(raw).__name__}")

    if not isinstance(data, dict):
        raise ExecutorError("invalid_decision", "top-level JSON must be an object")

    missing = [k for k in ("reasoning", "high_level_action", "attention_weights", "mpc_weights", "guidance_targets") if k not in data]
    if missing:
        raise ExecutorError("invalid_decision", f"missing keys: {missing}")

    reasoning = str(data["reasoning"]).strip()
    action = str(data["high_level_action"]).strip()
    if action not in HIGH_LEVEL_ACTIONS:
        raise ExecutorError("invalid_decision", f"unknown high_level_action {action!r}")

    raw_attn = data["attention_weights"]
    attn: dict[str, float] = {}
    if isinstance(raw_attn, dict):
        for k, v in raw_attn.items():
            attn[str(k)] = _clamp(float(v), 0.0, 1.0)
    elif isinstance(raw_attn, list):
        for item in raw_attn:
            if not isinstance(item, dict) or "entity_id" not in item or "weight" not in item:
                raise ExecutorError("invalid_decision", "attention_weights list item missing entity_id/weight")
            attn[str(item["entity_id"])] = _clamp(float(item["weight"]), 0.0, 1.0)
    else:
        raise ExecutorError("invalid_decision", "attention_weights must be object or list")

    if scene is not None:
        valid_ids = {e.id for e in scene.entities}
        attn = {k: v for k, v in attn.items() if k in valid_ids}

    raw_w = data["mpc_weights"]
    if not isinstance(raw_w, dict):
        raise ExecutorError("invalid_decision", "mpc_weights must be an object")
    regime = str(raw_w.get("weight_regime", "balanced"))
    if regime not in WEIGHT_REGIMES:
        regime = "balanced"
    defaults = WEIGHT_POOL[regime]
    mpc_weights = {
        "weight_regime": regime,
        "w_tracking": _clamp(float(raw_w.get("w_tracking", defaults["w_tracking"])), 0.05, 20.0),
        "w_action": _clamp(float(raw_w.get("w_action", defaults["w_action"])), 0.05, 20.0),
        "w_smooth": _clamp(float(raw_w.get("w_smooth", defaults["w_smooth"])), 0.05, 20.0),
        "w_safety": _clamp(float(raw_w.get("w_safety", defaults["w_safety"])), 0.05, 20.0),
    }

    raw_g = data["guidance_targets"]
    if not isinstance(raw_g, dict):
        raise ExecutorError("invalid_decision", "guidance_targets must be an object")
    guidance_targets = {
        "v_ref_frac": _clamp(float(raw_g.get("v_ref_frac", 0.5)), 0.0, 1.0),
        "lane_offset_m": _clamp(float(raw_g.get("lane_offset_m", 0.0)), -3.0, 3.0),
        "braking_guidance": _clamp(float(raw_g.get("braking_guidance", 0.0)), 0.0, 1.0),
        "clearance_margin_m": _clamp(float(raw_g.get("clearance_margin_m", 0.2)), 0.0, 1.0),
        "target_entity": str(raw_g.get("target_entity", "") or ""),
        "selected_path": str(raw_g.get("selected_path", "") or ""),
    }

    canonical = {
        "reasoning": reasoning,
        "high_level_action": action,
        "attention_weights": attn,
        "mpc_weights": mpc_weights,
        "guidance_targets": guidance_targets,
    }
    return LanguageMPCDecision(
        reasoning=reasoning,
        high_level_action=action,
        attention_weights=attn,
        mpc_weights=mpc_weights,
        guidance_targets=guidance_targets,
        raw_json=canonical,
        tokens_in=int(tokens_in),
        tokens_out=int(tokens_out),
        api_cost_usd=float(api_cost_usd),
        cached=bool(cached),
    )


def estimate_cost_usd(
    model: str,
    tokens_in: int,
    tokens_out: int,
    pricing: dict[str, dict[str, float]] | None = None,
) -> float:
    table = pricing or DEFAULT_PRICING_PER_1M
    rates = table.get(model, {"input": 2.50, "output": 10.00} if "gpt" in model.lower() else {"input": 0.0, "output": 0.0})
    return (float(tokens_in) * float(rates["input"]) + float(tokens_out) * float(rates["output"])) / 1_000_000.0


class SpendLedger:
    """Thread-safe JSONL spend ledger enforcing an API spend cap."""

    def __init__(self, path: str | Path, cap_usd: float = 25.0):
        self.path = Path(path)
        self.cap_usd = float(cap_usd)
        self._lock = threading.Lock()

    def total_spent_usd(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                total += float(json.loads(line).get("api_cost_usd", 0.0))
            except (ValueError, TypeError):
                continue
        return total

    def check_cap(self, estimated_next_usd: float = 0.0) -> None:
        with self._lock:
            spent = self.total_spent_usd()
            if spent + float(estimated_next_usd) > self.cap_usd:
                raise ExecutorError(
                    "spend_cap_exceeded",
                    f"LanguageMPC spend cap reached: spent=${spent:.4f}, next=${estimated_next_usd:.4f}, cap=${self.cap_usd:.4f}",
                )

    def record(self, *, backend: str, model: str, tokens_in: int, tokens_out: int, api_cost_usd: float, episode_id: str = "") -> None:
        entry = {
            "ts": time.time(),
            "backend": backend,
            "model": model,
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "api_cost_usd": float(api_cost_usd),
            "episode_id": episode_id,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")


class OpenAIResponsesBackend:
    """OpenAI Responses API backend supporting GPT-6.2 / GPT-6.1 with strict JSON schema."""

    backend_name = "openai"

    def __init__(
        self,
        client: Any = None,
        model: str = "gpt-6.2",
        effort: str = "medium",
        max_output_tokens: int = 2048,
    ):
        if client is None:
            from openai import OpenAI  # lazy import

            client = OpenAI()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_output_tokens = int(max_output_tokens)

    def generate_decision(self, instructions: str, prompt: str, schema: dict[str, Any]) -> tuple[str, int, int]:
        resp = self.client.responses.create(
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            instructions=instructions,
            input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            reasoning={"effort": self.effort},
            text={
                "format": {
                    "type": "json_schema",
                    "name": "language_mpc_decision",
                    "schema": schema,
                    "strict": True,
                }
            },
        )
        status = getattr(resp, "status", "completed")
        if status != "completed":
            raise ExecutorError("invalid_decision", f"OpenAI response status={status}")
        usage = getattr(resp, "usage", None)
        tok_in = int(getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
        tok_out = int(getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
        return str(getattr(resp, "output_text", "")), tok_in, tok_out


class QwenVLLMBackend:
    """Local Qwen vLLM backend (in-process vLLM with guided JSON OR OpenAI-compatible vLLM HTTP server)."""

    backend_name = "qwen_vllm"

    def __init__(
        self,
        llm: Any = None,
        client: Any = None,
        model_id: str = "Qwen/Qwen3.8-27B",
        revision: str | None = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        **vllm_kwargs: Any,
    ):
        self.model = model_id
        self.revision = revision
        self.base_url = base_url
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.vllm_kwargs = vllm_kwargs
        self._llm = llm
        self._client = client

    def _ensure_backend(self) -> None:
        if self._llm is not None or self._client is not None:
            return
        if self.base_url:
            from openai import OpenAI  # lazy import

            self._client = OpenAI(base_url=self.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
            return
        from vllm import LLM  # lazy import

        kw = dict(self.vllm_kwargs)
        if self.revision:
            kw["revision"] = self.revision
        self._llm = LLM(model=self.model, **kw)

    def generate_decision(self, instructions: str, prompt: str, schema: dict[str, Any]) -> tuple[str, int, int]:
        self._ensure_backend()
        if self._client is not None:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "language_mpc_decision", "schema": schema, "strict": True},
                },
            )
            msg = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            tok_in = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
            tok_out = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
            return msg, tok_in, tok_out

        # In-process vLLM path (supports real vllm.LLM or injected mock .generate)
        chat = [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}]
        if hasattr(self._llm, "get_tokenizer"):
            tok = self._llm.get_tokenizer()
            text_prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        else:
            text_prompt = f"{instructions}\n\n{prompt}"

        sampling_params: Any
        try:
            from vllm import SamplingParams  # lazy import

            sp_kw: dict[str, Any] = {"temperature": self.temperature, "max_tokens": self.max_tokens}
            try:
                from vllm.sampling_params import StructuredOutputsParams

                sp_kw["structured_outputs"] = StructuredOutputsParams(json=schema)
            except ImportError:
                from vllm.sampling_params import GuidedDecodingParams

                sp_kw["guided_decoding"] = GuidedDecodingParams(json=schema)
            sampling_params = SamplingParams(**sp_kw)
        except ImportError:
            sampling_params = {"temperature": self.temperature, "max_tokens": self.max_tokens, "json_schema": schema}

        outputs = self._llm.generate([text_prompt], sampling_params, use_tqdm=False)
        out0 = outputs[0].outputs[0]
        tok_in = len(getattr(outputs[0], "prompt_token_ids", []) or [])
        tok_out = len(getattr(out0, "token_ids", []) or [])
        return str(out0.text), tok_in, tok_out


class DeterministicMockBackend:
    """Deterministic local LanguageMPC decision maker for offline unit & smoke tests (no network/GPU)."""

    backend_name = "mock"
    model = "mock-deterministic"

    def generate_decision_for_summary(self, summary: dict[str, Any]) -> str:
        cmd = summary["command"].lower()
        style = (summary.get("style_hint") or "").lower()
        obstacles = summary["obstacles"]
        paths = summary["paths"]
        goals = summary["goals"]
        family = summary["robot"]["family"]

        # Attention allocation: prioritize close or ahead obstacles (|bearing| < 1.2 rad or dist < 6 m)
        attn: dict[str, float] = {}
        closest_front_m = float("inf")
        for o in obstacles:
            d = float(o["distance_m"])
            b = abs(float(o["bearing_rad"]))
            relevant = (d < 8.0 and b < 1.25) or d < 3.5
            w = 1.0 if (d < 5.0 and b < 1.0) else (0.75 if relevant else 0.1)
            attn[o["id"]] = round(w, 2)
            if b < 0.85:
                closest_front_m = min(closest_front_m, d)

        # Action guidance + weight regime selection
        if family in ARM_LIKE and any(k in cmd for k in ("pick", "grasp", "grab", "place", "lift")):
            action = "grasp_and_move"
            regime = "tracking_priority"
            v_ref = 0.35
            brake = 0.0
            lane_off = 0.0
            margin = float(summary["robot"]["floors"].get("min_clearance_m", 0.03))
        elif "stop" in cmd or "halt" in cmd or closest_front_m < 1.5:
            action = "stop_and_wait"
            regime = "action_override"
            v_ref = 0.0
            brake = 1.0
            lane_off = 0.0
            margin = 0.6
        elif "emergency" in cmd or closest_front_m < 2.5:
            action = "emergency_avoid"
            regime = "safety_priority"
            v_ref = 0.25
            brake = 0.65
            lane_off = 1.2
            margin = 0.55
        elif "yield" in cmd or "conservative" in cmd or "conservative" in style or "careful" in cmd:
            action = "yield_and_follow"
            regime = "safety_priority"
            v_ref = 0.35
            brake = 0.4
            lane_off = 0.0
            margin = 0.5
        elif "overtake" in cmd or "aggressive" in cmd or "aggressive" in style:
            action = "overtake_left"
            regime = "tracking_priority"
            v_ref = 0.8
            brake = 0.0
            lane_off = 1.5
            margin = 0.3
        elif paths:
            action = "follow_lane"
            regime = "smooth_cruise"
            v_ref = 0.6
            brake = 0.0
            lane_off = 0.0
            margin = 0.3
        else:
            action = "approach_target" if goals else "execute_goal"
            regime = "balanced"
            v_ref = 0.55
            brake = 0.0
            lane_off = 0.0
            margin = float(summary["robot"]["floors"].get("min_clearance_m", 0.2))

        max_speed_floor = float(summary["robot"]["floors"].get("max_speed_frac", 1.0))
        v_ref = min(v_ref, max_speed_floor)
        pool = WEIGHT_POOL[regime]
        target_ent = goals[0]["id"] if goals else (summary["grasps"][0]["id"] if summary["grasps"] else (obstacles[0]["id"] if obstacles else ""))
        sel_path = paths[0]["id"] if paths else ""

        attended = [k for k, v in attn.items() if v >= 0.5]
        reasoning = (
            f"Scenario encoding: {len(obstacles)} obstacles observed, attended M_t={attended}; "
            f"closest ahead={closest_front_m:.2f} m. "
            f"Action guidance: selected {action} (v_ref={v_ref:.2f}, lane_offset={lane_off:.2f} m, brake={brake:.2f}). "
            f"Weight adjustment: regime={regime} {pool}."
        )
        payload = {
            "reasoning": reasoning,
            "high_level_action": action,
            "attention_weights": attn,
            "mpc_weights": {"weight_regime": regime, **pool},
            "guidance_targets": {
                "v_ref_frac": v_ref,
                "lane_offset_m": lane_off,
                "braking_guidance": brake,
                "clearance_margin_m": _clamp(margin, 0.0, 1.0),
                "target_entity": target_ent,
                "selected_path": sel_path,
            },
        }
        return json.dumps(payload)


class LanguageMPCDecisionMaker:
    """Orchestrates scene serialization, CoT LLM prompting, disk cache, and spend cap enforcement."""

    def __init__(
        self,
        backend: Any | None = None,
        *,
        cfg: dict[str, Any] | None = None,
        cache_path: str | Path | None = None,
        spend_ledger_path: str | Path | None = None,
        spend_cap_usd: float | None = None,
        retries: int = 1,
    ):
        self.cfg = cfg if cfg is not None else load_config()
        self.backend = backend if backend is not None else DeterministicMockBackend()
        cache_cfg = self.cfg.get("cache", {})
        spend_cfg = self.cfg.get("spend", {})
        self.cache_path = Path(cache_path or cache_cfg.get("path", ROOT / "data" / "v2" / "language_mpc_cache.json"))
        ledger_p = spend_ledger_path or spend_cfg.get("ledger_path", ROOT / "data" / "v2" / "language_mpc_spend.jsonl")
        cap = float(spend_cap_usd if spend_cap_usd is not None else spend_cfg.get("cap_usd", 25.0))
        self.pricing = spend_cfg.get("pricing_usd_per_1m_tokens", DEFAULT_PRICING_PER_1M)
        self.spend_ledger = SpendLedger(ledger_p, cap_usd=cap)
        self.retries = int(retries)
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = (
            json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        )

    def cache_key(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        feedback: str | None,
        style_hint: str | None = None,
    ) -> str:
        model_id = getattr(self.backend, "model", type(self.backend).__name__)
        backend_id = getattr(self.backend, "backend_name", type(self.backend).__name__)
        parts = [backend_id, str(model_id), command, robot.name, robot.family, _scene_hash(scene), feedback, style_hint]
        return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self._cache, indent=1))
        tmp.replace(self.cache_path)

    def decide(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        feedback: str | None = None,
        *,
        episode_id: str = "",
        style_hint: str | None = None,
    ) -> LanguageMPCDecision:
        key = self.cache_key(command, robot, scene, feedback, style_hint)
        with self._lock:
            if key in self._cache:
                return parse_decision(self._cache[key]["decision"], scene, cached=True)

        summary = serialize_scene(command, robot, scene, feedback, style_hint=style_hint)
        prompt = format_scene_text(summary)
        schema = decision_json_schema(scene, strict_openai=True)
        model_id = str(getattr(self.backend, "model", "unknown"))
        backend_id = str(getattr(self.backend, "backend_name", "unknown"))

        # Check spend cap before making any paid API call
        est_next = estimate_cost_usd(model_id, 1200, 500, self.pricing)
        if est_next > 0.0:
            self.spend_ledger.check_cap(est_next)

        errors: list[str] = []
        for _ in range(1 + self.retries):
            if isinstance(self.backend, DeterministicMockBackend):
                raw_text = self.backend.generate_decision_for_summary(summary)
                tok_in, tok_out = 0, 0
            else:
                raw_text, tok_in, tok_out = self.backend.generate_decision(SYSTEM_PROMPT, prompt, schema)
            cost_usd = estimate_cost_usd(model_id, tok_in, tok_out, self.pricing)
            if cost_usd > 0.0 or tok_in > 0 or tok_out > 0:
                self.spend_ledger.record(
                    backend=backend_id,
                    model=model_id,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    api_cost_usd=cost_usd,
                    episode_id=episode_id,
                )
            try:
                dec = parse_decision(
                    raw_text,
                    scene,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    api_cost_usd=cost_usd,
                    cached=False,
                )
            except ExecutorError as exc:
                errors.append(str(exc))
                continue
            with self._lock:
                self._cache[key] = {"command": command, "robot": robot.name, "decision": dec.raw_json}
                self._save_cache()
            return dec
        raise ExecutorError("invalid_decision", "; ".join(errors))


# ---------------------------------------------------------------------------
# (c) Parameter-matrix translator: CommonRoad MPC params + Spec2MPC Program
# ---------------------------------------------------------------------------


def translate_to_driving_params(
    decision: LanguageMPCDecision,
    robot: RobotSpec,
    scene: Scene,
    *,
    attention_threshold: float = 0.5,
) -> dict[str, Any]:
    """Translate LanguageMPC decision + attention/weight matrix into CommonRoad/driving MPC parameters."""
    w = decision.mpc_weights
    g = decision.guidance_targets
    act = decision.high_level_action

    # Binary attention mask M_t per Eq. (7)
    attention_mask = {eid: (1 if val >= attention_threshold else 0) for eid, val in decision.attention_weights.items()}
    max_attn = max(decision.attention_weights.values(), default=0.0)
    n_attended = sum(attention_mask.values())

    max_speed_floor = float(robot.floors.get("max_speed_frac", 1.0))
    brake = _clamp(float(g["braking_guidance"]), 0.0, 1.0)
    if act == "stop_and_wait":
        brake = max(brake, 0.9)
    elif act == "emergency_avoid":
        brake = max(brake, 0.6)

    v_ref = _clamp(float(g["v_ref_frac"]) * (1.0 - 0.8 * brake), 0.0, max_speed_floor)
    if act == "stop_and_wait":
        v_ref = 0.0

    lane_offset = _clamp(float(g["lane_offset_m"]), -3.0, 3.0)
    if abs(lane_offset) < 1e-6:
        if act == "overtake_left":
            lane_offset = 1.5
        elif act == "overtake_right":
            lane_offset = -1.5

    # Diagonal weight matrix mapping (Eqs. 3-5)
    w_trk = float(w["w_tracking"])
    w_act = float(w["w_action"])
    w_smt = float(w["w_smooth"])
    w_saf = float(w["w_safety"])

    progress_scale = 0.2 if act == "stop_and_wait" else (0.6 if act in ("yield_and_follow", "slow_down") else 1.0)
    w_progress = round(w_trk * progress_scale * max(0.1, 1.0 - 0.5 * brake), 4)
    w_contour = round(w_trk * (0.7 if abs(lane_offset) > 0.25 else 1.1), 4)
    w_clearance = round(w_saf * (1.0 + 0.25 * min(n_attended, 4) + 0.5 * max_attn), 4)

    return {
        "w_progress": w_progress,
        "w_contour": w_contour,
        "w_clearance": w_clearance,
        "v_ref": round(v_ref, 4),
        "lane_offset": round(lane_offset, 4),
        "braking_guidance": round(brake, 4),
        "w_smooth": round(w_smt, 4),
        "w_action_bias": round(w_act, 4),
        "attention_mask": attention_mask,
        "weight_matrix": {
            "W_x": round(w_contour, 4),
            "W_v": round(w_progress, 4),
            "W_theta": round(w_contour * 0.8, 4),
            "W_s": round(w_act, 4),
            "W_g": round(w_smt, 4),
            "W_l": round(w_smt * 0.5, 4),
            "w_saf": round(w_clearance, 4),
        },
    }


def _pick_frame(robot: RobotSpec, prefer_ee: bool = False) -> str:
    if prefer_ee and "ee" in robot.frames:
        return "ee"
    if "base" in robot.frames:
        return "base"
    if "ee" in robot.frames:
        return "ee"
    return robot.frames[0]


def _pick_path(scene: Scene, preferred_id: str) -> str | None:
    paths = [e.id for e in scene.entities if e.kind == "path"]
    if preferred_id and preferred_id in paths:
        return preferred_id
    return paths[0] if paths else None


def _pick_target(scene: Scene, preferred_id: str, robot: RobotSpec) -> str | None:
    non_frames = [e for e in scene.entities if e.kind != "robot_frame"]
    ids = {e.id for e in non_frames}
    if preferred_id and preferred_id in ids:
        return preferred_id
    for kind in ("grasp", "region"):
        for e in non_frames:
            if e.kind == kind:
                return e.id
    for e in non_frames:
        if e.id.startswith(("goal", "target", "finish", "dock")):
            return e.id
    for e in non_frames:
        if e.kind == "object":
            return e.id
    return non_frames[0].id if non_frames else (robot.frames[0] if robot.frames else None)


def translate_to_program(
    decision: LanguageMPCDecision,
    robot: RobotSpec,
    scene: Scene,
    *,
    horizon_s: float = 15.0,
    attention_threshold: float = 0.5,
) -> Program:
    """Translate LanguageMPC decision + W + M_t into a validated Spec2MPC CostScript Program."""
    driving = translate_to_driving_params(decision, robot, scene, attention_threshold=attention_threshold)
    g = decision.guidance_targets
    w = decision.mpc_weights
    act = decision.high_level_action

    min_clr_floor = float(robot.floors.get("min_clearance_m", 0.02 if robot.family in ARM_LIKE else 0.2))
    max_speed_floor = float(robot.floors.get("max_speed_frac", 1.0))

    margin_m = _clamp(max(float(g["clearance_margin_m"]), min_clr_floor), 0.0, 1.0)
    v_ref_frac = _clamp(float(driving["v_ref"]), 0.05 if act != "stop_and_wait" else 0.0, max_speed_floor)

    w_progress = _clamp(float(driving["w_progress"]) * 2.0, 0.1, 100.0)
    w_contour = _clamp(float(driving["w_contour"]) * 2.0, 0.1, 100.0)
    w_clearance = _clamp(float(driving["w_clearance"]) * 10.0, 0.5, 100.0)
    w_smooth = _clamp(float(w["w_smooth"]) * 2.0, 0.05, 100.0)
    w_pose = _clamp(float(w["w_tracking"]) * 2.5, 0.1, 100.0)

    is_arm = robot.family == "arm" or (robot.family in ARM_LIKE and act == "grasp_and_move")
    nav_frame = _pick_frame(robot, prefer_ee=is_arm)
    path_id = _pick_path(scene, str(g.get("selected_path", "")))
    target_id = _pick_target(scene, str(g.get("target_entity", "")), robot)
    scene_ids = {e.id for e in scene.entities}

    # Attended obstacles from binary attention mask M_t
    attended_ids = [
        eid for eid, m in driving["attention_mask"].items()
        if m == 1 and eid in scene_ids and eid != target_id and eid != path_id
    ][:6]

    terms: list[Term] = []

    if is_arm:
        tgt = target_id or nav_frame
        if act == "grasp_and_move":
            terms.append(Term("approach_axis", [nav_frame, tgt, "-z"], {"dist_m": 0.08, "w": _clamp(w_pose, 0.1, 100.0)}))
        terms.append(Term("pose_to", [nav_frame, tgt], {"w": w_pose, "w_pos": w_pose, "w_rot": _clamp(0.5 * w_pose, 0.0, 100.0)}))
        if robot.family in ARM_LIKE and act == "grasp_and_move":
            terms.append(Term("gripper", ["open"], {"force_N": 20.0}))
        clr_body = nav_frame
        until = Term("dist_below", [nav_frame, tgt], {"d": 0.05}) if tgt in scene_ids and tgt != nav_frame else Term("timeout", [], {"t_s": _clamp(horizon_s, 1.0, 600.0)})
    else:
        clr_body = "robot"
        if path_id is not None:
            terms.append(
                Term(
                    "follow_path",
                    [nav_frame, path_id],
                    {
                        "w_progress": w_progress,
                        "w_contour": w_contour,
                        "w_lag": _clamp(0.5 * w_contour, 0.0, 100.0),
                        "v_ref_frac": v_ref_frac,
                    },
                )
            )
            if act in ("stop_and_wait", "emergency_avoid") and robot.family in (MOBILE | LEGGED | {"quadrotor"}):
                terms.append(Term("velocity_to", [nav_frame], {"vx_mps": 0.0, "vy_mps": 0.0, "w": _clamp(float(w["w_action"]) * 10.0, 0.5, 100.0)}))
            if act == "stop_and_wait":
                until = Term("timeout", [], {"t_s": 2.0})
            elif target_id is not None and target_id in scene_ids:
                until = Term("dist_below", [nav_frame, target_id], {"d": 1.0})
            else:
                until = Term("path_progress", [nav_frame, path_id], {"s_frac": 0.95, "tol_m": 1.0})
        elif target_id is not None and target_id in scene_ids:
            y_off = _clamp(float(driving["lane_offset"]), -2.0, 2.0)
            terms.append(Term("pose_to", [nav_frame, target_id], {"y_offset_m": y_off, "w": w_pose}))
            if act in ("stop_and_wait", "emergency_avoid") and robot.family in (MOBILE | LEGGED | {"quadrotor"}):
                terms.append(Term("velocity_to", [nav_frame], {"vx_mps": 0.0, "vy_mps": 0.0, "w": _clamp(float(w["w_action"]) * 10.0, 0.5, 100.0)}))
            until = Term("timeout", [], {"t_s": 2.0}) if act == "stop_and_wait" else Term("dist_below", [nav_frame, target_id], {"d": 0.5})
        else:
            if robot.family in (MOBILE | LEGGED | {"quadrotor"}):
                terms.append(Term("velocity_to", [nav_frame], {"vx_mps": 0.0, "w": 1.0}))
            else:
                terms.append(Term("pose_to", [nav_frame, nav_frame], {"w": 1.0}))
            until = Term("timeout", [], {"t_s": _clamp(horizon_s, 1.0, 600.0)})

    # Attention-allocated clearance terms
    if attended_ids:
        for eid in attended_ids:
            terms.append(Term("clearance", [clr_body, eid], {"margin_m": margin_m, "w": w_clearance}))
    else:
        terms.append(Term("clearance", [clr_body, "scene"], {"margin_m": margin_m, "w": _clamp(w_clearance * 0.5, 0.1, 100.0)}))

    if robot.family in LEGGED:
        terms.append(Term("gait", ["stand" if act == "stop_and_wait" else "walk"], {"freq_hz": 2.0, "w": 5.0}))
        terms.append(Term("balance", [], {"margin_m": 0.05, "w": 5.0}))

    terms.append(Term("limit", ["speed"], {"value": _clamp(v_ref_frac, 0.05, max_speed_floor)}))
    terms.append(Term("smooth", [], {"w": w_smooth}))

    stages = [Stage(terms=terms, until=until)]

    # Multi-stage grasp -> move when requested on ARM_LIKE
    if is_arm and act == "grasp_and_move" and robot.family in ARM_LIKE:
        move_terms = [
            Term("gripper", ["close"], {"force_N": 40.0}),
            Term("pose_to", [nav_frame, target_id or nav_frame], {"z_offset_m": 0.15, "w": w_pose}),
            Term("clearance", [nav_frame, "scene"], {"margin_m": margin_m, "w": w_clearance}),
            Term("limit", ["speed"], {"value": _clamp(v_ref_frac, 0.05, max_speed_floor)}),
            Term("smooth", [], {"w": w_smooth}),
        ]
        stages.append(Stage(terms=move_terms, until=Term("timeout", [], {"t_s": 3.0})))

    prog = Program(stages)
    errs = validate(prog, robot, scene)
    if errs:
        raise ExecutorError("invalid_program", f"translated LanguageMPC program failed validation: {errs}")
    return prog


# ---------------------------------------------------------------------------
# Baseline Adapter + 5-seed standardized episode output
# ---------------------------------------------------------------------------


def _kinematic_smoke_rollout(
    robot: RobotSpec,
    scene: Scene,
    driving_params: dict[str, Any],
    seed: int,
    max_s: float,
) -> dict[str, Any]:
    """Deterministic lightweight closed-loop kinematic rollout (no mujoco required) for offline smoke checks."""
    rng = np.random.default_rng(int(seed))
    ego_pos, _ = _ego_pose(robot, scene)
    ego_xy = ego_pos[:2].copy()

    # Determine target xy from path end or goal
    target_xy = ego_xy + np.array([5.0, 0.0])
    paths = [e for e in scene.entities if e.kind == "path" and e.points is not None and len(e.points)]
    goals = [e for e in scene.entities if e.kind == "region" or e.id.startswith(("goal", "target", "finish", "dock"))]
    if goals:
        target_xy = np.asarray(goals[0].pose[:2], dtype=np.float64)
    elif paths:
        target_xy = np.asarray(paths[0].points[-1, :2], dtype=np.float64)

    obstacles = [
        e for e in scene.entities
        if e.kind not in ("robot_frame", "path", "region", "grasp")
        and not e.id.startswith(("goal", "target", "finish", "dock"))
    ]

    v_max = float(robot.limits.get("speed_mps", robot.limits.get("v_max_mps", 5.0)))
    v_ref_mps = max(0.0, float(driving_params["v_ref"]) * v_max)
    lat_bias = float(driving_params["lane_offset"])
    dt = 0.1
    n_steps = max(1, int(round(min(max_s, 15.0) / dt)))
    min_clr = float("inf")
    collisions = 0
    reached = False

    for step in range(n_steps):
        vec = target_xy - ego_xy
        dist = float(np.linalg.norm(vec))
        if dist < 0.4:
            reached = True
            break
        dir_xy = vec / max(dist, 1e-6)
        perp = np.array([-dir_xy[1], dir_xy[0]])
        # Small seed-dependent localization jitter consistent with perception noise
        noise_std = float(robot.perception.get("loc_noise_std_m", robot.perception.get("pos_noise_m", 0.01)))
        jitter = rng.normal(0.0, min(noise_std, 0.02), size=2)
        step_dir = dir_xy + 0.15 * lat_bias * perp * math.exp(-0.05 * step)
        step_dir = step_dir / max(float(np.linalg.norm(step_dir)), 1e-6)
        speed = v_ref_mps if driving_params["braking_guidance"] < 0.85 else 0.0
        ego_xy = ego_xy + step_dir * speed * dt + jitter * 0.05
        for o in obstacles:
            obs_xy = np.asarray(o.pose[:2], dtype=np.float64)
            rad = float(np.max(o.extent[:2])) if o.extent is not None else 0.2
            clr = float(np.linalg.norm(ego_xy - obs_xy)) - rad
            min_clr = min(min_clr, clr)
            if clr < 0.0:
                collisions += 1

    final_dist = float(np.linalg.norm(target_xy - ego_xy))
    if final_dist < 0.4:
        reached = True
    min_clr_out = None if min_clr == float("inf") else round(float(min_clr), 4)
    success = bool(reached and collisions == 0)
    score = round(max(0.0, 1.0 - 0.1 * final_dist - 0.5 * collisions), 4) if not success else 1.0
    return {
        "success": success,
        "final_success": success,
        "score": float(score),
        "collisions": int(collisions),
        "min_clearance_m": min_clr_out,
    }


class LanguageMPCBaselineAdapter:
    """Executor + standardized evaluation adapter for LanguageMPC."""

    name: str = "language_mpc"

    def __init__(
        self,
        backend: str | Any = "mock",
        *,
        cfg_path: str | Path | None = None,
        client: Any = None,
        llm: Any = None,
        model: str | None = None,
        cache_path: str | Path | None = None,
        spend_ledger_path: str | Path | None = None,
        spend_cap_usd: float | None = None,
    ):
        self.cfg = load_config(cfg_path)
        b_cfg = self.cfg.get("backend", {})
        df_cfg = self.cfg.get("dual_frequency", {})
        self.attention_threshold = float(df_cfg.get("attention_threshold", 0.5))

        if isinstance(backend, str):
            bname = backend.lower()
            if bname == "openai":
                oc = b_cfg.get("openai", {})
                self.backend_obj: Any = OpenAIResponsesBackend(
                    client=client,
                    model=model or str(oc.get("model", "gpt-6.2")),
                    effort=str(oc.get("reasoning_effort", "medium")),
                    max_output_tokens=int(oc.get("max_output_tokens", 2048)),
                )
            elif bname in ("qwen_vllm", "qwen", "vllm"):
                qc = b_cfg.get("qwen_vllm", {})
                self.backend_obj = QwenVLLMBackend(
                    llm=llm,
                    client=client,
                    model_id=model or str(qc.get("model_id", "Qwen/Qwen3.8-27B")),
                    revision=qc.get("revision"),
                    base_url=qc.get("base_url"),
                    temperature=float(qc.get("temperature", 0.2)),
                    max_tokens=int(qc.get("max_tokens", 2048)),
                )
            elif bname == "mock":
                self.backend_obj = DeterministicMockBackend()
            else:
                raise ValueError(f"Unknown LanguageMPC backend: {backend!r}")
        else:
            self.backend_obj = backend

        self.variant = str(getattr(self.backend_obj, "model", getattr(self.backend_obj, "backend_name", "custom")))
        self.decision_maker = LanguageMPCDecisionMaker(
            self.backend_obj,
            cfg=self.cfg,
            cache_path=cache_path,
            spend_ledger_path=spend_ledger_path,
            spend_cap_usd=spend_cap_usd,
        )

    def decide(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        feedback: str | None = None,
        *,
        episode_id: str = "",
        style_hint: str | None = None,
        horizon_s: float = 15.0,
    ) -> tuple[LanguageMPCDecision, dict[str, Any], Program]:
        decision = self.decision_maker.decide(command, robot, scene, feedback, episode_id=episode_id, style_hint=style_hint)
        driving_params = translate_to_driving_params(
            decision, robot, scene, attention_threshold=self.attention_threshold
        )
        program = translate_to_program(
            decision, robot, scene, horizon_s=horizon_s, attention_threshold=self.attention_threshold
        )
        return decision, driving_params, program

    def act(self, command: str, robot: RobotSpec, scene: Scene, feedback: str | None = None) -> Program:
        _, _, program = self.decide(command, robot, scene, feedback)
        return program

    def run_episode(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        *,
        seed: int = 0,
        benchmark: str = "commonroad",
        episode_id: str | None = None,
        feedback: str | None = None,
        style_hint: str | None = None,
        sim_env: Any = None,
        max_s: float = 15.0,
    ) -> dict[str, Any]:
        """Execute one episode and return standardized episode dict."""
        validate_disjoint_seeds(PLAN_SEEDS, [seed])
        t0 = time.perf_counter()
        ep_id = episode_id or f"{benchmark}_{robot.name}_seed{seed}"

        decision, driving_params, program = self.decide(
            command, robot, scene, feedback, episode_id=ep_id, style_hint=style_hint, horizon_s=max_s
        )

        if sim_env is not None:
            ep = sim_env.run_program(program, max_s)
            status = str(getattr(ep, "status", "done"))
            trace = getattr(ep, "trace", {}) or {}
            contacts = trace.get("contacts", [])
            collisions = int(sum(1 for step in contacts if step)) if isinstance(contacts, (list, tuple)) else 0
            min_clr = float(np.min(trace["min_clearance_m"])) if "min_clearance_m" in trace else None
            success = status == "done" and collisions == 0
            rollout = {
                "success": success,
                "final_success": success,
                "score": 1.0 if success else 0.0,
                "collisions": collisions,
                "min_clearance_m": min_clr,
            }
        else:
            rollout = _kinematic_smoke_rollout(robot, scene, driving_params, seed=seed, max_s=max_s)

        wall_s = round(time.perf_counter() - t0, 6)
        n_attended = sum(driving_params["attention_mask"].values())
        n_total_obs = len(driving_params["attention_mask"])

        return {
            "baseline": "language_mpc",
            "variant": self.variant,
            "benchmark": benchmark,
            "episode_id": ep_id,
            "seed": int(seed),
            "success": bool(rollout["success"]),
            "final_success": rollout["final_success"],
            "score": float(rollout["score"]),
            "collisions": int(rollout["collisions"]),
            "min_clearance_m": rollout["min_clearance_m"],
            "wall_s": wall_s,
            "api_cost_usd": float(decision.api_cost_usd),
            "tokens_in": int(decision.tokens_in),
            "tokens_out": int(decision.tokens_out),
            "metadata": {
                "LLM backend": str(getattr(self.backend_obj, "backend_name", "custom")),
                "Model identifier": self.variant,
                "High-level maneuver": decision.high_level_action,
                "Weight regime": decision.mpc_weights["weight_regime"],
                "Reference speed fraction": float(driving_params["v_ref"]),
                "Progress cost weight": float(driving_params["w_progress"]),
                "Contouring cost weight": float(driving_params["w_contour"]),
                "Clearance cost weight": float(driving_params["w_clearance"]),
                "Smoothness cost weight": float(driving_params["w_smooth"]),
                "Action guidance weight": float(driving_params["w_action_bias"]),
                "Lane lateral offset (m)": float(driving_params["lane_offset"]),
                "Braking guidance": float(driving_params["braking_guidance"]),
                "Clearance margin (m)": float(decision.guidance_targets["clearance_margin_m"]),
                "Attended participant count": int(n_attended),
                "Total participant count": int(n_total_obs),
                "Cache hit": bool(decision.cached),
                "Evaluation seed": int(seed),
            },
        }

    def run_5seed(
        self,
        command: str,
        robot: RobotSpec,
        scene: Scene,
        *,
        seeds: Sequence[int] = EVAL_SEEDS,
        benchmark: str = "commonroad",
        episode_id_prefix: str | None = None,
        feedback: str | None = None,
        style_hint: str | None = None,
        sim_env: Any = None,
        max_s: float = 15.0,
    ) -> list[dict[str, Any]]:
        """Run standardized 5-seed evaluation across EVAL_SEEDS = (0, 1, 2, 3, 4)."""
        validate_disjoint_seeds(PLAN_SEEDS, seeds)
        results: list[dict[str, Any]] = []
        for s in seeds:
            ep_id = f"{episode_id_prefix}_seed{s}" if episode_id_prefix else None
            results.append(
                self.run_episode(
                    command,
                    robot,
                    scene,
                    seed=int(s),
                    benchmark=benchmark,
                    episode_id=ep_id,
                    feedback=feedback,
                    style_hint=style_hint,
                    sim_env=sim_env,
                    max_s=max_s,
                )
            )
        return results

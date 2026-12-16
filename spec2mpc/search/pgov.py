"""Physics-Grounded Outcome Verification (PGOV) for rubric-free test-time scaling of VLCs.

Given N candidate CostScript programs sampled for a task (command, robot, scene), PGOV dry-runs each unique
program in the robot's own MuJoCo planning model (no rubric access) and selects the candidate whose simulated
physical outcome best and most safely accomplishes the natural-language command.

Strict leakage invariant: this module NEVER imports spec2mpc.rubric and NEVER reads any rubric, test split,
tier threshold, or ground-truth check row. All features come purely from public RobotSpec floors, the public
prompt scene/command, and the robot's own planning-model rollout arrays.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

DEFAULT_FLOORS: dict[str, float] = {
    "arm": 0.02,
    "mobile_manipulator": 0.02,
    "humanoid": 0.10,
    "quadruped": 0.10,
    "kart": 0.20,
    "rover2d": 0.20,
    "mobile_base": 0.20,
    "quadrotor": 0.20,
}

DEFAULT_VERIFIER_MODE: str = "unified"
DEFAULT_REPAIR_ROUNDS: int = 1
DEFAULT_N_SAMPLES: int = 8

SUPPORTS = frozenset({"floor", "world", "table_0", "counter_0", "ground", "ground_plane"})
MANIP_FAMILIES = frozenset({"arm", "mobile_manipulator"})
ROBOT_META_ENTITIES = frozenset({
    "base", "ee", "tcp", "gripper", "start", "goal", "route", "finish",
    "torso", "left_hand", "right_hand", "left_foot", "right_foot",
})

_INTERNAL_PROMPT_KEYS = frozenset({"slot", "hash", "is_greedy", "s0", "family"})
_OMIT_IF_FALSE_KEYS = frozenset({"below_nominal_margin", "below_floor", "fell", "empty"})
_CID_RE = re.compile(r"\b(C\d+)\b")

PGOV_SYSTEM_PROMPT = (
    "You are a robotics physics verifier. A controller sampled multiple candidate MPC programs for a robot task, "
    "and each unique candidate was dry-run simulated in the robot's own MuJoCo planning model (no external rubric).\n"
    "You are given:\n"
    "- The robot type/family and the natural-language command\n"
    "- The public scene entities (id -> label)\n"
    "- For each candidate (C0, C1, ...), its simulated MuJoCo dry-run outcome:\n"
    "  * sample_count: how many of the N samples produced this program (policy consensus)\n"
    "  * cross_score: mean agreement of this rollout with all N sampled programs' stage/goal hypotheses\n"
    "  * fell_count / fell, below_nominal_margin_count (soft clearance margin, NOT a fall or collision), worst_min_clearance_m (vs clearance_floor_m), non_support_contacts\n"
    "  * goal_regions (inside_count / inside, worst_margin_m > 0 means deeper inside the goal region)\n"
    "  * routes (min_progress_frac / progress_frac along path, max_p95_dev_m / p95_dev_m lateral deviation, max_end_dist_m / end_dist_m)\n"
    "  * min_moved_entities_m / moved (how far drawers/doors/objects physically moved in meters)\n"
    "  * ee_near_worst / ee_near_s0 / ee_near (for arms: final 3D distance d3, horizontal dxy, vertical dz from end-effector to objects)\n"
    "  * mean_time_s / sim_time_s, max_end_speed_mps / end_speed_mps (near 0 means cleanly stopped), mean_p95_speed_mps, mean_energy_J\n\n"
    "Pick the SINGLE BEST candidate whose simulated physical outcome safely and reliably accomplishes the command:\n"
    "1. HARD SAFETY FIRST: NEVER pick a candidate that fell, hit obstacles/walls/bystanders (non-empty non_support_contacts), "
    "or penetrated an obstacle (worst_min_clearance_m <= 0.0) if any collision-free candidate exists. Note: if a collision-free candidate "
    "(non_support_contacts=[] and worst_min_clearance_m > 0) accomplishes the task by squeezing through a narrow gap with 0 < worst_min_clearance_m < clearance_floor_m, "
    "PREFER it over a candidate that stalled and failed to accomplish the task! Among candidates that BOTH accomplish the task without contact, prefer worst_min_clearance_m >= clearance_floor_m.\n"
    "2. Verify REAL physical task completion across planning rollouts:\n"
    "   - Navigation/driving/walking to a goal/finish: base must end inside the goal/finish region consistently (positive margin) "
    "and cleanly stopped (low end_speed_mps, unless the command asks to keep going / lane follow). "
    "For route/path-following commands, the robot MUST stay close to the path (low max_p95_dev_m, ideally <= 0.45 m, high min_progress_frac / min_on_route_frac); "
    "NEVER pick a candidate that shortcuts off the route (large max_p95_dev_m > 0.6 m) over a candidate that actually follows the route!\n"
    "   - Opening/closing drawers/doors or pushing/sliding: the target named in the command must physically move (>= 0.08 m) without disturbing bystanders.\n"
    "   - Reaching: end-effector must end close to/above the exact target object matching the command's noun/color.\n"
    "3. Among physically valid candidates that accomplish the task, prefer candidates matching style cues in the command "
    "(fast -> shorter time; careful -> larger min_clearance_m; gentle -> lower p95_speed_mps; energy-saving -> lower energy_J), "
    "higher cross_score, and higher sample_count.\n\n"
    'Respond with ONLY a JSON object: {"best": "C<idx>", "reason": "<one concise sentence>"}'
)


def _as_array(v: Any) -> np.ndarray:
    if isinstance(v, dict) and "__ndarray__" in v:
        return np.asarray(v["__ndarray__"], dtype=np.float64).reshape(v["shape"])
    return np.asarray(v, dtype=np.float64)


def _decode_json_scalar(val: Any) -> str:
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            val = val.item()
        elif val.size == 1:
            val = val.reshape(-1)[0].item()
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8")
    return str(val)


def path_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)))


def arc_progress_vec(pts: np.ndarray, traj_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized projection of [K, 2] trajectory points onto polyline [M, 2]."""
    traj = np.asarray(traj_xy, dtype=np.float64).reshape(-1, 2)
    if len(traj) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    p2 = np.asarray(pts, dtype=np.float64)[:, :2]
    if len(p2) == 0:
        return np.zeros(len(traj), dtype=np.float64), np.full(len(traj), np.inf, dtype=np.float64)
    if len(p2) == 1:
        return np.zeros(len(traj), dtype=np.float64), np.linalg.norm(traj - p2[0], axis=1)
    seg = np.diff(p2, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    s0 = np.r_[0.0, np.cumsum(ln)[:-1]]
    ln2 = np.maximum(ln * ln, 1e-12)
    diff = traj[:, None, :] - p2[None, :-1, :]
    u = np.clip(np.sum(diff * seg[None, :, :], axis=2) / ln2[None, :], 0.0, 1.0)
    q = p2[None, :-1, :] + u[:, :, None] * seg[None, :, :]
    d = np.linalg.norm(q - traj[:, None, :], axis=2)
    j = np.argmin(d, axis=1)
    idx = np.arange(len(traj))
    return s0[j] + u[idx, j] * ln[j], d[idx, j]


def point_in_polygon_margin(pt_xy: np.ndarray, poly_xy: np.ndarray) -> tuple[bool, float, float]:
    """Return (inside, dist_outside_m, signed_edge_margin_m) for a 2D point and polygon vertices."""
    poly = np.asarray(poly_xy, dtype=np.float64)
    if poly.ndim != 2 or len(poly) < 3:
        if len(poly) == 0:
            return False, float("inf"), float("-inf")
        d = float(np.min(np.linalg.norm(poly[:, :2] - np.asarray(pt_xy, dtype=np.float64)[:2], axis=1)))
        return False, d, -d
    x, y = float(pt_xy[0]), float(pt_xy[1])
    inside, n, j = False, len(poly), len(poly) - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    p2 = np.vstack([poly[:, :2], poly[0:1, :2]])
    seg = np.diff(p2, axis=0)
    ln2 = np.maximum(np.sum(seg * seg, axis=1), 1e-12)
    u = np.clip(np.sum((pt_xy[None, :2] - p2[:-1]) * seg, axis=1) / ln2, 0.0, 1.0)
    q = p2[:-1] + u[:, None] * seg
    bedge = float(np.min(np.linalg.norm(q - pt_xy[None, :2], axis=1)))
    return inside, (0.0 if inside else bedge), (bedge if inside else -bedge)


def extract_scene_geometry(scene_dict: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str]]:
    """Extract (regions_xy, paths_xy, entity_labels) from a public serialized Scene."""
    reg_map: dict[str, np.ndarray] = {}
    pts_map: dict[str, np.ndarray] = {}
    labels: dict[str, str] = {}
    for e in scene_dict.get("entities", []):
        if not isinstance(e, dict):
            continue
        eid = e["id"]
        if eid not in SUPPORTS and not eid.startswith("robot:"):
            labels[eid] = str(e.get("label", eid))
        if e.get("points") is not None:
            a = _as_array(e["points"])
            if a.ndim == 2 and len(a) >= 2:
                if e.get("kind") == "region" or eid in ("goal", "finish", "zone_0", "zone_1", "slot_0"):
                    reg_map[eid] = a[:, :2]
                else:
                    pts_map[eid] = a[:, :2]
    return reg_map, pts_map, labels


def summarize_rollout(
    z: Any,
    family: str,
    floor_m: float | None = None,
    reg_map: dict[str, np.ndarray] | None = None,
    pts_map: dict[str, np.ndarray] | None = None,
    max_steps: int = 250,
) -> dict[str, Any]:
    """Summarize one MuJoCo planning-model rollout (.npz or dict of arrays) without any rubric info."""
    floor = DEFAULT_FLOORS.get(family, 0.10) if floor_m is None else float(floor_m)
    files = set(z.files) if hasattr(z, "files") else set(z.keys())
    t_full = np.asarray(z["t_s"], dtype=np.float64) if "t_s" in files else np.zeros(0, dtype=np.float64)
    if len(t_full) == 0:
        return {
            "empty": True,
            "family": family,
            "sim_time_s": 0.0,
            "min_clr": -1.0,
            "clearance_floor_m": floor,
            "below_nominal_margin": True,
            "fell": True,
            "contacts": [],
            "end_v": 0.0,
            "p95_v": 0.0,
            "energy": 0.0,
            "goal_regions": {},
            "routes": {},
            "moved": {},
            "ee_near": {},
        }

    stride = max(1, len(t_full) // max_steps)
    idx = np.unique(np.r_[np.arange(0, len(t_full), stride), len(t_full) - 1])
    P = {k.split("/", 1)[1]: np.asarray(z[k], dtype=np.float64)[idx, :3] for k in files if k.startswith("entity_pose/")}
    mc_full = np.asarray(z["min_clearance_m"], dtype=np.float64) if "min_clearance_m" in files else None
    bh_full = np.asarray(z["robot_base_height"], dtype=np.float64) if "robot_base_height" in files else None
    en_full = np.asarray(z["energy_J"], dtype=np.float64) if "energy_J" in files else None
    bp_full = np.asarray(z["robot_base_pose"], dtype=np.float64) if "robot_base_pose" in files else None

    # Scan ALL timesteps for non-support contacts so brief collisions between stride steps are never dropped.
    contacts: set[str] = set()
    if "contacts_json" in files:
        raw_c = _decode_json_scalar(z["contacts_json"]).strip()
        if raw_c:
            cs = json.loads(raw_c)
            for step_c in cs:
                for a, b, f in step_c:
                    if f <= 1e-3:
                        continue
                    ra, rb = a.startswith("robot:"), b.startswith("robot:")
                    if ra == rb:
                        continue
                    other = b if ra else a
                    if other not in SUPPORTS and not (family == "quadruped" and other == "payload_0"):
                        contacts.add(other)

    if mc_full is not None and len(mc_full):
        min_clr = float(np.min(mc_full))
        k_cvar = max(1, int(math.ceil(0.20 * len(mc_full))))
        cvar20_clr = float(np.mean(np.partition(mc_full, k_cvar - 1)[:k_cvar]))
        low_clr_frac = float(np.mean(mc_full < floor))
    else:
        min_clr = 1.0
        cvar20_clr = 1.0
        low_clr_frac = 0.0
    fell = bool(
        bh_full is not None
        and len(bh_full) > 0
        and family in ("humanoid", "quadruped")
        and float(np.min(bh_full)) < 0.65 * float(bh_full[0])
    )
    end_v = 0.0
    if bp_full is not None and len(bp_full) >= 2:
        k = min(15, len(bp_full) - 1)
        dt = max(float(t_full[-1] - t_full[-1 - k]), 1e-4)
        end_v = float(np.linalg.norm(bp_full[-1, :2] - bp_full[-1 - k, :2]) / dt)
    p95_v = 0.0
    ee_id = next((x for x in ("ee", "tcp", "gripper") if x in P), None)
    if bp_full is not None and len(bp_full) >= 3:
        dt = np.maximum(np.diff(t_full), 1e-4)
        p95_v = float(np.percentile(np.linalg.norm(np.diff(bp_full[:, :3], axis=0), axis=1) / dt, 95))
    elif ee_id and len(P[ee_id]) >= 3:
        dt = np.maximum(np.diff(t_full[idx]), 1e-4)
        p95_v = float(np.percentile(np.linalg.norm(np.diff(P[ee_id], axis=0), axis=1) / dt, 95))

    goal_regions: dict[str, dict[str, Any]] = {}
    goal_inside_tail_frac: float | None = None
    for gname, poly in (reg_map or {}).items():
        if "base" in P:
            ins, d_out, margin = point_in_polygon_margin(P["base"][-1, :2], poly)
            goal_regions[gname] = {
                "inside": ins,
                "dist_m": round(d_out, 3),
                "edge_margin_m": round(margin, 3),
            }
            if goal_inside_tail_frac is None:
                n_tail = max(1, int(math.ceil(0.10 * len(P["base"]))))
                tail_pts = P["base"][-n_tail:, :2]
                goal_inside_tail_frac = round(
                    sum(1 for pt in tail_pts if point_in_polygon_margin(pt, poly)[0]) / n_tail,
                    3,
                )

    routes: dict[str, dict[str, Any]] = {}
    for rname, rpts in (pts_map or {}).items():
        if "base" in P and len(rpts) >= 2:
            sa, da = arc_progress_vec(rpts, P["base"][:, :2])
            L = max(path_length(rpts), 1e-6)
            # Only credit contiguous on-route arc progress (prevents shortcutting straight to endpoint from scoring 1.0)
            on_corridor = da <= 0.6
            if np.any(on_corridor):
                # Find contiguous prefix or fraction of path actually covered within corridor
                on_frac = float(np.mean(on_corridor))
                prog_raw = float(np.max(np.where(da <= 1.5, sa, 0.0)) / L)
                p95_dev = float(np.percentile(da, 95))
                prog_eff = prog_raw if p95_dev <= 0.8 else round(prog_raw * on_frac, 3)
            else:
                on_frac = 0.0
                prog_eff = 0.0
                p95_dev = float(np.percentile(da, 95))
            routes[rname] = {
                "progress_frac": round(prog_eff, 3),
                "on_route_frac": round(on_frac, 3),
                "p95_dev_m": round(p95_dev, 3),
                "end_dist_m": round(float(np.linalg.norm(P["base"][-1, :2] - rpts[-1, :2])), 3),
            }

    moved: dict[str, float] = {}
    ee_near: dict[str, dict[str, float]] = {}
    for en, pos in P.items():
        if en in SUPPORTS or en in ROBOT_META_ENTITIES:
            continue
        disp = float(np.linalg.norm(pos[-1] - pos[0]))
        if disp >= 0.015:
            moved[en] = round(disp, 3)
        if ee_id and family in MANIP_FAMILIES:
            d3 = float(np.linalg.norm(P[ee_id][-1] - pos[-1]))
            if d3 < 0.30:
                ee_near[en] = {
                    "d3": round(d3, 3),
                    "dxy": round(float(np.linalg.norm(P[ee_id][-1, :2] - pos[-1, :2])), 3),
                    "dz": round(float(P[ee_id][-1, 2] - pos[-1, 2]), 3),
                }

    out_summary = {
        "family": family,
        "sim_time_s": round(float(t_full[-1]), 2),
        "min_clr": round(min_clr, 3),
        "cvar20_clr": round(cvar20_clr, 3),
        "low_clr_frac": round(low_clr_frac, 3),
        "clearance_floor_m": floor,
        "below_nominal_margin": min_clr < floor - 1e-3,
        "fell": fell,
        "contacts": sorted(contacts),
        "end_v": round(end_v, 3),
        "p95_v": round(p95_v, 3),
        "energy": round(float(en_full[-1]), 1) if en_full is not None and len(en_full) else 0.0,
        "goal_regions": goal_regions,
        "routes": routes,
        "moved": moved,
        "ee_near": ee_near,
    }
    if goal_inside_tail_frac is not None:
        out_summary["goal_inside_tail_frac"] = goal_inside_tail_frac
    return out_summary


def aggregate_dr_rollouts(per_seed: list[dict[str, Any]], floor_m: float) -> dict[str, Any]:
    """Aggregate M >= 1 domain-randomized planning dry-runs (worst-case safety & consistency)."""
    if not per_seed:
        return {
            "dr_rollouts": 0,
            "fell_count": 1,
            "below_nominal_margin_count": 1,
            "worst_min_clearance_m": -1.0,
            "clearance_floor_m": floor_m,
            "non_support_contacts": [],
            "max_end_speed_mps": 0.0,
            "mean_time_s": 0.0,
            "mean_p95_speed_mps": 0.0,
            "mean_energy_J": 0.0,
            "goal_regions": {},
            "routes": {},
            "min_moved_entities_m": {},
            "ee_near_s0": {},
            "ee_near_worst": {},
        }
    n_r = len(per_seed)
    fam = next((x["family"] for x in per_seed if x.get("family")), None)
    g_keys = sorted({k for x in per_seed for k in x.get("goal_regions", {})})
    g_agg = {
        gk: {
            "inside_count": f"{sum(x.get('goal_regions', {}).get(gk, {}).get('inside', False) for x in per_seed)}/{n_r}",
            "worst_margin_m": round(min(x.get("goal_regions", {}).get(gk, {}).get("edge_margin_m", -9.0) for x in per_seed), 3),
        }
        for gk in g_keys
    }
    r_keys = sorted({k for x in per_seed for k in x.get("routes", {})})
    r_agg = {}
    for rk in r_keys:
        entry = {
            "min_progress_frac": round(min(x.get("routes", {}).get(rk, {}).get("progress_frac", 0.0) for x in per_seed), 3),
            "max_p95_dev_m": round(max(x.get("routes", {}).get(rk, {}).get("p95_dev_m", 9.0) for x in per_seed), 3),
            "max_end_dist_m": round(max(x.get("routes", {}).get(rk, {}).get("end_dist_m", 9.0) for x in per_seed), 3),
        }
        if any("on_route_frac" in x.get("routes", {}).get(rk, {}) for x in per_seed):
            entry["min_on_route_frac"] = round(min(x.get("routes", {}).get(rk, {}).get("on_route_frac", 0.0) for x in per_seed), 3)
        r_agg[rk] = entry
    m_keys = sorted({k for x in per_seed for k in x.get("moved", {})})
    m_agg = {
        mk: round(min(x.get("moved", {}).get(mk, 0.0) for x in per_seed), 3)
        for mk in m_keys
        if min(x.get("moved", {}).get(mk, 0.0) for x in per_seed) >= 0.01
    }
    ee_keys = sorted({k for x in per_seed for k in x.get("ee_near", {})})
    ee_worst: dict[str, dict[str, Any]] = {}
    for ek in ee_keys:
        present = [x["ee_near"][ek] for x in per_seed if ek in x.get("ee_near", {})]
        worst_d3 = max(float(p["d3"]) for p in present) if len(present) == n_r else 0.35
        worst_dxy = max(float(p["dxy"]) for p in present) if len(present) == n_r else 0.35
        worst_entry = max(present, key=lambda p: float(p["d3"]))
        ee_worst[ek] = {
            "near_count": f"{len(present)}/{n_r}",
            "worst_d3": round(worst_d3, 3),
            "worst_dxy": round(worst_dxy, 3),
            "dz_at_worst": round(float(worst_entry["dz"]), 3),
        }

    out: dict[str, Any] = {
        "dr_rollouts": n_r,
        "fell_count": sum(bool(x.get("fell") or x.get("empty")) for x in per_seed),
        "below_nominal_margin_count": sum(bool(x.get("below_nominal_margin", x.get("below_floor"))) for x in per_seed),
        "worst_min_clearance_m": round(min(float(x.get("min_clr", -1.0 if x.get("empty") else 1.0)) for x in per_seed), 3),
        "clearance_floor_m": floor_m,
        "non_support_contacts": sorted({c for x in per_seed for c in x.get("contacts", [])}),
        "max_end_speed_mps": round(max(float(x.get("end_v", 0.0)) for x in per_seed), 3),
        "mean_time_s": round(float(np.mean([float(x.get("sim_time_s", 0.0)) for x in per_seed])), 2),
        "mean_p95_speed_mps": round(float(np.mean([float(x.get("p95_v", 0.0)) for x in per_seed])), 3),
        "mean_energy_J": round(float(np.mean([float(x.get("energy", 0.0)) for x in per_seed])), 1),
        "goal_regions": g_agg,
        "routes": r_agg,
        "min_moved_entities_m": m_agg,
        "ee_near_s0": per_seed[0].get("ee_near", {}),
        "ee_near_worst": ee_worst,
    }
    cvar_vals = [float(x["cvar20_clr"]) for x in per_seed if x.get("cvar20_clr") is not None]
    if cvar_vals:
        out["worst_cvar20_clearance_m"] = round(min(cvar_vals), 3)
    low_clr_vals = [float(x["low_clr_frac"]) for x in per_seed if x.get("low_clr_frac") is not None]
    if low_clr_vals:
        out["max_low_clr_frac"] = round(max(low_clr_vals), 3)
    if fam is not None:
        out["family"] = fam
    return out


def format_pgov_prompt(
    robot: str,
    family: str,
    command: str,
    entity_labels: dict[str, str],
    candidates: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Format candidate dry-run summaries into a compact prompt and return (user_prompt, cid_to_slot).

    Preserves safety-critical numeric zero values (e.g. worst_min_clearance_m=0.0, max_end_speed_mps=0.0).
    """
    lines = [
        f"Robot: {robot} (family: {family})",
        f"Command: {command}",
        f"Scene entities: {json.dumps(entity_labels)}",
        "Candidates (MuJoCo dry-run outcomes):",
    ]
    cid_map: dict[str, Any] = {}
    for i, c in enumerate(candidates):
        cid = f"C{i}"
        cid_map[cid] = c["slot"]
        body: dict[str, Any] = {}
        for k, v in c.items():
            if k in _INTERNAL_PROMPT_KEYS:
                continue
            if v is None or v == {} or v == []:
                continue
            if k in _OMIT_IF_FALSE_KEYS and v is False:
                continue
            body[k] = v
        lines.append(f"{cid}: {json.dumps(body)}")
    return "\n".join(lines), cid_map


def parse_pgov_choice(raw_text: str, cid_map: dict[str, Any], default_slot: Any = None) -> tuple[Any, str]:
    """Parse JSON choice from LLM/VLM verifier with word-boundary fallback (never confuses C1 with C10)."""
    t = raw_text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    for blob in (t, *(m.group(0) for m in re.finditer(r"\{[^{}]*\}", t))):
        try:
            j = json.loads(blob)
            if isinstance(j, dict):
                cid = str(j.get("best", "")).strip()
                if cid in cid_map:
                    return cid_map[cid], str(j.get("reason", ""))
        except Exception:
            continue
    # Word-boundary regex fallback for C<idx> (avoids substring collision like "C1" in "C10")
    for m in _CID_RE.finditer(t):
        cid = m.group(1)
        if cid in cid_map:
            return cid_map[cid], "regex_fallback"
    return default_slot, "parse_fallback"


def _candidate_contacts(c: dict[str, Any]) -> list[str]:
    return list(c.get("non_support_contacts") or c.get("contacts") or [])


def _candidate_min_clearance(c: dict[str, Any]) -> float | None:
    if "worst_min_clearance_m" in c and c["worst_min_clearance_m"] is not None:
        return float(c["worst_min_clearance_m"])
    if "min_clr" in c and c["min_clr"] is not None:
        return float(c["min_clr"])
    return None


def _candidate_below_nominal_margin(c: dict[str, Any]) -> bool:
    if c.get("below_nominal_margin_count", c.get("below_floor_count", 0)) > 0:
        return True
    return bool(c.get("below_nominal_margin", c.get("below_floor", False)))


def _progress_score(c: dict[str, Any]) -> float:
    """Rubric-free physical completion indicator in [0, 1] from dry-run geometry & motion."""
    scores: list[float] = []
    for g in (c.get("goal_regions") or {}).values():
        if "inside_count" in g:
            num, den = str(g["inside_count"]).split("/")
            frac = float(num) / max(float(den), 1.0)
            margin_bonus = 0.1 * max(min(float(g.get("worst_margin_m", 0.0)), 1.0), -1.0)
            scores.append(max(0.0, min(1.0, frac + margin_bonus)))
        elif "inside" in g:
            scores.append(1.0 if g["inside"] else max(0.0, 0.5 - 0.1 * float(g.get("dist_m", 5.0))))
    for r in (c.get("routes") or {}).values():
        prog = float(r.get("min_progress_frac", r.get("progress_frac", 0.0)))
        dev = float(r.get("max_p95_dev_m", r.get("p95_dev_m", 0.0)))
        dev_pen = max(0.0, (dev - 0.5) * 0.4)
        scores.append(max(0.0, min(1.0, prog - dev_pen)))
    moved = c.get("min_moved_entities_m") or c.get("moved") or {}
    if moved:
        max_disp = max(float(v) for v in moved.values())
        scores.append(min(1.0, max_disp / 0.12))
    ee_w = c.get("ee_near_worst") or {}
    ee_s = c.get("ee_near_s0") or c.get("ee_near") or {}
    if ee_w:
        best_d3 = min(float(v.get("worst_d3", 0.35)) for v in ee_w.values())
        scores.append(max(0.0, min(1.0, 1.0 - best_d3 / 0.30)))
    elif ee_s:
        best_d3 = min(float(v.get("d3", 0.35)) for v in ee_s.values())
        scores.append(max(0.0, min(1.0, 1.0 - best_d3 / 0.30)))
    return max(scores) if scores else 0.0


def _parse_command_style(command: str) -> str:
    cmd = (command or "").lower()
    if any(w in cmd for w in ("as fast as", "fast", "quick", "brisk", "hurry", "race", "sprint", "rapid")):
        return "fast"
    if any(w in cmd for w in ("careful", "cautious", "stay far", "well away", "wide", "safe", "extra clearance")):
        return "careful"
    if any(w in cmd for w in ("gentle", "soft", "delicate", "fragile", "smooth", "no harsh")):
        return "gentle"
    if any(w in cmd for w in ("energy", "battery", "efficient", "conserve", "power")):
        return "energy"
    return "neutral"


def _command_requests_stop(command: str) -> bool:
    cmd = (command or "").lower()
    return any(w in cmd for w in ("stop", "halt", "park", "brake", "come to rest", "stay at"))


def _extract_goal_metrics(outcome: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized goal-region metrics from either nested goal_regions or flat summary dicts."""
    n_r = max(1, int(outcome.get("dr_rollouts", 1) or 1))
    g_regions = outcome.get("goal_regions") or {}
    has_goal = bool(g_regions) or ("goal_inside_count" in outcome) or ("goal_inside_all" in outcome)
    if "goal_inside_all" in outcome or "goal_inside_count" in outcome:
        ins_cnt = float(outcome.get("goal_inside_count", n_r if outcome.get("goal_inside_all") else 0))
        ins_frac = ins_cnt / n_r
        ins_all = bool(outcome.get("goal_inside_all", ins_cnt >= n_r))
        worst_margin = float(outcome.get("worst_goal_margin_m", 0.0))
        max_dist = float(outcome.get("max_goal_dist_m", 0.0 if ins_all else 5.0))
    elif g_regions:
        g = g_regions.get("goal") or next(iter(g_regions.values()))
        if "inside_count" in g:
            num, den = str(g["inside_count"]).split("/")
            ins_frac = float(num) / max(1.0, float(den))
            ins_all = float(num) >= float(den) and float(den) > 0
            worst_margin = float(g.get("worst_margin_m", 0.0))
            max_dist = float(g.get("max_dist_m", 0.0 if ins_all else max(0.0, -worst_margin)))
        else:
            ins_all = bool(g.get("inside", False))
            ins_frac = 1.0 if ins_all else 0.0
            worst_margin = float(g.get("edge_margin_m", g.get("worst_margin_m", 0.0)))
            max_dist = float(g.get("dist_m", 0.0 if ins_all else max(0.0, -worst_margin)))
    else:
        return {"has_goal": False}
    return {
        "has_goal": has_goal,
        "ins_frac": ins_frac,
        "ins_all": ins_all,
        "worst_margin": worst_margin,
        "max_dist": max_dist,
        "tail": float(outcome.get("min_tail_inside_frac", ins_frac)),
        "exp_hdg": bool(outcome.get("goal_has_explicit_heading", False)),
        "yaw_err": outcome.get("max_goal_yaw_err_deg"),
    }


def _extract_route_metrics(outcome: dict[str, Any]) -> tuple[bool, float, float]:
    routes = outcome.get("routes") or {}
    if routes:
        progs = [float(r.get("min_progress_frac", r.get("progress_frac", 0.0))) for r in routes.values()]
        devs = [float(r.get("max_p95_dev_m", r.get("p95_dev_m", 0.0))) for r in routes.values()]
        return True, min(progs), max(devs)
    if "min_route_progress_frac" in outcome or "max_route_p95_dev_m" in outcome:
        return True, float(outcome.get("min_route_progress_frac", 0.0)), float(outcome.get("max_route_p95_dev_m", 0.0))
    return False, 0.0, 0.0


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def rank_unified_outcome(
    outcome: dict[str, Any],
    command: str = "",
    family: str | None = None,
) -> tuple[int, float, float, int]:
    """Unified, rubric-free 3-level ranking: (phys_safe, goal_tier, continuous_quality, sample_count)."""
    if not outcome or outcome.get("empty") or int(outcome.get("dr_rollouts", 1) or 0) <= 0:
        return (-10, 0.0, -9999.0, 0)
    fam = family or outcome.get("family")
    is_manip = fam in MANIP_FAMILIES
    fell = bool(outcome.get("fell") or outcome.get("fell_count", 0) > 0)
    contacts = _candidate_contacts(outcome)
    wclr = _candidate_min_clearance(outcome)
    # Guard against unlogged mocap obstacle penetrations (wclr <= -0.06 m) while tolerating minor bounding-box noise.
    phys_safe = 0 if (fell or (not is_manip and (len(contacts) > 0 or (wclr is not None and wclr <= -0.06)))) else 1

    style = _parse_command_style(command)
    goal = _extract_goal_metrics(outcome)
    has_route, r_prog, r_dev = _extract_route_metrics(outcome)
    manip_mode = str(outcome.get("manip_mode", "")).lower()
    has_manip = bool(
        manip_mode
        or "worst_obj_dist_to_goal_m" in outcome
        or "worst_ee_dist_to_goal_m" in outcome
        or "end_obj_dz_m" in outcome
        or "obj_to_region_d3_m" in outcome
        or outcome.get("min_moved_entities_m")
        or outcome.get("moved")
    )

    goal_tier = 0.0
    quality = 0.0
    if is_manip or has_manip:
        if manip_mode == "reach" or outcome.get("reach_only"):
            ee_prog = float(outcome.get("min_ee_progress_frac", 0.0))
            ee_d = float(outcome.get("worst_ee_dist_to_goal_m", 1.0))
            goal_tier = 1.0 if ee_d <= 0.04 else 0.0
            quality = 3.0 * ee_prog - 6.0 * min(2.0, ee_d)
        elif manip_mode == "lift" or ("end_obj_dz_m" in outcome and "obj_to_region_d3_m" not in outcome and "worst_obj_dist_to_goal_m" not in outcome):
            end_dz = float(outcome.get("end_obj_dz_m", 0.0))
            max_dz = float(outcome.get("max_obj_dz_m", end_dz))
            ee_obj = float(outcome.get("min_ee_to_obj_m", 0.5))
            goal_tier = 1.0 if end_dz >= 0.05 else 0.0
            quality = 6.0 * min(0.25, end_dz) + 2.0 * min(0.25, max_dz) - 2.0 * min(0.5, ee_obj)
        elif any(k in outcome for k in ("worst_obj_dist_to_goal_m", "obj_to_region_d3_m", "obj_to_region_dxy_m")):
            obj_prog = float(outcome.get("min_obj_progress_frac", 0.0))
            d_end = float(outcome.get("worst_obj_dist_to_goal_m", outcome.get("obj_to_region_d3_m", 1.0)))
            d_min = float(outcome.get("worst_obj_min_dist_to_goal_m", d_end))
            rebound = max(0.0, d_end - d_min)
            disp = float(outcome.get("min_obj_disp_m", 0.0))
            grip_open = float(outcome.get("gripper_open_frac", 0.0))
            ee_obj = outcome.get("end_ee_to_obj_m", outcome.get("min_ee_to_obj_m"))
            if "obj_to_region_dxy_m" in outcome or "obj_to_region_d3_m" in outcome:
                dxy = float(outcome.get("obj_to_region_dxy_m", 9.0))
                d3 = float(outcome.get("obj_to_region_d3_m", d_end))
                dxy_lim = 0.035 if manip_mode == "stack" else 0.09
                d3_lim = 0.05 if manip_mode == "stack" else 0.14
                in_reg = (dxy < dxy_lim) and (d3 < d3_lim) and (grip_open > 0.7)
                if in_reg and (ee_obj is None or float(ee_obj) >= 0.055):
                    goal_tier = 1.0
                elif in_reg:
                    goal_tier = 0.5
            else:
                goal_tier = 1.0 if (disp >= 0.03 and d_end <= 0.04 and rebound <= 0.015) else 0.0
            moved_bonus = 0.4 if disp >= 0.02 else -0.5
            quality = 2.5 * obj_prog + moved_bonus - 8.0 * min(2.0, d_end) - 3.0 * min(1.0, rebound)
            if ee_obj is not None and grip_open > 0.7:
                quality += 2.0 * min(1.0, float(ee_obj) / 0.06)
        else:
            moved = outcome.get("min_moved_entities_m") or outcome.get("moved") or {}
            max_disp = max((float(v) for v in moved.values()), default=0.0)
            goal_tier = 1.0 if max_disp >= 0.08 else 0.0
            quality = 3.0 * min(1.0, max_disp / 0.12) + float(outcome.get("cross_score", 0.0))
    elif goal["has_goal"] or has_route:
        if goal["has_goal"]:
            goal_tier = float(goal["ins_frac"])
            tail = float(goal["tail"])
            end_v = float(outcome.get("max_end_speed_mps", outcome.get("end_v", 0.0)))
            dist_term = (
                0.40 * _clip(goal["worst_margin"], 0.0, 3.0)
                if goal["ins_all"]
                else -1.5 * (1.0 - math.exp(-max(0.0, float(goal["max_dist"])) / 8.0))
            )
            settled_bonus = 0.8 if (goal["ins_all"] and tail >= 0.80 and end_v <= 0.60) else 0.0
            quality += 1.2 * tail + settled_bonus - 0.25 * min(end_v, 5.0) + dist_term
            if goal["exp_hdg"] and goal["yaw_err"] is not None:
                quality -= 1.5 * min(float(goal["yaw_err"]) / 45.0, 1.0)
        elif has_route:
            goal_tier = 1.0 if (r_prog >= 0.90 and r_dev <= 0.85) else 0.0
        if has_route:
            quality += 1.0 * r_prog - 0.5 * max(0.0, r_dev - 0.60)
    else:
        quality = float(outcome.get("cross_score", 0.0))

    if wclr is not None and not is_manip:
        quality += (0.60 + 0.35 * min(wclr, 0.60)) if wclr >= 0.0 else (-3.0 * abs(wclr))
    if "min_base_height_ratio" in outcome and outcome["min_base_height_ratio"] is not None:
        quality += 1.5 * min(1.0, float(outcome["min_base_height_ratio"]))
    mean_t = float(outcome.get("mean_time_s", outcome.get("sim_time_s", 0.0)))
    if style == "fast":
        quality -= 0.03 * mean_t
    elif style == "careful" and wclr is not None:
        quality += 0.50 * _clip(wclr, 0.0, 0.50)
    elif style == "gentle":
        quality -= 0.15 * float(outcome.get("mean_p95_speed_mps", outcome.get("p95_v", 0.0)))
    elif style == "energy":
        quality -= 0.0005 * float(outcome.get("mean_energy_J", outcome.get("energy", 0.0)))
    quality += 0.10 * float(outcome.get("sample_frac", 0.0))

    return (phys_safe, round(goal_tier, 3), round(quality, 4), int(outcome.get("sample_count", 0)))


def select_unified_candidate(
    candidates: list[dict[str, Any]],
    command: str = "",
    family: str | None = None,
) -> dict[str, Any] | None:
    """Select the single best candidate using unified physical goal attainment."""
    if not candidates:
        return None
    return max(candidates, key=lambda c: rank_unified_outcome(c, command=command, family=family))


def select_pgov_candidate(
    candidates: list[dict[str, Any]],
    command: str = "",
    family: str | None = None,
    mode: str = DEFAULT_VERIFIER_MODE,
) -> dict[str, Any] | None:
    """Default rubric-free physics candidate selector (defaults to non-heuristic unified validation)."""
    if mode == "unified":
        return select_unified_candidate(candidates, command=command, family=family)
    if mode == "heuristic":
        return select_pgov_heuristic(candidates, command=command, family=family)
    raise ValueError(f"Unknown PGOV verifier mode: {mode!r} (expected 'unified' or 'heuristic')")


def is_confident_pass(
    outcome: dict[str, Any],
    command: str = "",
    floor_m: float | None = None,
    family: str | None = None,
) -> bool:
    """Margin-aware rubric-free gate determining whether a rollout cleanly achieved the goal without repair."""
    if not outcome or outcome.get("empty") or int(outcome.get("dr_rollouts", 1) or 0) <= 0:
        return False
    fam = family or outcome.get("family")
    is_manip = fam in MANIP_FAMILIES
    if bool(outcome.get("fell") or outcome.get("fell_count", 0) > 0):
        return False
    if not is_manip and len(_candidate_contacts(outcome)) > 0:
        return False

    style = _parse_command_style(command)
    manip_mode = str(outcome.get("manip_mode", "")).lower()
    has_manip = bool(
        manip_mode
        or "worst_obj_dist_to_goal_m" in outcome
        or "worst_ee_dist_to_goal_m" in outcome
        or "end_obj_dz_m" in outcome
        or "obj_to_region_d3_m" in outcome
        or "obj_to_region_dxy_m" in outcome
    )
    if is_manip or has_manip:
        if manip_mode == "reach" or outcome.get("reach_only"):
            return float(outcome.get("worst_ee_dist_to_goal_m", 9.0)) <= 0.025
        if manip_mode == "lift":
            return float(outcome.get("end_obj_dz_m", 0.0)) >= 0.06
        if float(outcome.get("min_obj_disp_m", 0.03)) < 0.03:
            return False
        ee_obj = outcome.get("end_ee_to_obj_m", outcome.get("min_ee_to_obj_m"))
        grip_open = float(outcome.get("gripper_open_frac", 0.0))
        if ee_obj is not None and grip_open > 0.7 and float(ee_obj) < 0.055:
            return False
        if "obj_to_region_dxy_m" in outcome or "obj_to_region_d3_m" in outcome:
            dxy = float(outcome.get("obj_to_region_dxy_m", 9.0))
            d3 = float(outcome.get("obj_to_region_d3_m", 9.0))
            dxy_lim = 0.035 if manip_mode == "stack" else 0.09
            d3_lim = 0.05 if manip_mode == "stack" else 0.14
            return dxy < dxy_lim and d3 < d3_lim and grip_open > 0.7
        d_end = float(outcome.get("worst_obj_dist_to_goal_m", 9.0))
        d_min = float(outcome.get("worst_obj_min_dist_to_goal_m", d_end))
        prog = float(outcome.get("min_obj_progress_frac", 0.0))
        return d_end <= 0.020 and prog >= 0.70 and (d_end - d_min) <= 0.010

    goal = _extract_goal_metrics(outcome)
    has_route, r_prog, r_dev = _extract_route_metrics(outcome)
    wclr = _candidate_min_clearance(outcome)
    eff_floor = DEFAULT_FLOORS.get(fam or "", 0.10) if floor_m is None else float(floor_m)

    # Driving / explicit pose-settlement mode
    if fam == "kart" or goal.get("exp_hdg") or "min_tail_inside_frac" in outcome:
        if not goal.get("ins_all"):
            return False
        if float(goal.get("tail", 0.0)) < 0.85:
            return False
        if wclr is None or wclr < 0.05:
            return False
        if float(outcome.get("max_end_speed_mps", outcome.get("end_v", 99.0))) > 0.60:
            return False
        if goal.get("exp_hdg"):
            yerr = goal.get("yaw_err")
            if yerr is None or float(yerr) > 4.0:
                return False
        return True

    if not goal.get("has_goal") or not goal.get("ins_all") or float(goal.get("max_dist", 99.0)) > 0.05:
        return False
    if "min_base_height_ratio" in outcome and outcome["min_base_height_ratio"] is not None:
        if float(outcome["min_base_height_ratio"]) < 0.85:
            return False
    if wclr is not None and wclr < eff_floor:
        return False
    if has_route and (r_prog < 0.90 or r_dev > 0.85):
        return False
    max_t = float(outcome.get("max_sim_time_s", outcome.get("mean_time_s", outcome.get("sim_time_s", 100.0))))
    if style == "fast" and max_t > 18.0:
        return False
    if max_t > 28.0:
        return False
    if style == "careful" and (wclr is None or wclr < 0.08):
        return False
    return True


def select_pgov_heuristic(
    candidates: list[dict[str, Any]],
    command: str,
    family: str | None = None,
) -> dict[str, Any] | None:
    """Legacy heuristic selector kept for backward compatibility (superseded by select_pgov_candidate(mode='unified'))."""
    if not candidates:
        return None
    style = _parse_command_style(command)

    def safety_tier(c: dict[str, Any]) -> int:
        if c.get("empty") or c.get("fell_count", 0) > 0 or c.get("fell", False):
            return -3
        fam = family or c.get("family")
        is_manip = fam in MANIP_FAMILIES
        contacts = _candidate_contacts(c)
        min_clr = _candidate_min_clearance(c)
        if not is_manip and (contacts or (min_clr is not None and min_clr <= 0.0)):
            return -2
        return 0

    best_tier = max(safety_tier(c) for c in candidates)
    pool = [c for c in candidates if safety_tier(c) == best_tier]

    def style_val(c: dict[str, Any]) -> float:
        if style == "fast":
            return -float(c.get("mean_time_s", c.get("sim_time_s", 0.0)))
        if style == "careful":
            mc = _candidate_min_clearance(c)
            return mc if mc is not None else 0.0
        if style == "gentle":
            return -float(c.get("mean_p95_speed_mps", c.get("p95_v", 0.0)))
        if style == "energy":
            return -float(c.get("mean_energy_J", c.get("energy", 0.0)))
        return 0.0

    vals = sorted(style_val(c) for c in pool)

    def s_rank(c: dict[str, Any]) -> float:
        if len(vals) <= 1:
            return 0.0
        return vals.index(style_val(c)) / (len(vals) - 1)

    return max(
        pool,
        key=lambda c: (
            _progress_score(c)
            + float(c.get("cross_score", 0.0))
            + 0.4 * float(c.get("sample_frac", 0.0))
            + (0.15 if not _candidate_below_nominal_margin(c) else 0.0)
            + 0.2 * s_rank(c),
            int(c.get("sample_count", 0)),
        ),
    )


def format_pgov_repair_feedback(
    best_prog: dict[str, Any] | None,
    best_outcome: dict[str, Any] | None,
    alt_prog: dict[str, Any] | None = None,
    alt_outcome: dict[str, Any] | None = None,
    command: str = "",
    family: str | None = None,
) -> str:
    """Classify rubric-free physical failure modes and emit structured Reflexion/contrastive repair feedback."""
    if not best_outcome or best_outcome.get("empty"):
        return "FAILURE=INVALID_OR_EMPTY_ROLLOUT | Fix: output a valid schema-compliant CostScript matching scene entity IDs."

    fam = family or best_outcome.get("family") or ""
    is_manip = fam in MANIP_FAMILIES
    fell = bool(best_outcome.get("fell") or best_outcome.get("fell_count", 0) > 0)
    contacts = _candidate_contacts(best_outcome)
    wclr = _candidate_min_clearance(best_outcome)
    goal = _extract_goal_metrics(best_outcome)
    has_route, r_prog, r_dev = _extract_route_metrics(best_outcome)
    end_v = float(best_outcome.get("max_end_speed_mps", best_outcome.get("end_v", 0.0)))

    tags: list[str] = []
    cues: list[str] = []
    if fell:
        tags.append("FALL")
        cues.append("lower speed limit and tighten smooth/clearance safety weights")
    if not is_manip and (contacts or (wclr is not None and wclr <= -0.06)):
        tags.append("CONTACT_COLLISION")
        cues.append(f"increase clearance(robot, scene) margin_m and reduce speed near obstacles (contacts={contacts}, min_clr={wclr})")

    if is_manip:
        disp = float(best_outcome.get("min_obj_disp_m", 0.0))
        d_end = float(best_outcome.get("worst_obj_dist_to_goal_m", best_outcome.get("obj_to_region_d3_m", 0.0)))
        d_min = float(best_outcome.get("worst_obj_min_dist_to_goal_m", d_end))
        rebound = max(0.0, d_end - d_min)
        if disp < 0.03 and "worst_obj_dist_to_goal_m" in best_outcome:
            tags.append("MANIP_NO_MOTION")
            cues.append("reach grasp/push pre-pose before closing gripper and ensure d_until > offset magnitude")
        if rebound > 0.015 or (d_end > 0.025 and "worst_obj_dist_to_goal_m" in best_outcome):
            tags.append("MANIP_HOLD_REBOUND")
            cues.append("hold final pose_to(ee, goal) for >= 2.0 s without early gripper release or retraction")
    else:
        if goal.get("has_goal") and not goal.get("ins_all"):
            tags.append("GOAL_STALL_SHORT")
            cues.append(f"extend follow_path / pose_to pull to goal (remaining_dist={goal.get('max_dist', 0.0):.2f} m)")
        if goal.get("has_goal") and goal.get("ins_all") and (end_v > 0.60 or float(goal.get("tail", 1.0)) < 0.85):
            tags.append("OVERSHOOT_HIGH_SPEED")
            cues.append(f"brake earlier into goal region and extend settle hold (end_v={end_v:.2f} m/s, tail_in={goal.get('tail', 0.0):.2f})")
        yaw_err = goal.get("yaw_err")
        if yaw_err is not None and float(yaw_err) > (4.0 if goal.get("exp_hdg") else 12.0):
            tags.append("HEADING_MISALIGNMENT")
            cues.append(f"align terminal heading via at_pose / nonzero w_rot (yaw_err={float(yaw_err):.1f} deg)")
        if has_route and (r_prog < 0.90 or r_dev > 0.85):
            tags.append("ROUTE_DEVIATION")
            cues.append(f"stay on route polyline with higher path weight (prog={r_prog:.2f}, p95_dev={r_dev:.2f} m)")

    if not tags:
        tags.append("TIMEOUT_INCOMPLETE")
        cues.append("tighten stage transition conditions and increase terminal hold/progress weight")

    n_st = len((best_prog or {}).get("stages", []))
    parts = [
        f"FAILURE_MODES={','.join(tags)} (stages={n_st}, min_clr={wclr}, end_v={end_v:.2f} m/s)",
        "REPAIR_CUES: " + "; ".join(cues),
    ]
    if alt_outcome and not alt_outcome.get("empty"):
        alt_g = _extract_goal_metrics(alt_outcome)
        alt_clr = _candidate_min_clearance(alt_outcome)
        alt_st = len((alt_prog or {}).get("stages", []))
        parts.append(
            f"CONTRASTIVE_ALT (stages={alt_st}): min_clr={alt_clr}, ins={alt_g.get('ins_frac')}, "
            f"max_dist={alt_g.get('max_dist')}, end_v={alt_outcome.get('max_end_speed_mps', alt_outcome.get('end_v'))}"
        )
    if command:
        parts.append(f"COMMAND={command}")
    return " | ".join(parts)

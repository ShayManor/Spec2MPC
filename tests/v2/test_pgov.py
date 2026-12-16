"""Unit tests for spec2mpc.search.pgov (rubric-free Physics-Grounded Outcome Verification)."""
from __future__ import annotations

import ast
import inspect
import json
import numpy as np

from spec2mpc.search import pgov
from spec2mpc.search.pgov import (
    aggregate_dr_rollouts,
    arc_progress_vec,
    format_pgov_prompt,
    parse_pgov_choice,
    point_in_polygon_margin,
    select_pgov_heuristic,
    summarize_rollout,
)


def _dummy_trace(
    *,
    K: int = 50,
    min_clr: float = 0.25,
    fell: bool = False,
    contacts: list | None = None,
    end_xy: tuple[float, float] = (5.0, 0.0),
    drawer_disp: float = 0.0,
    t_end: float = 4.0,
    contacts_as_bytes: bool = False,
) -> dict:
    t = np.linspace(0.0, t_end, K)
    base = np.zeros((K, 7))
    base[:, 0] = np.linspace(0.0, end_xy[0], K)
    base[:, 1] = np.linspace(0.0, end_xy[1], K)
    base[:, 2] = np.linspace(1.0, 0.3 if fell else 0.98, K)
    base[:, 3] = 1.0
    drawer = np.zeros((K, 7))
    drawer[:, 0] = np.linspace(0.5, 0.5 + drawer_disp, K)
    drawer[:, 3] = 1.0
    c_str = json.dumps(contacts if contacts is not None else [[] for _ in range(K)])
    return {
        "t_s": t,
        "min_clearance_m": np.full(K, min_clr),
        "robot_base_height": base[:, 2],
        "robot_base_pose": base,
        "energy_J": np.linspace(0.0, 42.0, K),
        "entity_pose/base": base,
        "entity_pose/drawer_0": drawer,
        "contacts_json": np.asarray(c_str.encode("utf-8")) if contacts_as_bytes else c_str,
    }


def test_strict_rubric_free_leakage_invariant():
    """Verify pgov.py NEVER imports spec2mpc.rubric anywhere in its AST."""
    tree = ast.parse(inspect.getsource(pgov))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "rubric" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "rubric" not in (node.module or "")


def test_point_in_polygon_and_arc_progress():
    sq = np.array([[4.0, -1.0], [6.0, -1.0], [6.0, 1.0], [4.0, 1.0]])
    ins, dist, margin = point_in_polygon_margin(np.array([5.0, 0.0]), sq)
    assert ins is True and dist == 0.0 and abs(margin - 1.0) < 1e-6
    ins2, dist2, margin2 = point_in_polygon_margin(np.array([2.0, 0.0]), sq)
    assert ins2 is False and abs(dist2 - 2.0) < 1e-6 and margin2 < 0.0
    # Degenerate polygon (<3 vertices) should not crash
    ins3, dist3, margin3 = point_in_polygon_margin(np.array([0.0, 0.0]), np.array([[3.0, 4.0]]))
    assert ins3 is False and abs(dist3 - 5.0) < 1e-6 and abs(margin3 + 5.0) < 1e-6

    route = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    s, d = arc_progress_vec(route, np.array([[0.0, 0.0], [5.0, 0.5], [10.0, 0.0]]))
    assert np.allclose(s, [0.0, 5.0, 10.0]) and np.allclose(d, [0.0, 0.5, 0.0])
    # Empty / single-point edge cases
    s_e, d_e = arc_progress_vec(route, np.zeros((0, 2)))
    assert len(s_e) == 0 and len(d_e) == 0
    s_1, d_1 = arc_progress_vec(np.array([[1.0, 2.0]]), np.array([[1.0, 5.0]]))
    assert np.allclose(s_1, [0.0]) and np.allclose(d_1, [3.0])


def test_summarize_detects_fall_floor_contacts_without_stride_drop():
    sq = np.array([[4.0, -1.0], [6.0, -1.0], [6.0, 1.0], [4.0, 1.0]])
    ok = summarize_rollout(_dummy_trace(min_clr=0.25, fell=False), "humanoid", floor_m=0.10, reg_map={"goal": sq})
    assert not ok["fell"] and not ok["below_nominal_margin"] and ok["goal_regions"]["goal"]["inside"]
    assert ok["family"] == "humanoid"

    # Single-step collision at an off-stride index (step 1 of 1000, stride=4) MUST still be detected!
    contacts_1000 = [[] for _ in range(1000)]
    contacts_1000[1] = [["robot:base", "obs_7", 25.0]]
    brief_hit = summarize_rollout(
        _dummy_trace(K=1000, min_clr=0.05, contacts=contacts_1000, contacts_as_bytes=True),
        "rover2d",
        floor_m=0.20,
        reg_map={"goal": sq},
    )
    assert "obs_7" in brief_hit["contacts"]

    # Short trace (< 15 steps) moving fast must NOT report end_v == 0.0
    short = summarize_rollout(_dummy_trace(K=5, end_xy=(4.0, 0.0), t_end=1.0), "rover2d", floor_m=0.20)
    assert short["end_v"] > 3.5

    # Empty trace edge case has complete schema
    emp = summarize_rollout({"t_s": np.array([])}, "rover2d", floor_m=0.20)
    assert emp["empty"] and emp["fell"] and emp["below_nominal_margin"]
    assert emp["clearance_floor_m"] == 0.20 and emp["family"] == "rover2d" and emp["goal_regions"] == {}


def test_aggregate_dr_rollouts_worst_case_and_ee_near():
    s0 = summarize_rollout(_dummy_trace(min_clr=0.30, fell=False), "arm", floor_m=0.02)
    s0["ee_near"] = {"mug_0": {"d3": 0.04, "dxy": 0.02, "dz": 0.03}}
    s1 = summarize_rollout(_dummy_trace(min_clr=0.01, fell=False), "arm", floor_m=0.02)
    s1["ee_near"] = {"mug_0": {"d3": 0.18, "dxy": 0.12, "dz": 0.13}}
    agg = aggregate_dr_rollouts([s0, s1], floor_m=0.02)
    assert agg["dr_rollouts"] == 2 and agg["below_nominal_margin_count"] == 1
    assert agg["worst_min_clearance_m"] == 0.01
    assert agg["family"] == "arm"
    assert agg["ee_near_worst"]["mug_0"]["near_count"] == "2/2"
    assert agg["ee_near_worst"]["mug_0"]["worst_d3"] == 0.18

    # Empty rollout list edge case
    agg_empty = aggregate_dr_rollouts([], floor_m=0.10)
    assert agg_empty["dr_rollouts"] == 0 and agg_empty["fell_count"] == 1 and agg_empty["clearance_floor_m"] == 0.10


def test_prompt_preserves_safety_critical_zeroes_and_parse_no_prefix_collision():
    cands = [
        {"slot": i, "worst_min_clearance_m": 0.0 if i == 0 else 0.15, "max_end_speed_mps": 0.0, "sample_count": 1}
        for i in range(12)
    ]
    prompt, cmap = format_pgov_prompt("rover2d", "rover2d", "go to goal", {"goal": "goal"}, cands)
    # Must preserve worst_min_clearance_m: 0.0 and max_end_speed_mps: 0.0!
    c0_line = [ln for ln in prompt.splitlines() if ln.startswith("C0:")][0]
    c0_obj = json.loads(c0_line.split("C0: ", 1)[1])
    assert "worst_min_clearance_m" in c0_obj and c0_obj["worst_min_clearance_m"] == 0.0
    assert "max_end_speed_mps" in c0_obj and c0_obj["max_end_speed_mps"] == 0.0

    # Parse C10 without colliding with C1!
    slot10, mode = parse_pgov_choice("After inspecting all rollouts, the best candidate is C10.", cmap, default_slot=0)
    assert slot10 == 10 and mode == "regex_fallback"
    # Embedded JSON inside prose
    slot11, reason = parse_pgov_choice('Here is my answer: {"best": "C11", "reason": "clean"}', cmap, default_slot=0)
    assert slot11 == 11 and reason == "clean"
    # Malformed fallback
    slot_fb, _ = parse_pgov_choice("not json at all", cmap, default_slot=0)
    assert slot_fb == 0


def test_heuristic_hard_safety_penetration_and_narrow_gap_completion():
    # 1. Non-falling beats falling
    cands_fall = [
        {"slot": 0, "fell_count": 1, "cross_score": 0.99, "sample_count": 10, "sample_frac": 0.8},
        {"slot": 1, "fell_count": 0, "below_nominal_margin_count": 0, "cross_score": 0.70, "sample_count": 2, "sample_frac": 0.2, "mean_time_s": 5.0},
    ]
    assert select_pgov_heuristic(cands_fall, "walk to the goal quickly")["slot"] == 1

    # 2. Collision-free goal-reaching through narrow gap (0 < min_clr < floor) MUST beat stalled candidate (min_clr > floor)
    cands_gap = [
        {
            "slot": 0,
            "family": "rover2d",
            "fell_count": 0,
            "worst_min_clearance_m": 0.35,
            "below_nominal_margin_count": 0,
            "non_support_contacts": [],
            "goal_regions": {"goal": {"inside_count": "0/1", "worst_margin_m": -4.0}},
            "routes": {"route": {"min_progress_frac": 0.05}},
            "sample_count": 3,
            "sample_frac": 0.5,
        },
        {
            "slot": 1,
            "family": "rover2d",
            "fell_count": 0,
            "worst_min_clearance_m": 0.08,
            "below_nominal_margin_count": 1,
            "non_support_contacts": [],
            "goal_regions": {"goal": {"inside_count": "1/1", "worst_margin_m": 0.3}},
            "routes": {"route": {"min_progress_frac": 0.98}},
            "sample_count": 1,
            "sample_frac": 0.16,
        },
    ]
    assert select_pgov_heuristic(cands_gap, "navigate to the goal")["slot"] == 1

    # 3. Penetration (worst_min_clearance_m <= 0.0) or contacts (including summarize_rollout 'contacts' key) MUST be rejected
    cands_pen = [
        {"slot": 0, "family": "rover2d", "min_clr": 0.0, "contacts": [], "goal_regions": {"goal": {"inside": True, "dist_m": 0.0}}},
        {"slot": 1, "family": "rover2d", "min_clr": 0.12, "contacts": ["obs_1"], "goal_regions": {"goal": {"inside": True, "dist_m": 0.0}}},
        {"slot": 2, "family": "rover2d", "min_clr": 0.12, "contacts": [], "goal_regions": {"goal": {"inside": False, "dist_m": 1.0}}},
    ]
    assert select_pgov_heuristic(cands_pen, "go to goal")["slot"] == 2

    # 4. Arm manipulation allows object contact
    cands_arm = [
        {"slot": 0, "family": "arm", "min_clr": 0.0, "contacts": ["drawer_0"], "moved": {"drawer_0": 0.15}},
        {"slot": 1, "family": "arm", "min_clr": 0.05, "contacts": [], "moved": {}},
    ]
    assert select_pgov_heuristic(cands_arm, "open the drawer")["slot"] == 0


def test_route_shortcutting_penalized_in_summary_and_heuristic():
    # Curved route going (0,0) -> (5,4) -> (10,0), while shortcutting robot goes straight (0,0) -> (10,0)
    curved_route = np.array([[0.0, 0.0], [5.0, 4.0], [10.0, 0.0]])
    shortcut_tr = _dummy_trace(end_xy=(10.0, 0.0))
    summ = summarize_rollout(shortcut_tr, "humanoid", floor_m=0.10, pts_map={"route": curved_route})
    assert summ["routes"]["route"]["p95_dev_m"] > 2.0
    assert summ["routes"]["route"]["progress_frac"] < 0.6

    # Heuristic must prefer the candidate that stays on the route over the shortcutting one
    cands = [
        {"slot": 0, "family": "humanoid", "fell_count": 0, "routes": {"route": {"min_progress_frac": 1.0, "max_p95_dev_m": 3.5}}},
        {"slot": 1, "family": "humanoid", "fell_count": 0, "routes": {"route": {"min_progress_frac": 0.96, "max_p95_dev_m": 0.2}}},
    ]
    assert select_pgov_heuristic(cands, "follow the route to its end")["slot"] == 1


def test_unified_verifier_commonroad_zero_contact_dip_and_non_stopping_goal():
    from spec2mpc.search.pgov import is_confident_pass, rank_unified_outcome, select_unified_candidate

    # 1. Contact-free goal reach with -0.057m planning-seed bounding-box noise MUST beat a 16.2m miss!
    c_noisy_pass = {
        "slot": "pass",
        "family": "kart",
        "dr_rollouts": 2,
        "non_support_contacts": [],
        "worst_min_clearance_m": -0.057,
        "goal_inside_count": 2,
        "goal_inside_all": True,
        "worst_goal_margin_m": 1.584,
        "max_goal_dist_m": 0.0,
        "min_tail_inside_frac": 1.0,
        "min_route_progress_frac": 0.99,
        "goal_has_explicit_heading": False,
        "max_end_speed_mps": 4.2,
    }
    c_bad_miss = {
        "slot": "miss",
        "family": "kart",
        "dr_rollouts": 2,
        "non_support_contacts": [],
        "worst_min_clearance_m": 0.360,
        "goal_inside_count": 1,
        "goal_inside_all": False,
        "worst_goal_margin_m": -16.21,
        "max_goal_dist_m": 16.21,
        "min_tail_inside_frac": 0.4,
        "min_route_progress_frac": 0.7,
        "goal_has_explicit_heading": False,
        "max_end_speed_mps": 9.4,
    }
    assert select_unified_candidate([c_bad_miss, c_noisy_pass], "drive to the goal")["slot"] == "pass"

    # 2. High-speed moving highway goal MUST NOT trigger greedy early-exit without settling (<= 0.60 m/s)
    c_moving_goal = dict(c_noisy_pass, worst_min_clearance_m=0.12, max_end_speed_mps=4.5)
    assert is_confident_pass(c_moving_goal, "merge into the target lane", family="kart") is False
    c_settled_goal = dict(c_moving_goal, max_end_speed_mps=0.35)
    assert is_confident_pass(c_settled_goal, "merge into the target lane", family="kart") is True
    c_explicit_pose = dict(c_moving_goal, goal_has_explicit_heading=True, max_goal_yaw_err_deg=2.0)
    assert is_confident_pass(c_explicit_pose, "park at the goal", family="kart") is False

    # 3. Actual physical contact or deep unlogged penetration (wclr <= -0.06 m) MUST lose to mild noise / clean pass
    c_coll = dict(c_settled_goal, slot="coll", non_support_contacts=["car_321"])
    assert rank_unified_outcome(c_noisy_pass, "drive") > rank_unified_outcome(c_coll, "drive")
    c_deep_pen = dict(c_settled_goal, slot="deep_pen", non_support_contacts=[], worst_min_clearance_m=-0.25)
    c_mild_pos = dict(c_settled_goal, slot="mild_pos", worst_min_clearance_m=0.02)
    assert rank_unified_outcome(c_mild_pos, "drive") > rank_unified_outcome(c_deep_pen, "drive")

    # 4. Partial goal reach (ins=1/2, max_dist=23m) MUST beat ins=0/2 (max_dist=20m), even with 45 deg heading error vs 4.8 deg
    c_ins1 = dict(c_bad_miss, slot="ins1", goal_inside_count=1, goal_inside_all=False, max_goal_dist_m=23.0, worst_goal_margin_m=-23.0, goal_has_explicit_heading=True, max_goal_yaw_err_deg=45.0)
    c_ins0 = dict(c_bad_miss, slot="ins0", goal_inside_count=0, goal_inside_all=False, max_goal_dist_m=20.0, worst_goal_margin_m=-20.0, goal_has_explicit_heading=True, max_goal_yaw_err_deg=4.8)
    assert rank_unified_outcome(c_ins1, "drive") > rank_unified_outcome(c_ins0, "drive")


def test_unified_verifier_ur5e_retraction_and_barn_metaworld_gates():
    from spec2mpc.search.pgov import is_confident_pass, select_unified_candidate

    # UR5e: retracted release MUST beat hovering placement even if hovering is slightly closer to bin center
    c_hover = {
        "slot": "hover",
        "family": "arm",
        "manip_mode": "place",
        "dr_rollouts": 2,
        "obj_to_region_dxy_m": 0.015,
        "obj_to_region_d3_m": 0.020,
        "min_obj_progress_frac": 0.96,
        "min_obj_disp_m": 0.35,
        "gripper_open_frac": 1.0,
        "end_ee_to_obj_m": 0.016,
    }
    c_retracted = {
        "slot": "retracted",
        "family": "arm",
        "manip_mode": "place",
        "dr_rollouts": 2,
        "obj_to_region_dxy_m": 0.024,
        "obj_to_region_d3_m": 0.032,
        "min_obj_progress_frac": 0.94,
        "min_obj_disp_m": 0.35,
        "gripper_open_frac": 1.0,
        "end_ee_to_obj_m": 0.140,
    }
    assert is_confident_pass(c_hover, "place the can in the bin", family="arm") is False
    assert is_confident_pass(c_retracted, "place the can in the bin", family="arm") is True
    assert select_unified_candidate([c_hover, c_retracted], "place the can in the bin", family="arm")["slot"] == "retracted"

    # ICRA BARN: 41.8s crawl on planning seeds MUST NOT trigger confident early-exit
    barn_crawl = {
        "family": "rover2d",
        "dr_rollouts": 2,
        "non_support_contacts": [],
        "worst_min_clearance_m": 0.148,
        "goal_regions": {"goal": {"inside_count": "2/2", "worst_margin_m": 0.05}},
        "routes": {"route": {"min_progress_frac": 0.95, "max_p95_dev_m": 0.25}},
        "max_sim_time_s": 41.85,
    }
    assert is_confident_pass(barn_crawl, "navigate carefully to the goal", floor_m=0.04, family="rover2d") is False
    barn_clean = dict(barn_crawl, max_sim_time_s=13.5)
    assert is_confident_pass(barn_clean, "navigate to the goal", floor_m=0.04, family="rover2d") is True

    # Meta-World: 0.035m rebound MUST NOT trigger confident early-exit
    mw_rebound = {
        "family": "arm",
        "manip_mode": "place",
        "dr_rollouts": 2,
        "min_obj_disp_m": 0.09,
        "worst_obj_dist_to_goal_m": 0.035,
        "worst_obj_min_dist_to_goal_m": 0.005,
        "min_obj_progress_frac": 0.80,
    }
    assert is_confident_pass(mw_rebound, "open the drawer", family="arm") is False


def test_default_r1_and_unified_verifier_config():
    from pathlib import Path
    import pytest
    import yaml

    from spec2mpc.search import pgov

    assert pgov.DEFAULT_VERIFIER_MODE == "unified"
    assert pgov.DEFAULT_REPAIR_ROUNDS == 1
    assert pgov.DEFAULT_N_SAMPLES == 8

    c_heur_only = {
        "slot": "close_miss",
        "family": "kart",
        "dr_rollouts": 2,
        "non_support_contacts": [],
        "worst_min_clearance_m": 0.40,
        "goal_inside_count": 0,
        "goal_inside_all": False,
        "worst_goal_margin_m": -12.0,
        "max_goal_dist_m": 12.0,
        "min_tail_inside_frac": 0.0,
    }
    c_unified_win = {
        "slot": "reached_goal",
        "family": "kart",
        "dr_rollouts": 2,
        "non_support_contacts": [],
        "worst_min_clearance_m": -0.02,
        "goal_inside_count": 2,
        "goal_inside_all": True,
        "worst_goal_margin_m": 1.2,
        "max_goal_dist_m": 0.0,
        "min_tail_inside_frac": 1.0,
    }
    assert pgov.select_pgov_candidate([c_heur_only, c_unified_win], "drive to the goal", family="kart")["slot"] == "reached_goal"
    with pytest.raises(ValueError):
        pgov.select_pgov_candidate([c_unified_win], "drive to the goal", mode="invalid")

    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "v2" / "executor.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    ver = cfg["verification"]
    assert ver["verifier"] == "unified"
    assert ver["repair_rounds"] == 1
    assert ver["n_samples"] == 8
    assert ver["early_exit"] is True


def test_cvar_telemetry_and_repair_feedback():
    import numpy as np
    from spec2mpc.search import pgov

    # 1. summarize_rollout computes CVaR-20% clearance, low_clr_frac, and goal_inside_tail_frac
    tr = {
        "t_s": np.linspace(0.0, 10.0, 20),
        "min_clearance_m": np.array([0.5] * 16 + [0.05] * 4),
        "robot_base_pose": np.column_stack([np.linspace(0.0, 5.0, 20), np.zeros((20, 6))]),
        "entity_pose/base": np.column_stack([np.linspace(0.0, 5.0, 20), np.zeros((20, 6))]),
    }
    reg = {"goal": np.array([[4.0, -1.0], [6.0, -1.0], [6.0, 1.0], [4.0, 1.0]])}
    summ = pgov.summarize_rollout(tr, family="kart", floor_m=0.20, reg_map=reg)
    assert summ["min_clr"] == 0.05
    assert summ["cvar20_clr"] == 0.05
    assert summ["low_clr_frac"] == 0.2
    assert summ["goal_inside_tail_frac"] == 1.0

    # 2. aggregate_dr_rollouts preserves worst_cvar20_clearance_m & max_low_clr_frac
    s2 = dict(summ, min_clr=0.12, cvar20_clr=0.18, low_clr_frac=0.1)
    agg = pgov.aggregate_dr_rollouts([summ, s2], floor_m=0.20)
    assert agg["worst_cvar20_clearance_m"] == 0.05
    assert agg["max_low_clr_frac"] == 0.2

    # 3. Failure-typed contrastive feedback produces structured tags with zero rubric leakage
    c_fail = {
        "slot": "fail",
        "family": "kart",
        "dr_rollouts": 2,
        "non_support_contacts": ["car_7"],
        "worst_min_clearance_m": -0.18,
        "goal_inside_count": 0,
        "goal_inside_all": False,
        "max_goal_dist_m": 8.5,
        "max_end_speed_mps": 4.2,
    }
    fb = pgov.format_pgov_repair_feedback({"stages": [1, 2]}, c_fail, {"stages": [1, 2, 3]}, agg, "drive", "kart")
    assert "CONTACT_COLLISION" in fb and "GOAL_STALL_SHORT" in fb and "CONTRASTIVE_ALT" in fb




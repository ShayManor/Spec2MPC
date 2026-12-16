"""export_hf.build_row: one fake approved label in, one row with every exported column out."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("export_hf", ROOT / "scripts" / "v2" / "export_hf.py")
export_hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_hf)


def test_build_row_columns_and_values():
    prog = {"stages": [{"terms": [{"type": "pose_to", "args": ["base", "goal"], "params": {}}],
                        "until": {"type": "timeout", "args": [], "params": {"t_s": 5.0}}}]}
    verdict = {"task_id": "locomujoco/Atlas_walk/7", "split": "train", "verdict": "approve", "reasons": [],
               "note": "3/3 seeds", "reviewer": "rev-x", "reviewed_at": "2026-11-10T00:00:00"}
    card = {"split": "train", "source": "locomujoco",
            "public": {"task_id": "locomujoco/Atlas_walk/7", "family": "humanoid", "robot": {"name": "h1"},
                       "scene_seed": 7, "command": "walk to the spot", "goal": "walk_to"}}
    rec = {"task_id": "locomujoco/Atlas_walk/7", "best_program": "STAGE ... END", "best_program_json": prog,
           "pool_item": "p7", "t47": {"release_clr_m": 0.23},
           "best_score": {"success": True, "score": 0.9, "obstacle_contacts": 0, "n_success": 3, "n_seeds": 3,
                          "per_seed": [{"seed": s, "success": True, "min_clear_m": 0.3 + s} for s in range(3)],
                          "eval_replay": [{"ok": True}]}}
    row = export_hf.build_row(verdict, card, rec, "r1_x", "abc", "def", {"card_verdict": "approve",
                                                                        "reviewer": "cards-agent"}, None)
    assert list(row) == export_hf.COLUMNS
    assert row["id"] == "locomujoco/Atlas_walk/7" and row["scene_id"] == "Atlas_walk" and row["scene_seed"] == 7
    assert row["robot"] == "h1" and row["style"] is None
    assert row["non_commercial"] is True and "CC BY-NC" in row["source_license"]
    assert json.loads(row["oracle_program"]) == prog and row["oracle_round"] == "r1_x"
    assert row["success_rate"] == 1.0 and row["min_clearance_m"] == 0.3 and row["release_clr_m"] == 0.23
    assert row["obstacle_contacts"] == 0 and row["eval_replay_ok"] is True
    assert row["review_verdict"] == "approve" and row["reviewer"] == "rev-x" and row["review_reason"] == "3/3 seeds"
    assert row["card_review_verdict"] == "approve"


def test_style_from_generated_id():
    assert export_hf.style_of("reach-careful-ur5e-96b229-s110000", "generated") == "careful"
    assert export_hf.scene_id("reach-careful-ur5e-96b229-s110000", 110000) == "s110000"

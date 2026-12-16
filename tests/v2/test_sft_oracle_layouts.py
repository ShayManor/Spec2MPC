"""T42: oracle_to_sft reads both record layouts: slashed <task_id>.json with "best", and run_oracle.py's flat
task_id.replace('/', '__') name with "best_program_json". Filters (success, contacts, duplicate_of) are unchanged."""
from __future__ import annotations

import json

from spec2mpc.core import Program, Stage, Term
from spec2mpc.executor.sft import oracle_to_sft


def test_oracle_to_sft_reads_slashed_best_and_flat_best_program_json(tmp_path):
    prog = Program([Stage([], Term("timeout", [], {"t_s": 1.0}))]).to_json()
    ok = {"success": True, "obstacle_contacts": 0}
    recs = {"src/slashed": {"family": "rover2d", "best": prog, "best_score": ok},
            "src/flat": {"family": "rover2d", "best_program_json": prog, "best_score": ok},
            "src/contact": {"family": "rover2d", "best_program_json": prog,
                            "best_score": {"success": True, "obstacle_contacts": 2}},
            "src/dup": {"family": "rover2d", "best_program_json": prog, "best_score": ok, "duplicate_of": "src/flat"},
            "src/fail": {"family": "rover2d", "best_program_json": prog,
                         "best_score": {"success": False, "obstacle_contacts": 0}}}
    (tmp_path / "src").mkdir()
    for tid, d in recs.items():
        name = f"{tid}.json" if "best" in d else f"{tid.replace('/', '__')}.json"
        (tmp_path / name).write_text(json.dumps(d))
    pubs = [{"task_id": tid, "command": tid, "robot": {}, "scene": {}} for tid in [*recs, "src/missing"]]
    rows = oracle_to_sft(tmp_path, pubs)
    assert [r["command"] for r in rows] == ["src/slashed", "src/flat"]
    assert all(r["program"] == prog for r in rows)

"""Task 27: style rank (rank-only style score among candidates that pass every seed) and the distinct-program check."""
from __future__ import annotations

import numpy as np

from spec2mpc.core import TaskTest
from spec2mpc.oracle import style as ST
from spec2mpc.oracle.search import _key


def _trace(xs: np.ndarray, dt: float = 0.02, tilt: float = 0.0, energy_per_step: float = 1.0) -> dict:
    # base moving along x through positions xs; the goal (x >= xs[-1] - 0.05) holds from arrival to the end
    t = np.arange(len(xs)) * dt
    q = np.tile([np.cos(tilt / 2), np.sin(tilt / 2), 0.0, 0.0], (len(xs), 1))
    pose = np.c_[xs, np.zeros(len(xs)), np.full(len(xs), 0.8), q]
    return {"t_s": t, "entity_pose/base": pose, "energy_J": np.cumsum(np.full(len(xs), energy_per_step)),
            "_done": np.flatnonzero(xs >= xs[-1] - 0.05)[0]}


def _walk(v: float, dist: float = 4.0, hold_s: float = 2.0, dt: float = 0.02) -> np.ndarray:
    n = int(round(dist / v / dt))
    return np.r_[np.linspace(0.0, dist, n), np.full(int(hold_s / dt), dist)]


def _value(style: str, tr: dict, monkeypatch, family: str = "humanoid") -> float:
    monkeypatch.setattr(ST, "completion_index", lambda preds, t: int(t["_done"]))
    return ST.style_value(style, tr, TaskTest("x", [], [], 30.0), family)


def test_card_style_from_task_id_or_test():
    from spec2mpc.core import TaskCard, TaskPublic
    def card(tid, preds=(), graded=()):
        pub = TaskPublic(tid, "humanoid", None, 0, "", "follow_course")
        return TaskCard(pub, TaskTest(tid, list(preds), list(graded), 10.0), "train", "x")
    assert ST.card_style(card("follow_course-energy_saving-go2-82acda-s0")) == "energy_saving"
    assert ST.card_style(card("walk_to-gentle-g1-7b01c5-s1")) == "gentle"
    tb = {"type": "time_below", "args": [], "t_s": 5.0}
    assert ST.card_style(card("locomujoco/G1_run/1", [tb])) == "fast"
    assert ST.card_style(card("locomujoco/G1_walk/2", [], [{"term": "tilt", "args": ["base"]}])) == "careful"
    assert ST.card_style(card("locomujoco/G1_walk/3", [], [{"term": "time", "args": []}])) == "neutral"


def test_fast_ranks_raw_time_unsaturated(monkeypatch):
    # both arrive well inside any time limit; the faster one still ranks higher
    assert _value("fast", _trace(_walk(0.7)), monkeypatch) > _value("fast", _trace(_walk(0.5)), monkeypatch)


def test_neutral_ranks_closeness_to_nominal_speed(monkeypatch):
    v = ST.FAMILIES["humanoid"]["v_nom_mps"]
    near, fast, slow = (_value("neutral", _trace(_walk(x)), monkeypatch) for x in (v, 1.4 * v, 0.6 * v))
    assert near > fast and near > slow


def test_careful_ranks_slow_band_then_tilt_and_jerk(monkeypatch):
    v = ST.FAMILIES["humanoid"]["v_nom_mps"]
    lo, hi = ST.CFG["style_rank"]["careful_speed_frac"]
    band = 0.5 * (lo + hi) * v
    assert _value("careful", _trace(_walk(band)), monkeypatch) > _value("careful", _trace(_walk(v)), monkeypatch)
    assert _value("careful", _trace(_walk(band)), monkeypatch) > \
        _value("careful", _trace(_walk(band), tilt=0.3), monkeypatch)
    wob = _walk(band)
    wob[:-100] += 0.03 * np.sin(np.arange(len(wob) - 100) * 0.6)
    assert _value("careful", _trace(_walk(band)), monkeypatch) > _value("careful", _trace(wob), monkeypatch)


def test_speed_runs_to_arrival_not_through_a_goal_shuffle(monkeypatch):
    # t27p: g1 arrives fast, then shuffles in the goal at about 0.12 m/s until its stage times out, and "stopped"
    # holds only at the end; the careful and neutral speed must be the arrival speed, not the diluted mean
    dt, v_arr = 0.02, 0.9
    shuffle = 4.0 + 0.15 * (1.0 - np.abs(((np.arange(int(15.0 / dt)) * dt * 0.12 / 0.15) % 2.0) - 1.0))
    tr = _trace(np.r_[_walk(v_arr, hold_s=0.0), shuffle, np.full(25, shuffle[-1])])
    arrive, end = int(tr["_done"]), len(tr["t_s"]) - 25
    test = TaskTest("x", [{"pred": "in_region", "args": ["base", "goal"]},
                         {"pred": "stopped", "args": ["base"], "max_mps": 0.15, "window_s": 0.5}], [], 30.0)
    stops = lambda preds: any(ST.normalize(d)[0] == "stopped" for d in preds)  # noqa: E731
    monkeypatch.setattr(ST, "completion_index", lambda preds, t: end if stops(preds) else arrive)
    v_nom = ST.FAMILIES["humanoid"]["v_nom_mps"]
    hi = ST.CFG["style_rank"]["careful_speed_frac"][1] * v_nom
    assert abs(ST.style_value("neutral", tr, test, "humanoid") + abs(v_arr - v_nom) / v_nom) < 0.02
    assert ST.style_value("careful", tr, test, "humanoid") <= -(v_arr - hi) / v_nom + 0.02
    assert ST.style_value("fast", tr, test, "humanoid") == -float(tr["t_s"][end]) / 30.0  # fast keeps completion


def test_gentle_ranks_accel_and_jerk(monkeypatch):
    smooth = 4.0 * (1 - np.cos(np.linspace(0, np.pi, 400))) / 2
    smooth = np.r_[smooth, np.full(100, 4.0)]
    step = np.r_[np.linspace(0.0, 4.0, 200), np.full(300, 4.0)]  # same distance, hard start and stop
    assert _value("gentle", _trace(smooth), monkeypatch) > _value("gentle", _trace(step), monkeypatch)


def test_energy_saving_ranks_energy_per_metre(monkeypatch):
    xs = _walk(0.5)
    assert _value("energy_saving", _trace(xs, energy_per_step=1.0), monkeypatch) > \
        _value("energy_saving", _trace(xs, energy_per_step=2.0), monkeypatch)


def test_key_ranks_style_only_among_full_successes():
    full_hi = {"success": True, "n_success": 3, "n_seeds": 3, "score": 0.9, "progress": 1.0, "style": -0.1}
    full_lo = {"success": True, "n_success": 3, "n_seeds": 3, "score": 1.0, "progress": 1.0, "style": -0.5}
    part = {"success": False, "n_success": 2, "n_seeds": 3, "score": 1.0, "progress": 1.0, "style": 0.0}
    part_lo = {"success": False, "n_success": 2, "n_seeds": 3, "score": 0.5, "progress": 1.0}
    assert _key(full_hi) > _key(full_lo) > _key(part) > _key(part_lo)
    # without a style (non-legged families) the rubric score ranks as before
    a = {"success": True, "n_success": 3, "n_seeds": 3, "score": 0.9, "progress": 1.0}
    b = {"success": True, "n_success": 3, "n_seeds": 3, "score": 1.0, "progress": 1.0}
    assert _key(b) > _key(a)


def test_distinct_keeps_unique_programs():
    assert ST.distinct({"fast": ["A", "B"], "careful": ["C"]}) == {"fast": "A", "careful": "C"}


def test_distinct_gives_shared_program_to_the_style_ranking_it_higher():
    # A is fast's best and careful's second: fast keeps it and careful keeps its own best, C
    assert ST.distinct({"fast": ["A", "B"], "careful": ["C", "A"]}) == {"fast": "A", "careful": "C"}
    assert ST.distinct({"fast": ["B", "A"], "careful": ["A", "C"]}) == {"fast": "B", "careful": "A"}
    # equal rank: the fixed style order decides (fast before neutral); neutral takes its next program
    assert ST.distinct({"neutral": ["A", "D"], "fast": ["A", "B"]}) == {"fast": "A", "neutral": "D"}


def test_distinct_marks_duplicate_when_nothing_left():
    out = ST.distinct({"fast": ["A"], "neutral": ["A"], "careful": ["A", "E"]})
    assert out == {"fast": "A", "neutral": None, "careful": "E"}


def _prog(v: float) -> str:
    from spec2mpc.core import Program, Stage, Term
    return Program([Stage([Term("follow_path", ["base", "route"], {"w_progress": v})],
                          Term("timeout", [], {"t_s": 4.0}))]).to_text()


def test_run_oracle_distinct_moves_or_drops_a_shared_program(tmp_path):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts" / "v2"))
    import run_oracle
    from spec2mpc.executor.sft import oracle_to_sft
    out = tmp_path / "rt"
    (out / "rollouts").mkdir(parents=True)
    A, B, C = _prog(1.0), _prog(2.0), _prog(3.0)
    # fast and neutral both kept A; neutral has B as a 3/3 alternative; careful kept A with nothing else
    cands = {"fast": [(A, -0.1)], "neutral": [(A, -0.2), (B, -0.4), (C, None)], "careful": [(A, -0.3)]}
    for st, rows in cands.items():
        tid = f"follow_course-{st}-go2-82acda-s0"
        run_oracle._write_rollouts(out / "rollouts" / f"{tid}.parquet", [
            {"task_id": tid, "program": p, "success": sv is not None, "style": sv, "i": i, "score": 1.0}
            for i, (p, sv) in enumerate(rows)])
        (out / f"{tid}.json").write_text(json.dumps({
            "task_id": tid, "family": "quadruped", "status": "ok", "best_program": A, "best_program_json": {},
            "best_score": {"success": True}}))
    assert run_oracle.main(["distinct", "--out", str(tmp_path), "--round", "rt"]) == 0
    rec = {st: json.loads((out / f"follow_course-{st}-go2-82acda-s0.json").read_text()) for st in cands}
    assert rec["fast"]["best_program"] == A and "distinct" not in rec["fast"]
    assert rec["neutral"]["best_program"] == B and rec["neutral"]["distinct"]["replaced"] == A
    assert rec["careful"]["duplicate_of"] == "fast"
    pubs = [{"task_id": f"follow_course-{st}-go2-82acda-s0", "command": "", "robot": {}, "scene": {}}
            for st in cands]
    for st in cands:  # oracle_to_sft reads the program under "best"
        rec[st]["best"] = rec[st]["best_program_json"] or {"stages": []}
        (out / f"follow_course-{st}-go2-82acda-s0.json").write_text(json.dumps(rec[st]))
    kept = oracle_to_sft(out, pubs)
    assert len(kept) == 2  # careful's duplicate is not a training row


def _round(tmp_path, recs: dict, cands: dict, family: str = "quadruped"):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts" / "v2"))
    import run_oracle
    out = tmp_path / "rt"
    (out / "rollouts").mkdir(parents=True, exist_ok=True)
    for st, rows in cands.items():
        tid = f"follow_course-{st}-go2-82acda-s0"
        run_oracle._write_rollouts(out / "rollouts" / f"{tid}.parquet", [
            {"task_id": tid, "program": p, "success": sv is not None, "style": sv, "i": i, "score": 1.0}
            for i, (p, sv) in enumerate(rows)])
        (out / f"{tid}.json").write_text(json.dumps({"task_id": tid, "family": family, "status": "ok",
                                                     "best_program": recs[st][0], "best_program_json": {},
                                                     "best_score": recs[st][1]}))
    run = lambda: run_oracle.main(["distinct", "--out", str(tmp_path), "--round", "rt"])  # noqa: E731
    read = lambda: {st: json.loads((out / f"follow_course-{st}-go2-82acda-s0.json").read_text())  # noqa: E731
                    for st in cands}
    return run, read


def test_distinct_failed_style_takes_nothing_and_replay_failures_are_no_fallback(tmp_path):
    A, B, C = _prog(1.0), _prog(2.0), _prog(3.0)
    # fast failed its record: it must not take A from careful. neutral's B ranked above A and failed the eval replay
    recs = {"fast": (A, {"success": False}), "careful": (A, {"success": True}),
            "neutral": (A, {"success": True, "eval_replay": [{"rank": 0, "ok": False, "program": B},
                                                             {"rank": 1, "ok": True, "program": A}]})}
    cands = {"fast": [(A, -0.1)], "careful": [(A, -0.3)], "neutral": [(B, -0.1), (A, -0.2), (C, -0.5)]}
    run, read = _round(tmp_path, recs, cands)
    assert run() == 0
    rec = read()
    assert "duplicate_of" not in rec["fast"] and "duplicate_of" not in rec["careful"]
    assert rec["careful"]["best_program"] == A
    assert rec["neutral"]["best_program"] == C  # B failed the replay, so C is the fallback
    assert rec["neutral"]["best_score"]["style"] == -0.5 and rec["neutral"]["distinct"]["replaced"] == A
    assert run() == 0 and read() == rec  # a second run gives the same result


def test_distinct_leaves_non_legged_families_alone(tmp_path):
    A = _prog(1.0)
    recs = {"fast": (A, {"success": True}), "careful": (A, {"success": True})}
    run, read = _round(tmp_path, recs, {"fast": [(A, -0.1)], "careful": [(A, -0.3)]}, family="kart")
    assert run() == 0
    assert all("duplicate_of" not in r and "distinct" not in r for r in read().values())


def test_vla_oracle_programs_skip_duplicates(tmp_path):
    import json
    from spec2mpc.baselines.vla_v2.record import oracle_programs
    from spec2mpc.core import Program
    pj = Program.from_text(_prog(1.0)).to_json()
    for st, extra in (("fast", {}), ("careful", {"duplicate_of": "fast"})):
        (tmp_path / f"{st}.json").write_text(json.dumps({
            "task_id": f"follow_course-{st}-go2-82acda-s0", "status": "ok", "best_score": {"success": True},
            "best_program_json": pj, **extra}))
    assert list(oracle_programs(tmp_path)) == ["follow_course-fast-go2-82acda-s0"]

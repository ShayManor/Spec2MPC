import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from spec2mpc.executor.grpo_nodes import (alive, claim, group_advantages, latest_round, plan_round,  # noqa: E402
                                          recover_stale, write_json)


def test_group_advantages_normalized():
    a = group_advantages([0.0, 1.0, 1.0, 0.0])
    assert sum(a) == pytest.approx(0.0, abs=1e-9)
    assert a[1] > 0 > a[0]
    assert group_advantages([0.5] * 8) == [0.0] * 8
    assert group_advantages([]) == []


def test_plan_round_deterministic_and_covers_goals():
    by = {"reach": [f"r{i}" for i in range(54)], "pick": [f"p{i}" for i in range(5)], "push": ["u0", "u1"]}
    p = plan_round(by, 3, 6, seed=0)
    assert p == plan_round(by, 3, 6, seed=0)
    assert len(p) == 6 and len(set(p)) == 6
    assert {t[0] for t in p} == {"r", "p", "u"}  # every goal visited before any repeats
    assert plan_round(by, 4, 6) != p


def test_claim_and_recover(tmp_path):
    pend, run = tmp_path / "pending", tmp_path / "running"
    pend.mkdir()
    write_json(pend / "a.json", {"x": 1})
    write_json(pend / "b.json", {"x": 2})
    f = claim(pend, run, "w1")
    assert f.name == "a.json@w1" and json.loads(f.read_text()) == {"x": 1}
    assert claim(pend, run, "w2").name == "b.json@w2"
    assert claim(pend, run, "w3") is None
    old = time.time() - 10_000
    os.utime(f, (old, old))
    assert recover_stale(pend, run, stale_s=600) == ["a.json@w1"]
    assert (pend / "a.json").exists() and not f.exists()


def test_alive_and_latest_round(tmp_path):
    hb = tmp_path / "hb"
    assert not alive(hb)
    hb.touch()
    assert alive(hb)
    old = time.time() - 10_000
    os.utime(hb, (old, old))
    assert not alive(hb)
    assert latest_round(tmp_path) == 0
    for r in (1, 2):
        (tmp_path / "rounds" / f"{r:04d}" / "adapter").mkdir(parents=True)
    (tmp_path / "rounds" / "0001" / "adapter" / "READY").touch()
    assert latest_round(tmp_path) == 1  # round 2 adapter is not finished


def test_score_reward_and_release_terms():
    from rlnewarm_score import release_terms, reward

    assert reward(0.5, 0.8, False) == pytest.approx(0.25)
    assert reward(1.0, 0.8, True) == pytest.approx(0.5 + 1.0 + 0.4)
    assert reward(1.0, -0.3, True) == pytest.approx(1.5)
    tr = {"clearance_m": {"box_0": [0.3, 0.02], "cup_0": [0.01, 0.5]}, "min_clearance_m": [0.0],
          "contacts": [[["robot/hand", "table_0"]], [["robot/hand", "box_0"], ["cup_0", "robot/finger"]],
                       [["robot/hand", "box_0"]], [], [["robot/hand", "box_0"]]]}
    mc, bad = release_terms(tr, exempt={"cup_0"}, targets={"cup_0"})
    assert mc == pytest.approx(0.02)  # cup_0 is exempt
    assert bad == {"box_0": 2}  # table_0 is a support, cup_0 the target, box_0 touched twice


def test_stratified_sample():
    from rlnewarm import stratified_sample

    by = {"a": [f"a{i}" for i in range(60)], "b": [f"b{i}" for i in range(30)], "c": [f"c{i}" for i in range(10)]}
    s = stratified_sample(by, 15, seed=0)
    assert len(s) == 15 and len(set(s)) == 15
    assert [sum(t[0] == g for t in s) for g in "abc"] == [9, 5, 1] or \
        [sum(t[0] == g for t in s) for g in "abc"] == [9, 4, 2]
    assert s == stratified_sample(by, 15, seed=0)

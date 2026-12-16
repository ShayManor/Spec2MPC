"""Card review verdict format (scripts/v2/example_gallery.py): make, validate, write, load, approved."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

import example_gallery as eg  # noqa: E402


def _v(**kw) -> dict:
    d = dict(task_id="reach-careful-ur5e-97962d-s0", split="train", verdict="approve", reasons=[], note="",
             reviewer="rev-pilot", sheet="data/previews/v2_review/train/reach-careful-ur5e-97962d-s0.png",
             record=None, reviewed_at="2026-11-03T22:00:00+00:00")
    d.update(kw)
    return d


def test_valid_verdicts_pass():
    eg.validate_verdict(_v())
    eg.validate_verdict(_v(verdict="reject", reasons=["infeasible", "wrong_spawn"], note="goal inside a wall",
                           record="/scratch/x/r0fp/a.json"))
    eg.validate_verdict(_v(task_id="barn/world_0/682937139", split="val", verdict="fix", reasons=["other"],
                           note="re-oracle"))


@pytest.mark.parametrize("bad", [
    dict(verdict="maybe"),
    dict(split="heldout_goal"),
    dict(reasons=["infeasible"]),  # approve takes no reasons
    dict(verdict="reject"),  # reject needs a reason
    dict(verdict="fix", reasons=["not_a_code"], note="x"),
    dict(verdict="fix", reasons=["other", "other"], note="x"),
    dict(verdict="reject", reasons=["infeasible"], note=""),  # reject needs a note
    dict(reviewer=""),
    dict(record=""),
    dict(reviewed_at="yesterday"),
])
def test_invalid_verdicts_fail(bad):
    with pytest.raises(ValueError):
        eg.validate_verdict(_v(**bad))


def test_extra_or_missing_keys_fail():
    with pytest.raises(ValueError):
        eg.validate_verdict({**_v(), "score": 1.0})
    d = _v()
    del d["note"]
    with pytest.raises(ValueError):
        eg.validate_verdict(d)


def test_write_load_roundtrip(tmp_path):
    a = eg.make_verdict("barn/world_0/682937139", "train", "reject", ["wrong_spawn"], "spawns at origin", "rev",
                        "s.png", "/r/barn__world_0__682937139.json")
    b = eg.make_verdict("reach-careful-ur5e-97962d-s0", "val", "approve", [], "", "rev", "t.png")
    pa, pb = eg.write_verdict(a, tmp_path), eg.write_verdict(b, tmp_path)
    assert pa == tmp_path / "train" / "barn__world_0__682937139.json" and pb.parent.name == "val"
    got = eg.load_verdicts(root=tmp_path)
    assert got == {a["task_id"]: a, b["task_id"]: b}
    assert eg.approved(root=tmp_path) == {b["task_id"]} and eg.approved("train", tmp_path) == set()


def test_load_rejects_misfiled(tmp_path):
    d = eg.make_verdict("reach-careful-ur5e-97962d-s0", "val", "approve", [], "", "rev", "t.png")
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "reach-careful-ur5e-97962d-s0.json").write_text(json.dumps(d))
    with pytest.raises(ValueError):
        eg.load_verdicts(root=tmp_path)


def test_repo_verdicts_valid():
    eg.load_verdicts()  # every committed verdict under data/v2/reviews parses


def _search_settings(card, cfg, monkeypatch) -> dict:
    # the Batcher kwargs, episode horizon and replan period oracle.search.search uses for a record config
    # (run_oracle.py's argument mapping); the planner and the episodes are stubbed, nothing simulates
    import importlib
    S = importlib.import_module("spec2mpc.oracle.search")
    got: dict = {}

    class FakeBatcher:
        def __init__(self, robot, **kw):
            got.setdefault("batcher", kw)

    def fake_run_episode(pub, program, seed, max_s, batcher, *, replan_every=1, **kw):
        got.setdefault("episode", (max_s, replan_every))
        raise RuntimeError("stub")

    monkeypatch.setattr(S, "Batcher", FakeBatcher)
    monkeypatch.setattr(S, "run_episode", fake_run_episode)
    monkeypatch.setattr(S, "start_scene", lambda pub, seed, b: S.ground_truth_scene(card))
    S.search(card, 3, cfg["seed"], 1, plan_coarse=None if cfg["plan_coarse"] < 0 else bool(cfg["plan_coarse"]),
             plan_hz=cfg["plan_hz"], plan_dt=cfg["plan_dt"] if cfg["plan_dt"] != 0 else None,
             backend=cfg["backend"], nthread=cfg["nthread"] or None, stall_s=cfg["stall_s"],
             max_s=cfg["max_s"] or None, n_seeds=cfg["n_seeds"] or None)
    return got


CFG = {"budget": 96, "workers": 8, "seed": 0, "plan_coarse": -1, "plan_hz": 50.0, "plan_dt": -1.0, "backend": "mjx",
       "nthread": 0, "stall_s": 1.0, "stop_score": None, "max_s": 0.0, "n_seeds": 0, "patience": 8}


@pytest.mark.parametrize("task_id,cfg", [
    ("open_drawer-neutral-vx300s-975161-s0", CFG),  # arm, MJX cannot hold vx300s: eval_plan on CPU
    ("open_drawer-neutral-vx300s-975161-s0", {**CFG, "max_s": 5.0, "plan_dt": 0.04}),  # robust ignores max_s
    ("go_to-neutral-rover2d-a938df-s0", {**CFG, "max_s": 5.0}),  # not an EVAL_FAMILY: PLAN and max_s
])
def test_review_rerun_plans_as_the_search(task_id, cfg, monkeypatch):
    # review verdicts are judged under the planner the oracle search used (drawer24 review: the record config's
    # PLAN_GROUND plan_dt 0.02 on MJX ends vx300s drawers at 0.645 open; eval_plan passes them 3/3)
    from spec2mpc.core import load_json
    from spec2mpc.oracle.search import localize_card
    card = localize_card(load_json(ROOT / "data" / "v2" / "cards" / "train" / f"{task_id}.json"))
    got = _search_settings(card, cfg, monkeypatch)
    ps = eg.plan_settings(cfg, card.public_view(), card.test)
    b = got["batcher"]
    assert (ps["plan_coarse"], ps["plan_dt"], ps["backend"]) == (b["plan_coarse"], b["plan_dt"], b["backend"])
    assert (ps["horizon"], ps["replan_every"]) == got["episode"]

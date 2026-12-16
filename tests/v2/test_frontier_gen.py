"""frontier_gen: cost ledger, response cache, stratified pilot and one generate call against a fake client."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spec2mpc.core import Entity, Program, RobotSpec, Scene, Stage, Term, to_jsonable

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("frontier_gen", ROOT / "scripts" / "v2" / "frontier_gen.py")
fg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fg)

CFGS = {"arm": {"prompt": {"docs": True, "n_examples": 0}, "decode": {"max_program_tokens": 1024}},
        "nonarm": {"prompt": {"docs": True, "n_examples": 0, "compact": True},
                   "decode": {"think": False, "max_program_tokens": 6144}}}


def _rec() -> dict:
    robot = RobotSpec(family="kart", name="kart_0", mjcf_path="x.xml", params={"mass_kg": 160.0}, frames=["base"],
                      actuators=["steer", "throttle"], limits={"speed_mps": 10.0},
                      floors={"min_clearance_m": 0.3, "max_speed_frac": 0.9, "max_force_frac": 0.9},
                      runtime={"control_hz": 20.0}, perception={"pos_noise_m": 0.05})
    scene = Scene([Entity("goal_0", "goal", "region", np.array([5.0, 2.0, 0.0, 1, 0, 0, 0.0]),
                          np.array([0.5, 0.5, 0.1]), None, None)], None, 0.0)
    return {"task_id": "t/1", "family": "kart", "command": "drive to the goal", "robot": to_jsonable(robot),
            "scene": to_jsonable(scene), "examples": "example 1\ncommand: x\noutput: {}", "examples_ids": ["a", "b"]}


def _goto() -> Program:
    return Program([Stage([Term("pose_to", ["base", "goal_0"], {})], Term("dist_below", ["base", "goal_0"], {"d": 0.3}))])


class FakeResponses:
    def __init__(self, texts: list[str]):
        self.texts, self.calls = texts, []

    def create(self, **kw):
        self.calls.append(kw)
        u = SimpleNamespace(input_tokens=1000, input_tokens_details=SimpleNamespace(cached_tokens=400),
                            output_tokens=500, output_tokens_details=SimpleNamespace(reasoning_tokens=300))
        return SimpleNamespace(status="completed", output_text=self.texts[min(len(self.calls), len(self.texts)) - 1],
                               usage=u, model="m", id=f"r{len(self.calls)}")


def test_usage_cost():
    assert fg.usage_cost({"input": 1000, "cached": 400, "output": 500}) == pytest.approx(
        600 * 2e-6 + 400 * 0.1e-6 + 500 * 10e-6)


def test_ledger_cap_and_resume(tmp_path):
    led = fg.Ledger(tmp_path / "cost.jsonl", cap=1.0)
    assert led.reserve(0.6) and not led.reserve(0.5)
    led.settle(0.6, {"usd": 0.4})
    assert led.reserve(0.5) and led.spent == pytest.approx(0.4)
    assert fg.Ledger(tmp_path / "cost.jsonl", cap=1.0).spent == pytest.approx(0.4)  # restart keeps the spend


def test_stratified_covers_every_family():
    recs = [{"task_id": f"{f}{i}", "family": f} for f, n in (("arm", 582), ("kart", 32), ("humanoid", 158))
            for i in range(n)]
    s = fg.stratified(recs, 30)
    fams = {f: sum(r["family"] == f for r in s) for f in ("arm", "kart", "humanoid")}
    assert len(s) == 30 and min(fams.values()) >= 3 and fams["arm"] > fams["humanoid"]
    assert s == fg.stratified(recs, 30)


def test_generate_caches_and_logs_cost(tmp_path):
    api = FakeResponses([json.dumps(_goto().to_json())])
    client = SimpleNamespace(responses=api)
    led, cache = fg.Ledger(tmp_path / "cost.jsonl", 30.0), fg.Cache(tmp_path / "cache.jsonl")
    row = fg.generate(client, led, cache, _rec(), "medium", CFGS)
    assert row["valid"] and Program.from_json(row["program"]) == _goto() and len(api.calls) == 1
    assert "example 1" in api.calls[0]["instructions"] and api.calls[0]["reasoning"] == {"effort": "medium"}
    assert row["cost_usd"] == pytest.approx(led.spent) and led.reserved == pytest.approx(0.0)
    row2 = fg.generate(client, led, fg.Cache(tmp_path / "cache.jsonl"), _rec(), "medium", CFGS)
    assert len(api.calls) == 1 and row2["program"] == row["program"]  # served from the disk cache, no new spend
    assert len((tmp_path / "cost.jsonl").read_text().splitlines()) == 1


def test_invalid_retries_once_then_fails(tmp_path):
    api = FakeResponses(["not json"])
    client = SimpleNamespace(responses=api)
    row = fg.generate(client, fg.Ledger(tmp_path / "c.jsonl", 30.0), fg.Cache(tmp_path / "k.jsonl"), _rec(), "low", CFGS)
    assert not row["valid"] and row["attempts"] == 2 and len(api.calls) == 2 and row["program"] is None


def test_budget_blocks_request(tmp_path):
    api = FakeResponses([json.dumps(_goto().to_json())])
    with pytest.raises(fg.BudgetExceeded):
        fg.generate(SimpleNamespace(responses=api), fg.Ledger(tmp_path / "c.jsonl", 0.01),
                    fg.Cache(tmp_path / "k.jsonl"), _rec(), "medium", CFGS)
    assert not api.calls

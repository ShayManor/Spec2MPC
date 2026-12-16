"""HELDOUT-TYPE: cross-family nn retrieval, oracle programs from records, exact-match rate, few_shot any_family."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from spec2mpc.core import Entity, RobotSpec, Scene, to_jsonable

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v2" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ht = _load("heldout_type")
fs = _load("few_shot_gen_modal")


def _rec(task_id: str, family: str, command: str, program: dict | None = None) -> dict:
    robot = RobotSpec(family=family, name=f"{family}_0", mjcf_path=f"x/{family}.xml", params={}, frames=["ee"],
                      actuators=["j1"], limits={}, floors={}, runtime={}, perception={})
    scene = Scene([Entity("cup", "object", "cup", np.zeros(7), np.array([0.1, 0.1, 0.1]), None, None)], None, 0.0)
    return {"task_id": task_id, "family": family, "command": command, "robot": to_jsonable(robot),
            "scene": to_jsonable(scene), "program": program or {"stages": [{"id": task_id}]}}


class FakeEncoder:
    name = "fake"

    def encode(self, texts: list[str]) -> np.ndarray:
        # "cup" commands one way, "door" a second, the rest a third; rows L2-normalized   [N, 3]
        v = np.array([[1.0, 0.0, 0.1] if "cup" in t else [0.0, 1.0, 0.1] if "door" in t else [0.0, 0.0, 1.0]
                      for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_train_families_has_no_heldout_family() -> None:
    fams = ht.train_families()
    assert fams and not set(ht.FAMILIES) & set(fams)


def test_nn_crosses_families_and_skips_invalid(monkeypatch) -> None:
    import spec2mpc.text.encoder as te

    monkeypatch.setattr(te, "make_text_encoder", lambda cfg: FakeEncoder())
    monkeypatch.setattr("spec2mpc.executor.decode.parse_program",
                        lambda s: type("P", (), {"to_json": lambda self: json.loads(s)})())
    # the nearest train row ("bad") does not validate on the robot, the next one does
    monkeypatch.setattr("spec2mpc.program.validate", lambda p, r, s: ["bad frame"] if "bad" in json.dumps(p.to_json()) else [])
    train = [_rec("bad", "arm", "reach the cup"), _rec("ok", "mobile_base", "reach the cup now"),
             _rec("door", "arm", "open the door")]
    (row,) = ht.nn_programs(train, [_rec("q", "quadrotor", "fly to the cup")])
    assert row["valid"] and row["nn_task_id"] == "ok" and row["nn_family"] == "mobile_base" and row["rank"] == 1
    (none,) = ht.nn_programs(train[:1], [_rec("q", "quadrotor", "fly to the cup")])
    assert not none["valid"] and none["program"] is None and none["errors"] == ["no valid neighbour"]


def test_oracle_programs_last_dir_wins_and_missing_fails(tmp_path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "t1.json").write_text(json.dumps({"best_program_json": {"v": 1}, "n_success": 0}))
    (b / "t1.json").write_text(json.dumps({"best_program_json": {"v": 2}, "n_success": 3}))
    meta = [{"task_id": "t1", "stem": "t1", "family": "quadrotor"}, {"task_id": "t/2", "stem": "t__2", "family": "quadrotor"}]
    r1, r2 = ht.oracle_programs(meta, [a, b])
    assert r1["valid"] and r1["program"] == {"v": 2} and r1["n_success"] == 3
    assert not r2["valid"] and r2["program"] is None and r2["record"] == ""


def test_exact_rate_counts_valid_rows_only() -> None:
    train = [{"program": {"b": 1, "a": 2}}]
    rows = [{"valid": True, "program": {"a": 2, "b": 1}}, {"valid": True, "program": {"a": 3}},
            {"valid": False, "program": None}]
    assert ht.exact_rate(rows, train) == {"exact": 1, "valid": 2, "n": 3, "rate": 0.5}


def test_few_shot_any_family(tmp_path, monkeypatch) -> None:
    import spec2mpc.text.encoder as te

    monkeypatch.setattr(te, "make_text_encoder", lambda cfg: FakeEncoder())
    train = [_rec("a1", "arm", "reach the cup"), _rec("m1", "mobile_base", "go to the cup"),
             _rec("a2", "arm", "open the door")]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (tmp_path / "held.txt").write_text("q\n")
    (tmp_path / "prompts.jsonl").write_text(json.dumps(_rec("q", "quadrotor", "fly to the cup")) + "\n")
    monkeypatch.setattr(fs, "TRAIN", tmp_path / "train.jsonl")
    monkeypatch.setattr(fs, "HELD", tmp_path / "held.txt")
    monkeypatch.setattr(fs, "render_example", lambda n, t: t["task_id"])
    assert fs.retrieve(2, tmp_path / "prompts.jsonl")[0]["examples_ids"] == []  # same family only: none
    assert fs.retrieve(2, tmp_path / "prompts.jsonl", any_family=True)[0]["examples_ids"] == ["a1", "m1"]


def test_compare_groups_adds_sourced_quadrotor_cards() -> None:
    meta = {"fly": {"family": "quadrotor"}, "guard/x": {"family": "quadrotor"}, "mm": {"family": "mobile_manipulator"}}
    g = ht.compare_groups(meta, {"fly": "generated", "guard/x": "guard", "mm": "generated"})
    assert list(g) == ["quadrotor", "quadrotor sourced", "mobile_manipulator", "pooled"]
    assert g["quadrotor"] == ["fly", "guard/x"] and g["quadrotor sourced"] == ["guard/x"] and g["pooled"] == list(meta)

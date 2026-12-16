"""SFT-HR: held-out robot filter, and robot exclusion in the nn and few_shot retrieval pools."""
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


hr = _load("sfthr")
fs = _load("few_shot_gen_modal")


def _rec(task_id: str, name: str, family: str = "arm", command: str = "reach the cup", mjcf: str = "") -> dict:
    robot = RobotSpec(family=family, name=name, mjcf_path=mjcf or f"mujoco_menagerie/x_{name}/{name}.xml",
                      params={}, frames=["ee"], actuators=["j1"], limits={}, floors={}, runtime={}, perception={})
    scene = Scene([Entity("cup", "object", "cup", np.zeros(7), np.array([0.1, 0.1, 0.1]), None, None)], None, 0.0)
    return {"task_id": task_id, "family": family, "command": command, "robot": to_jsonable(robot),
            "scene": to_jsonable(scene), "program": {"stages": []}}


def test_is_hr_by_name_path_and_task_id() -> None:
    assert hr.is_hr(_rec("reach-fast-ur5e-1-s0", "ur5e"))
    assert hr.is_hr(_rec("walk_to-fast-spot-2-s0", "spot", "quadruped"))
    # renamed robot whose MJCF or task id still names a held-out robot
    assert hr.is_hr(_rec("t1", "arm_0", mjcf="mujoco_menagerie/universal_robots_ur5e/ur5e.xml"))
    assert hr.is_hr(_rec("walk_to-fast-spot-2-s0", "q_0", "quadruped"))
    assert not hr.is_hr(_rec("reach-fast-xarm7-1-s0", "xarm7"))
    assert not hr.is_hr(_rec("walk_to-fast-go2-1-s0", "go2", "quadruped"))
    assert not hr.is_hr(_rec("spotless-xarm7-s0", "xarm7"))  # "spot" inside another word is not the robot


def test_exclude_robots_keeps_order_and_drops_all_hr() -> None:
    rows = [_rec("a", "xarm7"), _rec("b", "ur5e"), _rec("c", "go2", "quadruped"), _rec("d", "spot", "quadruped")]
    assert [r["task_id"] for r in hr.exclude_robots(rows)] == ["a", "c"]
    assert [r["task_id"] for r in hr.exclude_robots(rows, ("ur5e",))] == ["a", "c", "d"]


class FakeEncoder:
    name = "fake"

    def encode(self, texts: list[str]) -> np.ndarray:
        # "cup" commands point one way, the rest the other; rows L2-normalized   [N, 2]
        v = np.array([[1.0, 0.0] if "cup" in t else [0.0, 1.0] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_nn_programs_pool_excludes_hr(monkeypatch) -> None:
    import spec2mpc.text.encoder as te

    monkeypatch.setattr(te, "make_text_encoder", lambda cfg: FakeEncoder())
    monkeypatch.setattr("spec2mpc.program.validate", lambda p, r, s: [])
    pool = hr.exclude_robots([_rec("ur", "ur5e"), _rec("xa", "xarm7", command="reach the cup now"),
                              _rec("ki", "kinova_gen3", command="open the door")])
    rows = hr.nn_programs(pool, [_rec("q", "ur5e")])
    assert rows[0]["nn_task_id"] == "xa" and rows[0]["nn_robot"] == "xarm7"


def test_few_shot_retrieve_excludes_robots(tmp_path, monkeypatch) -> None:
    import spec2mpc.text.encoder as te

    monkeypatch.setattr(te, "make_text_encoder", lambda cfg: FakeEncoder())
    train = [_rec("ur1", "ur5e"), _rec("ur2", "ur5e"), _rec("xa", "xarm7", command="reach the cup now"),
             _rec("vx", "vx300s", command="open the door"), _rec("sp", "spot", "quadruped")]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (tmp_path / "held.txt").write_text("q\n")
    (tmp_path / "prompts.jsonl").write_text(json.dumps(_rec("q", "ur5e")) + "\n")
    monkeypatch.setattr(fs, "TRAIN", tmp_path / "train.jsonl")
    monkeypatch.setattr(fs, "HELD", tmp_path / "held.txt")
    full = fs.retrieve(2, tmp_path / "prompts.jsonl")
    assert full[0]["examples_ids"] == ["ur1", "ur2"]  # without the exclusion the same robot wins
    got = fs.retrieve(2, tmp_path / "prompts.jsonl", ("ur5e", "spot"))
    assert got[0]["examples_ids"] == ["xa", "vx"]
    assert "ur5e" not in got[0]["examples"]


def test_gen_retries_invalid_then_writes_rows(tmp_path, monkeypatch):
    # cmd_gen without vLLM: a fake generator returns an unparseable output, then a valid program on the retry
    import argparse
    import types

    import yaml

    from spec2mpc.executor import decode

    row = json.loads((ROOT / "data" / "v2" / "sfthr" / "train.jsonl").read_text().splitlines()[0])
    good = row["program"] if isinstance(row["program"], str) else json.dumps(row["program"])
    calls = []

    class Gen:
        def __init__(self, *a, **kw):
            self.lora, self.think = a[5], True
            self.llm = types.SimpleNamespace(generate=self.generate)

        def _prompt(self, msgs):
            return {"prompt": "p"}

        def _json_params(self, schema, n):
            return None

        def generate(self, prompts, params, use_tqdm, lora_request):
            calls.append(len(prompts))
            text = "not json" if len(calls) == 1 else good
            return [types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[types.SimpleNamespace(text=text, token_ids=[3])])
                    for _ in prompts]

    monkeypatch.setattr(decode, "VLLMGenerator", Gen)
    cfg = yaml.safe_load((ROOT / "configs" / "v2" / "executor.yaml").read_text())
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "p.jsonl").write_text(json.dumps(row) + "\n")
    out = tmp_path / "o.jsonl"
    hr.cmd_gen(argparse.Namespace(config=str(tmp_path / "c.yaml"), adapter="ad", prompts=str(tmp_path / "p.jsonl"),
                                  out=str(out), temperature=0.0, max_len=100, max_seqs=1))
    (r,) = [json.loads(l) for l in out.read_text().splitlines()]
    assert calls == [1, 1] and r["valid"] and r["attempts"] == 2 and r["errors"] == ["unparseable"]
    assert r["task_id"] == row["task_id"] and r["adapter"] == "ad" and r["error"] is None


def test_load_backbone_gpu_via_ram_opt_in(monkeypatch):
    # cfg gpu_via_ram (GB10) moves every parameter and buffer through a RAM copy to cuda; absent, nothing moves
    import sys
    import types

    from spec2mpc.executor import sft

    moved = []

    class T:
        def __init__(self):
            self.data = self

        def clone(self):
            return self

        def to(self, dev):
            moved.append(dev)
            return self

    class Model:
        def parameters(self):
            return [T(), T()]

        def buffers(self):
            return [T()]

    class M:
        @staticmethod
        def from_pretrained(*a, **kw):
            return Model()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModelForMultimodalLM=M, AutoProcessor=M))
    cfg = {"backbone": {"model_id": "m", "revision": "r"}}
    sft.load_backbone(cfg)
    assert moved == []
    psl = types.SimpleNamespace(safe_load_file=None)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(utils=types.SimpleNamespace(save_and_load=psl)))
    monkeypatch.setitem(sys.modules, "peft.utils", types.SimpleNamespace(save_and_load=psl))
    monkeypatch.setitem(sys.modules, "peft.utils.save_and_load", psl)
    monkeypatch.setitem(sys.modules, "safetensors.torch", types.SimpleNamespace(load_file=lambda f: {"w": T()}))
    sft.load_backbone({**cfg, "gpu_via_ram": True})
    assert moved == ["cuda"] * 3
    w = psl.safe_load_file("a.safetensors", device="cuda")  # adapter weights: RAM copy, then the device
    assert list(w) == ["w"] and moved == ["cuda"] * 4

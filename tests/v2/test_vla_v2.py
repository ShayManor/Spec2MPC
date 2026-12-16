import json
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import (ActionChunkSource, Episode, Program, RobotSpec, Scene, Stage, TaskCard, TaskPublic,
                           TaskTest, Term, save_json)
from spec2mpc.baselines.vla_v2 import VLAExecutor, dataset, record

# (family, nq, nu) of the robots R0 demos come from
DIMS = [("arm", 9, 8), ("arm", 6, 6), ("rover2d", 3, 2), ("mobile_base", 9, 2), ("mobile_manipulator", 24, 8)]


def _robot(family: str = "rover2d", name: str = "rover2d", nu: int = 2, rate_hz: float = 100.0) -> RobotSpec:
    return RobotSpec(family=family, name=name, mjcf_path="x.xml", params={}, frames=["base"],
                     actuators=[f"a{i}" for i in range(nu)], limits={},
                     floors={"min_clearance_m": 0.1, "max_speed_frac": 0.5, "max_force_frac": 0.5},
                     runtime={"control_rate_hz": rate_hz}, perception={})


def _card(tid: str, split: str, source: str = "generated") -> TaskCard:
    pub = TaskPublic(tid, "rover2d", _robot(), 0, f"drive to the goal ({tid})", "go_to")
    return TaskCard(pub, TaskTest(tid, [{"type": "inside", "args": ["base", "goal"]}], [], 10.0), split, source)


def _program() -> Program:
    return Program([Stage([Term("pose_to", ["base", "goal"], {})], Term("dist_below", ["base", "goal"], {"d": 0.3}))])


def _oracle_json(d: Path, card: TaskCard, success: bool = True) -> None:
    save_json({"task_id": card.public.task_id, "family": card.public.family, "split": card.split,
               "source": card.source, "status": "ok", "best_program_json": _program().to_json(),
               "best_score": {"success": success, "score": 1.0 if success else 0.1}},
              d / f"{card.public.task_id.replace('/', '__')}.json")


def _stub_replay(card: TaskCard, program: Program, seed: int) -> tuple[Episode, dict]:
    T, nq, nu = 5, 3, 2
    frames = {"images": np.zeros((T, record.IMG_PX, record.IMG_PX, 3), np.uint8),
              "state": np.random.default_rng(seed).normal(size=(T, nq)).astype(np.float32),
              "actions": np.ones((T, nu), np.float32)}
    return Episode(card.public.task_id, "oracle", [program], {}, "done", 0.0), frames


def test_demos_train_split_only(tmp_path):
    odir = tmp_path / "oracle"
    odir.mkdir()
    cards = [_card("train_ok", "train"), _card("val_ok", "val"), _card("train_fail", "train"),
             _card("locomujoco/walk/0", "train", source="locomujoco")]
    for c in cards:
        _oracle_json(odir, c, success=c.public.task_id != "train_fail")
    out = record.demos(odir, cards, 2, out_dir=tmp_path / "demos", replay=_stub_replay)
    metas = [json.loads(p.read_text()) for p in sorted((out / "episodes").glob("*.json"))]
    assert {m["task_id"] for m in metas} == {"train_ok"}
    assert sorted(m["seed"] for m in metas) == [0, 1]
    assert all(m["kept"] and m["n_frames"] == 5 for m in metas)
    # resumable: a second call replays nothing
    calls = []
    record.demos(odir, cards, 2, out_dir=out, replay=lambda *a: calls.append(a) or _stub_replay(*a))
    assert calls == []
    # a card file outside the train split is refused even when its oracle record claims train
    _oracle_json(odir, _card("val_ok", "train"))
    record.demos(odir, cards, 2, out_dir=out, replay=_stub_replay)
    assert not list((out / "episodes").glob("val_ok*"))


def test_recorder_records_hold_segment():
    # frames stop when the program ends and resume (on the stop command) for the hold segment
    class _Mpc:
        status = "running"

        def step(self, qpos, qvel, scene):
            return np.zeros(2)

    class _Env:
        def render(self):
            return np.zeros((2, 2, 3), np.uint8)

    mpc = _Mpc()
    rec = record._Recorder(mpc, _Env(), 1)
    for st in ["running", "running", "done", "done"]:
        mpc.status = st
        rec.step(np.zeros(3), np.zeros(3), Scene([], None, 0.0))
    assert len(rec.actions) == 2
    rec.holding = True
    for _ in range(3):
        rec.step(np.zeros(3), np.zeros(3), Scene([], None, 0.0))
    assert len(rec.actions) == 5


def test_cat_trace_continues_counters():
    a = {"t_s": np.arange(3.0), "energy_J": np.array([0.0, 1.0, 2.0]), "floor_clips": np.full(3, 1.0),
         "entity_extent/box": np.ones(3), "entity_pose/base": np.zeros((3, 7))}
    b = {"t_s": np.arange(3.0, 5.0), "energy_J": np.array([0.5, 1.0]), "floor_clips": np.zeros(2),
         "entity_extent/box": np.ones(3), "entity_pose/base": np.ones((2, 7))}
    c = record._cat(a, b)
    np.testing.assert_allclose(c["t_s"], np.arange(5.0))
    np.testing.assert_allclose(c["energy_J"], [0, 1, 2, 2.5, 3])
    np.testing.assert_allclose(c["floor_clips"], 1.0)
    assert c["entity_extent/box"].shape == (3,) and c["entity_pose/base"].shape == (5, 7)


def test_camera_env_one_renderer_freed_in_own_context(monkeypatch):
    # a renderer left to the garbage collector frees its GL objects in the live renderer's context (corrupt r0 frames)
    import types
    import mujoco
    log = []

    class FakeRenderer:
        def __init__(self, m, *a, **k):
            self.m, self.scene = m, types.SimpleNamespace(ngeom=0, maxgeom=10)
            self._gl_context = types.SimpleNamespace(make_current=lambda: log.append(("current", m)))

        def update_scene(self, d, camera=None):
            pass

        def render(self):
            return np.zeros((2, 2, 3), np.uint8)

        def close(self):
            log.append(("close", self.m))

    monkeypatch.setattr(mujoco, "Renderer", FakeRenderer)
    monkeypatch.setattr(record.CameraEnv, "_renderer", None)
    monkeypatch.setattr(record.CameraEnv, "_render_model", None)
    envs = []
    for m in ("model_a", "model_b"):
        e = record.CameraEnv.__new__(record.CameraEnv)
        e.m, e.d, e.robot, e._static, e.robot_frames = m, None, _robot(), [], lambda: []
        e.render([])
        envs.append(e)
    assert record.CameraEnv._renderer.m == "model_b" and "_renderer" not in vars(envs[0])
    assert log == [("current", "model_a"), ("close", "model_a")]


def _demo_dir(tmp_path: Path, ids: list[str]) -> Path:
    d = tmp_path / "demos"
    record.demos(_oracle_dir(tmp_path, ids), [_card(t, "train") for t in ids], 1, out_dir=d, replay=_stub_replay)
    return d


def _oracle_dir(tmp_path: Path, ids: list[str]) -> Path:
    odir = tmp_path / "oracle"
    odir.mkdir()
    for t in ids:
        _oracle_json(odir, _card(t, "train"))
    return odir


def test_approved_ids_latest_verdict(tmp_path):
    r = tmp_path / "reviews"
    r.mkdir()
    (r / "a.jsonl").write_text('{"task_id": "c1", "verdict": "approve"}\n{"task_id": "c2", "verdict": "approve"}\n')
    (r / "b.json").write_text(json.dumps([{"task_id": "c2", "verdict": "reject"}, {"task_id": "c3", "approved": True},
                                          {"task_id": "c4", "approved": False}]))
    assert dataset.approved_ids(r) == {"c1", "c3"}
    assert dataset.approved_ids(tmp_path / "missing") == set()


def test_build_lerobot_only_approved(tmp_path, monkeypatch):
    import sys
    import types
    d = _demo_dir(tmp_path, ["c1", "c2", "c3"])
    rv = tmp_path / "reviews"
    rv.mkdir()
    with pytest.raises(ValueError):  # no reviews: nothing may be trained on
        dataset.build_lerobot(d, "x/y", reviews_dir=rv)
    (rv / "r.jsonl").write_text('{"task_id": "c1", "verdict": "approve"}\n{"task_id": "c2", "verdict": "reject"}\n')
    tasks = []

    class _DS:
        root = tmp_path / "lr"

        @classmethod
        def create(cls, **kw):
            return cls()

        def add_frame(self, f):
            tasks.append(f["task"])

        def save_episode(self):
            pass

    mod = types.ModuleType("lerobot.common.datasets.lerobot_dataset")
    mod.LeRobotDataset = _DS
    for name in ["lerobot", "lerobot.common", "lerobot.common.datasets"]:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    dataset.build_lerobot(d, "x/y", reviews_dir=rv)
    assert set(tasks) == {dataset.prompt_text("drive to the goal (c1)", _robot())} and len(tasks) == 5
    assert json.loads((d / "norm.json").read_text()).keys() == {"rover2d/rover2d"}


@pytest.mark.parametrize("family,nq,nu", DIMS)
def test_action_padding_roundtrip(family, nq, nu):
    rng = np.random.default_rng(0)
    emb = f"{family}/r{nq}"
    a = rng.normal(2.0, 3.0, size=(40, nu))
    q = rng.normal(-1.0, 0.5, size=(40, nq))
    stats = {emb: dataset.fit_stats(q, a)}
    pa = dataset.normalize_actions(stats, emb, a)
    ps = dataset.normalize_state(stats, emb, q)
    assert pa.shape == (40, dataset.ACTION_DIM) and ps.shape == (40, dataset.STATE_DIM)
    assert np.all(pa[:, nu:] == 0) and np.all(ps[:, nq:] == 0)
    np.testing.assert_allclose(dataset.denormalize_actions(stats, emb, pa), a, atol=1e-5)
    np.testing.assert_allclose(dataset.unpad(dataset.pad(a, dataset.ACTION_DIM), nu), a)


class _StubPolicy:
    def __init__(self, horizon: int = dataset.HORIZON):
        self.horizon, self.calls = horizon, []

    def infer(self, obs: dict) -> dict:
        self.calls.append(obs)
        return {"actions": np.zeros((self.horizon, dataset.ACTION_DIM), np.float32)}


@pytest.mark.parametrize("rate_hz,hold", [(20.0, 1), (100.0, 5), (200.0, 10)])
def test_executor_chunk_shape(rate_hz, hold):
    robot = _robot("arm", "panda", nu=8, rate_hz=rate_hz)
    emb = dataset.embodiment(robot)
    stats = {emb: dataset.fit_stats(np.ones((4, 9)), np.full((4, 8), 3.0))}
    pol = _StubPolicy()
    ex = VLAExecutor(pol, stats)
    img = np.zeros((dataset.IMG_PX, dataset.IMG_PX, 3), np.uint8)
    src = ex.act("pick up the red block", robot, Scene([], img, 0.0), None)
    assert isinstance(src, ActionChunkSource)
    chunk = src.next_chunk(Scene([], img, 0.0), np.zeros(9))
    assert chunk.shape == (dataset.HORIZON * hold, 8)
    np.testing.assert_allclose(chunk, 3.0, atol=1e-4)  # zeros in normalized space are the per-robot mean
    obs = pol.calls[0]
    assert obs["observation/state"].shape == (dataset.STATE_DIM,)
    assert obs["observation/image"].shape == (dataset.IMG_PX, dataset.IMG_PX, 3)
    assert obs["prompt"] == dataset.prompt_text("pick up the red block", robot)


def test_executor_unknown_embodiment_errors():
    from spec2mpc.core import ExecutorError
    ex = VLAExecutor(_StubPolicy(), {})
    with pytest.raises(ExecutorError):
        ex.act("go", _robot(), Scene([], None, 0.0), None)


@pytest.mark.slow
def test_record_one_rover_episode(tmp_path):
    # real replay and render of one BARN card with a go-to program (ideas8: MUJOCO_GL=osmesa or egl)
    from spec2mpc.core import load_json
    card = load_json(sorted(Path("data/v2/cards/train").glob("barn__*.json"))[0])
    goal = next(e for e in record.CameraEnv(card.public.robot).world_of(card.public)[1].entities if e.kind == "region"
                and e.id != "start")
    prog = Program([Stage([Term("pose_to", ["base", goal.id], {})], Term("timeout", [], {"t_s": 2.0}))])
    ep, fr = record.replay(card, prog, 0)
    assert fr["images"].shape[1:] == (dataset.IMG_PX, dataset.IMG_PX, 3) and fr["images"].std() > 0
    assert len(fr["state"]) == len(fr["actions"]) == len(fr["images"]) > 10
    # the program ends on its timeout, then HOLD_S of the stop command is recorded and the trace continues through it
    n_hold = len(fr["actions"]) - int(fr["hold_from"])
    assert abs(n_hold - round(record.HOLD_S * dataset.VLA_HZ)) <= 1
    assert ep.trace["t_s"][-1] > 2.0 + record.HOLD_S - 0.1


def test_remote_policy_roundtrip():
    import threading
    from spec2mpc.baselines.vla_v2 import RemotePolicy, modal_train
    pol = _StubPolicy()
    srv = modal_train.policy_server(pol, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        obs = {"observation/image": np.zeros((dataset.IMG_PX, dataset.IMG_PX, 3), np.uint8),
               "observation/state": np.ones(dataset.STATE_DIM, np.float32), "prompt": "arm panda: reach"}
        out = RemotePolicy(f"http://127.0.0.1:{srv.server_address[1]}").infer(obs)
    finally:
        srv.shutdown()
    assert out["actions"].shape == (dataset.HORIZON, dataset.ACTION_DIM)
    assert pol.calls[0]["prompt"] == "arm panda: reach" and isinstance(pol.calls[0]["prompt"], str)

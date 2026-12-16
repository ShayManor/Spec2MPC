"""Unit and offline E2E smoke tests for pi0.5 (openpi) & SmolVLA (lerobot) vla_v2 baselines."""
from __future__ import annotations

import ast
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

from spec2mpc.baselines.vla_v2 import dataset
from spec2mpc.baselines.vla_v2.executor import RemotePolicy, VLAChunks, VLAExecutor
from spec2mpc.baselines.vla_v2.smolvla import (
    DEFAULT_ACTION_KEY,
    DEFAULT_CAMERA_KEY,
    DEFAULT_STATE_KEY,
    EVAL_SEEDS,
    PLAN_SEEDS,
    SmolVLAChunks,
    SmolVLAExecutor,
    SmolVLASpecConfig,
    VLABaselineAdapter,
    build_lerobot_train_cli,
    build_smolvla_config,
    convert_spec2mpc_to_lerobot,
    is_holdout_leak,
    load_smolvla_executor,
    load_smolvla_spec_config,
    validate_disjoint_eval_seeds,
)
from spec2mpc.baselines.vla_v2.train_prep import (
    generate_training_commands,
    main as train_prep_main,
    run_smoke_check,
    validate_demo_dir,
    validate_lerobot_export,
    validate_norm_stats,
)
from spec2mpc.core import ActionChunkSource, ExecutorError, RobotSpec, Scene

EMBODIMENT_DIMS = [
    ("arm", "sawyer", 7, 4, 20.0),
    ("arm", "panda", 9, 8, 100.0),
    ("rover2d", "rover2d", 3, 2, 100.0),
    ("mobile_manipulator", "stretch", 24, 8, 200.0),
]

STANDARD_EPISODE_KEYS = {
    "baseline",
    "variant",
    "benchmark",
    "episode_id",
    "seed",
    "success",
    "final_success",
    "score",
    "collisions",
    "min_clearance_m",
    "wall_s",
    "api_cost_usd",
    "tokens_in",
    "tokens_out",
    "metadata",
}


def _robot(family: str = "rover2d", name: str = "rover2d", nu: int = 2, rate_hz: float = 100.0) -> RobotSpec:
    return RobotSpec(
        family=family,
        name=name,
        mjcf_path=f"{name}.xml",
        params={},
        frames=["base"],
        actuators=[f"a{i}" for i in range(nu)],
        limits={},
        floors={"min_clearance_m": 0.1, "max_speed_frac": 0.5, "max_force_frac": 0.5},
        runtime={"control_rate_hz": rate_hz},
        perception={},
    )


class _StubPolicy:
    def __init__(self, horizon: int = dataset.HORIZON, fill: float = 0.0):
        self.horizon = horizon
        self.fill = fill
        self.calls: list[dict] = []

    def infer(self, obs: dict) -> dict:
        self.calls.append(obs)
        return {"actions": np.full((self.horizon, dataset.ACTION_DIM), self.fill, dtype=np.float32)}


def _write_demo_bundle(
    base: Path,
    *,
    task_id: str = "barn/world_12_train",
    family: str = "rover2d",
    robot_name: str = "rover2d",
    nq: int = 3,
    nu: int = 2,
    rate_hz: float = 100.0,
    source: str = "generated",
    approved: bool = True,
    n_frames: int = 6,
) -> tuple[Path, Path]:
    demo_dir = base / "demos"
    ep_dir = demo_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    reviews_dir = base / "reviews"
    reviews_dir.mkdir(parents=True, exist_ok=True)

    robot = _robot(family=family, name=robot_name, nu=nu, rate_hz=rate_hz)
    rng = np.random.default_rng(7)
    stem = task_id.replace("/", "__") + "__s0"
    np.savez_compressed(
        ep_dir / f"{stem}.npz",
        state=rng.normal(size=(n_frames, nq)).astype(np.float32),
        actions=rng.normal(size=(n_frames, nu)).astype(np.float32),
        images=rng.integers(0, 255, size=(n_frames, dataset.IMG_PX, dataset.IMG_PX, 3), dtype=np.uint8),
    )
    meta = {
        "task_id": task_id,
        "seed": 0,
        "family": family,
        "robot": robot_name,
        "embodiment": dataset.embodiment(robot),
        "source": source,
        "command": f"execute {task_id}",
        "prompt": dataset.prompt_text(f"execute {task_id}", robot),
        "hold": dataset.hold_steps(robot),
        "status": "done",
        "n_frames": n_frames,
        "kept": True,
    }
    (ep_dir / f"{stem}.json").write_text(json.dumps(meta))
    verdict = "approve" if approved else "reject"
    with (reviews_dir / "reviews.jsonl").open("a") as f:
        f.write(json.dumps({"task_id": task_id, "verdict": verdict}) + "\n")
    return demo_dir, reviews_dir


@pytest.mark.parametrize("family,name,nq,nu,rate_hz", EMBODIMENT_DIMS)
def test_pad_unpad_normalize_roundtrip(family: str, name: str, nq: int, nu: int, rate_hz: float):
    rng = np.random.default_rng(0)
    robot = _robot(family=family, name=name, nu=nu, rate_hz=rate_hz)
    emb = dataset.embodiment(robot)
    q = rng.normal(-0.5, 0.8, size=(32, nq)).astype(np.float32)
    a = rng.normal(1.2, 2.5, size=(32, nu)).astype(np.float32)
    stats = {emb: dataset.fit_stats(q, a)}

    nq_pad = dataset.normalize_state(stats, emb, q)
    na_pad = dataset.normalize_actions(stats, emb, a)
    assert nq_pad.shape == (32, dataset.STATE_DIM)
    assert na_pad.shape == (32, dataset.ACTION_DIM)
    assert np.all(nq_pad[:, nq:] == 0.0)
    assert np.all(na_pad[:, nu:] == 0.0)

    a_rec = dataset.denormalize_actions(stats, emb, na_pad)
    np.testing.assert_allclose(a_rec, a, atol=1e-5)
    np.testing.assert_allclose(dataset.unpad(dataset.pad(a, dataset.ACTION_DIM), nu), a)


@pytest.mark.parametrize("executor_cls", [VLAExecutor, SmolVLAExecutor])
@pytest.mark.parametrize("rate_hz,expected_hold", [(20.0, 1), (100.0, 5), (200.0, 10)])
def test_pi05_and_smolvla_action_chunking(executor_cls, rate_hz: float, expected_hold: int):
    robot = _robot("arm", "panda", nu=8, rate_hz=rate_hz)
    emb = dataset.embodiment(robot)
    stats = {emb: dataset.fit_stats(np.ones((4, 9)), np.full((4, 8), 2.5))}
    pol = _StubPolicy(horizon=dataset.HORIZON, fill=0.0)
    ex = executor_cls(pol, stats)
    img = np.zeros((dataset.IMG_PX, dataset.IMG_PX, 3), dtype=np.uint8)
    src = ex.act("pick up the puck", robot, Scene([], img, 0.0), None)
    assert isinstance(src, ActionChunkSource)
    assert isinstance(src, (VLAChunks, SmolVLAChunks))

    chunk = src.next_chunk(Scene([], img, 0.0), np.zeros(9, dtype=np.float32))
    assert chunk.shape == (dataset.HORIZON * expected_hold, 8)
    np.testing.assert_allclose(chunk, 2.5, atol=1e-4)
    assert pol.calls[0]["prompt"] == dataset.prompt_text("pick up the puck", robot)


def test_unknown_embodiment_raises_executor_error():
    pol = _StubPolicy()
    for ex in (VLAExecutor(pol, {}), SmolVLAExecutor(pol, {})):
        with pytest.raises(ExecutorError):
            ex.act("go", _robot(), Scene([], None, 0.0), None)


def test_yaml_configs_and_smolvla_config_builder(monkeypatch):
    pi_cfg = yaml.safe_load(Path("configs/v2/baselines/vla_pi05.yaml").read_text())
    smol_raw = yaml.safe_load(Path("configs/v2/baselines/vla_smolvla.yaml").read_text())
    assert pi_cfg["baseline"] == "finetuned_vla"
    assert smol_raw["baseline"] == "finetuned_vla"
    assert tuple(pi_cfg["evaluation"]["eval_seeds"]) == EVAL_SEEDS
    assert tuple(smol_raw["evaluation"]["eval_seeds"]) == EVAL_SEEDS

    spec = load_smolvla_spec_config("configs/v2/baselines/vla_smolvla.yaml")
    assert spec.n_action_steps == dataset.HORIZON
    assert spec.chunk_size == 50
    cli = build_lerobot_train_cli(spec, "spec2mpc/smolvla_v2_r0", "/tmp/out")
    assert cli[0] == "lerobot-train" and "--policy.path=lerobot/smolvla_base" in cli

    # Mock official lerobot config classes to verify build_smolvla_config without installing lerobot
    class _FakeFeature:
        def __init__(self, type, shape):
            self.type, self.shape = type, shape

    class _FakeSmolVLAConfig:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.validated = False

        def validate_features(self):
            assert self.n_action_steps <= self.chunk_size
            assert DEFAULT_CAMERA_KEY in self.input_features
            assert DEFAULT_STATE_KEY in self.input_features
            assert DEFAULT_ACTION_KEY in self.output_features
            self.validated = True

    cfg_mod = types.ModuleType("lerobot.configs")
    cfg_mod.FeatureType = types.SimpleNamespace(VISUAL="VISUAL", STATE="STATE", ACTION="ACTION")
    cfg_mod.PolicyFeature = _FakeFeature
    smol_cfg_mod = types.ModuleType("lerobot.policies.smolvla.configuration_smolvla")
    smol_cfg_mod.SmolVLAConfig = _FakeSmolVLAConfig

    for name in ("lerobot", "lerobot.policies", "lerobot.policies.smolvla"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.configs", cfg_mod)
    monkeypatch.setitem(sys.modules, "lerobot.policies.smolvla.configuration_smolvla", smol_cfg_mod)

    built = build_smolvla_config(spec)
    assert built.validated is True
    assert built.max_action_dim == dataset.ACTION_DIM


def test_convert_spec2mpc_to_lerobot_offline_and_mocked(tmp_path: Path, monkeypatch):
    demo_dir, reviews_dir = _write_demo_bundle(tmp_path, task_id="barn/world_12_train", approved=True)

    # 1) Offline v2.1 export (no lerobot dependency)
    exp = convert_spec2mpc_to_lerobot(
        demo_dir,
        "spec2mpc/test_smolvla",
        out_dir=tmp_path / "lr_offline",
        reviews_dir=reviews_dir,
        use_lerobot_writer=False,
    )
    assert exp["writer_mode"] == "offline_v21"
    assert exp["n_episodes"] == 1 and exp["n_frames"] == 6
    rep = validate_lerobot_export(exp["root"], expected_camera_key=DEFAULT_CAMERA_KEY)
    assert rep["ok"] is True

    # 2) Mocked official LeRobotDataset writer
    recorded_frames: list[dict] = []

    class _MockLeRobotDS:
        root = tmp_path / "lr_official"

        @classmethod
        def create(cls, **kw):
            assert DEFAULT_CAMERA_KEY in kw["features"]
            assert DEFAULT_STATE_KEY in kw["features"]
            assert DEFAULT_ACTION_KEY in kw["features"]
            return cls()

        def add_frame(self, frame: dict):
            recorded_frames.append(frame)

        def save_episode(self):
            pass

    lr_ds_mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
    lr_ds_mod.LeRobotDataset = _MockLeRobotDS
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", lr_ds_mod)

    exp2 = convert_spec2mpc_to_lerobot(
        demo_dir,
        "spec2mpc/test_smolvla",
        out_dir=tmp_path / "lr_official",
        reviews_dir=reviews_dir,
        use_lerobot_writer=True,
    )
    assert exp2["writer_mode"] == "lerobot"
    assert len(recorded_frames) == 6
    assert recorded_frames[0][DEFAULT_ACTION_KEY].shape == (dataset.ACTION_DIM,)


def test_remote_policy_http_loopback_pi05_and_smolvla(tmp_path: Path):
    import io

    pol = _StubPolicy(horizon=dataset.HORIZON, fill=0.0)

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            z = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
            obs = {k: z[k] for k in z.files}
            obs["prompt"] = str(obs["prompt"])
            act = np.asarray(pol.infer(obs)["actions"], dtype=np.float32)
            buf = io.BytesIO()
            np.savez(buf, actions=act)
            self.send_response(200)
            self.send_header("Content-Length", str(buf.tell()))
            self.end_headers()
            self.wfile.write(buf.getvalue())

        def log_message(self, *args) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        robot = _robot("arm", "sawyer", nu=4, rate_hz=20.0)
        emb = dataset.embodiment(robot)
        stats = {emb: dataset.fit_stats(np.zeros((4, 7)), np.full((4, 4), 1.5))}
        norm_path = tmp_path / "norm.json"
        norm_path.write_text(json.dumps(stats))

        img = np.zeros((dataset.IMG_PX, dataset.IMG_PX, 3), dtype=np.uint8)
        sc = Scene([], img, 0.0)

        # pi0.5 RemotePolicy
        pi_ex = VLAExecutor(RemotePolicy(url), stats)
        pi_chunk = pi_ex.act("reach", robot, sc, None).next_chunk(sc, np.zeros(7, dtype=np.float32))
        assert pi_chunk.shape == (dataset.HORIZON, 4)
        np.testing.assert_allclose(pi_chunk, 1.5, atol=1e-4)

        # SmolVLA RemotePolicy via load_smolvla_executor
        smol_ex = load_smolvla_executor(url, norm_path, config_path="configs/v2/baselines/vla_smolvla.yaml")
        smol_chunk = smol_ex.act("reach", robot, sc, None).next_chunk(sc, np.zeros(7, dtype=np.float32))
        assert smol_chunk.shape == (dataset.HORIZON, 4)
        np.testing.assert_allclose(smol_chunk, 1.5, atol=1e-4)
        assert len(pol.calls) == 2
    finally:
        srv.shutdown()


def test_5seed_standardized_adapter_and_seed_disjointness():
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_eval_seeds((0, 100), PLAN_SEEDS)

    robot = _robot("rover2d", "rover2d", nu=2, rate_hz=100.0)
    emb = dataset.embodiment(robot)
    stats = {emb: dataset.fit_stats(np.zeros((4, 3)), np.zeros((4, 2)))}
    adapter = VLABaselineAdapter(SmolVLAExecutor(_StubPolicy(), stats), model_family="smolvla")
    tasks = [{"task_id": "barn/world_12_train", "robot": robot, "command": "go to goal"}]

    def _rollout(ex, task, seed):
        sc = Scene([], np.zeros((dataset.IMG_PX, dataset.IMG_PX, 3), dtype=np.uint8), 0.0)
        ch = ex.act(task["command"], task["robot"], sc, None).next_chunk(sc, np.zeros(3, dtype=np.float32))
        assert ch.shape == (dataset.HORIZON * 5, 2)
        return {"success": seed % 2 == 0, "score": 1.0 if seed % 2 == 0 else 0.25, "collisions": 0, "min_clearance_m": 0.4}

    rows = adapter.evaluate_5seed(tasks, _rollout, benchmark="barn")
    assert [r["seed"] for r in rows] == list(EVAL_SEEDS)
    for r in rows:
        assert STANDARD_EPISODE_KEYS.issubset(r.keys())
        assert r["api_cost_usd"] == 0.0 and r["tokens_in"] == 0 and r["tokens_out"] == 0


def test_train_prep_smoke_check_and_command_generation(capsys):
    res = run_smoke_check(
        "both",
        pi05_config="configs/v2/baselines/vla_pi05.yaml",
        smolvla_config="configs/v2/baselines/vla_smolvla.yaml",
    )
    assert res["ok"] is True
    assert res["steps_verified"] == ["record", "norm", "dataset-pack", "config-build", "inference-loop"]
    assert res["eval_episodes_per_model"] == {"pi05": 10, "smolvla": 10}

    rc = train_prep_main(["--model", "both", "--smoke-check", "--emit-commands", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert "pi05" in payload["commands"] and "smolvla" in payload["commands"]
    assert "#SBATCH" in payload["commands"]["pi05"]["slurm_script"]
    assert "lerobot-train" in payload["commands"]["smolvla"]["commands"]["colab_train"]

    cmds = generate_training_commands("both", repo_id="spec2mpc/r0", demo_dir="data/v2/vla/r0", out_dir="out")
    assert "ShayManor/Spec2MPC" in cmds["smolvla"]["commands"]["hf_sync"]


def test_zero_leakage_holdouts_and_ast_rubric_guard(tmp_path: Path):
    # 1) Unseen robot holdout rejection (spot, ur5e, omni) & noncommercial source rejection
    for bad_robot in ("spot", "ur5e", "omni"):
        assert is_holdout_leak({"embodiment": f"fam/{bad_robot}"}) is not None
        d, rv = _write_demo_bundle(tmp_path / bad_robot, task_id=f"test/{bad_robot}_0", robot_name=bad_robot)
        rep = validate_demo_dir(d, check_holdout=True)
        assert rep["ok"] is False
        with pytest.raises(ValueError, match="holdout leakage"):
            convert_spec2mpc_to_lerobot(d, "spec2mpc/bad", reviews_dir=rv, use_lerobot_writer=False)

    # 2) MT10 exclusion when forbid_mt10=True
    d_mt, _ = _write_demo_bundle(
        tmp_path / "mt10",
        task_id="metaworld/reach-v3/ep0",
        family="arm",
        robot_name="sawyer",
        nq=7,
        nu=4,
        rate_hz=20.0,
        source="metaworld",
    )
    assert validate_demo_dir(d_mt, check_holdout=True, forbid_mt10=True)["ok"] is False

    # 3) Norm stats holdout rejection
    bad_norm = tmp_path / "bad_norm.json"
    bad_norm.write_text(json.dumps({"quadruped/spot": dataset.fit_stats(np.zeros((4, 3)), np.zeros((4, 2)))}))
    assert validate_norm_stats(bad_norm, check_holdout=True)["ok"] is False

    # 4) AST check: ZERO imports of spec2mpc.rubric / eval / oracle and ZERO "cards/test"
    for path in (
        Path("spec2mpc/baselines/vla_v2/smolvla.py"),
        Path("spec2mpc/baselines/vla_v2/train_prep.py"),
    ):
        txt = path.read_text()
        assert "cards/test" not in txt
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("spec2mpc.rubric", "spec2mpc.eval", "spec2mpc.oracle"))

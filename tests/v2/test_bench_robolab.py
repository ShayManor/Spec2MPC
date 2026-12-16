import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.bench import BenchObs, BenchSimEnv, HoldController, run_episode
from spec2mpc.bench.robolab import (cam_pose_in_base, quat_mul, quat_rotate, replica_qpos, to_droid_action)
from spec2mpc.core import Entity, Program, RobotSpec, Scene, Stage, Term
from spec2mpc.orchestrator import RecordedAgent

ROOT = Path(__file__).parent.parent.parent
ENV_DIR = ROOT / "envs" / "robolab"
PANDA = RobotSpec("arm", "panda", "panda.xml", {}, ["ee"], [f"actuator{i}" for i in range(1, 9)], {}, {}, {}, {})
SECRET = "hidden_predicate_threshold_0.123"


def _stub_app():
    spec = importlib.util.spec_from_file_location("stub_executor", ENV_DIR / "stub_executor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.create_app()


@pytest.fixture(scope="module")
def server_url():
    from werkzeug.serving import make_server

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = make_server("127.0.0.1", port, _stub_app(), threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


class FakeBench:
    """BenchEnv with a first-order joint plant; succeeds when the gripper control stays open for `need` steps."""

    def __init__(self, need: int = 10, horizon: int = 200):
        self.name, self.robot, self.control_dt_s = "FakeTask", PANDA, 1 / 15
        self.max_s, self.need, self.horizon = horizon / 15, need, horizon
        self.secret = SECRET  # stands in for the benchmark's success test; must never leave the adapter

    def _obs(self) -> BenchObs:
        return BenchObs(np.zeros((4, 6, 3), np.uint8), None, None, None, self.q.copy(), np.zeros(9),
                        self.k * self.control_dt_s)

    def reset(self, seed: int) -> BenchObs:
        self.q, self.k, self.open_steps, self.ctrls = np.full(9, 0.1), 0, 0, []
        return self._obs()

    def step(self, ctrl):
        a = to_droid_action(ctrl)
        self.ctrls.append(a)
        self.q[:7] += 0.5 * (a[:7] - self.q[:7])
        self.open_steps += int(a[7] < 0.5)
        self.k += 1
        return self._obs(), self.open_steps >= self.need or self.k >= self.horizon

    def result(self) -> dict:
        ok = self.open_steps >= self.need
        return {"success": ok, "score": 1.0 if ok else self.open_steps / self.need, "info": {"bench_term_step": self.k}}


def _perceive(obs, robot):
    return Scene([], obs.rgb, obs.t_s)


def _hold(robot):
    return HoldController(robot, 1 / 15, 255.0)


def test_droid_action_mapping():
    q = np.arange(7) * 0.1
    np.testing.assert_allclose(to_droid_action(np.r_[q, 255.0]), np.r_[q, 0.0], atol=1e-6)  # open
    np.testing.assert_allclose(to_droid_action(np.r_[q, 0.0])[7], 1.0)  # closed
    assert to_droid_action(np.r_[q, 255.0]).shape == (8,)


def test_replica_qpos():
    q = replica_qpos(np.arange(7) * 0.1, np.array([0.0]))
    assert q.shape == (9,) and q[7] == q[8] == pytest.approx(0.04)
    assert replica_qpos(np.zeros(7), np.array([1.0]))[7] == pytest.approx(0.0)


def test_cam_pose_opengl_to_opencv_in_base():
    # OpenGL camera with identity world orientation looks along -z; in OpenCV axes its z (forward) is world -z
    base_pos, base_quat = np.array([1.0, 0.0, 0.0]), np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    p = cam_pose_in_base(np.array([1.0, 2.0, 3.0]), np.array([1.0, 0, 0, 0]), base_pos, base_quat)
    np.testing.assert_allclose(p[:3], [2.0, 0.0, 3.0], atol=1e-9)  # base yawed +90 deg
    fwd = quat_rotate(quat_mul(base_quat, p[3:]), np.array([0, 0, 1.0]))  # back to world
    np.testing.assert_allclose(fwd, [0, 0, -1.0], atol=1e-9)
    assert np.linalg.norm(p[3:]) == pytest.approx(1.0)


def test_one_episode_through_server(server_url, tmp_path):
    bench = FakeBench(need=10)
    out = run_episode(bench, server_url, "stub", "put the banana in the bowl", bench="fake", perceive=_perceive,
                      make_controller=_hold, agent=RecordedAgent(["put the banana in the bowl"]),
                      results_dir=tmp_path)
    assert out["success"] is True and out["score"] == 1.0
    assert out["info"]["n_commands"] == 1 and out["info"]["statuses"] == ["bench_done"]
    np.testing.assert_allclose(bench.ctrls[0][:7], 0.1)  # hold program kept the arm at its start pose
    rows = (tmp_path / "fake" / "stub.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["success"] is True


def test_program_ends_then_next_command(server_url, tmp_path):
    # the hold program ends at its 3 s timeout (45 steps); the agent then issues a second command
    bench = FakeBench(need=60)
    out = run_episode(bench, server_url, "stub", "goal", bench="fake", perceive=_perceive, make_controller=_hold,
                      agent=RecordedAgent(["a", "b"]), results_dir=tmp_path)
    assert out["info"]["statuses"] == ["done", "bench_done"] and out["success"]


def test_bench_done_stops_later_commands(server_url, tmp_path):
    bench = FakeBench(need=5)
    out = run_episode(bench, server_url, "stub", "goal", bench="fake", perceive=_perceive, make_controller=_hold,
                      agent=RecordedAgent(["a", "b", "c"]), results_dir=tmp_path)
    assert out["info"]["statuses"] == ["bench_done", "bench_done", "bench_done"]
    assert out["info"]["bench_steps"] == 5


def test_executor_error_reported(tmp_path):
    def post(url, payload):
        return 500, {"error": "invalid_program"}

    bench = FakeBench()
    out = run_episode(bench, "http://unused", "stub", "goal", bench="fake", perceive=_perceive, make_controller=_hold,
                      agent=RecordedAgent(["a"]), post=post, results_dir=tmp_path)
    assert out["info"]["statuses"] == ["executor_error:invalid_program"] and out["success"] is False


def test_invalid_reference_stops_without_stepping():
    class Dropped(HoldController):
        def step(self, qpos, qvel, scene):
            self.status = "invalid_reference"
            return np.zeros(8)

    env = BenchSimEnv(FakeBench(), _perceive, lambda r: Dropped(r, 1 / 15))
    env.reset(0)
    ep = env.run_program(Program([Stage([], Term("timeout", [], {"t_s": 1.0}))]), 5.0)
    assert ep.status == "invalid_reference" and env.n_steps == 0


def test_adapters_never_export_tests(server_url, tmp_path):
    out = run_episode(FakeBench(), server_url, "stub", "goal", bench="fake", perceive=_perceive,
                      make_controller=_hold, agent=RecordedAgent(["a"]), results_dir=tmp_path)
    assert set(out) == {"success", "score", "info"}
    assert SECRET not in json.dumps(out) and SECRET not in (tmp_path / "fake" / "stub.jsonl").read_text()


def test_adapter_module_has_no_isaac_imports_at_top():
    # spec2mpc.bench.robolab must import without Isaac Sim; Isaac imports are deferred
    assert "isaaclab" not in sys.modules and "robolab" not in sys.modules


HAS_ISAAC = importlib.util.find_spec("isaaclab") is not None


@pytest.mark.slow
@pytest.mark.requires_robolab
@pytest.mark.skipif(not HAS_ISAAC, reason="needs the Isaac Lab 2.2.0 container on an RTX 48 GB GPU")
def test_robolab_one_task_runs(server_url, tmp_path):
    r = subprocess.run([sys.executable, str(ENV_DIR / "smoke.py"), "--task", "BananaInBowlTask", "--headless",
                        "--executor-url", server_url, "--results-dir", str(tmp_path)],
                       capture_output=True, text=True, timeout=3600, env=os.environ)
    line = [s for s in r.stdout.splitlines() if s.startswith("RESULT ")]
    assert r.returncode == 0 and line, r.stdout[-3000:] + r.stderr[-3000:]
    out = json.loads(line[0][len("RESULT "):])
    assert isinstance(out["success"], bool) and 0.0 <= out["score"] <= 1.0


def _fake_worker(tmp_path):
    # a socket server speaking the robolab_worker.py protocol over a 2-step episode
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port, seen = srv.getsockname()[1], []

    def obs(k, done=False):
        np.save(tmp_path / f"rgb{k}.npy", np.full((4, 6, 3), k, np.uint8))
        np.save(tmp_path / f"depth{k}.npy", np.ones((4, 6), np.float32))
        return {"qpos": [0.1 * k] * 9, "qvel": [0.0] * 9, "t_s": k / 15, "done": done,
                "rgb": str(tmp_path / f"rgb{k}.npy"), "depth": str(tmp_path / f"depth{k}.npy"),
                "K": np.eye(3).tolist(), "cam_pose": [0, 0, 0, 1, 0, 0, 0]}

    def run():
        conn, _ = srv.accept()
        f, k = conn.makefile("rw"), 0
        for line in f:
            req = json.loads(line)
            seen.append(req)
            cmd = req["cmd"]
            if cmd == "open":
                rep = {"name": "Fake-v0", "instruction": "put the cube in the bin", "control_dt_s": 1 / 15,
                       "max_s": 2.0}
            elif cmd == "reset":
                k, rep = 0, obs(0)
            elif cmd == "step":
                k += 1
                rep = obs(k, done=k >= 2)
            elif cmd == "result":
                rep = {"success": True, "score": 1.0, "info": {"bench_term_step": 2}}
            elif cmd == "bad":
                rep = {"error": "ValueError: nope"}
            else:
                rep = {"ok": True}
            f.write(json.dumps(rep) + "\n")
            f.flush()
            if cmd == "close":
                break
        conn.close()
        srv.close()

    threading.Thread(target=run, daemon=True).start()
    return port, seen


def test_worker_env_protocol(tmp_path):
    from spec2mpc.bench.robolab import RoboLabWorker, RoboLabWorkerEnv

    port, seen = _fake_worker(tmp_path)
    w = RoboLabWorker(port, connect_s=5.0)
    env = RoboLabWorkerEnv(w, "FakeTask", PANDA)
    assert (env.name, env.instruction, env.max_s) == ("Fake-v0", "put the cube in the bin", 2.0)
    o = env.reset(0)
    assert o.rgb.shape == (4, 6, 3) and o.depth.shape == (4, 6) and o.qpos.shape == (9,) and not env.done
    o, done = env.step(np.arange(8.0))
    assert not done and o.rgb[0, 0, 0] == 1 and o.t_s == pytest.approx(1 / 15)
    _, done = env.step(np.zeros(8))
    assert done and env.done
    assert env.result()["success"] is True
    assert seen[0] == {"cmd": "open", "task": "FakeTask", "seed": 0}
    assert seen[2]["ctrl"] == list(np.arange(8.0))
    with pytest.raises(RuntimeError, match="nope"):
        w.call("bad")
    w.close()


def _run_bench_mod():
    spec = importlib.util.spec_from_file_location("run_bench", ENV_DIR / "run_bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_goal_labels_add_content_words():
    labels = _run_bench_mod().goal_labels("Pick up the two bagels from the table and place them onto the plate")
    assert "bagel" in labels and "plate" in labels
    assert not {"pick", "up", "two", "the", "table", "place"} & set(labels)


def test_goal_labels_join_colors_to_their_noun():
    # OWLv2 on round 5 frames: "yellow bottle" scored 0.24 to 0.29 where "bottle" scored 0.08
    gl = _run_bench_mod().goal_labels
    assert {"yellow block", "red block"} <= set(gl("Stack the yellow block on the red block"))
    assert {"red cube", "blue cube"} <= set(gl("Put the red and blue cubes in the bowl"))
    assert "green block" in gl("Pick up the block that is green")
    assert not [x for x in gl("Put the mustard in the left bin") if " " in x]  # no color, no phrase


def test_detect_names_a_box_by_its_color_phrase(monkeypatch):
    # OWLv2 keeps one label per box (its best query): on round 6 Stack frames "block" (0.43) beat "yellow block"
    # (0.39) on the yellow block, so a color phrase above threshold on the same box now names it
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from spec2mpc.perception.v2 import image_stack as st
    labels = ["block", "yellow block", "red block"]
    p = torch.tensor([[0.43, 0.39, 0.11], [0.32, 0.11, 0.05], [0.30, 0.10, 0.31], [0.05, 0.40, 0.02]])
    boxes = [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]]

    class Proc:
        def __call__(self, **kw):
            return SimpleNamespace(to=lambda dev: {})

        def post_process_grounded_object_detection(self, out, threshold, target_sizes, text_labels):
            keep = p.max(-1).values > threshold  # the transformers rule: best query per box, strict threshold
            return [{"scores": p.max(-1).values[keep], "boxes": torch.tensor(boxes, dtype=torch.float)[keep],
                     "text_labels": [text_labels[0][i] for i in p.argmax(-1)[keep]]}]

    model = lambda **kw: SimpleNamespace(logits=torch.logit(p)[None])  # noqa: E731
    monkeypatch.setitem(st._CACHE, "fake", (Proc(), model, "cpu"))
    got = {int(b[0]): lab for lab, _, b in st.detect(np.zeros((10, 80, 3), np.uint8), labels, 0.15, "fake")}
    assert got == {0: "yellow block", 20: "block", 40: "red block", 60: "yellow block"}  # 0.11 stays below 0.15


def test_tool_tcp_ee_follows_the_hand_axis(tmp_path, monkeypatch):
    # bench ee: TCP_M along the hand's z axis from the flange at any arm pose (the old world-z shift was only right
    # for a vertical approach); robot frames are read from the registry by name, so the test restores it
    import mujoco

    from spec2mpc.robots.v2 import load_robot, robot_frames_as_entities
    from spec2mpc.robots.v2.registry import _member

    try:
        base = load_robot("arm", "panda", None)
    except Exception as e:
        pytest.skip(f"panda unavailable: {e}")
    monkeypatch.setitem(_member("arm", "panda"), "frames", dict(_member("arm", "panda")["frames"]))
    rb = _run_bench_mod()
    r = rb.tool_tcp_robot(base, tmp_path)
    m = mujoco.MjModel.from_xml_path(r.mjcf_path)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    d.qpos[:7] += [0.4, -0.3, 0.2, 0.5, -0.6, 0.9, 0.3]  # hand tilted away from vertical
    mujoco.mj_kinematics(m, d)
    hand = m.body("hand").id
    want = d.xpos[hand] + d.xmat[hand].reshape(3, 3)[:, 2] * rb.TCP_M
    ee = {e.id: e for e in robot_frames_as_entities(r, d.qpos.copy())}["ee"]
    assert abs(d.xmat[hand].reshape(3, 3)[2, 2]) < 0.95
    assert np.allclose(ee.pose[:3], want, atol=1e-6) and rb.TCP_M == pytest.approx(0.1584)


def test_tool_tcp_robot_takes_the_isaac_droid_drive(tmp_path, monkeypatch):
    # the bench copy is built from registry.robot_mjspec (the round-2 copy loaded panda.xml's stock gripper and lost
    # the sites); its arm servos are the Isaac DROID drive (kp 400, kv 80, no joint damping, no gravity: the registry
    # servos ran seconds ahead of the Isaac arm), each site once, and ee is the Robotiq TCP site
    import mujoco

    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.robots.v2.registry import _member, _nominal_model, frame_ref, robot_mjspec

    try:
        base = load_robot("arm", "panda", None)
    except Exception as e:
        pytest.skip(f"panda unavailable: {e}")
    monkeypatch.setitem(_member("arm", "panda"), "frames", dict(_member("arm", "panda")["frames"]))
    r = _run_bench_mod().tool_tcp_robot(base, tmp_path)
    m, ref = robot_mjspec(r.mjcf_path).compile(), _nominal_model(base.mjcf_path)
    assert np.allclose(m.actuator_gainprm[:7, 0], 400.0) and np.allclose(m.actuator_biasprm[:7, 1:3], [-400.0, -80.0])
    assert np.allclose(m.actuator_gainprm[7], ref.actuator_gainprm[7]) and np.allclose(m.actuator_biasprm[7], ref.actuator_biasprm[7])
    assert np.allclose(m.dof_damping[:7], 0.0) and np.allclose(m.dof_damping[7:], ref.dof_damping[7:])
    assert np.allclose(m.opt.gravity, 0.0)
    names = [m.site(i).name for i in range(m.nsite)]
    assert sorted(names) == ["bench_tcp", "tcp"] and frame_ref(r, "ee") == ("site", "bench_tcp")
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    Rh, Rt = d.body("hand").xmat.reshape(3, 3), d.site("bench_tcp").xmat.reshape(3, 3)
    u = Rh @ [np.cos(_run_bench_mod().ROBOTIQ_YAW_RAD), np.sin(_run_bench_mod().ROBOTIQ_YAW_RAD), 0.0]
    assert np.allclose(Rt[:, 1], -u, atol=1e-5) and np.allclose(Rt[:, 2], Rh[:, 2])  # ee y = the Robotiq opening axis


def test_bench_replica_tracks_the_measured_isaac_arm(tmp_path, monkeypatch):
    # Isaac DROID arm step response measured on RoboLab (fixtures/robolab_isaac_step.json): the bench copy follows it
    # within 0.01 rad RMS; the registry servos the bench used through round 4 ran ahead of it (0.04 rad RMS)
    import json

    import mujoco

    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.robots.v2.registry import _member, robot_mjspec

    try:
        base = load_robot("arm", "panda", None)
    except Exception as e:
        pytest.skip(f"panda unavailable: {e}")
    monkeypatch.setitem(_member("arm", "panda"), "frames", dict(_member("arm", "panda")["frames"]))
    f = json.loads((Path(__file__).parent / "fixtures" / "robolab_isaac_step.json").read_text())
    q_isaac = np.array(f["q_isaac"])  # [T + 1, 7]

    def rms(m):
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        d = mujoco.MjData(m)
        d.qpos[:7], d.qpos[7:9], d.ctrl[:7], d.ctrl[7] = f["q0"], 0.04, f["q0"], 255.0
        q = [d.qpos[:7].copy()]
        for u in f["ctrl"]:
            d.ctrl[:7] = u
            for _ in range(round(f["control_dt_s"] / m.opt.timestep)):
                mujoco.mj_step(m, d)
            q.append(d.qpos[:7].copy())
        return float(np.sqrt(np.mean((np.array(q) - q_isaac) ** 2)))
    bench = rms(mujoco.MjModel.from_xml_path(_run_bench_mod().tool_tcp_robot(base, tmp_path).mjcf_path))
    registry = rms(robot_mjspec(base.mjcf_path).compile())
    assert bench < 0.01 and registry > 0.03


def test_bench_solver_rolls_out_at_the_plant_step(tmp_path, monkeypatch):
    # at the 15 Hz bench rate the planner rolls out at the plant timestep (a 1/15 s step mispredicts the panda servo
    # speeds and froze the arm) and samples one bench period of servo lead
    import dataclasses

    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.robots.v2.registry import _member

    try:
        base = load_robot("arm", "panda", None)
    except Exception as e:
        pytest.skip(f"panda unavailable: {e}")
    monkeypatch.setitem(_member("arm", "panda"), "frames", dict(_member("arm", "panda")["frames"]))
    rb = _run_bench_mod()
    r = rb.tool_tcp_robot(base, tmp_path)
    r = dataclasses.replace(r, runtime={**r.runtime, "control_rate_hz": 15.0})
    mpc = rb.bench_solver(r, backend="cpu")
    assert mpc.batcher._mp.opt.timestep == pytest.approx(0.002) and mpc.batcher.k == 1
    assert mpc._psub * 0.002 == pytest.approx(1 / 15, abs=0.002)
    assert mpc.cfg["servo_lead_s"] == pytest.approx(1 / 15)
    assert mpc.cfg["hold_rot_scale"] == pytest.approx((0.11 / 0.2654) ** 2, rel=1e-2)  # fix B at the bench TCP's lever


def test_perceive_holds_a_missed_entity_one_frame(tmp_path, monkeypatch):
    # an entity missing from one frame keeps its last pose for that frame (programs that point at it stay valid);
    # a second miss drops it
    import types

    import spec2mpc.perception.v2 as pv2
    import spec2mpc.robots.v2 as rv2
    from spec2mpc.core.types import Entity

    def ent(i, x):
        return Entity(i, i, "object", np.array([x, 0, 0, 1.0, 0, 0, 0]), np.full(3, 0.02), None, None)
    frames = iter([[ent("cup_0", 0.1), ent("bowl_0", 0.5)], [ent("bowl_0", 0.6)], [ent("bowl_0", 0.7)]])
    monkeypatch.setattr(pv2, "perceive_images", lambda *a, **k: Scene(next(frames), None, 0.0))
    monkeypatch.setattr(rv2, "robot_frames_as_entities", lambda robot, q: [])
    rb = _run_bench_mod()
    monkeypatch.setattr(rb, "self_mask", lambda depth, *a: depth)
    rec = rb.Recorder(tmp_path, "T", ["cup"], None)
    rec.n = 1  # past the frame-0 body check
    obs = types.SimpleNamespace(rgb=np.zeros((8, 8, 3), np.uint8), depth=np.zeros((8, 8)), K=np.eye(3),
                                cam_pose=np.eye(4), t_s=0.0, qpos=np.zeros(9))
    ids = [sorted(e.id for e in rec.perceive(obs, PANDA).entities) for _ in range(3)]
    assert ids == [["bowl_0", "cup_0"], ["bowl_0", "cup_0"], ["bowl_0"]]
    assert [len(f["objects"]) for f in rec.trace["perception"]] == [2, 1, 1]  # the trace logs detections only


def _obj(i, x, y=0.0, label=None):
    from spec2mpc.core.types import Entity
    return Entity(i, label or i.rsplit("_", 1)[0], "object", np.array([x, y, 0.03, 1.0, 0, 0, 0]), np.full(3, 0.02),
                  None, None)


def test_tracks_keep_ids_when_detection_order_swaps():
    # Stack round 4: block_1 jumped between blocks because ids followed detection order each frame
    from spec2mpc.core.types import Entity
    tr = _run_bench_mod().Tracks()
    f0 = tr.assign([_obj("block_0", 0.30), _obj("block_1", 0.45), _obj("tray_0", 0.6)])
    assert [e.id for e in f0] == ["block_0", "block_1", "tray_0"]
    g = Entity("block_0/grasp_0", "grasp", "grasp", np.r_[0.46, 0, 0.03, 1.0, 0, 0, 0], None, None, "block_0")
    f1 = tr.assign([_obj("block_0", 0.46), _obj("block_1", 0.31), g])  # order swapped, objects moved 1 cm
    assert {e.id: round(float(e.pose[0]), 2) for e in f1 if e.kind == "object"} == {"block_1": 0.46, "block_0": 0.31}
    assert [(e.id, e.parent) for e in f1 if e.kind == "grasp"] == [("block_1/grasp_0", "block_1")]
    f2 = tr.assign([_obj("block_0", 0.31), _obj("block_1", 0.46), _obj("block_2", 0.9)])  # a new block: a new id
    assert {e.id for e in f2} == {"block_0", "block_1", "block_2"}
    assert {e.id: round(float(e.pose[0]), 2) for e in f2}["block_0"] == 0.31


def test_tracks_hysteresis_on_class_flip_and_misses():
    tr = _run_bench_mod().Tracks()
    tr.assign([_obj("cube_0", 0.40)])
    f1 = tr.assign([_obj("box_0", 0.41, label="box")])  # the detector renamed the same object, 1 cm away: same id
    assert [(e.id, e.label) for e in f1] == [("cube_0", "cube")]
    f2 = tr.assign([_obj("box_0", 0.50, label="box")])  # 9 cm away and another class: a new track
    assert [e.id for e in f2] == ["box_0"]
    for _ in range(3):  # cube_0 missed for 3 frames keeps its id when it is seen again
        tr.assign([])
    assert [e.id for e in tr.assign([_obj("cube_0", 0.40)])] == ["cube_0"]
    t2 = _run_bench_mod().Tracks()
    t2.assign([_obj("cube_0", 0.40)])
    for _ in range(t2.MISS_MAX + 1):
        t2.assign([])
    assert "cube_0" not in t2.pos


def test_self_mask_removes_the_gripper_and_keeps_a_held_object(tmp_path, monkeypatch):
    # Mustard round 4 detected the gripper as handle_0; Rubik's merged the fingers into the cube. Depth pixels on the
    # palm, fingers and wrist go invalid; an object between open fingers and the table below keep theirs
    import mujoco

    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.robots.v2.registry import _member

    try:
        base = load_robot("arm", "panda", None)
    except Exception as e:
        pytest.skip(f"panda unavailable: {e}")
    monkeypatch.setitem(_member("arm", "panda"), "frames", dict(_member("arm", "panda")["frames"]))
    rb = _run_bench_mod()
    r = rb.tool_tcp_robot(base, tmp_path)
    m = mujoco.MjModel.from_xml_path(r.mjcf_path)
    d = mujoco.MjData(m)
    q = np.r_[0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0, 0.04, 0.04]  # DROID start, open
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    h, R = d.xpos[m.body("hand").id], d.xmat[m.body("hand").id].reshape(3, 3)
    R = R @ _yaw(rb.ROBOTIQ_YAW_RAD)  # Robotiq opening axis = x of this frame
    pts = {"palm": h + R @ [0.02, 0.0, 0.08], "finger": h + R @ [0.05, 0.0, 0.15], "knuckle": h + R @ [0.065, 0.0, 0.09],
           "held": h + R @ [0.0, 0.01, 0.15], "wrist": d.xpos[m.body("link7").id] + [0.0, 0.0, 0.03],
           "table": h + R @ [0.0, 0.0, 0.35], "far": h + [0.3, 0.2, -0.3]}
    K = np.array([[300.0, 0, 320], [0, 300.0, 240], [0, 0, 1]])
    cam = np.r_[h + [0.0, 0.0, 1.2], 0.0, 1.0, 0.0, 0.0]  # 1.2 m above the hand looking down (OpenCV z = world -z)
    from spec2mpc.perception.v2.image_stack import _cam_to_world
    T = _cam_to_world(cam)
    gone = set()
    for k, p in pts.items():  # one valid pixel per image (points overlap in this view)
        c = T[:3, :3].T @ (p - T[:3, 3])
        u, v = int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])
        depth = np.zeros((480, 640), np.float32)
        depth[v, u] = c[2]
        out = rb.self_mask(depth, K, cam, r, q)
        if np.isnan(out[v, u]):
            gone.add(k)
        assert np.isnan(out).sum() <= 1 and (out[depth == 0] == 0).all()
    assert gone == {"palm", "finger", "knuckle", "wrist"}


def _yaw(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _splat(groups, K, cam, H=480, W=640):
    # z-buffered depth image [H, W] of point groups (world [N, 3]) and the index of the group seen at each pixel
    from spec2mpc.perception.v2.image_stack import _cam_to_world
    T = _cam_to_world(cam)
    depth, lab = np.full((H, W), np.inf, np.float32), np.full((H, W), -1)
    for i, p in enumerate(groups):
        c = (p - T[:3, 3]) @ T[:3, :3]
        u, v = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]).astype(int), (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]).astype(int)
        ok = (c[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        for uu, vv, zz in zip(u[ok], v[ok], c[ok, 2]):
            if zz < depth[vv, uu]:
                depth[vv, uu], lab[vv, uu] = zz, i
    depth[~np.isfinite(depth)] = 0
    return depth, lab


def _bench_panda(tmp_path, monkeypatch):
    import mujoco

    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.robots.v2.registry import _member

    try:
        base = load_robot("arm", "panda", None)
    except Exception as e:
        pytest.skip(f"panda unavailable: {e}")
    monkeypatch.setitem(_member("arm", "panda"), "frames", dict(_member("arm", "panda")["frames"]))
    rb = _run_bench_mod()
    r = rb.tool_tcp_robot(base, tmp_path)
    m = mujoco.MjModel.from_xml_path(r.mjcf_path)
    return rb, r, m, mujoco.MjData(m)


def test_self_mask_keeps_the_whole_held_object_when_closed(tmp_path, monkeypatch):
    # Stack round 5: the gripper closed on the 5 cm yellow block and the finger mask removed the block's depth points,
    # so the held block was perceived at z = -0.23 m. Every point of the block between the pads stays; the pads go
    import mujoco

    rb, r, m, d = _bench_panda(tmp_path, monkeypatch)
    half = 0.025  # Robotiq pads closed on a 5 cm block
    f = rb.FINGER_OPEN_M * half / (0.5 * rb.ROBOTIQ_OPEN_M)  # replica finger joint at that opening
    q = np.r_[0.3, 0.1, 0.0, -2.2, 0.0, 2.3, 0.4, f, f]
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    h, R = d.xpos[m.body("hand").id], d.xmat[m.body("hand").id].reshape(3, 3)
    R0, R = R, R @ _yaw(rb.ROBOTIQ_YAW_RAD)  # Robotiq opening axis = x of R
    rng = np.random.default_rng(0)
    face = rng.uniform(-1, 1, (60000, 3))
    face[np.arange(60000), rng.integers(0, 3, 60000)] = rng.choice([-1.0, 1.0], 60000)  # on the cube's surface
    block = h + (face * [half - 0.001, 0.025, 0.025] + [0, 0, rb.TCP_M]) @ R.T
    pad = rng.uniform([half, -0.011, 0.13], [half + 0.008, 0.011, 0.18], (20000, 3))
    pads = np.concatenate([pad, pad * [-1, 1, 1]]) @ R.T + h
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    for eye in ([0.0, 0.5, 0.5], [0.6, 0.0, 0.4], [0.0, 0.0, 0.8]):  # oblique and overhead views of the grasp
        c = h + R[:, 2] * rb.TCP_M
        eye = R @ R0.T @ eye  # views turned with the gripper
        z = c - (c + eye)
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.0, 0.0, 1.0]) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
        x /= np.linalg.norm(x)
        cam = np.eye(4)  # camera to world, OpenCV axes
        cam[:3, :3], cam[:3, 3] = np.stack([x, np.cross(z, x), z], 1), c + eye
        depth, lab = _splat([block, pads], K, cam)
        out = rb.self_mask(depth, K, cam, r, q)
        kept = ~np.isnan(out)
        inside = np.zeros_like(kept)  # block pixels more than FINGER_IN_M inside the pads: all kept
        v, u = np.nonzero(lab == 0)
        zz = depth[v, u]
        pw = np.stack([(u + 0.5 - K[0, 2]) * zz / K[0, 0], (v + 0.5 - K[1, 2]) * zz / K[1, 1], zz], 1) @ cam[:3, :3].T \
            + cam[:3, 3]
        inside[v, u] = np.abs((pw - h) @ R[:, 0]) < half - rb.FINGER_IN_M - 0.002
        assert (lab == 0).sum() > 500 and kept[inside].all() and kept[lab == 0].mean() > 0.85, eye
        if (lab == 1).sum() > 50:
            assert (~kept[lab == 1]).mean() > 0.99, eye


def test_self_mask_covers_the_upper_arm(tmp_path, monkeypatch):
    # round 5: 6.0 % of detections sat on links 2 to 5 (handle, ball, box at 0.35 to 0.55 m). Points on every arm
    # link's mesh surface go; a point 10 cm off the arm stays
    import mujoco

    rb, r, m, d = _bench_panda(tmp_path, monkeypatch)
    q = np.r_[0.4, 0.2, 0.1, -2.2, 0.1, 2.4, 0.6, 0.04, 0.04]
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    rng = np.random.default_rng(1)
    groups = []
    for n in ("link2", "link3", "link4", "link5"):
        b = m.body(n).id
        for g in np.nonzero(m.geom_bodyid == b)[0]:
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            tri = v[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]]
            p = np.einsum("fkc,fcd->fkd", rng.dirichlet(np.ones(3), (len(tri), 4)), tri).reshape(-1, 3)
            groups.append(p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    arm = np.concatenate(groups)
    off = d.xpos[m.body("link3").id] + [0.0, 0.0, 0.25]  # 10 cm or more above the elbow housing
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    cam = np.r_[d.xpos[m.body("link3").id] + [0.0, 0.0, 1.5], 0.0, 1.0, 0.0, 0.0]  # overhead, looking down
    depth, lab = _splat([arm, off[None]], K, cam)
    out = rb.self_mask(depth, K, cam, r, q)
    assert (lab == 0).sum() > 1000 and np.isnan(out[lab == 0]).mean() == 1.0
    assert (lab == 1).sum() == 1 and not np.isnan(out[lab == 1]).any()


def test_tracks_reacquire_a_lost_object_under_a_new_class():
    # Mustard round 5: bottle_0 missed for two frames under the gripper and came back 5 cm away as tool_2
    tr = _run_bench_mod().Tracks()
    tr.assign([_obj("bottle_0", 0.587, 0.006), _obj("bin_0", 0.5, -0.3)])
    tr.assign([_obj("bin_0", 0.5, -0.3)])
    tr.assign([_obj("bin_0", 0.5, -0.3)])
    f = tr.assign([_obj("tool_0", 0.569, 0.057, label="tool"), _obj("bin_0", 0.5, -0.3)])
    assert [(e.id, e.label) for e in f] == [("bottle_0", "bottle"), ("bin_0", "bin")]
    f = tr.assign([_obj("tool_0", 0.57, 0.05, label="tool"), _obj("bin_0", 0.5, -0.3)])  # seen: cross-class gate
    assert [e.id for e in f] == ["bottle_0", "bin_0"] and f[0].label == "tool"  # label: the most frequent class
    f = tr.assign([_obj("handle_0", 0.64, 0.05, label="handle"), _obj("bin_0", 0.5, -0.3)])  # 7 cm, track not lost
    assert [e.id for e in f] == ["handle_0", "bin_0"]
    t2 = _run_bench_mod().Tracks()
    t2.assign([_obj("bottle_0", 0.587, 0.006)])
    t2.assign([])
    assert [e.id for e in t2.assign([_obj("tool_0", 0.70, 0.006, label="tool")])] == ["tool_0"]  # 11 cm: new


def _step(t, finger, target, hand=(0.4, 0.0, 0.3), yaw=0.0):
    # one bench step as RoboLabEnv.state() logs it: panda_link8 pose pointing down (hand z = world -z), finger joint
    q = np.array([0.0, np.cos(yaw / 2), np.sin(yaw / 2), 0.0])  # 180 deg about x, then yaw about world z
    return {"t_s": t, "ee": [*hand, *q], "finger": [finger, target, 0.0],
            "objects": {"cube": [9.0, 9.0, 9.0]}}  # ground truth: must never be read


def _cube(i="cube_0", p=(0.4, 0.0, 0.3 - 0.1584)):
    from spec2mpc.core.types import Entity
    c = np.array(p)
    g = Entity(f"{i}/grasp_0", "grasp", "grasp", np.r_[c, 1.0, 0, 0, 0], None, np.stack([c - [0.02, 0, 0],
                                                                                          c + [0.02, 0, 0]]), i)
    return [Entity(i, i.rsplit("_", 1)[0], "object", np.r_[c, 1.0, 0, 0, 0], np.full(3, 0.02),
                   c + np.random.default_rng(0).uniform(-0.02, 0.02, (50, 3)), None), g]


def test_held_object_follows_the_hand_without_detections():
    # Rubik's and Mustard round 6: the gripper closed on the object, OWLv2 then put no box on it and the reference
    # went invalid. The held cube keeps its id and moves rigidly with the hand until the gripper opens
    rb = _run_bench_mod()
    tr, held = rb.Tracks(), rb.Held()
    steps = [_step(0.0, 0.0, 0.0)]
    ents = held.update(tr.assign(_cube()), steps, 0.0, tr)
    assert held.id is None and {e.id for e in ents} == {"cube_0", "cube_0/grasp_0"}
    steps += [_step(0.1 * k, min(0.3, 0.1 * k), np.pi / 4) for k in range(1, 9)]  # closes, stops at 0.3 rad
    steps += [_step(0.9 + 0.1 * k, 0.3, np.pi / 4, hand=(0.4, 0.05 * k, 0.3 + 0.03 * k), yaw=0.2 * k)
              for k in range(1, 5)]  # lifts, moves sideways and turns
    ents = held.update(tr.assign([]), steps, 1.3, tr)  # not detected
    assert held.id == "cube_0"
    e = {x.id: x for x in ents}
    assert set(e) == {"cube_0", "cube_0/grasp_0"} and e["cube_0/grasp_0"].parent == "cube_0"
    np.testing.assert_allclose(e["cube_0"].pose[:3], [0.4, 0.2, 0.42 - 0.1584], atol=1e-6)
    g = e["cube_0/grasp_0"].points  # grasp contacts turned with the hand (yaw 0.8 rad, about world z)
    np.testing.assert_allclose(g[1] - g[0], 0.04 * np.array([np.cos(0.8), np.sin(0.8), 0.0]), atol=1e-6)
    for _ in range(tr.MISS_MAX + 2):  # longer than a track survives a miss
        ents = held.update(tr.assign([_cube("box_0", (0.4, 0.2, 0.42 - 0.15))[0]]), steps, 1.3, tr)
    assert held.id == "cube_0" and [x.id for x in ents if x.kind == "object"] == ["cube_0"]  # duplicate dropped
    steps.append(_step(1.4, 0.25, 0.0))  # gripper commanded open: released
    ents = held.update(tr.assign([]), steps, 1.4, tr)
    assert held.id is None and not ents


def test_held_object_needs_contact_near_the_pads():
    rb = _run_bench_mod()
    tr, held = rb.Tracks(), rb.Held()
    closing = [_step(0.1 * k, min(0.3, 0.1 * k), np.pi / 4) for k in range(9)]
    held.update(tr.assign(_cube(p=(0.4, 0.1, 0.14))), closing, 0.8, tr)  # cube 10 cm from the pads
    assert held.id is None
    tr, held = rb.Tracks(), rb.Held()
    air = [_step(0.1 * k, min(np.pi / 4, 0.1 * k), np.pi / 4) for k in range(12)]  # fingers close fully: nothing
    held.update(tr.assign(_cube()), air, 1.1, tr)
    assert held.id is None
    tr, held = rb.Tracks(), rb.Held()
    moving = [_step(0.1 * k, 0.05 * k, np.pi / 4) for k in range(6)]  # still closing: no contact yet
    held.update(tr.assign(_cube()), moving, 0.5, tr)
    assert held.id is None
    held.update(tr.assign(_cube()), moving + [_step(0.6, 0.25, np.pi / 4)] * 3, 0.8, tr)
    assert held.id == "cube_0"
    held.update(tr.assign([]), moving + [_step(0.6, 0.25, np.pi / 4)] * 3 + [_step(0.9, np.pi / 4, np.pi / 4)], 0.9,
                tr)  # slipped out: the finger closed fully
    assert held.id is None


def test_held_object_is_the_one_at_the_pads_when_the_close_began():
    # Mustard round 7: the bottle was gripped at 4.1 s, the finger kept moving during the lift and only went still at
    # 5.6 s with the hand 10 cm higher, where a bin box (merged with the hand and bottle) reached the TCP
    rb = _run_bench_mod()
    tr, held = rb.Tracks(), rb.Held()
    steps = [_step(0.0, 0.0, 0.0)]
    held.update(tr.assign(_cube("bottle_0")), steps, 0.0, tr)
    steps += [_step(0.1 * k, min(0.27, 0.1 * k), np.pi / 4) for k in range(1, 5)]
    steps += [_step(0.4 + 0.1 * k, 0.27 + 0.02 * min(k, 5), np.pi / 4, hand=(0.4, 0.0, 0.3 + 0.02 * min(k, 5)))
              for k in range(1, 9)]  # lifts 10 cm while the finger creeps, then still
    b = _cube("bin_0", (0.4, -0.2, 0.2))[0]
    b.extent[:] = [0.25, 0.25, 0.1]  # covers the TCP, center 20 cm away
    ents = held.update(tr.assign([b]), steps, 1.2, tr)
    assert held.id == "bottle_0" and "bottle_0" in {e.id for e in ents}
    # Rubik's round 6 frames: the cube was also detected as a second box 1.5 cm nearer the TCP just before the close;
    # the established track (the executor's reference) is the one held
    tr, held = rb.Tracks(), rb.Held()
    for k in range(3):
        held.update(tr.assign(_cube(p=(0.4, 0.015, 0.3 - 0.1584))), [_step(0.1 * k, 0.0, 0.0)], 0.1 * k, tr)
    ents = tr.assign(_cube(p=(0.4, 0.015, 0.3 - 0.1584)) + _cube("cube_9"))
    assert len({e.id for e in ents if e.kind == "object"}) == 2
    held.update(ents, [_step(0.3, 0.0, 0.0)], 0.3, tr)
    steps = [_step(0.3, 0.0, 0.0)] + [_step(0.3 + 0.1 * k, min(0.27, 0.1 * k), np.pi / 4) for k in range(1, 7)]
    held.update(tr.assign([]), steps, 0.9, tr)
    assert held.id == "cube_0"


def test_held_object_over_a_container_keeps_the_container_and_drops_duplicates():
    # Rubik's SFT4 replay at 17 to 18 s: the bowl under the held cube had its center in the cube box and was dropped
    rb = _run_bench_mod()
    tr, held = rb.Tracks(), rb.Held()
    steps = [_step(0.0, 0.0, 0.0)]
    cube = _cube(p=(0.4, 0.0, 0.3 - 0.1584))
    held.update(tr.assign(cube), steps, 0.0, tr)
    steps += [_step(0.1 * k, min(0.27, 0.1 * k), np.pi / 4) for k in range(1, 7)]
    held.update(tr.assign([]), steps, 0.6, tr)
    assert held.id == "cube_0"
    bowl = _cube("bowl_0", (0.405, -0.008, 0.3 - 0.1584 - 0.010))
    bowl[0].extent[:] = [0.068, 0.07, 0.063]
    dup = _cube("cube_9", (0.405, 0.0, 0.3 - 0.1584))  # same label with a larger box
    dup[0].extent[:] = [0.055, 0.055, 0.03]
    tool = _cube("tool_0", (0.41, 0.0, 0.3 - 0.1584))  # the held cube under another label
    ents = bowl + dup + tool
    out = held.update(ents, steps, 0.7, tr)
    assert {e.id for e in out if e.kind == "object"} == {"cube_0", "bowl_0"}
    assert any(e.parent == "bowl_0" for e in out)
    assert not any(e.parent in ("cube_9", "tool_0") for e in out)


def test_perceive_keeps_a_held_object_and_logs_it(tmp_path, monkeypatch):
    import types

    import spec2mpc.perception.v2 as pv2
    import spec2mpc.robots.v2 as rv2

    frames = iter([_cube(), []])
    monkeypatch.setattr(pv2, "perceive_images", lambda *a, **k: Scene(next(frames), None, 0.0))
    monkeypatch.setattr(rv2, "robot_frames_as_entities", lambda robot, q: [])
    rb = _run_bench_mod()
    monkeypatch.setattr(rb, "self_mask", lambda depth, *a: depth)
    bench = types.SimpleNamespace(steps=[_step(0.0, 0.0, 0.0)])
    rec = rb.Recorder(tmp_path, "T", ["cube"], bench)
    rec.n = 1
    obs = types.SimpleNamespace(rgb=np.zeros((8, 8, 3), np.uint8), depth=np.zeros((8, 8)), K=np.eye(3),
                                cam_pose=np.eye(4), t_s=0.0, qpos=np.zeros(9))
    rec.perceive(obs, PANDA)
    bench.steps += [_step(0.1 * k, min(0.3, 0.1 * k), np.pi / 4) for k in range(1, 9)]
    bench.steps += [_step(0.9 + 0.1 * k, 0.3, np.pi / 4, hand=(0.4, 0.0, 0.3 + 0.05 * k)) for k in range(1, 5)]
    for _ in range(3):  # missed in this frame and beyond the one-frame hold
        frames = iter([[]])
        ids = {e.id for e in rec.perceive(obs, PANDA).entities}
    assert ids == {"cube_0", "cube_0/grasp_0"}
    assert rec.trace["perception"][-1]["objects"] == [] and rec.trace["perception"][-1]["held"]["id"] == "cube_0"
    np.testing.assert_allclose(rec.trace["perception"][-1]["held"]["pos"], [0.4, 0.0, 0.5 - 0.1584], atol=1e-3)


def test_cost_ledger_logs_and_stops(tmp_path):
    rb = _run_bench_mod()

    class R:
        model, status = "m", "completed"

        class usage:
            input_tokens, output_tokens = 1000, 500
            input_tokens_details = type("D", (), {"cached_tokens": 200})

    class Client:
        class responses:
            @staticmethod
            def create(**kw):
                return R()

    led = rb.CostLedger(tmp_path / "cost.jsonl", cap=0.015, worst_usd=0.005)  # 2 calls = 0.0132
    c = led.wrap(Client(), ["T"])
    c.responses.create()
    usd = 800 * rb.USD_IN + 200 * rb.USD_CACHED + 500 * rb.USD_OUT
    assert led.spent == pytest.approx(usd)
    row = json.loads((tmp_path / "cost.jsonl").read_text())
    assert row["task"] == "T" and row["usd"] == pytest.approx(usd)
    c.responses.create()
    with pytest.raises(rb.CapReached):
        c.responses.create()
    assert rb.CostLedger(tmp_path / "cost.jsonl", 1.0, 0.0).spent == pytest.approx(2 * usd)

    def lost(**kw):
        raise ConnectionError

    Client.responses.create = staticmethod(lost)  # a request that died in flight counts its worst case on resume
    with pytest.raises(ConnectionError):
        rb.CostLedger(tmp_path / "cost.jsonl", 1.0, 0.005).wrap(Client(), ["T"]).responses.create()
    assert rb.CostLedger(tmp_path / "cost.jsonl", 1.0, 0.005).spent == pytest.approx(2 * usd + 0.005)
    assert rb.CostLedger(tmp_path / "cost.jsonl", 1.0, 0.005).spent == pytest.approx(2 * usd + 0.005)


def test_only_this_bench_adds_the_executor_text_to_the_orchestrator_prompt():
    import hashlib

    from spec2mpc.orchestrator.agent import SYSTEM, OpenAIAgent

    rb = _run_bench_mod()
    assert hashlib.md5(SYSTEM.encode()).hexdigest() == "fe098faf0bd8dc280581a3b543f917e1"  # the prompt of every other bench
    assert OpenAIAgent(client=object()).system == SYSTEM
    assert rb.SYSTEM_BENCH.startswith(SYSTEM + "\nEach command starts with the hand open")
    assert "system=SYSTEM_BENCH" in Path(rb.__file__).read_text()


def test_post_sends_the_training_prompt_form_and_fixed_agent_replays(tmp_path, monkeypatch):
    # training and eval prompts: no camera image, robot frames first, no grasp entities; --commands needs no OpenAI
    import spec2mpc.orchestrator.loop as loop

    sent = []
    monkeypatch.setattr(loop, "_urllib_post", lambda url, p: (sent.append(p), (200, {"program": None}))[1])
    rb = _run_bench_mod()
    rec = rb.Recorder(tmp_path, "T", [], None)
    ents = [{"id": "cube_0", "kind": "object"}, {"id": "cube_0/grasp_0", "kind": "grasp"},
            {"id": "base", "kind": "robot_frame"}, {"id": "ee", "kind": "robot_frame"}]
    rec.post("u", {"command": "c", "scene": {"entities": ents, "image": [1], "t_s": 0.0}})
    assert [e["id"] for e in sent[0]["scene"]["entities"]] == ["base", "ee", "cube_0"]
    assert sent[0]["scene"]["image"] is None
    a, h = rb.FixedAgent(["one", "two"]), []
    for want in ("one", "two", rb.DONE):
        c = a.next("goal", None, h)
        assert c == want
        h.append((c, "done"))


def test_tracks_hide_an_occluded_track_instead_of_missing_it():
    # Stack pilot r2: red_block_0 under the arm from 4 to 11 s was dropped after MISS_MAX frames and came back as
    # red_block_1, and the program that pointed at red_block_0 ended with invalid_reference
    tr = _run_bench_mod().Tracks()
    tr.assign([_obj("red_block_0", 0.40, label="red block"), _obj("cube_0", 0.6)])
    for _ in range(tr.MISS_MAX + 3):
        tr.assign([_obj("cube_0", 0.6)], {"red_block_0"})
        assert tr.hidden == {"red_block_0"}
    assert [e.id for e in tr.assign([_obj("red_block_0", 0.41, label="red block"), _obj("cube_0", 0.6)])] \
        == ["red_block_0", "cube_0"]
    assert tr.occ["red_block_0"] == 0 and tr.hidden == set()
    t2 = _run_bench_mod().Tracks()
    t2.OCC_MAX = 2
    t2.assign([_obj("cube_0", 0.4)])
    hid = [bool(t2.assign([], {"cube_0"}) or t2.hidden) for _ in range(3)]
    assert hid == [True, True, False]  # held OCC_MAX frames, then counted as misses
    for _ in range(t2.MISS_MAX):
        t2.assign([])
    assert "cube_0" not in t2.pos


def _overhead():
    # camera 1 m above (0.5, 0, 0) looking down (OpenCV axes), K f 500 px, 480 x 640; the table plane z = 0 at depth 1
    cam = np.eye(4)
    cam[:3, :3], cam[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0.5, 0.0, 1.0]
    return np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]), cam, np.ones((480, 640), np.float32)


def test_occluded_needs_a_nearer_surface_or_robot_pixels_in_front():
    from spec2mpc.core.types import Entity
    rb = _run_bench_mod()
    K, cam, table = _overhead()
    cube = {"cube_0": Entity("cube_0", "cube", "object", np.array([0.5, 0, 0.02, 1.0, 0, 0, 0]), np.full(3, 0.04),
                             None, None)}  # footprint about pixels 229 to 251, 309 to 331
    arm = table.copy()
    arm[200:280, 280:360] = 0.6  # the arm 40 cm above the table, over the cube's place
    gone = arm.copy()
    gone[arm == 0.6] = np.nan  # self-masked robot pixels
    assert rb.occluded(cube, arm, gone, K, cam) == {"cube_0"}
    assert rb.occluded(cube, arm, arm, K, cam) == {"cube_0"}  # any surface 3 cm in front of the box counts
    assert rb.occluded(cube, table, table, K, cam) == set()  # the place is empty: the cube moved, no hold
    behind = table.copy()
    behind[200:280, 280:360] = np.nan  # robot pixels at table depth, behind the cube's place
    assert rb.occluded(cube, table, behind, K, cam) == set()
    part = table.copy()
    part[229:240, 300:340] = 0.6  # about half of the footprint covered
    assert rb.occluded(cube, part, part, K, cam) == {"cube_0"}
    edge = table.copy()
    edge[229:232, 300:340] = 0.6  # a sliver
    assert rb.occluded(cube, edge, edge, K, cam) == set()


def test_perceive_keeps_an_occluded_entity_at_its_last_pose(tmp_path, monkeypatch):
    # Rubik's pilot r1: bowl_0 missed under the hand and the held cube from 27.4 s, and the place program ended with
    # invalid_reference before its release stage. A covered entity stays in the scene at its last detected pose
    import types

    import spec2mpc.perception.v2 as pv2
    import spec2mpc.robots.v2 as rv2
    from spec2mpc.core.types import Entity

    def ent(i, x):
        return Entity(i, i.rsplit("_", 1)[0], "object", np.array([x, 0, 0, 1.0, 0, 0, 0]), np.full(3, 0.02), None,
                      None)
    rb = _run_bench_mod()
    monkeypatch.setattr(rv2, "robot_frames_as_entities", lambda robot, q: [])
    monkeypatch.setattr(rb, "self_mask", lambda depth, *a: depth)
    monkeypatch.setattr(rb, "occluded", lambda last, *a: {i for i in last if i == "bowl_0"})
    obs = types.SimpleNamespace(rgb=np.zeros((8, 8, 3), np.uint8), depth=np.zeros((8, 8)), K=np.eye(3),
                                cam_pose=np.eye(4), t_s=0.0, qpos=np.zeros(9))
    for occ_max, want in ((None, ["bowl_0"] * 8), (0, ["bowl_0", "bowl_0", None, None, None, None, None, None])):
        frames = iter([[ent("bowl_0", 0.5), ent("cup_0", 0.1)]] + [[ent("cup_0", 0.1)]] * 7)
        monkeypatch.setattr(pv2, "perceive_images", lambda *a, **k: Scene(next(frames), None, 0.0))
        rec = rb.Recorder(tmp_path, "T", ["cup"], None, occ_max=occ_max)
        rec.n = 1  # past the frame-0 body check
        rec.refs = {"bowl_0", "cup_0"}  # the current program's objects
        got = []
        for _ in range(8):
            b = [e for e in rec.perceive(obs, PANDA).entities if e.id.startswith("bowl")]
            got.append(b[0].id if b else None)
            assert not b or float(b[0].pose[0]) == 0.5
        assert got == want
        assert ("occluded" in rec.trace["perception"][1]) and "occluded" not in rec.trace["perception"][0]


def test_occlusion_hold_keeps_only_objects_the_program_references(tmp_path, monkeypatch):
    # fixes replay F1d: phantom cube_4/6/7 detections were held while covered; only referenced objects are kept now
    import types

    import spec2mpc.perception.v2 as pv2
    import spec2mpc.robots.v2 as rv2
    from spec2mpc.core.types import Entity

    def ent(i, x):
        return Entity(i, i.rsplit("_", 1)[0], "object", np.array([x, 0, 0, 1.0, 0, 0, 0]), np.full(3, 0.02), None,
                      None)
    rb = _run_bench_mod()
    monkeypatch.setattr(rv2, "robot_frames_as_entities", lambda robot, q: [])
    monkeypatch.setattr(rb, "self_mask", lambda depth, *a: depth)
    monkeypatch.setattr(rb, "occluded", lambda last, *a: set(last))
    frames = iter([[ent("bowl_0", 0.5), ent("cube_4", 0.1)]] + [[]] * 4)
    monkeypatch.setattr(pv2, "perceive_images", lambda *a, **k: Scene(next(frames), None, 0.0))
    rec = rb.Recorder(tmp_path, "T", ["cube"], None)
    rec.n = 1
    import spec2mpc.orchestrator.loop as loop
    prog = {"stages": [{"terms": [{"type": "pose_to", "args": ["bowl_0/grasp_0", "ee"], "params": {}}],
                        "until": {"type": "timeout", "args": [], "params": {"t_s": 1.0}}}]}
    monkeypatch.setattr(loop, "_urllib_post", lambda url, p: (200, {"program": prog}))
    rec.post("u", {"command": "c", "scene": {"entities": [], "image": None, "t_s": 0.0}})
    assert rec.refs == {"bowl_0", "ee"}
    obs = types.SimpleNamespace(rgb=np.zeros((8, 8, 3), np.uint8), depth=np.zeros((8, 8)), K=np.eye(3),
                                cam_pose=np.eye(4), t_s=0.0, qpos=np.zeros(9))
    ids = [sorted(e.id for e in rec.perceive(obs, PANDA).entities) for _ in range(5)]
    assert ids[0] == ["bowl_0", "cube_0"] and ids[1] == ["bowl_0", "cube_0"]  # frame 1: the one-frame hold
    assert ids[2:] == [["bowl_0"]] * 3


def test_keep_closed_while_holding():
    # Stack pilot r2: cmd2 began with the pick template's "gripper open" while the block was held; the block dropped
    rb = _run_bench_mod()

    def prog(*g):
        return {"stages": [{"terms": ([{"type": "gripper", "args": [x], "params": {}}] if x else [])
                            + [{"type": "pose_to", "args": ["cube_0", "ee"], "params": {}}],
                            "until": {"type": "timeout", "args": [], "params": {"t_s": 1.0}}} for x in g]}

    def grips(p):
        return [next((t["args"][0] for t in s["terms"] if t["type"] == "gripper"), None) for s in p["stages"]]
    p = prog("open", "open", "close", "close", "open")
    assert rb.keep_closed(p) == 2 and grips(p) == ["close", "close", "close", "close", "open"]  # the release stays
    p = prog("open", None, "open")
    assert rb.keep_closed(p) == 1 and grips(p) == ["close", None, "open"]  # no close stage: the last stage releases
    p = prog("close", "open")
    assert rb.keep_closed(p) == 0
    assert rb.keep_closed({"stages": []}) == 0


def test_until_reached_rewrites_moving_stages_only():
    # P4: pose_to stages without a gripper change end on reaching the target (offsets kept, 1.5x timeout);
    # stages that open or close the hand keep their timeout
    rb = _run_bench_mod()

    def st(g, a, b, z, t):
        return {"terms": ([{"type": "gripper", "args": [g], "params": {}}] if g else [])
                + [{"type": "pose_to", "args": [a, b], "params": {"w_pos": 2.0, "z_offset_m": z}}],
                "until": {"type": "timeout", "args": [], "params": {"t_s": t}}}
    p = {"stages": [st("open", "cube_0", "ee", -0.1, 2.5), st("open", "cube_0", "ee", -0.01, 3.0),
                    st("close", "ee", "ee", 0.0, 1.2), st("close", "ee", "ee", 0.15, 2.5),
                    st("open", "ee", "ee", 0.0, 1.0), st(None, "ee", "base", 0.12, 4.0)]}
    assert rb.until_reached(p) == 3
    u = [s["until"] for s in p["stages"]]
    assert [x["type"] for x in u] == ["timeout", "reached", "timeout", "reached", "timeout", "reached"]
    assert u[1] == {"type": "reached", "args": ["cube_0", "ee"],
                    "params": {"t_s": 4.5, "tol_m": 0.015, "min_s": 0.5, "z_offset_m": -0.01}}
    assert u[3]["args"] == ["ee", "ee"] and u[5]["params"]["z_offset_m"] == 0.12
    q = {"stages": [{"terms": [{"type": "gripper", "args": ["close"], "params": {}}],
                     "until": {"type": "timeout", "args": [], "params": {"t_s": 1.0}}}]}
    assert rb.until_reached(q) == 0 and rb.until_reached({"stages": []}) == 0
    Program.from_json(p)  # the client parses the rewritten program
    # and the solver's validate() accepts it (smoke run: an unknown UNTIL type made every program invalid_reference)
    from spec2mpc.program.validate import validate
    cube = Entity("cube_0", "cube", "object", np.r_[0.5, 0.0, 0.03, 1, 0, 0, 0], np.full(3, 0.02), None, None)
    base = Entity("base", "base", "robot_frame", np.r_[0.0, 0.0, 0.0, 1, 0, 0, 0], None, None, None)
    assert validate(Program.from_json(p), PANDA, Scene([cube, base], None, 0.0)) == []
    bad = {"stages": [dict(p["stages"][1], until=dict(p["stages"][1]["until"], args=["cube_0", "mug_9"]))]}
    assert validate(Program.from_json(bad), PANDA, Scene([cube, base], None, 0.0)) == ["invalid_reference"]


def _fake_owl(monkeypatch, p, boxes):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from spec2mpc.perception.v2 import image_stack as st

    class Proc:
        def __call__(self, **kw):
            return SimpleNamespace(to=lambda dev: {})

        def post_process_grounded_object_detection(self, out, threshold, target_sizes, text_labels):
            keep = p.max(-1).values > threshold
            return [{"scores": p.max(-1).values[keep], "boxes": torch.tensor(boxes, dtype=torch.float)[keep],
                     "text_labels": [text_labels[0][i] for i in p.argmax(-1)[keep]]}]

    model = lambda **kw: SimpleNamespace(logits=torch.logit(p)[None])  # noqa: E731
    monkeypatch.setitem(st._CACHE, "fake", (Proc(), model, "cpu"))
    return st


def test_detect_prefers_a_goal_label_on_a_near_tie(monkeypatch):
    # Mustard pilot: the left bin came out as "tray" (r1) and "bin" (r2) on the same scene
    torch = pytest.importorskip("torch")
    labels = ["tray", "bin", "bottle"]
    p = torch.tensor([[0.30, 0.27, 0.01], [0.40, 0.20, 0.01], [0.02, 0.01, 0.50]])
    st = _fake_owl(monkeypatch, p, [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]])
    rgb = np.zeros((10, 60, 3), np.uint8)
    assert [x[0] for x in st.detect(rgb, labels, 0.15, "fake")] == ["bottle", "tray", "tray"]  # off by default
    got = {int(b[0]): lab for lab, _, b in st.detect(rgb, labels, 0.15, "fake", prefer=["bin"])}
    assert got == {0: "bin", 20: "tray", 40: "bottle"}  # 0.27 >= 0.8 x 0.30; 0.20 < 0.8 x 0.40


def test_detect_color_phrase_needs_the_hue(monkeypatch):
    # Stack pilot r2: the green block was named "yellow block" from 7 s on and cmd6 aimed at it
    torch = pytest.importorskip("torch")
    labels = ["block", "yellow block"]
    p = torch.tensor([[0.30, 0.40], [0.30, 0.40]])
    st = _fake_owl(monkeypatch, p, [[0, 0, 10, 10], [20, 0, 30, 10]])
    rgb = np.zeros((10, 30, 3), np.uint8)
    rgb[:, :10] = [230, 200, 30]  # yellow, hue about 52 deg
    rgb[:, 20:] = [40, 180, 60]  # green, hue about 129 deg
    assert [x[0] for x in st.detect(rgb, labels, 0.15, "fake")] == ["yellow block", "yellow block"]
    got = {int(b[0]): lab for lab, _, b in st.detect(rgb, labels, 0.15, "fake", color_check=True)}
    assert got == {0: "yellow block", 20: "block"}
    assert st.color_frac(rgb, np.array([0, 0, 10, 10]), "white") is None  # no hue range: not checked


def test_tracks_drop_a_second_box_on_one_object():
    # fixes replay, Stack r2: two red-block boxes at 3 s made red_block_1 beside red_block_0; at 6 s the one box went
    # to red_block_1, red_block_0 was dropped after MISS_MAX misses, and cmd1 ended with invalid_reference on it
    from spec2mpc.core.types import Entity
    tr = _run_bench_mod().Tracks()
    tr.assign([_obj("red_block_0", 0.506, 0.226, label="red block")])
    g = Entity("red_block_1/grasp_0", "grasp", "grasp", np.r_[0.506, 0.237, 0.03, 1.0, 0, 0, 0], None, None,
               "red_block_1")
    f = tr.assign([_obj("red_block_0", 0.506, 0.237, label="red block"),
                   _obj("red_block_1", 0.506, 0.2375, label="red block"), g, _obj("block_0", 0.506, 0.25)])
    assert [e.id for e in f] == ["red_block_0", "block_0"] and set(tr.pos) == {"red_block_0", "block_0"}
    f = tr.assign([_obj("red_block_0", 0.506, 0.231, label="red block")])
    assert [e.id for e in f] == ["red_block_0"]
    f = tr.assign([_obj("red_block_0", 0.506, 0.23, label="red block"), _obj("red_block_1", 0.6, 0.0, label="red block")])
    assert [e.id for e in f] == ["red_block_0", "red_block_1"]  # a second red block 10 cm away is a new track

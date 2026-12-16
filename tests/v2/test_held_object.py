"""pose_to(object, target) moves a held object: the cost uses the object as perceived, carried by the ee. Programs
that move a robot frame are as before; the decoding grammar and the executor prompt offer the form on HELD_ROBOTS."""
from __future__ import annotations

import dataclasses
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import Entity, Program, RobotSpec, Scene, Stage, Term
from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx, Ref, _Seen, entity_ids
from spec2mpc.program import json_schema, validate

T1 = Term("timeout", [], {"t_s": 1.0})
TOP = np.array([0.0, 1.0, 0.0, 0.0])  # hand pointing down
CFG = {"weights": {"pose_pos": 1.0, "pose_rot": 0.0, "terminal": 0.0}, "held_avg_s": 1.0}


def _robot(family: str = "arm", frames: tuple = ("base", "ee")) -> RobotSpec:
    return RobotSpec(family=family, name="r", mjcf_path="", params={}, frames=list(frames), actuators=[], limits={},
                     floors={}, runtime={}, perception={})


def _ent(id: str, pos, kind: str = "object", q=(1.0, 0.0, 0.0, 0.0), ext=(0.02, 0.02, 0.03)) -> Entity:
    return Entity(id, id, kind, np.r_[np.asarray(pos, float), q], None if kind == "robot_frame" else np.array(ext), None, None)


def _scene(mug=(0.5, 0.0, 0.3), plate=(0.6, 0.2, 0.2), ee=(0.5, 0.0, 0.31), t: float = 0.0) -> Scene:
    return Scene([_ent("base", (0, 0, 0), "robot_frame"), _ent("ee", ee, "robot_frame", TOP), _ent("mug_0", mug),
                  _ent("plate_0", plate, "fixture")], None, t)


def _prog(*args: str) -> Program:
    return Program([Stage([Term("pose_to", list(args), {"z_offset_m": 0.06})], T1)])


def _build(scene: Scene, args=("mug_0", "plate_0")):
    R = np.diag([1.0, -1.0, -1.0])
    ctx = Ctx(["base", "ee"], scene, np.stack([np.zeros(3), scene.get("ee").pose[:3]]), np.stack([np.eye(3), R]), CFG,
              0.02, [], False, 0.0)
    return BUILDERS["pose_to"](Term("pose_to", list(args), {"z_offset_m": 0.06}), ctx)


def _feat(ee) -> dict:  # the ee at ee over the plan
    p = np.zeros((3, 2, 3))
    p[:, 1] = ee
    return {"fpos": p, "fmat": np.broadcast_to(np.stack([np.eye(3), np.diag([1.0, -1.0, -1.0])]), (3, 2, 3, 3))}


def test_validate_accepts_a_held_object_on_arms_only():
    assert validate(_prog("mug_0", "plate_0"), _robot(), _scene()) == []
    assert validate(_prog("ee", "plate_0"), _robot(), _scene()) == []
    assert validate(_prog("plate_0", "mug_0"), _robot(), _scene()) == ["unknown_frame"]  # a fixture
    assert validate(_prog("mug_0", "mug_0"), _robot(), _scene()) == ["unknown_frame"]
    assert validate(_prog("mug_0", "plate_0"), _robot("quadruped"), _scene()) == ["unknown_frame"]
    assert validate(_prog("mug_0", "plate_0"), _robot(frames=("base",)), _scene()) == ["unknown_frame"]
    # only pose_to moves an object
    p = Program([Stage([Term("approach_axis", ["mug_0", "plate_0", "-z"], {})], T1)])
    assert validate(p, _robot(), _scene()) == ["unknown_frame"]


def test_grammar_and_prompt_are_unchanged():
    from spec2mpc.executor.prompt import vocab_doc
    schema = json_schema(_robot(), _scene())
    pose = next(v for v in schema["properties"]["stages"]["items"]["properties"]["terms"]["items"]["anyOf"]
                if v["properties"]["type"]["enum"] == ["pose_to"])
    assert pose["properties"]["args"]["prefixItems"][0]["enum"] == ["base", "ee"]
    assert "pose_to(frame, pointer)" in vocab_doc(_robot())


def _panda() -> RobotSpec:
    return dataclasses.replace(_robot(), name="panda")


def _fixture_scene() -> Scene:
    s = _scene()
    parts = [_ent("drawer_0", (0.3, 0.5, 0.2), "fixture"), _ent("drawer_0_handle", (0.3, 0.4, 0.2)),
             dataclasses.replace(_ent("lid_0", (0.5, 0.0, 0.35)), parent="mug_0"),
             _ent("zone_0", (0.5, 0.1, 0.2), "region")]
    return Scene(s.entities + parts, None, 0.0)


def _pose_args(robot: RobotSpec, scene: Scene) -> dict:
    terms = json_schema(robot, scene)["properties"]["stages"]["items"]["properties"]["terms"]["items"]["anyOf"]
    return next(v for v in terms if v["properties"]["type"]["enum"] == ["pose_to"])["properties"]["args"]


def _pairs(args: dict) -> set:
    arrays = args.get("anyOf", [args])
    return {(a, b) for x in arrays for a in x["prefixItems"][0]["enum"] for b in x["prefixItems"][1]["enum"]}


def test_panda_grammar_offers_standalone_objects_only():
    s = _fixture_scene()
    plain, held = _pairs(_pose_args(_robot(), s)), _pairs(_pose_args(_panda(), s))
    assert plain < held
    assert {a for a, _ in held - plain} == {"mug_0"}  # no fixture, fixture part, attached part or region
    assert {b for _, b in held - plain} == {"ee", "plate_0", "drawer_0", "drawer_0_handle", "zone_0"}
    assert all(validate(_prog(*p), _panda(), s) == [] for p in held)
    # no object in the scene, or no ee: the plain schema
    empty = Scene([e for e in s.entities if e.kind != "object"], None, 0.0)
    assert "anyOf" not in _pose_args(_panda(), empty)
    assert "anyOf" not in _pose_args(dataclasses.replace(_panda(), frames=["base"]), s)


def test_panda_schema_samples_validate():
    from test_program import _sample, _schema_ok
    r, s = _panda(), _fixture_scene()
    schema, rng, held = json_schema(r, s), random.Random(0), 0
    for _ in range(300):
        inst = _sample(schema, rng)
        assert _schema_ok(schema, inst)
        assert validate(Program.from_json(inst), r, s) == [], inst
        held += any(t["type"] == "pose_to" and t["args"][0] == "mug_0" for st in inst["stages"] for t in st["terms"])
    assert held


@pytest.mark.parametrize("name,family", [("r", "arm"), ("ur5e", "arm"), ("robosuite_panda", "arm"),
                                         ("tiago", "mobile_manipulator"), ("go2", "quadruped"), ("kart", "kart")])
def test_other_robots_keep_their_prompt_and_schema(monkeypatch, name: str, family: str):
    from spec2mpc.executor import prompt
    r, s = dataclasses.replace(_robot(family), name=name), _fixture_scene()
    now = json.dumps(json_schema(r, s)), prompt.vocab_doc(r), prompt.vocab_doc(None)
    for m in ("spec2mpc.program", "spec2mpc.program.vocab", "spec2mpc.program.validate"):
        monkeypatch.setattr(sys.modules[m], "HELD_ROBOTS", frozenset())
    assert now == (json.dumps(json_schema(r, s)), prompt.vocab_doc(r), prompt.vocab_doc(None))
    assert "pose_to(object" not in now[1] + now[2]


def test_panda_prompt_has_the_form_once():
    from spec2mpc.executor.prompt import vocab_doc
    d = vocab_doc(_panda())
    assert d.count("- pose_to(object, pointer)") == d.count("- pose_to(frame, pointer)") == 1


def test_label_text_round_trips_in_decoder_form():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "v2"))
    from sft4 import decodable

    from spec2mpc.core import to_jsonable
    from spec2mpc.executor.decode import parse_program
    from spec2mpc.executor.sft import to_sft_row
    r, s = _panda(), _fixture_scene()
    p = Program([Stage([Term("pose_to", ["mug_0", "ee"], {"w_pos": 2.0, "z_offset_m": -0.08800000000000001})], T1),
                 Stage([Term("pose_to", ["mug_0", "plate_0"], {"w_pos": 2.0, "x_offset_m": 0.0, "z_offset_m": 0.1})],
                       T1)])
    d = decodable(p.to_json())
    rec = {"command": "put the mug on the plate", "robot": to_jsonable(r), "scene": to_jsonable(s), "program": d}
    row = to_sft_row(rec, {"docs": True, "n_examples": 0, "compact": True})["messages"]
    got = parse_program(row[-1]["content"])
    assert "- pose_to(object, pointer)" in row[0]["content"]
    assert validate(got, r, s) == []
    assert got == Program.from_json(d) and got.stages[0].terms[0].params["z_offset_m"] == -0.088
    assert list(got.stages[0].terms[0].params) == ["z_offset_m", "w_pos"]  # vocab order: guided decoding needs it
    order = list(_props(r, s))
    idx = [order.index(k) for k in got.stages[1].terms[0].params]
    assert idx == sorted(idx)


def _props(r: RobotSpec, s: Scene) -> dict:
    terms = json_schema(r, s)["properties"]["stages"]["items"]["properties"]["terms"]["items"]["anyOf"]
    v = next(v for v in terms if v["properties"]["type"]["enum"] == ["pose_to"])
    return v["properties"]["params"]["properties"]


def test_robot_frame_terms_keep_plain_refs():
    fn, srcs = _build(_scene(), ("ee", "plate_0"))
    assert [type(s) for s in srcs] == [Ref, Ref]


def test_cost_is_zero_when_the_object_not_the_ee_is_at_the_target():
    s = _scene(mug=(0.52, 0.01, 0.3))  # 20 and 10 mm off the hand's axis, 10 mm below the pads
    fn, srcs = _build(s)
    d = [x.dyn(s) for x in srcs]
    tgt = np.array([0.6, 0.2, 0.26])
    ee = tgt - np.array([0.02, 0.01, -0.01])
    assert np.all(np.asarray(fn(_feat(ee), d)) < 1e-5)
    assert np.allclose(np.asarray(fn(_feat(tgt), d)), np.linalg.norm([0.02, 0.01, 0.01]), atol=1e-5)
    assert [i for x in srcs for i in entity_ids(x)] == ["mug_0", "plate_0"]


def test_offset_follows_slip_and_averages_noise():
    s = _scene()
    _, (a, b) = _build(s)
    a.dyn(s)
    # the hand moves with the object: the same offset
    s = _scene(mug=(0.7, 0.1, 0.4), ee=(0.7, 0.1, 0.41), t=0.1)
    assert np.allclose(a.dyn(s)["pos"], [0, 0, 0.01])  # along the hand's z, down
    # the same frame again (a held track) changes nothing, however far the hand moved on
    assert np.allclose(a.dyn(_scene(mug=(0.7, 0.1, 0.4), ee=(0.8, 0.1, 0.41), t=0.2))["pos"], [0, 0, 0.01])
    rng = np.random.default_rng(0)
    for k in range(150):  # 20 mm of slip along x, then noisy frames for 5 s
        s = _scene(mug=np.array([0.72, 0.1, 0.4]) + rng.normal(size=3) * 0.007, ee=(0.7, 0.1, 0.41), t=0.2 + k / 30)
        p = a.dyn(s)["pos"]
    assert np.linalg.norm(p - [0.02, 0, 0.01]) < 0.005
    # the target is averaged too
    for k in range(60):
        q = b.dyn(_scene(plate=np.array([0.6, 0.2, 0.2]) + rng.normal(size=3) * 0.007, t=k / 30))["pos"]
    assert np.linalg.norm(q - [0.6, 0.2, 0.2]) < 0.004


def test_grasp_form_brings_the_ee_to_the_averaged_object():
    assert validate(_prog("mug_0", "ee"), _robot(), _scene()) == []
    fn, (a, b) = _build(_scene(), ("mug_0", "ee"))  # z_offset_m 0.06: the ee 60 mm below the object
    assert type(b) is Ref and b.frame == 1 and isinstance(a, _Seen) and a.frame < 0
    rng = np.random.default_rng(0)
    for k in range(60):
        d = [x.dyn(_scene(mug=np.array([0.5, 0.0, 0.3]) + rng.normal(size=3) * 0.007, t=k / 30)) for x in (a, b)]
    assert np.linalg.norm(d[0]["pos"] - [0.5, 0.0, 0.3]) < 0.004
    assert np.all(np.asarray(fn(_feat([0.5, 0.0, 0.24]), d)) < 0.004)


def test_scene_without_robot_frames_rides_on_the_entry_pose():
    s = _scene()
    _, (a, _) = _build(s)
    assert isinstance(a, _Seen) and a.frame == 1
    assert np.allclose(a.dyn(Scene([e for e in s.entities if e.kind != "robot_frame"], None, 0.0))["pos"], [0, 0, 0.01])


def test_dropped_held_object_raises():
    s = _scene()
    _, (a, _) = _build(s)
    with pytest.raises(KeyError):
        a.dyn(Scene([e for e in s.entities if e.id != "mug_0"], None, 0.0))


def test_panda_moves_the_object_point_to_the_target():
    # closed loop on the kinematic plan model: a point 4 cm off the hand, carried rigidly, reaches the target while the
    # ee stays that far from it
    try:
        from spec2mpc.robots.v2 import load_robot, robot_frames_as_entities
        r = load_robot("arm", "panda", 0)
    except Exception as e:  # menagerie missing on this machine
        pytest.skip(f"panda unavailable: {e}")
    import mujoco
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    mpc = OracleMPC(r, Batcher(r, plan_coarse=True, backend="cpu", n_samples=12), seed=0)
    d = mujoco.MjData(mpc.m)
    d.qpos[:] = mpc.m.key_qpos[0]
    mujoco.mj_forward(mpc.m, d)
    off = np.array([0.04, 0.0, 0.03])

    def scene(t: float) -> Scene:
        fr = robot_frames_as_entities(r, d.qpos)
        ee = next(e for e in fr if e.id == "ee").pose
        from spec2mpc.mpc.sampling.costs import quat_to_mat
        return Scene(fr + [_ent("mug_0", ee[:3] + quat_to_mat(ee[3:]) @ off), _ent("plate_0", tgt, "fixture")], None, t)

    tgt = np.zeros(3)
    tgt = scene(0.0).get("mug_0").pose[:3] + [0.0, 0.08, -0.05]
    mpc.set_program(Program([Stage([Term("pose_to", ["mug_0", "plate_0"], {"w": 5.0}),
                                    Term("relative_pose", ["ee", "base"], {"w_pos": 0.0, "w_rot": 5.0})],
                                   Term("timeout", [], {"t_s": 60.0}))]), scene(0.0))
    mpc.batcher.register()
    e0 = np.linalg.norm(scene(0.0).get("mug_0").pose[:3] - tgt)
    for k in range(150):
        d.ctrl[:] = mpc.step(d.qpos.copy(), d.qvel.copy(), scene(k * mpc.dt))
        for _ in range(mpc.n_sub):
            mujoco.mj_step(mpc.m, d)
    mpc.batcher.unregister()
    s = scene(0.0)
    assert np.linalg.norm(s.get("mug_0").pose[:3] - tgt) < 0.3 * e0
    assert np.linalg.norm(s.get("ee").pose[:3] - tgt) > 0.03

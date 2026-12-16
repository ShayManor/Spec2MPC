"""Orientation-hold solver variants (configs/v2/mpc/sampling.yaml): B hold_lever_ref_m scales the ee hold's rotation
weight by min(1, (ref / L)^2); C hold_null_frac moves a fraction of the samples in the null space of the ee rotation
Jacobian. Both are off by default, and off leaves the planner as it was."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Program, Scene, Stage, Term
from spec2mpc.mpc.sampling import solver as S

HOLD = Term("relative_pose", ["ee", "base"], {"w_pos": 0.0, "w_rot": 30.0})


def _robot(name: str):
    try:
        from spec2mpc.robots.v2 import load_robot
        return load_robot("arm", name, 0)
    except Exception as e:  # menagerie missing on this machine
        pytest.skip(f"arm/{name} unavailable: {e}")


def _mpc(name: str, monkeypatch, **switches):
    base = S.load_cfg
    monkeypatch.setattr(S, "load_cfg", lambda fam: dict(base(fam), **switches))
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    r = _robot(name)
    return OracleMPC(r, Batcher(r, plan_coarse=True, backend="cpu", n_samples=12), seed=0)


def _run(mpc, terms, n: int = 3) -> list[np.ndarray]:
    # n control steps from the home pose toward a point 0.2 m beside the start ee
    d = mujoco.MjData(mpc.m)
    if mpc.m.nkey:
        d.qpos[:] = mpc.m.key_qpos[0]
    mujoco.mj_forward(mpc.m, d)
    go = Term("pose_to", ["ee", "base"], {"x_offset_m": 0.4, "y_offset_m": 0.2, "z_offset_m": 0.4})
    mpc.set_program(Program([Stage([go, *terms], Term("timeout", [], {"t_s": 10.0}))]), Scene([], None, 0.0))
    mpc.batcher.register()
    try:
        return [mpc.step(d.qpos.copy(), d.qvel.copy(), Scene([], None, 0.0)) for _ in range(n)]
    finally:
        mpc.batcher.unregister()


def test_switch_defaults():
    for fam in ("arm", "mobile_manipulator"):
        cfg = S.load_cfg(fam)
        assert cfg["hold_lever_ref_m"] == 0.11 and cfg["hold_null_frac"] == 0.0


def test_off_matches_absent_switches(monkeypatch):
    # the config's zero switches plan exactly as a config without the keys (the planner before the variants)
    base = S.load_cfg
    absent = lambda fam: {k: v for k, v in base(fam).items() if k not in ("hold_lever_ref_m", "hold_null_frac")}  # noqa: E731
    off = _run(_mpc("panda", monkeypatch, hold_lever_ref_m=0.0), [HOLD])
    monkeypatch.setattr(S, "load_cfg", absent)
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    r = _robot("panda")
    ref = _run(OracleMPC(r, Batcher(r, plan_coarse=True, backend="cpu", n_samples=12), seed=0), [HOLD])
    assert all(np.array_equal(a, b) for a, b in zip(off, ref))


def test_B_scales_the_hold_by_the_lever(monkeypatch):
    from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx
    panda = _mpc("panda", monkeypatch, hold_lever_ref_m=0.11)
    assert panda._lever_m == pytest.approx(0.2099, abs=1e-3)  # joint7 anchor to the pad TCP
    assert panda.cfg["hold_rot_scale"] == pytest.approx((0.11 / panda._lever_m) ** 2)
    assert "hold_rot_scale" not in _mpc("ur5e", monkeypatch, hold_lever_ref_m=0.11).cfg  # flange ee: 0.1 m lever
    # the hold cost of one tilted step scales by hold_rot_scale
    F = len(panda.robot.frames)
    fpos, fmat = np.zeros((F, 3)), np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
    tilt = np.array([[1, 0, 0], [0, np.cos(0.2), -np.sin(0.2)], [0, np.sin(0.2), np.cos(0.2)]])
    feat = {"fpos": np.stack([fpos, fpos]), "fmat": np.stack([fmat, fmat])}
    feat["fmat"][1, panda.robot.frames.index("ee")] = tilt
    cost = []
    for cfg in (dict(panda.cfg), {k: v for k, v in panda.cfg.items() if k != "hold_rot_scale"}):
        ctx = Ctx(list(panda.robot.frames), Scene([], None, 0.0), fpos, fmat, cfg, 0.02, [], False, 0.0)
        fn, srcs = BUILDERS["relative_pose"](HOLD, ctx)
        cost.append(float(fn(feat, [s.dyn(ctx.scene) for s in srcs])[0]))
    assert cost[0] == pytest.approx(panda.cfg["hold_rot_scale"] * cost[1], rel=1e-5) and cost[1] > 0


def test_C_samples_keep_the_ee_orientation(monkeypatch):
    mpc = _mpc("panda", monkeypatch, hold_null_frac=0.5)
    _run(mpc, [], n=1)
    assert mpc._proj is None  # no hold in the stage: plain samples
    _run(mpc, [HOLD], n=2)
    T = mpc._proj
    assert T is not None and T.shape == (mpc.m.nu, mpc.m.nu)
    jr = np.zeros((3, mpc.m.nv))
    mujoco.mj_jac(mpc.m, mpc.d, None, jr, mpc._ee_pos(mpc.d), mpc._ee_body)
    dq = np.random.default_rng(0).standard_normal((200, mpc.m.nu)) * 0.04
    v = np.zeros((200, mpc.m.nv))
    v[:, mpc._null_dofs] = (dq @ T.T)[:, mpc._null_acts]
    assert np.abs(v @ jr.T).max() < 1e-9  # the projected moves do not turn the ee
    size = np.linalg.norm((dq @ T.T)[:, mpc._null_acts], axis=1).mean()
    assert size == pytest.approx(np.linalg.norm(dq[:, mpc._null_acts], axis=1).mean(), rel=0.1)
    assert np.array_equal(T[np.ix_(mpc.gripper, mpc.gripper)], np.eye(len(mpc.gripper)))  # the gripper untouched

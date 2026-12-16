"""T33: rover2d logs geom clearance like arm and mobile_manipulator; the geom metric measures the nearest cylinder."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from spec2mpc.core.io import from_jsonable
from spec2mpc.mpc.sampling.env import MjSimEnv

BARN = Path("data/v2/cards/train/barn__world_100__1366408740.json")


def _box_to_cylinders(c: np.ndarray, R: np.ndarray, half: np.ndarray, cyl: np.ndarray, r: float) -> np.ndarray:
    # c [2] box center, R [2, 2] box axes in columns, half [2] half sizes, cyl [N, 2] centers -> [N] signed distances
    loc = (cyl - c) @ R  # [N, 2] centers in the box frame
    q = np.abs(loc) - half
    out = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
    return out - r


def test_barn_clearance_is_the_nearest_cylinder():
    if not BARN.exists():
        pytest.skip("BARN card not generated")
    pub = from_jsonable(json.loads(BARN.read_text())["public"])
    env = MjSimEnv(pub.robot)
    env.mpc = SimpleNamespace(dt=0.02)  # no JAX compile; holding the controls does not use the MPC
    env.reset(pub, 0)
    m, d = env.m, env.d
    cg = [g for g in range(m.ngeom) if m.geom(g).name.startswith("obstacles:")]
    cyl, r = d.geom_xpos[cg][:, :2].copy(), float(m.geom_size[cg[0]][0])
    bg = next(g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(int(b) for b in env.map.bodies))
    R, half = d.geom_xmat[bg].reshape(3, 3)[:2, :2], m.geom_size[bg][:2]
    # a spot 3-20 cm from the nearest cylinder, far from the field centroid
    xs, ys = np.meshgrid(np.arange(-4.5, 0.0, 0.05), np.arange(4.0, 12.0, 0.05))
    pts = np.c_[xs.ravel(), ys.ravel()]
    near = np.array([_box_to_cylinders(p, R, half, cyl, r).min() for p in pts])
    ok = (near > 0.03) & (near < 0.2)
    far = np.linalg.norm(pts - cyl.mean(0), axis=1)
    target = pts[ok][np.argmax(far[ok])]
    # base_x and base_y are slide joints; solve for the joint offsets that move the base geom onto the target
    ax = np.stack([d.xaxis[j][:2] for j in (0, 1)], 1)  # [2, 2] world directions of the two slides
    d.qpos[:2] += np.linalg.solve(ax, target - d.geom_xpos[bg][:2])
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    assert np.allclose(d.geom_xpos[bg][:2], target, atol=1e-9)
    tr = env.run_actions(lambda sc: d.ctrl[env.map.act].copy(), 0.1).trace
    want = _box_to_cylinders(d.geom_xpos[bg][:2], d.geom_xmat[bg].reshape(3, 3)[:2, :2], half, cyl, r).min()
    # T34: one entity (and one clearance_m key) per cylinder
    per = np.stack([v for k, v in tr.items() if k.startswith("clearance_m/obstacles:")])
    assert len(per) == len(cg) and per.shape[1] == len(tr["t_s"])
    assert per.min(0)[-1] == pytest.approx(want, abs=1e-6)
    assert np.allclose(tr["min_clearance_m"], per.min(0))

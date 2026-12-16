"""T48d: clearance(robot, ...) also keeps the distal arm links (clear_links spheres) clear of the named boxes."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Entity, Scene, Term
from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx
from spec2mpc.mpc.sampling.solver import load_cfg
from spec2mpc.mpc.sampling.stages import link_points, resolve_frames
from spec2mpc.robots.v2.registry import build_model, load_robot

ARMS = ["panda", "ur5e", "ur10e", "xarm7", "kinova_gen3", "iiwa14", "sawyer", "vx300s"]


@pytest.mark.parametrize("fam,name", [("arm", n) for n in ARMS] + [("mobile_manipulator", n) for n in ("stretch", "tiago")])
def test_link_spheres_cover_the_link_geoms(fam, name):
    # every point of each clear_links geom's AABB lies inside some sphere of its body
    robot = load_robot(fam, name, None)
    m = build_model(robot)
    fr, gi, ctr, rad = link_points(m, robot)
    rng = np.random.default_rng(0)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b not in fr.ids or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        loc = c + rng.uniform(-1, 1, (200, 3)) * h
        if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            ax = int(np.argmax(h))  # round cross-section: keep the samples inside it
            o = [i for i in range(3) if i != ax]
            r = np.linalg.norm(loc[:, o] - c[o], axis=1)
            loc = loc[r <= h[o[0]]]
        p = m.geom_pos[g] + loc @ R.reshape(3, 3).T  # body frame
        mine = gi == fr.ids.index(b)
        dist = np.linalg.norm(p[:, None] - ctr[mine][None], axis=-1) - rad[mine][None]
        assert np.all(dist.min(1) <= 1e-9), (name, g)


def test_clearance_cost_sees_a_box_at_the_forearm():
    # a box at a forearm sphere, far from the base and ee points: costed with the link spheres, free without them
    robot = load_robot("arm", "sawyer", None)
    m = build_model(robot)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    fr = resolve_frames(m, robot)
    lf, gi, ctr, rad = link_points(m, robot)
    k = int(np.flatnonzero(gi == 0)[0])  # right_l4 (forearm)
    p = lf.pos(d)[0] + lf.mat(d)[0] @ ctr[k]
    assert min(np.linalg.norm(fr.pos(d) - p, axis=1)) > 0.1
    scene = Scene([Entity("box_0", "box", "object", np.r_[p, 1.0, 0, 0, 0], np.full(3, 0.01), None, None)], None, 0.0)
    feat = {"fpos": np.stack([fr.pos(d)] * 2), "fmat": np.stack([fr.mat(d)] * 2), "lpos": np.stack([lf.pos(d)] * 2),
            "lmat": np.stack([lf.mat(d)] * 2), "t": np.zeros(2)}
    term = Term("clearance", ["robot", "box_0"], {"margin_m": 0.02})
    cfg = load_cfg("arm")
    costs = []
    for c in (dict(cfg, link_pts=(gi, ctr, rad)), cfg):
        ctx = Ctx(list(robot.frames), scene, fr.pos(d), fr.mat(d), c, 0.02, [], False, 0.0)
        fn, (boxes,) = BUILDERS["clearance"](term, ctx)
        costs.append(float(fn(feat, [boxes.dyn(scene)])[0]))
    assert costs[0] > 0.0 and costs[1] == 0.0


def test_cpu_backend_reads_the_link_frames():
    # the CPU sensor rollout gives the same link frames as SamplingMPC._features
    from spec2mpc.oracle.batch import _SensorRollout
    robot = load_robot("arm", "sawyer", None)
    m = build_model(robot)
    ro = _SensorRollout(robot, m, 1)
    q = m.qpos0 + 0.3
    f0, _ = ro.features(q[None], np.zeros((1, m.nv)), np.zeros(1), np.zeros((1, 1, 1, m.nu)))
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    lf = link_points(m, robot)[0]
    assert np.allclose(f0["lpos"][0], lf.pos(d), atol=1e-5)
    assert np.allclose(f0["lmat"][0], lf.mat(d), atol=1e-5)

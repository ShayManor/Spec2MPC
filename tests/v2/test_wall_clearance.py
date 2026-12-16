"""Task 23: min_clearance counts scenes.walls() fixtures (polylines without a box extent)."""
from __future__ import annotations

import numpy as np

from spec2mpc.core import RobotSpec, Scene
from spec2mpc.oracle.batch import _quat_mats, min_clearance
from spec2mpc.robots.v2 import load_robot
from spec2mpc.tasks.scenes import WALL_THICK_M, _B, make_scene


def _robot(frames=("base",)) -> RobotSpec:
    # not a wheeled family: min_clearance measures the base point (Task 24 subtracts a wheeled footprint)
    return RobotSpec(family="quadrotor", name="kart_0", mjcf_path="x.xml", params={}, frames=list(frames),
                     actuators=["a0"], limits={}, floors={"min_clearance_m": 0.02}, runtime={}, perception={})


def _trace(scene: Scene, frames: dict[str, np.ndarray]) -> dict:
    # frames: id -> [T, 3] positions; static entity poses as MjSimEnv logs them
    T = len(next(iter(frames.values())))
    tr = {"t_s": np.arange(T) * 0.02}
    for k, p in frames.items():
        tr[f"entity_pose/{k}"] = np.c_[p, np.tile([1.0, 0, 0, 0], (T, 1))]
    for e in scene.entities:
        tr[f"entity_pose/{e.id}"] = np.tile(e.pose, (T, 1))
    return tr


def _walls(polylines, height=0.3) -> Scene:
    b = _B(np.random.default_rng(0))
    b.walls("w", "walls", [np.asarray(p, float) for p in polylines], height, WALL_THICK_M)
    return Scene(list(b.ents), None, 0.0)


def _old_min_clearance(trace: dict, robot: RobotSpec, gt) -> np.ndarray:
    # min_clearance before Task 23 (boxes only)
    T = len(trace["t_s"])
    fr = [trace[f"entity_pose/{f}"][:, :3] for f in robot.frames if f"entity_pose/{f}" in trace]
    ents = [e for e in gt.entities if e.kind in ("object", "fixture") and e.extent is not None and e.id != "floor"
            and f"entity_pose/{e.id}" in trace]
    if not fr or not ents:
        return np.full(T, 10.0)
    p = np.stack(fr, 1)
    out = np.full(T, np.inf)
    for e in ents:
        pose = trace[f"entity_pose/{e.id}"]
        R = _quat_mats(pose[:, 3:])
        local = np.einsum("tji,tfj->tfi", R, p - pose[:, None, :3])
        q = np.abs(local) - np.asarray(e.extent, np.float64)
        d = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)
        out = np.minimum(out, d.min(1))
    return out


def test_straight_wall_distance():
    sc = _walls([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]])
    # 0.5 m beside the wall, inside it, and 0.5 m above its top
    p = np.array([[2.0, 0.5, 0.1], [2.0, 0.0, 0.1], [2.0, 0.0, 0.8]])
    c = min_clearance(_trace(sc, {"base": p}), _robot(), sc)
    assert abs(c[0] - (0.5 - WALL_THICK_M / 2)) < 1e-9
    assert c[1] < 0.0
    assert abs(c[2] - 0.5) < 1e-9
    # before Task 23 walls were invisible: the no-entity sentinel
    assert np.all(_old_min_clearance(_trace(sc, {"base": p}), _robot(), sc) == 10.0)


def test_two_loops_have_no_join_segment():
    # inner and outer square loops, 0.5 m vertex spacing; walls() joins inner[-1] = (1, 0) to outer[0] = (3, 0)
    def square(h):
        s = np.arange(-h, h, 0.5)
        sides = [np.c_[np.full_like(s, h), s], np.c_[-s, np.full_like(s, h)], np.c_[np.full_like(s, -h), -s],
                 np.c_[s, np.full_like(s, -h)]]
        loop = np.concatenate(sides)
        loop = np.roll(loop, -int(np.argmin(np.linalg.norm(loop - [h, 0.0], axis=1))), 0)
        return np.r_[loop, loop[:1]]
    sc = _walls([square(1.0), square(3.0)])
    c = min_clearance(_trace(sc, {"base": np.array([[2.0, 0.0, 0.1], [0.0, 2.0, 0.1]])}), _robot(), sc)
    assert np.allclose(c, 1.0 - WALL_THICK_M / 2)


def test_generated_track_start_is_clear_of_both_walls():
    rb = load_robot("kart", "kart", 0)
    _, sc = make_scene("track", rb, 0)
    path, wall = sc.get("track_0").points, sc.get("track_0_wall").points[:, :2]
    p = np.c_[path[:, :2], np.full(len(path), 0.1)]
    c = min_clearance(_trace(sc, {"base": p}), _robot(), Scene([sc.get("track_0_wall")], None, 0.0))
    # the centre line is half a track width from either wall; brute force over the true per-loop segments
    left, right = np.split(wall, 2)
    ref = np.full(len(p), np.inf)
    for loop in (left, right):
        for a, b in zip(loop[:-1], loop[1:]):
            ab = b - a
            u = np.clip(((p[:, :2] - a) @ ab) / (ab @ ab), 0, 1)
            ref = np.minimum(ref, np.linalg.norm(p[:, :2] - (a + u[:, None] * ab), axis=1))
    assert np.allclose(c, ref - WALL_THICK_M / 2) and c.min() > 0.2


def test_box_only_scene_unchanged():
    rb = load_robot("kart", "kart", 0)
    _, sc = make_scene("floor_obstacles", rb, 0)
    assert not any(e.kind == "fixture" and e.extent is None and e.points is not None for e in sc.entities)
    rng = np.random.default_rng(1)
    fr = {"base": rng.uniform(-3, 3, (200, 3)), "ee": rng.uniform(-3, 3, (200, 3))}
    tr, r = _trace(sc, fr), _robot(("base", "ee"))
    assert np.array_equal(min_clearance(tr, r, sc), _old_min_clearance(tr, r, sc))
    assert np.all(min_clearance(tr, r, sc) < 10.0)

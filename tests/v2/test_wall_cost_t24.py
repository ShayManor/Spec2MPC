"""Task 24: clearance(.., scene) sees walls() fixtures segment by segment, refills its slots with entities
perceived after stage entry, leaves out the floor; min_clearance measures wheeled bodies, not base points."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from spec2mpc.core import Entity, RobotSpec, Scene, Term
from spec2mpc.mpc.sampling.costs import _Boxes, _clearance, box_dist, wall_boxes, Ctx
from spec2mpc.mpc.sampling.solver import load_cfg
from spec2mpc.mpc.sampling.stages import footprint_box, footprint_circles, footprint_radius
from spec2mpc.oracle.batch import _wall_clearance, min_clearance
from spec2mpc.robots.v2 import load_robot
from spec2mpc.tasks.scenes import WALL_THICK_M, _B, make_scene

Q0 = [1.0, 0.0, 0.0, 0.0]


def _walls(polylines, height=0.3) -> Scene:
    b = _B(np.random.default_rng(0))
    b.walls("w", "walls", [np.asarray(p, float) for p in polylines], height, WALL_THICK_M)
    return Scene(list(b.ents), None, 0.0)


def _frame(p) -> Entity:
    return Entity("base", "base", "robot_frame", np.r_[p, Q0], None, None, None)


def _box(i, p, ext) -> Entity:
    return Entity(i, i, "fixture", np.r_[p, Q0], np.asarray(ext, float), None, None)


def _cost(scene: Scene, z0: float, traj: np.ndarray, cloud="scene", margin=0.2, now: Scene | None = None):
    # clearance(robot, cloud) for a base-only robot standing at traj[0] (height z0) when the stage starts,
    # evaluated on traj [H+1, 3] against the scene perceived now (default: the stage-entry scene)
    p0 = np.r_[traj[0, :2], z0]
    ctx = Ctx(["base"], Scene([_frame(p0)] + list(scene.entities), None, 0.0), p0[None], np.eye(3)[None],
              load_cfg("kart"), 0.02, [], True, z0)
    fn, (src,) = _clearance(Term("clearance", ["robot", cloud], {"margin_m": margin}), ctx)
    now = now or scene
    d = src.dyn(Scene([_frame(traj[0])] + list(now.entities), None, 0.0))
    feat = {"t": jnp.zeros(len(traj)), "fpos": jnp.asarray(traj)[:, None]}
    return float(fn(feat, [{k: jnp.asarray(v) for k, v in d.items()}]).sum()), src, d


def test_wall_boxes_give_the_true_distance():
    rb = load_robot("kart", "kart", 0)
    for kind in ("course", "track", "road"):
        _, sc = make_scene(kind, rb, 0)
        w = next(e for e in sc.entities if wall_boxes(e) is not None)
        pos, mat, ext = wall_boxes(w)
        rng = np.random.default_rng(0)
        lo, hi = w.points[:, :2].min(0) - 2, w.points[:, :2].max(0) + 2
        p = np.c_[rng.uniform(lo, hi, (500, 2)), rng.uniform(0, 2 * w.pose[2], 500)]
        d = np.asarray(box_dist(jnp.asarray(p)[:, None], pos[None], mat[None], ext[None])).min(1)
        ref = _wall_clearance(p[None], w)[0]
        # equal up to the rounded corner of the rubric's slab at a segment end, (sqrt(2) - 1) x half thickness
        assert np.max(np.abs(d - ref)) <= (np.sqrt(2) - 1) * WALL_THICK_M / 2 + 1e-6
    sc = _walls([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], [[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]]])
    assert len(wall_boxes(sc.entities[0])[0]) == 5  # the join (3, 0) -> (0, 5) is no wall
    pos, mat, ext = wall_boxes(sc.entities[0])
    d = np.asarray(box_dist(jnp.asarray([[1.5, 0.5, 0.1]])[:, None], pos[None], mat[None], ext[None])).min()
    assert abs(d - (0.5 - WALL_THICK_M / 2)) < 1e-9


def test_cost_varies_with_command_near_a_wall():
    sc = _walls([[[x, 0.0] for x in range(-5, 6)]])
    start, t = np.array([0.0, 0.2, 0.1]), np.linspace(0, 1, 11)[:, None]
    toward = start + t * [0.0, -0.5, 0.0]
    along = start + t * [1.0, 0.0, 0.0]
    away = start + t * [0.0, 0.5, 0.0]
    c_to, src, d = _cost(sc, 0.1, toward)
    c_al, c_aw = _cost(sc, 0.1, along)[0], _cost(sc, 0.1, away)[0]
    assert len(d["on"]) == 10 + load_cfg("kart")["clearance_slots"] and src.ids == ["w"]
    assert c_to > c_al > 0.0 and c_aw == 0.0


def test_late_perceived_entity_fills_a_slot():
    cone = _box("cone_0", [3.0, 0.0, 0.2], [0.12, 0.12, 0.2])
    traj = np.array([0.0, 0.0, 0.16]) + np.linspace(0, 1, 11)[:, None] * [3.0, 0.0, 0.0]
    entry, later = Scene([], None, 0.0), Scene([cone], None, 0.0)
    c_none, src, d0 = _cost(entry, 0.16, traj)
    c_cone, _, d1 = _cost(entry, 0.16, traj, now=later)
    assert c_none == 0.0 and c_cone > 0.0
    assert d0["on"].shape == d1["on"].shape and d1["on"].sum() == 1  # same box count: nothing recompiles
    # nearest first when perception holds more than the slots
    src.slots = 1
    far = _box("far_0", [9.0, 0.0, 0.2], [0.1, 0.1, 0.2])
    d = src.dyn(Scene([_frame(traj[0]), far, cone], None, 0.0))
    assert np.allclose(d["pos"][d["on"] > 0], [[3.0, 0.0, 0.2]])
    # a named cloud is unchanged: its one entity, no slots
    _, src, d = _cost(later, 0.16, traj, cloud="cone_0")
    assert src.ids == ["cone_0"] and src.slots == 0 and d["on"].tolist() == [1.0]


def test_floor_left_out_of_the_scene_cloud():
    floor = _box("floor", [0.0, 0.0, 0.0], [100.0, 100.0, 0.0])
    idle = np.tile([0.0, 0.0, 0.16], (11, 1))  # a kart's base frame, wheels on the floor
    c, src, d = _cost(Scene([floor], None, 0.0), 0.16, idle, margin=1.0)
    assert c == 0.0 and src.skip == {"floor"} and d["on"].sum() == 0
    # named, the floor still counts (the frame is 0.16 m above it)
    assert _cost(Scene([floor], None, 0.0), 0.16, idle, cloud="floor", margin=1.0)[0] > 0.0
    # a box above the lowest frame is no support surface
    table = _box("table_0", [0.0, 0.0, 0.3], [1.0, 1.0, 0.05])
    assert _cost(Scene([table], None, 0.0), 0.16, idle, margin=1.0)[1].skip == set()


def test_min_clearance_measures_the_footprint_box_for_wheeled_families_only():
    sc = _walls([[[x, 0.0] for x in range(-5, 6)]])
    T = 3
    tr = {"t_s": np.arange(T) * 0.02, "entity_pose/base": np.tile([0.0, 2.0, 0.1] + Q0, (T, 1)),
          "entity_pose/w": np.tile(sc.entities[0].pose, (T, 1))}
    point = 2.0 - WALL_THICK_M / 2
    for fam, name in (("kart", "kart"), ("mobile_base", "diffdrive"), ("rover2d", "rover2d")):
        r = load_robot(fam, name, 0)
        assert r.frames == ["base"]
        c, h = footprint_box(r)  # user-approved 2026-11-08: the box's near side, at or past the old padded point
        assert np.allclose(min_clearance(tr, r, sc), point + c[1] - h[1])
        assert np.all(min_clearance(tr, r, sc) >= point - footprint_radius(r))
    other = RobotSpec(family="quadrotor", name="q", mjcf_path="x.xml", params={}, frames=["base"], actuators=[],
                      limits={}, floors={}, runtime={}, perception={})
    assert np.allclose(min_clearance(tr, other, sc), point)


def test_env_observes_walls_as_map_geometry():
    from spec2mpc.mpc.sampling.env import MjSimEnv
    rb = load_robot("kart", "kart", 0)
    xml, gt = make_scene("course", rb, 0)
    env = MjSimEnv(rb)
    env.reset_world(xml, gt, 0)
    w = env.observe().get("course_0_wall")
    # the ground-truth polyline, not perception's one bounding box around the whole wall body
    assert w.extent is None and np.array_equal(w.points, gt.get("course_0_wall").points)


def test_perception_sensor_follows_a_registry_base_frame():
    # kart "base" is site:base_site; the sensor must sit there, not at the world origin, so a cone
    # 45 m from the origin (past range_m) is seen when the kart is 5 m from it
    import mujoco
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.perception.v2.ground_truth import perceive_gt
    rb = load_robot("kart", "kart", 0)
    xml = ('<mujoco><worldbody><geom type="plane" size="100 100 0.1"/>'
           '<body name="cone_0" pos="45 0 0.3"><geom type="box" size="0.2 0.2 0.3"/></body></worldbody></mujoco>')
    m, _, _ = compose(xml, rb)
    d = mujoco.MjData(m)
    d.qpos[:3] = [40.0, 0.0, 0.3]
    mujoco.mj_forward(m, d)
    assert rb.perception["range_m"] < 45.0
    sc = perceive_gt(m, d, rb, {**rb.perception, "p_miss": 0.0}, np.random.default_rng(0))
    assert np.allclose(sc.get("base").pose[:2], [40.0, 0.0], atol=1e-6)
    assert sc.get("cone_0") is not None


def test_kart_clearance_margin_is_footprint_padded():
    # measured on lane_follow-neutral-kart-bc8645-s0: margin 0.2 from the base point lets the chassis hit cone_0
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    rb = load_robot("kart", "kart", 0)
    mpc = SamplingMPC(rb)
    assert mpc.clear_pad == footprint_circles(rb)[1] > 0.5
    assert np.isclose(mpc.pad_clearance(Term("clearance", ["robot", "scene"], {"margin_m": 0.2})).params["margin_m"],
                      0.2 + footprint_circles(rb)[1])

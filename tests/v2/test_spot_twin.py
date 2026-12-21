import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
from spec2mpc.core import Entity, Program, Scene, Stage, Term  # noqa: E402
from spec2mpc.deploy.spot.execute import run  # noqa: E402
from spec2mpc.deploy.spot.interface import SpotCommand, spot_arm_spec  # noqa: E402
from spec2mpc.deploy.spot.planner import SpotArmMPC  # noqa: E402
from spec2mpc.robots.v2.registry import menagerie_path  # noqa: E402

pytestmark = pytest.mark.skipif(not (Path(os.environ.get("MENAGERIE_PATH") or menagerie_path())
                                     / "boston_dynamics_spot" / "spot_arm.xml").exists(), reason="needs Menagerie")


def ent(id, kind, xyz, ext):
    return Entity(id, id, kind, np.array([*xyz, 1.0, 0, 0, 0]), np.array(ext), None, None)


def room(top=0.72, gap=4.0):
    # the tables face each other; the object and the place region are 0.18 m in from their edges
    return Scene([ent("table_1", "fixture", (-1.1, 0, top / 2), (0.35, 0.6, top / 2)),
                  ent("table_2", "fixture", (gap + 0.35, 0, top / 2), (0.35, 0.6, top / 2)),
                  ent("object_0", "object", (gap + 0.18, 0, top + 0.0605), (0.027, 0.027, 0.06)),
                  ent("place_0", "region", (-0.93, 0, top + 0.06), (0.08, 0.08, 0.005))], None, 0.0)


def fetch():
    # a fixed program that exercises the planner; the demo itself only runs programs VLC writes
    t = Term
    up, at = {"z_offset_m": 0.16, "w_pos": 2.0}, {"w_pos": 2.0}
    op, cl = t("gripper", ["open"], {}), t("gripper", ["close"], {})
    return Program([
        Stage([op, t("pose_to", ["ee", "object_0"], up)], t("dist_below", ["ee", "object_0"], {"d": 0.164})),
        Stage([op, t("pose_to", ["ee", "object_0"], at)], t("dist_below", ["ee", "object_0"], {"d": 0.015})),
        Stage([cl], t("gripper_closed", [], {})),
        Stage([cl, t("pose_to", ["object_0", "place_0"], up)], t("dist_below", ["object_0", "place_0"], {"d": 0.164})),
        Stage([cl, t("pose_to", ["object_0", "place_0"], at)], t("dist_below", ["object_0", "place_0"], {"d": 0.02})),
        Stage([op], t("timeout", [], {"t_s": 1.5})),
        Stage([op, t("pose_to", ["ee", "place_0"], {"z_offset_m": 0.16, "w_pos": 2.0})], t("timeout", [], {"t_s": 3.0}))])


def test_body_follows_velocity():
    from spec2mpc.deploy.spot.twin import TwinBody
    b = TwinBody(room())
    x0 = b.state().base[0]
    for _ in range(30):
        b.command(SpotCommand(base_vel=np.array([0.3, 0, 0])), 0.1)
    assert 0.6 < b.state().base[0] - x0 < 0.95


def test_fetch_delivers_without_touching_a_table():
    from spec2mpc.deploy.spot.twin import TwinBody
    b = TwinBody(room(), base=(0, 0, np.pi))
    r = run(b, SpotArmMPC(spot_arm_spec()), fetch(), 60.0)
    o = b.scene().get("object_0").pose[:3]
    assert r.status == "timeout", r.reason
    assert np.hypot(o[0] + 0.93, o[1]) < 0.04 and abs(o[2] - 0.78) < 0.01
    assert b.collisions() == [] and b.min_clearance_m >= 0.1


def test_closing_on_nothing_stops():
    from spec2mpc.deploy.spot.twin import TwinBody
    b = TwinBody(room(), base=(3.0, 0, 0))
    real = b.scene
    b.scene = lambda: Scene([dataclasses.replace(e, pose=e.pose + np.r_[0, 0.15, 0, 0, 0, 0, 0]) if e.id == "object_0" else e
                             for e in real().entities], None, real().t_s)  # perceived 15 cm to the side
    r = run(b, SpotArmMPC(spot_arm_spec()), fetch(), 60.0)
    assert (r.status, r.reason) == ("stopped", "missed grasp")


def test_approach_from_the_side_does_not_knock_the_object():
    # dist_below also holds beside the object, so the hover stage can end with the hand low and to one side
    from spec2mpc.deploy.spot.twin import TwinBody
    b = TwinBody(room(), seed=103, base=(0.5, 0, 0), obj_noise_m=0.03)
    r = run(b, SpotArmMPC(spot_arm_spec(), seed=103), fetch(), 60.0)
    assert r.status == "timeout", r.reason

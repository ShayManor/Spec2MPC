"""T36: the tracks kart walls are scenes.walls() fixtures, so they reach the planner as one clearance box per
MJCF wall geom (as the rover2d track_0_wall does), and contacts with their geoms still name the wall entity."""
from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Term
from spec2mpc.mpc.sampling.costs import BUILDERS, Ctx, wall_boxes
from spec2mpc.mpc.sampling.env import MjSimEnv
from spec2mpc.mpc.sampling.solver import load_cfg
from spec2mpc.tasks.sources import tracks

requires_tracks = pytest.mark.skipif(not tracks.available(), reason="track assets absent")


def _kart_card():
    return next(c for c in tracks.cards(6, 0) if c.public.family == "kart")


@requires_tracks
def test_wall_boxes_equal_the_mjcf_wall_geoms():
    xml, sc = tracks.scene(_kart_card())
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for wid in ("wall_left", "wall_right"):
        e = sc.get(wid)
        assert e.kind == "fixture" and e.extent is None
        pos, mat, ext = wall_boxes(e)
        g = [k for k in range(m.ngeom) if m.geom(k).name.startswith(f"{wid}:")]
        assert len(g) == len(pos)
        assert np.allclose(pos, d.geom_xpos[g], atol=1e-4)
        assert np.allclose(ext, m.geom_size[g], atol=1e-3)  # the MJCF writes sizes to 1 mm
        assert np.allclose(mat, d.geom_xmat[g].reshape(-1, 3, 3), atol=1e-4)


@requires_tracks
def test_planner_scene_and_clearance_cost_hold_the_walls():
    card = _kart_card()
    env = MjSimEnv(card.public.robot)
    env.mpc = SimpleNamespace(dt=0.04)  # no JAX compile; only the perceived scene and the cost are read
    scene = env.reset(card.public, 0)
    assert {"wall_left", "wall_right"} <= {e.id for e in scene.entities}
    g = next(k for k in range(env.m.ngeom) if env.m.geom(k).name == "wall_left:3")
    assert env._entity_of_geom(g) == "wall_left"  # no_contact(robot, wall_left) still sees these contacts
    base = scene.get("base").pose
    ctx = Ctx(["base"], scene, base[None, :3], np.eye(3)[None], load_cfg("kart"), 0.04, [], True, float(base[2]))
    fn, (boxes,) = BUILDERS["clearance"](Term("clearance", ["robot", "scene"], {"margin_m": 0.2}), ctx)
    assert boxes.ids == ["wall_left", "wall_right"]
    dyn = boxes.dyn(scene)
    n = sum(len(wall_boxes(scene.get(i))[0]) for i in boxes.ids)
    assert int(dyn["on"].sum()) == n
    # a point on a wall segment costs, the route start (between the walls) does not
    p_wall = np.r_[dyn["pos"][0][:2], 0.1]
    rt0 = np.r_[scene.get("route").points[0][:2], 0.1]
    for p, hit in ((p_wall, True), (rt0, False)):
        feat = {"t": np.zeros(2), "fpos": np.array([[base[:3]], [p]])}
        assert (float(fn(feat, [dyn])[0]) > 0.0) == hit

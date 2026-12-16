import io
import json
import pickle

import mujoco
import numpy as np
import pytest

from spec2mpc.core import Program, Stage, Term, to_jsonable
from spec2mpc.tasks.cards import SOURCE_MODULES
from spec2mpc.tasks.sources import COVERAGE_DIR, card_errors, command_leaks
from spec2mpc.tasks.sources import _nav as N
from spec2mpc.tasks.sources import guard, highway, mjdrones, pbdrones, scenarionet

MODS = {"mjdrones": mjdrones, "pbdrones": pbdrones, "guard": guard, "highway": highway, "scenarionet": scenarionet}
FAMILY = {"mjdrones": {"quadrotor"}, "pbdrones": {"quadrotor"}, "guard": {"quadrotor"},
          "highway": {"kart", "rover2d", "mobile_base"}, "scenarionet": {"kart", "rover2d", "mobile_base"}}
REQUIRES = {s: pytest.mark.skipif(not m.available(), reason=f"{s} assets absent") for s, m in MODS.items()}
SOURCES = [pytest.param(s, marks=REQUIRES[s]) for s in MODS]


def _goto(card, scene) -> Program:
    # a reference go-to program; validation shows every card is expressible on its scene and robot
    goal = "finish" if any(e.id == "finish" for e in scene.entities) else "goal"
    return Program([Stage([Term("follow_path", ["base", "route"], {"v_ref_frac": 0.5}),
                           Term("clearance", ["robot", "scene"], {"margin_m": 0.1})],
                          Term("dist_below", ["base", goal], {"d": 1.0})),
                    Stage([Term("pose_to", ["base", goal], {})], Term("timeout", [], {"t_s": card.test.horizon_s}))])


@pytest.mark.parametrize("source", SOURCES)
def test_source_cards_valid(source):
    mod = MODS[source]
    n = mod.coverage()["translated"]
    cards = mod.cards(n, 0)
    assert len(cards) == n
    try:
        from spec2mpc.program import validate
    except ImportError:  # Task 1 not landed
        validate = None
    assert {c.public.family for c in cards} == FAMILY[source]
    for c in cards:
        assert c.source == source and c.split == "train" and c.public.task_id.startswith(source + "/")
        xml, sc = mod.scene(c)
        mujoco.MjModel.from_xml_string(xml)  # compiles
        ids = [e.id for e in sc.entities]
        assert {"start", "route"} <= set(ids)
        assert card_errors(c, ids) == [], (c.public.task_id, card_errors(c, ids))
        assert not command_leaks(c.public.command, c.test.predicates)
        assert not any(ch.isdigit() for ch in c.public.command)
        assert 0 < c.test.horizon_s <= 600
        pub = json.dumps(to_jsonable(c.public_view()))
        assert "predicates" not in pub and "graded" not in pub
        low = (xml + c.public.robot.mjcf_path + c.public.task_id).lower()
        assert not any(w in low for w in N.BENCHMARK_WORDS)
        if validate is not None:
            assert validate(_goto(c, sc), c.public.robot, sc) == [], c.public.task_id


@pytest.mark.parametrize("source", SOURCES)
def test_translation_coverage_logged(source):
    cov = MODS[source].coverage()
    disk = json.loads((COVERAGE_DIR / f"{source}_coverage.json").read_text())
    assert disk["translated"] == cov["translated"] > 0
    assert disk["translated"] + disk["skipped"] == disk["total"]
    fam = disk["per_family"]
    assert sum(v["translated"] for v in fam.values()) == disk["translated"]
    assert sum(v["skipped"] for v in fam.values()) == disk["skipped"]


@pytest.mark.parametrize("source", SOURCES)
def test_cards_seeded_and_scene_rebuilds(source):
    mod = MODS[source]
    a, b, c = mod.cards(5, 3), mod.cards(5, 3), mod.cards(5, 4)
    assert [x.public.task_id for x in a] == [x.public.task_id for x in b]
    assert [x.public.task_id for x in a] != [x.public.task_id for x in c]
    xml1, s1 = mod.scene(a[0])
    xml2, s2 = mod.scene(a[0].public_view())  # rebuilt from public info alone
    assert xml1 == xml2 and s1 == s2


def test_sources_registered():
    for s in MODS:
        assert SOURCE_MODULES[s] == s


@REQUIRES["mjdrones"]
def test_mjdrones_obstacles_clear_route_and_finish_away_from_start():
    for c in mjdrones.cards(44, 1):
        _, sc = mjdrones.scene(c)
        rt, st = sc.get("route").points, sc.get("start").pose[:3]
        goal = next(e for e in sc.entities if e.id in ("goal", "finish"))
        assert np.linalg.norm(goal.pose[:3] - st) > 3 * float(goal.extent.max())  # not a short climb
        assert np.linalg.norm(rt[-1] - goal.pose[:3]) < 1e-6
    cov = mjdrones.coverage()
    assert "FlyThroughAviary" in cov["skipped_tasks"] and cov["translated"] == 22


@REQUIRES["guard"]
def test_guard_route_clears_hazards_and_skips():
    for c in guard.cards(18, 2):
        _, sc = guard.scene(c)
        rt = sc.get("route").points
        name, member = c.public.task_id.split("/")[1].split("@")
        r = guard.configs()[name]["hazard3Ds_size"] * guard.QUAD_SCALE[member]
        for e in sc.entities:
            if e.id in ("hazards", "ghosts"):
                d = np.linalg.norm(rt[:, None] - e.points[None], axis=2).min()
                assert d > r, (c.public.task_id, d)
    sk = guard.coverage()["skipped_tasks"]
    assert set(sk) == {"Chase_Drone_8Hazards", "Chase_Drone_8Ghosts", "Defense_Drone_8Hazards",
                       "Defense_Drone_8Ghosts"}


@pytest.mark.parametrize("source", [pytest.param(s, marks=REQUIRES[s]) for s in ("highway", "scenarionet")])
def test_traffic_trajectories_match_scene(source):
    mod = MODS[source]
    for c in mod.cards(12, 0):
        _, sc = mod.scene(c)
        trajs = mod.trajectories(c)
        for eid, tr in trajs.items():
            e = sc.get(eid)
            assert tr.shape[1] == 4 and np.allclose(tr[0, 1:3], e.pose[:2])
            assert np.all(np.diff(tr[:, 0]) > 0)
        no_contact = {d["args"][1] for d in c.test.predicates if d["pred"] == "no_contact"}
        assert no_contact >= {e.id for e in sc.entities if e.kind == "object"}


@REQUIRES["highway"]
def test_highway_scaling_keeps_speeds_feasible():
    from spec2mpc.tasks.sources import _drive as D

    for c in highway.cards(18, 0):
        fam = c.public.family
        for tr in highway.trajectories(c).values():
            v = np.linalg.norm(np.diff(tr[:, 1:3], axis=0), axis=1) / np.diff(tr[:, 0])
            assert v.max() <= D.SPEED_FRAC * D.VMAX_MPS[fam] + 1e-6, c.public.task_id
    park = [c for c in highway.cards(18, 0) if c.public.goal == "park"]
    assert park and all(any(d["pred"] == "at_pose" for d in c.test.predicates) for c in park)


@REQUIRES["highway"]
def test_highway_parking_walls_are_thin_boundary():
    # Task 20: the lot walls are WALL_THICK_M slabs on the boundary, not one box enclosing the lot
    from spec2mpc.mpc.sampling.costs import wall_boxes

    park = [c for c in highway.cards(18, 0) if c.public.goal == "park"]
    assert park
    for c in park:
        _, sc = highway.scene(c)
        boxes = wall_boxes(sc.get("walls"))
        assert boxes is not None and len(boxes[0]) == 4, c.public.task_id
        for p in (sc.get("start").pose[:3], sc.get("goal").pose[:3]):
            q = np.abs(np.einsum("sji,sj->si", boxes[1], p - boxes[0])) - boxes[2]
            assert (q.max(1) > 0).all(), c.public.task_id  # outside every wall slab


@REQUIRES["highway"]
def test_highway_single_obstacle_entity_matches_geom():
    # Task 20: a lone non-park obstacle (merge-v0) is an entity box with its geom's centre, yaw and half-sizes
    seen = 0
    for c in highway.cards(18, 0):
        xml, sc = highway.scene(c)
        m = mujoco.MjModel.from_xml_string(xml)
        gs = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("walls:")]
        if c.public.goal == "park" or len(gs) != 1:
            continue
        seen += 1
        e, d = sc.get("walls"), mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert np.allclose(e.extent, m.geom_size[gs[0]]), c.public.task_id
        assert np.allclose(e.pose[:3], d.geom_xpos[gs[0]]), c.public.task_id
        R = d.geom_xmat[gs[0]].reshape(3, 3)
        assert np.isclose(2 * np.arctan2(e.pose[6], e.pose[3]), np.arctan2(R[1, 0], R[0, 0]), atol=1e-6)
    assert seen


def test_scenarionet_unpickler_blocks_code():
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    with pytest.raises(pickle.UnpicklingError):
        scenarionet._Unpickler(io.BytesIO(pickle.dumps(Evil()))).load()
    ok = scenarionet._Unpickler(io.BytesIO(pickle.dumps({"a": np.arange(3)}))).load()
    assert np.array_equal(ok["a"], np.arange(3))

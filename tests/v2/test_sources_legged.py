import json

import mujoco
import numpy as np
import pytest

from spec2mpc.core import to_jsonable
from spec2mpc.rubric.v2.predicates import run
from spec2mpc.tasks.cards import SOURCE_MODULES
from spec2mpc.tasks.sources import COVERAGE_DIR, PREDICATE_NAMES, card_errors, command_leaks
from spec2mpc.tasks.sources import _legged as L
from spec2mpc.tasks.sources import _nav as N
from spec2mpc.tasks.sources import bigym, dmcontrol, locomujoco, playground, playground_legged

MODS = {"locomujoco": locomujoco, "dmcontrol": dmcontrol, "playground_legged": playground_legged}
REQUIRES = {s: pytest.mark.skipif(not m.available(), reason=f"{s} source absent") for s, m in MODS.items()}
SOURCES = [pytest.param(s, marks=REQUIRES[s]) for s in MODS]
FAMILIES = {"humanoid", "quadruped"}


def _specs(source: str) -> dict:
    mod = MODS[source]
    return mod._table()[2] if source == "locomujoco" else mod.SPECS


def _check(source: str, n: int, seed: int = 0) -> list:
    mod = MODS[source]
    cards = mod.cards(n, seed)
    assert len(cards) == n
    for c in cards:
        assert c.source == source and c.split == "train" and c.public.task_id.startswith(source + "/")
        assert c.public.family in FAMILIES
        xml, sc = mod.scene(c)
        mujoco.MjModel.from_xml_string(xml)  # compiles
        ids = [e.id for e in sc.entities]
        assert "start" in ids
        assert card_errors(c, ids) == [], (c.public.task_id, card_errors(c, ids))
        assert not command_leaks(c.public.command, c.test.predicates)
        assert not any(ch.isdigit() for ch in c.public.command)
        assert 0 < c.test.horizon_s <= 600
        pub = json.dumps(to_jsonable(c.public_view()))
        assert "predicates" not in pub and "graded" not in pub
        low = (xml + c.public.robot.mjcf_path).lower()
        assert not any(w in low for w in N.BENCHMARK_WORDS)
    return cards


@pytest.mark.parametrize("source", SOURCES)
def test_cards_valid(source):
    n = len(_specs(source))
    cards = _check(source, min(n, 60))
    assert {c.public.task_id.split("/")[1] for c in cards} <= set(_specs(source))


@REQUIRES["locomujoco"]
def test_locomujoco_families_and_routes():
    cards = locomujoco.cards(len(locomujoco._table()[2]), 1)
    assert {c.public.family for c in cards} == FAMILIES
    for c in cards[::7]:
        _, sc = locomujoco.scene(c)
        ids = {e.id for e in sc.entities}
        if "goal" in ids:  # the start is outside the goal and the route ends inside it
            g, rt = sc.get("goal"), sc.get("route")
            assert np.hypot(*g.pose[:2]) > g.extent[0]
            assert np.hypot(*(rt.points[-1, :2] - g.pose[:2])) <= g.extent[0] + 1e-9
        else:
            assert "home" in ids and any(d["pred"] == "upright" for d in c.test.predicates)


@REQUIRES["locomujoco"]
def test_locomujoco_follow_course_route_adherence():
    # Task 27: a follow_course card checks the route corridor at the goal radius and the route points at the route's
    # shape tolerance; walking the route itself passes both route predicates, the straight line from start to goal
    # fails at least one whenever it is a route_tol_m shortcut; a fast card on a measured member allows the route at
    # FEASIBLE_SPEED_FRAC of its feasible speed and the route's turns at that fraction of its feasible yaw rate
    cards = [c for c in locomujoco.cards(len(locomujoco._table()[2]), 1) if c.public.goal == "follow_course"]
    assert cards
    bent = 0
    for c in cards:
        _, sc = locomujoco.scene(c)
        g, pts = sc.get("goal"), sc.get("route").points
        ds = {d["pred"]: d for d in c.test.predicates}
        for name in ("on_route", "route_progress"):
            assert ds[name]["args"] == ["base", "route"] and np.allclose(ds[name]["path"], pts[:, :2], atol=1e-3)
        assert ds["on_route"]["tol_m"] == pytest.approx(g.extent[0], abs=1e-9)
        tol = ds["route_progress"]["tol_m"]
        assert tol == pytest.approx(locomujoco.route_tol_m(np.asarray(ds["route_progress"]["path"]), g.extent[0]), abs=1e-3)
        assert min(g.extent[0], locomujoco.ROUTE_TOL_FLOOR_M) - 1e-9 <= tol <= g.extent[0] + 1e-9
        vf = L.v_feasible_mps(c.public.family, c.public.robot.name)
        wf = L.w_feasible_rps(c.public.family, c.public.robot.name)
        if "time_below" in ds and vf is not None:
            turn_s = 0.0 if wf is None else locomujoco.route_turn_rad(pts) / wf
            assert ds["time_below"]["t_s"] >= round((N.arclen(pts) / vf + turn_s)
                                                    / locomujoco.FEASIBLE_SPEED_FRAC, 2) - 1e-9
            assert c.test.horizon_s >= ds["time_below"]["t_s"] + 5.0 - 1e-9
        dense = np.concatenate([np.linspace(a, b, 5, endpoint=False) for a, b in zip(pts[:-1], pts[1:])] + [pts[-1:]])
        tr = {"t_s": np.arange(len(dense)) * 0.05, "entity_pose/base": np.c_[dense, np.tile([1.0, 0, 0, 0], (len(dense), 1))]}
        assert run(ds["on_route"], tr)[-1] and run(ds["route_progress"], tr)[-1], c.public.task_id
        line = np.linspace(pts[0], pts[-1], len(dense))
        tr["entity_pose/base"] = np.c_[line, np.tile([1.0, 0, 0, 0], (len(line), 1))]
        chord, p2 = pts[-1, :2] - pts[0, :2], pts[:, :2] - pts[0, :2]
        far = np.linalg.norm(p2 - np.clip(p2 @ chord / max(chord @ chord, 1e-12), 0, 1)[:, None] * chord, axis=1).max()
        if 1.0 - np.hypot(*chord) / N.arclen(pts) >= locomujoco.ROUTE_CUT_FRAC and \
                far > 2 * locomujoco.ROUTE_TOL_FLOOR_M + 1e-3:  # the straight line is a shortcut (route_tol_m)
            bent += 1
            assert not (run(ds["on_route"], tr)[-1] and run(ds["route_progress"], tr)[-1]), c.public.task_id
    assert bent


def test_route_turn_counts_turns_not_jitter():
    # Task 27: the heading change a route asks for: a full circle turns 2 pi, a straight line nothing, also with
    # mocap jitter at a standstill start (steps far below TURN_DS_M) or gait sway, and a zig-zag both ways adds up
    th = np.linspace(0.0, 2 * np.pi, 49)
    assert locomujoco.route_turn_rad(np.c_[np.sin(th), 1 - np.cos(th)]) == pytest.approx(2 * np.pi, rel=0.1)
    line = np.c_[np.linspace(0.0, 5.0, 21), np.zeros(21)]
    assert locomujoco.route_turn_rad(line) == pytest.approx(0.0, abs=1e-9)
    jit = np.r_[np.c_[[0.0, 0.01, -0.01, 0.005], [0.0, 0.01, 0.0, -0.01]], line[1:]]
    assert locomujoco.route_turn_rad(jit) < 0.3
    x = np.linspace(0.0, 10.0, 201)
    assert locomujoco.route_turn_rad(np.c_[x, 0.02 * np.sin(2 * np.pi * x)]) < 1.0  # 2 cm sway, 1 m stride
    zz = np.c_[np.arange(5.0), [0.0, 1.0, 0.0, 1.0, 0.0]]  # three 90 degree turns between +-45 degree legs
    assert locomujoco.route_turn_rad(zz) == pytest.approx(1.5 * np.pi, rel=0.1)


def test_route_tol_catches_a_looped_route_shortcut():
    # Task 27 regression (Apollo random_walk): a route with a loop that stays within the goal radius of the straight
    # line; walking straight passed route_progress at the goal radius, and must fail at the route's tolerance, also
    # when a long tail makes the loop a small part of the route
    r = 0.5
    th = np.linspace(-np.pi / 2, 1.5 * np.pi, 13)
    for end in (3.0, 16.0):
        pts = np.r_[np.c_[np.linspace(0.0, 1.25, 6)[:-1], np.zeros(5)],
                    np.c_[1.25 + 0.2 * np.cos(th), 0.2 + 0.2 * np.sin(th)],
                    np.c_[np.linspace(1.25, end, int(4 * end))[1:], np.zeros(int(4 * end) - 1)]]
        line = np.c_[np.linspace(0.0, end, 400), np.zeros(400)]
        dense = np.concatenate([np.linspace(a, b, 5, endpoint=False) for a, b in zip(pts[:-1], pts[1:])] + [pts[-1:]])
        tol = locomujoco.route_tol_m(pts, r)
        assert _passes(pts, line, r) and _passes(pts, dense, tol) and not _passes(pts, line, tol), end


def _passes(pts, xy, tol):
    tr = {"t_s": np.arange(len(xy)) * 0.05,
          "entity_pose/base": np.c_[xy, np.zeros(len(xy)), np.tile([1.0, 0, 0, 0], (len(xy), 1))]}
    return bool(run({"pred": "route_progress", "args": ["base", "route"], "path": pts.tolist(), "tol_m": tol}, tr)[-1])


@REQUIRES["locomujoco"]
def test_locomujoco_forward_hops_ahead_and_airborne():
    # forward clips put the goal ahead of the start (robot faces +x); only hop cards require a flight phase
    tab = locomujoco._table()[0]
    cards = locomujoco.cards(3 * len(locomujoco._table()[2]), 5)
    hops = [c for c in cards if tab[c.public.task_id.split("/")[1]].clip in locomujoco.FORWARD_CLIPS]
    assert hops
    for c in hops:
        assert locomujoco.scene(c)[1].get("goal").pose[0] > 0.0, c.public.task_id
    for c in cards:
        hop = tab[c.public.task_id.split("/")[1]].kind == "hop"
        assert any(d["pred"] == "airborne" for d in c.test.predicates) == hop, c.public.task_id


def test_legged_fast_time_grades_inside_limit():
    preds, graded, _ = L.tests_for(L.Built("", None, [], 8.0), "fast")
    lim = next(d["t_s"] for d in preds if d["pred"] == "time_below")
    assert graded[0]["term"] == "time" and graded[0]["good"] < graded[0]["bad"] <= lim
    # Task 27: a feasible-speed route time raises the limit, never lowers it
    assert lim == 7.0
    preds, graded, _ = L.tests_for(L.Built("", None, [], 8.0, {"t_feasible_s": 20.0}), "fast")
    assert next(d["t_s"] for d in preds if d["pred"] == "time_below") == 20.0 == graded[0]["bad"]
    # a limit past the nominal horizon extends the horizon, so an episode can run to the limit and stop
    assert L.tests_for(L.Built("", None, [], 8.0, {"t_feasible_s": 12.0}), "fast")[2] == 21.0
    assert L.tests_for(L.Built("", None, [], 8.0, {"t_feasible_s": 30.0}), "fast")[2] == 35.0
    assert L.v_feasible_mps("humanoid", "g1") == 0.72 and L.v_feasible_mps("quadruped", "go2") is None
    assert L.w_feasible_rps("humanoid", "g1") == 0.48 and L.w_feasible_rps("quadruped", "go2") is None


@REQUIRES["dmcontrol"]
def test_dmcontrol_families():
    assert {c.public.family for c in dmcontrol.cards(len(dmcontrol.SPECS), 0)} == FAMILIES


@pytest.mark.parametrize("source", SOURCES)
def test_cards_seeded_and_scene_rebuilds(source):
    mod = MODS[source]
    a, b, c = mod.cards(5, 3), mod.cards(5, 3), mod.cards(5, 4)
    assert [x.public.task_id for x in a] == [x.public.task_id for x in b]
    assert [x.public.task_id for x in a] != [x.public.task_id for x in c]
    for x in a:
        xml1, s1 = mod.scene(x)
        xml2, s2 = mod.scene(x.public_view())  # rebuilt from public info alone
        assert xml1 == xml2 and s1 == s2


def test_hb_overlap_matches_humanoidbench_tasks():
    from spec2mpc.bench.humanoidbench import TASKS  # task names only; the benchmark itself is never imported

    assert L.HB_OVERLAP == {t.split("_")[0] for t in TASKS}
    assert L.HB_ROBOTS == {"h1"}


@pytest.mark.parametrize("source", SOURCES)
def test_no_humanoidbench_overlap(source):
    specs = _specs(source)
    for name, sp in specs.items():
        for m in sp.members:
            assert not L.overlaps(sp.family, m, sp.kind), (name, m)
    for c in MODS[source].cards(min(len(specs), 60), 2):
        sp = specs[c.public.task_id.split("/")[1]]
        assert not (c.public.robot.name in L.HB_ROBOTS and sp.kind in L.HB_OVERLAP), c.public.task_id
    for name, why in MODS[source].coverage()["skipped_tasks"].items():
        if why.startswith("heldout_overlap"):
            assert any(f" {k} " in why for k in L.HB_OVERLAP), (name, why)


@pytest.mark.parametrize("source", SOURCES)
def test_translations_use_known_predicates(source):
    for tr in MODS[source].translations():
        assert tr.predicates and all(d["pred"] in PREDICATE_NAMES for d in tr.predicates)
        assert not command_leaks(tr.command, tr.predicates)


@pytest.mark.parametrize("source", SOURCES + ["bigym"])
def test_translation_coverage_logged(source):
    mod = MODS.get(source, bigym)
    cov = mod.coverage()
    disk = json.loads((COVERAGE_DIR / f"{source}_coverage.json").read_text())
    assert disk["translated"] == cov["translated"]
    assert disk["translated"] + disk["skipped"] == disk["total"]
    assert (disk["translated"] > 0) == (source != "bigym")


@REQUIRES["locomujoco"]
def test_locomujoco_drops_h1_overlap():
    sk = locomujoco.coverage()["skipped_tasks"]
    assert sk["UnitreeH1_walk"].startswith("heldout_overlap")
    assert sk["UnitreeH1v2_lafan1_run1_subject2"].startswith("heldout_overlap")
    assert sk["UnitreeH1_velocity_flat"].startswith("heldout_overlap")
    assert locomujoco._table()[2]["UnitreeH1_onehopforward"].members == ("h1",)  # hop is not a HumanoidBench task


def test_playground_legged_skips():
    sk = playground_legged.SKIPPED
    assert sk["H1JoystickGaitTracking"].startswith("heldout_overlap")
    assert sk["Go1Getup"].startswith("initial_state")
    assert set(playground_legged.SPECS) | set(sk) == {"Go1Handstand", "Go1Footstand", "SpotJoystickGaitTracking",
                                                      "Go1Getup", "SpotGetup", "H1InplaceGaitTracking",
                                                      "H1JoystickGaitTracking"}


def test_bigym_coverage_only():
    assert not bigym.available() and bigym.translations() == []
    sk = bigym.skipped()
    assert sk["ReachTarget"].startswith("heldout_overlap") and sk["DrawerTopOpen"].startswith("heldout_overlap")
    assert sk["DishwasherOpen"].startswith("no_simulator")
    with pytest.raises(RuntimeError):
        bigym.cards(1, 0)


def test_registered_in_suite():
    for s in ("locomujoco", "dmcontrol", "playground_legged", "bigym"):
        assert SOURCE_MODULES[s] == s


def test_annulus_region_is_a_ring():
    tr = {"entity_points/ring": L.annulus(2.0, 5.0),
          "entity_pose/x": np.array([[0, 0, 0, 1, 0, 0, 0], [3, 0, 0, 1, 0, 0, 0], [0, -4.5, 0, 1, 0, 0, 0],
                                     [-1.9, 0, 0, 1, 0, 0, 0], [6, 0, 0, 1, 0, 0, 0], [2.2, 2.2, 0, 1, 0, 0, 0]],
                                    np.float64)}
    assert run({"pred": "in_region", "args": ["x", "ring"]}, tr).tolist() == [False, True, True, False, False, True]


def test_command_arc_bounds():
    rng = np.random.default_rng(0)
    for _ in range(20):
        pts, win = L.command_arc(rng, [(-1, 1), (-1, 1), (-1, 1)], (4.0, 8.0), 3.0, 1.0)
        assert np.all(np.abs(pts[:, :2]) <= 3.0) and np.hypot(*pts[-1, :2]) >= 1.0 and 4.0 <= win <= 8.0
        assert np.allclose(pts[0], 0.0)


@pytest.mark.parametrize("source", SOURCES + [pytest.param("playground", marks=pytest.mark.skipif(
    not playground.available(), reason="playground source absent"))])
def test_start_not_inside_a_solid_box(source):
    # Task 27: each wall geom is its own fixture box (no solid arena or corridor box around the robot), and an
    # hfield terrain is the "floor" entity, so the start lies outside every non-floor object or fixture box
    mod = MODS.get(source, playground)
    for c in mod.cards(len(mod.ENVS) if mod is playground else len(_specs(source)), 0):
        xml, sc = mod.scene(c)
        p = np.array([0.0, 0.0, 0.03])  # a foot at the start, just above the ground
        for e in sc.entities:
            if e.kind in ("object", "fixture") and e.extent is not None and e.id != "floor":
                assert not np.all(np.abs(p - e.pose[:3]) < e.extent), (c.public.task_id, e.id)
        m = mujoco.MjModel.from_xml_string(xml)
        ids = {e.id for e in sc.entities}
        for g in range(m.ngeom):  # every named "<entity>:<k>" world geom belongs to a scene entity
            if ":" in m.geom(g).name:
                assert m.geom(g).name.split(":")[0] in ids, (c.public.task_id, m.geom(g).name)

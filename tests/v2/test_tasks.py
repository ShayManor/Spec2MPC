import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np
import pytest

from spec2mpc.core import load_json, to_jsonable
from spec2mpc.eval.v2.suite import load_split_cards
from spec2mpc.robots.v2 import FAMILIES, build_model, list_robots, load_robot, robot_frames_as_entities
from spec2mpc.rubric.v2 import GRADED, INVARIANTS, PENALTIES, PREDICATES, evaluate, normalize
from spec2mpc.tasks import (
    GOALS,
    SCENE_KINDS,
    SPLITS,
    STYLES,
    assign_splits,
    build_scene,
    draft_commands,
    goals_for,
    has_threshold,
    make_card,
    make_scene,
    make_splits,
    propose_tasks,
    save_cards,
    thresholds,
    validate_proposal,
    with_command,
)

ROOT = Path(__file__).parent.parent.parent
BENCH = ("robolab", "libero", "humanoidbench")
_ROBOTS: dict = {}


def robot(family: str, i: int = 0, seed: int | None = 0):
    k = (family, i, seed)
    if k not in _ROBOTS:
        _ROBOTS[k] = load_robot(family, list_robots(family)[i], seed)
    return _ROBOTS[k]


def all_cards(seeds=(0, 1)):
    return [make_card(g, robot(f, i), s, st, "train") for g in GOALS.values() for f in g.families
            for i in range(min(2, len(list_robots(f)))) for s in seeds for st in g.styles]


@pytest.fixture(scope="module")
def cards():
    return all_cards()


def _pointer_ok(card, scene) -> list[str]:
    ok = {e.id for e in scene.entities} | set(card.public.robot.frames) | {"robot", "floor"}
    bad = []
    for d in card.test.predicates + card.test.graded:
        name, args, params = normalize(d)
        if name == "count":
            continue
        bad += [a for a in args if a not in ok]
        if name == "at_pose" and len(args) == 1:
            assert len(params["pose"]) in (3, 7)
    return bad


def test_every_goal_makes_valid_card():
    assert 28 <= len(GOALS) <= 34
    for g in GOALS.values():
        for f in g.families:
            c = make_card(g, robot(f), 0, "neutral", "train")
            xml, scene = build_scene(c.public)
            mujoco.MjModel.from_xml_string(xml)
            assert c.test.task_id == c.public.task_id and c.public.goal == g.name
            assert c.test.predicates and c.test.horizon_s > 0
            assert not _pointer_ok(c, scene), (g.name, f, _pointer_ok(c, scene))
            for d in c.test.predicates:
                assert normalize(d)[0] in PREDICATES
            for d in c.test.graded:
                assert normalize(d)[0] in GRADED or normalize(d)[0] in PENALTIES
            pub = json.dumps(to_jsonable(c.public_view()))
            assert "predicates" not in pub and "graded" not in pub


def test_goal_coverage_per_family():
    for f in FAMILIES:
        assert len(goals_for(f)) >= 2, f
    need = {"insert": "arm", "level_carry": "arm", "precise_place": "arm", "drive_lap": "kart",
            "follow_course": "kart", "go_to": "rover2d", "gate_course": "quadrotor", "inspect": "quadrotor",
            "walk_to": "humanoid", "carry": "quadruped"}
    for g, f in need.items():
        assert f in GOALS[g].families
    for g in GOALS.values():
        assert set(g.styles) == set(STYLES), g.name


def test_scene_kinds_compile_and_are_seeded():
    fam = {"tabletop": "arm", "shelf": "mobile_manipulator", "kitchen": "arm", "drawer_cabinet": "arm",
           "floor_obstacles": "quadruped", "terrain": "humanoid", "course": "rover2d", "track": "kart",
           "road": "mobile_base", "airspace": "quadrotor", "drawer_cabinet_raised": "arm",
           "floor_obstacles_dock": "mobile_base", "tabletop_stack": "arm"}
    assert set(fam) == set(SCENE_KINDS)
    for k, f in fam.items():
        x0, s0 = make_scene(k, robot(f), 3)
        x1, s1 = make_scene(k, robot(f), 3)
        x2, _ = make_scene(k, robot(f), 4)
        assert x0 == x1 and s0 == s1 and x0 != x2
        m = mujoco.MjModel.from_xml_string(x0)
        bodies = {m.body(i).name for i in range(m.nbody)}
        ids = [e.id for e in s0.entities]
        assert len(ids) == len(set(ids))
        assert {e.id for e in s0.entities if e.kind != "path"} <= bodies


def _static_trace(card) -> dict:
    # every entity and robot frame at its initial pose for two steps, nothing touching
    _, scene = build_scene(card.public)
    r = card.public.robot
    ents = list(scene.entities) + robot_frames_as_entities(r, build_model(r).qpos0)
    tr: dict = {"t_s": np.array([0.0, 1.0]), "contacts": [[], []], "robot_base_height": np.ones(2),
                "robot_base_pose": np.tile([0, 0, 1, 1, 0, 0, 0.0], (2, 1))}
    for e in ents:
        tr[f"entity_pose/{e.id}"] = np.tile(e.pose, (2, 1))
        if e.extent is not None:
            tr[f"entity_extent/{e.id}"] = e.extent
        if e.kind == "region" and e.points is not None:
            tr[f"entity_points/{e.id}"] = e.points
        if e.id.startswith(("drawer_", "door_")) and not e.id.endswith("handle"):
            tr[f"open_frac/{e.id}"] = np.full(2, 1.0 if e.id == "drawer_1" else 0.0)
    return tr


def test_cards_not_solved_at_start(cards):
    # the state predicates of a card must not already hold when nothing moves
    for c in {(c.public.goal, c.public.family): c for c in cards}.values():
        state = [d for d in c.test.predicates if normalize(d)[0] not in INVARIANTS | {"time_below"}]
        assert state, c.public.task_id
        assert not all(evaluate(state, _static_trace(c))), c.public.task_id


def test_manipulation_cards_keep_bystanders_still(cards):
    # arm and mobile_manipulator cards add one undisturbed predicate over every object the test does not name
    from spec2mpc.tasks.goals import CFG
    for c in {(c.public.goal, c.public.family, c.public.scene_seed): c for c in cards}.values():
        u = [d for d in c.test.predicates if d["pred"] == "undisturbed"]
        if c.public.family not in ("arm", "mobile_manipulator"):
            assert not u, c.public.task_id
            continue
        named = {a for d in c.test.predicates if d["pred"] != "undisturbed" for a in d["args"]}
        objs = [e.id for e in build_scene(c.public)[1].entities if e.kind == "object" and e.id not in named]
        assert [d["args"] for d in u] == ([objs] if objs else []), c.public.task_id
        assert all(d["tol_m"] == CFG["undisturbed_tol_m"] for d in u)
        assert all(evaluate(u, _static_trace(c))), c.public.task_id


def test_commands_have_no_thresholds(cards):
    for c in cards:
        assert not has_threshold(c.public.command, c.test), c.public.command
        assert not re.search(r"\d", c.public.command), c.public.command
    pp = make_card("precise_place", robot("arm"), 0, "neutral", "train")
    assert 0.005 in thresholds(pp.test)
    assert has_threshold("put it within 5 mm of the middle", pp.test)
    assert has_threshold("within half a centimetre... 0.5 cm", pp.test)
    assert not has_threshold("place the block exactly in the middle of the plate", pp.test)
    od = make_card("open_door", robot("arm"), 0, "neutral", "train")
    assert has_threshold("open the door at least 70%", od.test)


def test_splits_disjoint(cards):
    s = make_splits(cards)
    assert set(s) == set(SPLITS)
    ids = [t for v in s.values() for t in v]
    assert len(ids) == len(set(ids)) == len({c.public.task_id for c in cards})
    assert all(s[k] for k in SPLITS), {k: len(v) for k, v in s.items()}
    # paraphrase variants follow their base card
    c = cards[0]
    s2 = make_splits([c, with_command(c, "grab it", 1)])
    assert sum(len(v) for v in s2.values()) == 2 and any(len(v) == 2 for v in s2.values())


def test_heldout_type_absent_from_train(cards):
    by = {c.public.task_id: c for c in cards}
    s = make_splits(cards)
    assert {by[t].public.family for t in s["heldout_type"]} == {"quadrotor"}
    for k in ("train", "val", "heldout_goal", "heldout_robot"):
        assert "quadrotor" not in {by[t].public.family for t in s[k]}
    no_quad = [c for c in cards if c.public.family != "quadrotor"]
    s = make_splits(no_quad)
    assert {by[t].public.family for t in s["heldout_type"]} == {"rover2d"}
    assert "rover2d" not in {by[t].public.family for t in s["train"]}
    assert "humanoid" in {by[t].public.family for t in make_splits(cards)["train"]}


def test_save_cards_layout(tmp_path, cards):
    sub = assign_splits(cards[::40])
    paths = save_cards(sub, tmp_path)
    for p, c in zip(paths, sub):
        assert p == tmp_path / c.split / f"{c.public.task_id}.json"
        # the file keeps the MJCF path relative to the assets root; load_split_cards resolves it
        assert not os.path.isabs(load_json(p).public.robot.mjcf_path)
    loaded = {c.public.task_id: c for k in SPLITS for c in load_split_cards(k, tmp_path)}
    assert loaded == {c.public.task_id: c for c in sub}


def test_no_benchmark_assets():
    for k in SCENE_KINDS:
        for f in FAMILIES:
            try:
                xml, scene = make_scene(k, robot(f), 0)
            except Exception:
                continue  # a kind may not fit every family; compile coverage is in the tests above
            low = xml.lower()
            assert "file=" not in low and not any(w in low for w in BENCH)
            assert not any(w in e.label.lower() or w in e.id.lower() for e in scene.entities for w in BENCH)
    for p in list((ROOT / "spec2mpc" / "tasks").glob("*.py")) + [ROOT / "configs" / "v2" / "goals.yaml"]:
        low = p.read_text().lower()
        assert not any(re.search(rf"[\w/]*{w}[\w/]*\.(xml|usd|obj|stl|bddl)", low) for w in BENCH), p


def test_source_cards_in_suite(tmp_path, cards):
    import importlib

    from spec2mpc.tasks import SOURCE_MODULES, source_available, source_cards
    from spec2mpc.tasks.cards import CFG
    from spec2mpc.tasks.sources import card_errors, command_leaks

    names = [s for s in SOURCE_MODULES if source_available(s)]
    if not names:
        pytest.skip("no training source available")
    assert not any(w in s for s in SOURCE_MODULES for w in BENCH)
    src = source_cards(n=6)
    assert {c.source for c in src} == set(names)
    for c in src:
        mod = importlib.import_module(f"spec2mpc.tasks.sources.{SOURCE_MODULES[c.source]}")
        if hasattr(mod, "scene"):  # nav sources build their own scene
            ents = [e.id for e in mod.scene(c)[1].entities]
        else:  # manip sources run in the source simulator; entities come from the translation
            ents = {t.task: t.entities for t in mod.translations()[0]}[c.public.task_id.split("/")[1]]
        assert card_errors(c, ents) == [], (c.public.task_id, card_errors(c, ents))
        assert not command_leaks(c.public.command, c.test.predicates), c.public.command
        assert not any(w in c.public.task_id.lower() or w in c.public.robot.mjcf_path.lower() for w in BENCH)
    # source cards obey the generator's held-out rules
    suite = assign_splits(list(cards[::40]) + src, "quadrotor")
    hrob = {n for ns in CFG["splits"]["heldout_robots"].values() for n in ns}
    for c in suite:
        p = c.public
        if p.family == "quadrotor":
            assert c.split == "heldout_type", p.task_id
        elif p.robot.name in hrob:
            assert c.split == "heldout_robot", p.task_id
        elif p.goal in CFG["splits"]["heldout_goals"]:
            assert c.split == "heldout_goal", p.task_id
        else:
            assert c.split in ("train", "val"), p.task_id
    save_cards(suite, tmp_path)
    loaded = {c.public.task_id: c for k in SPLITS for c in load_split_cards(k, tmp_path)}
    assert loaded == {c.public.task_id: c for c in suite}


# ---- LLM-backed parts, stubbed ----

class StubLLM:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, instructions, user, schema):
        self.calls.append((instructions, user, schema))
        r = self.replies.pop(0)
        return json.dumps(r(user) if callable(r) else r)


def test_draft_commands_filters_thresholds():
    c = make_card("precise_place", robot("arm"), 0, "neutral", "train")
    llm = StubLLM([{"commands": ["center the block on the plate", "put it within 5 mm of the middle",
                                 c.public.command, "center the block on the plate"]},
                   {"commands": ["set the block right in the middle of the plate"]}])
    out = draft_commands(c, 2, llm=llm)
    assert out == ["center the block on the plate", "set the block right in the middle of the plate"]
    for ins, user, _ in llm.calls:
        text = ins + user
        assert not any(re.search(rf"(?<![\d.]){re.escape(repr(t))}(?!\d)", text) for t in thresholds(c.test))
        assert "predicates" not in text and "tol_" not in text


def _proposal(user, **over):
    goal = re.search(r"label the task with: ([a-z_]+)", user).group(1)
    p = {"goal": goal, "style": "gentle", "command": "lift the mug and hold it up",
         "predicates": [{"name": "held", "args": ["mug_0"], "params": []},
                        {"name": "upright", "args": ["mug_0"], "params": [{"name": "tol_rad", "value": 0.2}]}],
         "graded": [{"name": "accel", "args": ["mug_0"],
                     "params": [{"name": "good", "value": 0.5}, {"name": "bad", "value": 2.0}]}]}
    p.update(over)
    return p


def test_propose_keeps_only_oracle_solved():
    bad_ptr = lambda u: _proposal(u, predicates=[{"name": "held", "args": ["vase_9"], "params": []}])
    leak = lambda u: _proposal(u, command="hold the mug within 0.2 rad of upright")
    llm = StubLLM([bad_ptr, leak, _proposal, _proposal, _proposal])
    zero_calls, solve_calls = [], []

    def zero(card):
        zero_calls.append(card.public.task_id)
        return {"success": len(zero_calls) == 1, "score": 0.0}  # first valid one: default behaviour passes

    def solve(card):
        solve_calls.append(card.public.task_id)
        return {"success": len(solve_calls) == 2, "score": 1.0}  # oracle fails once, then solves

    log: list = []
    kept = propose_tasks(1, ["arm"], solve=solve, zero=zero, llm=llm, robots=lambda f, rng: robot(f), seed=0,
                         max_tries=5, log=log)
    assert len(kept) == 1 and len(llm.calls) == 5
    assert "unknown pointer" in log[0]["reject"] and "threshold" in log[1]["reject"]
    assert log[2]["reject"] == "zero program passes" and log[3]["reject"] == "oracle fails"
    c = kept[0]
    assert c.source == "proposed" and c.public.task_id == log[4]["kept"] == solve_calls[-1]
    assert c.public.goal in GOALS and c.test.predicates[0] == {"pred": "held", "args": ["mug_0"]}
    # the scene is rebuilt from the public part alone, and the test's pointers exist in it
    _, scene = build_scene(c.public)
    assert not _pointer_ok(c, scene)
    assert "mug_0" in llm.calls[-1][1] and "predicates" in json.dumps(llm.calls[-1][2])


def test_validate_proposal_errors():
    r = robot("quadruped")
    _, scene = make_scene("floor_obstacles", r, 0)
    out = {"predicates": [{"name": "teleport", "args": [], "params": []},
                          {"name": "open_frac", "args": ["goal_0"], "params": []},
                          {"name": "in_region", "args": ["ee", "goal_0"], "params": []}],
           "graded": [{"name": "speed", "args": ["base"], "params": [{"name": "good", "value": 1.0}]}]}
    errs = validate_proposal(out, r, scene)
    assert any("unknown predicate" in e for e in errs)
    assert any("open_frac: missing" in e for e in errs)
    assert any("unknown pointer ee" in e for e in errs)  # quadrupeds have no ee frame
    assert any("needs good and bad" in e for e in errs)


@pytest.mark.slow
def test_draft_commands_live():
    # one live gpt-6.1-sol call: set -a; . ~/.config/languagespec/oai.env; set +a
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
    c = make_card("level_carry", robot("arm"), 0, "gentle", "train")
    out = draft_commands(c, 3, rounds=1)
    assert 1 <= len(out) <= 3 and all(not has_threshold(o, c.test) for o in out)


def _seg_dist(p: np.ndarray, line: np.ndarray) -> float:
    # min distance from points [N, 2] to a polyline [M, 2]
    a, b = line[:-1][None], line[1:][None]
    t = np.clip(np.sum((p[:, None] - a) * (b - a), -1) / np.maximum(np.sum((b - a) ** 2, -1), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(p[:, None] - (a + t[..., None] * (b - a)), axis=-1)))


def test_kart_road_on_road_and_finish_inset():
    # on_road covers the spawn, the parking slot and the whole finish box; finish boxes keep clear of walls
    from spec2mpc.rubric.v2.predicates import _in_polygon, to_local
    from spec2mpc.tasks.scenes import LAYOUT
    r = robot("kart")
    ins, hl = LAYOUT["kart"]["finish_inset_m"], LAYOUT["kart"]["half_len_m"]
    for seed in range(4):
        for goal in ("lane_follow", "park"):
            c = make_card(goal, r, seed, "neutral", "train")
            _, s = build_scene(c.public)
            poly = np.asarray(next(d for d in c.test.predicates if d["pred"] == "on_road")["poly"])
            pts = np.r_[[[0.0, 0.0]], s.get("slot_0").points[:, :2], s.get("finish_0").points[:, :2]]
            assert _in_polygon(pts, poly).all(), (goal, seed)
            if goal == "park":  # a park scrapes neither the curb nor a cone
                hit = {d["args"][1] for d in c.test.predicates if d["pred"] == "no_contact"}
                assert {"road_0_curb"} | {e.id for e in s.entities if e.id.startswith("cone_")} <= hit, seed
        _, s = build_scene(make_card("drive_lap", r, seed, "neutral", "train").public)
        f, bar = s.get("finish_0"), s.get("barrier_0")
        x = to_local(np.c_[f.points[:, :2], np.zeros(4)], bar.pose[None])[:, 0]  # along the track
        assert np.min(np.abs(x)) - bar.extent[0] >= hl + ins, seed
        left, right = np.split(s.get("track_0_wall").points[:, :2], 2)
        # the box is straight and the wall curves: allow 0.1 m of the inset on a bend
        assert min(_seg_dist(f.points[:, :2], left), _seg_dist(f.points[:, :2], right)) >= ins - 0.1, seed
        _, s = build_scene(make_card("follow_course", r, seed, "neutral", "train").public)
        f = s.get("finish_0")
        assert _seg_dist(f.points[:, :2], s.get("course_0_wall").points[:, :2]) >= ins, seed


def test_task26_slide_kept_on(cards):
    # every slide and push card keeps its object on the table at every step; place and other cards do not get kept_on
    from spec2mpc.tasks.goals import CFG
    seen = set()
    for c in cards:
        g, ps = c.public.goal, c.test.predicates
        ko = [d for d in ps if d["pred"] == "kept_on"]
        if g in ("slide", "push"):
            obj = next(d["args"][0] for d in ps if d["pred"] == "in_region")
            assert ko == [{"pred": "kept_on", "args": [obj, "table_0"], "tol_m": CFG["slide_support_tol_m"]}], \
                c.public.task_id
        else:
            assert not ko, c.public.task_id
        seen.add(g)
    assert {"slide", "push", "place"} <= seen


def test_task26d_nav_obstacle_no_contact(cards):
    # every go_to, dock, walk_to and carry card fails on robot contact with any obstacle of its scene, in every style;
    # the careful contact_events graded terms stay
    from spec2mpc.tasks.goals import _obstacles
    seen = set()
    for c in cards:
        if c.public.goal not in ("go_to", "dock", "walk_to", "carry"):
            continue
        _, scene = build_scene(c.public)
        nc = [d["args"][1] for d in c.test.predicates if d["pred"] == "no_contact" and d["args"][0] == "robot"]
        assert nc == _obstacles(scene) and nc, c.public.task_id
        seen.add(c.public.task_id.split("-")[1])
    assert seen == set(STYLES)


def test_task25_rubric_gaps(cards):
    # drawer/door cards bound the handle speed (careful tightest, fast loosest) and careful and gentle push and slide
    # cards keep the object upright (other push styles end it upright); every handover ends upright; lane_follow keeps
    # the base to the right lane
    from spec2mpc.rubric.v2.predicates import _in_polygon
    from spec2mpc.tasks.goals import CFG
    from spec2mpc.tasks.scenes import _offset, layout
    seen = set()
    for c in cards:
        g, st, ps = c.public.goal, c.public.task_id.split("-")[1], c.test.predicates
        sb = [d for d in ps if d["pred"] == "speed_below"]
        ku = [d for d in ps if d["pred"] == "kept_upright"]
        if g in ("open_door", "open_drawer", "close_drawer"):
            (d,) = sb
            assert d["args"][0].endswith("_handle") and d["max_mps"] == CFG["part_max_mps"][st] and \
                d["window_s"] == CFG["part_window_s"], c.public.task_id
            seen.add(g)
        else:
            assert not sb, c.public.task_id
        if g in ("push", "slide") and st in ("careful", "gentle"):
            obj = next(d["args"][0] for d in ps if d["pred"] == "in_region")
            assert [d["args"] for d in ku] == [[obj]] and ku[0]["tol_rad"] == CFG["upright_tol_rad"], c.public.task_id
            seen.add(g)
        else:
            assert not ku, c.public.task_id
        if g == "push" and st not in ("careful", "gentle"):
            assert {"pred": "upright", "args": ["box_0"], "tol_rad": CFG["upright_tol_rad"]} in ps, c.public.task_id
        if g == "handover":
            obj = next(d["args"][0] for d in ps if d["pred"] == "held")
            assert {"pred": "upright", "args": [obj], "tol_rad": CFG["upright_tol_rad"]} in ps, c.public.task_id
            seen.add(g)
        if g == "lane_follow":
            _, s = build_scene(c.public)
            (d,) = [d for d in ps if d["pred"] == "on_road" and d["args"] == ["base", "lane_0"]]
            poly, lane, lw = np.asarray(d["poly"]), s.get("lane_0").points[:, :2], layout(c.public.robot, "lane_w_m")
            # in: spawn, finish centre, the lane up to just past the centreline (swing around the cone); out: the
            # oncoming lane's centreline
            ins = np.r_[[[0.0, 0.0]], s.get("finish_0").pose[None, :2], _offset(lane, 0.6 * lw, False)[1:-1]]
            assert _in_polygon(ins, poly).all(), c.public.task_id
            assert not _in_polygon(_offset(lane, lw, False)[1:-1], poly).any(), c.public.task_id
            seen.add(g)
    assert seen == {"open_door", "open_drawer", "close_drawer", "push", "slide", "handover", "lane_follow"}
    m = CFG["part_max_mps"]
    assert m["careful"] == min(m.values()) and m["fast"] == max(m.values()) < 0.45


def test_task26d_gentle_tip_fails(cards):
    # Task 26d-gentle: a gentle push or slide that tips the object 37 deg mid-motion fails, even when it ends upright
    seen = set()
    for c in cards:
        g, st = c.public.goal, c.public.task_id.split("-")[1]
        if g not in ("push", "slide") or st != "gentle":
            continue
        ku = [d for d in c.test.predicates if d["pred"] == "kept_upright"]
        obj = ku[0]["args"][0]
        tr = _static_trace(c)
        tr = {k: (np.r_[v[:1], v] if k.startswith(("robot_base_", "entity_pose/", "open_frac/")) else v)
              for k, v in tr.items()}
        tr["t_s"], tr["contacts"] = np.array([0.0, 0.5, 1.0]), [[], [], []]
        assert all(evaluate(ku, tr)), c.public.task_id
        a = np.radians(37.0)
        tr[f"entity_pose/{obj}"] = tr[f"entity_pose/{obj}"].copy()
        tr[f"entity_pose/{obj}"][1, 3:] = [np.cos(a / 2), np.sin(a / 2), 0.0, 0.0]
        assert not all(evaluate(ku, tr)), c.public.task_id
        seen.add(g)
    assert seen == {"push", "slide"}


def test_style_scale_overrides():
    # calibrated [good, bad] overrides replace the nominal-derived gentle and energy scales; other families keep them
    from spec2mpc.tasks.goals import CFG
    for fam, goal in (("kart", "drive_lap"), ("arm", "reach"), ("mobile_base", "go_to")):
        f, r = CFG["families"][fam], robot(fam)
        g = {d["term"]: d for d in make_card(goal, r, 0, "gentle", "train").test.graded}
        assert [g["accel"]["good"], g["accel"]["bad"]] == pytest.approx(
            f.get("gentle_a_mps2", [0.3 * f["a_nom_mps2"], f["a_nom_mps2"]]), abs=1e-3)
        assert [g["jerk"]["good"], g["jerk"]["bad"]] == pytest.approx(
            f.get("gentle_j_mps3", [0.2 * f["j_nom_mps3"], f["j_nom_mps3"]]), abs=1e-3)
        (e,) = [d for d in make_card(goal, r, 0, "energy_saving", "train").test.graded if d["term"] == "energy"]
        eg, eb = f.get("energy_saving_J_per_m", [f["energy_J_per_m"], 4 * f["energy_J_per_m"]])
        assert e["bad"] / e["good"] == pytest.approx(eb / eg, rel=1e-3)
    assert "gentle_a_mps2" in CFG["families"]["kart"] and "gentle_a_mps2" not in CFG["families"]["mobile_base"]


def test_base_goal_cards_require_rest(cards):
    # Task 20c: a base that must end in a region or at a pose must be at rest there (stopped at the family's
    # stop_mps); object regions and arm cards are unchanged; source cards get the same predicate
    from spec2mpc.tasks.goals import CFG, stop_at_rest
    for c in cards:
        ps = c.test.predicates
        base_goal = any(d["pred"] in ("in_region", "at_pose") and d["args"][:1] == ["base"] for d in ps)
        st = [d for d in ps if d["pred"] == "stopped"]
        fam = CFG["families"][c.public.family]
        assert len(st) == int(base_goal and "stop_mps" in fam), c.public.task_id
        if st:
            assert st[0]["args"] == ["base"] and st[0]["max_mps"] == fam["stop_mps"], c.public.task_id
    assert any(d["pred"] == "stopped" for c in cards if c.public.family == "kart" for d in c.test.predicates)
    src = [{"pred": "in_region", "args": ["base", "goal"]}, {"pred": "no_contact", "args": ["robot", "floor"]}]
    assert [d["pred"] for d in stop_at_rest(src, "quadrotor")] == ["in_region", "no_contact", "stopped"]
    assert stop_at_rest(stop_at_rest(src, "kart"), "kart") == stop_at_rest(src, "kart")
    assert stop_at_rest([{"pred": "in_region", "args": ["ball", "goal"]}], "humanoid")[-1]["pred"] == "in_region"
    assert stop_at_rest(src, "arm") == src
    # Task 21: stand cards hold that rest for stand_hold_s (no window_s), same stop_mps
    st = stop_at_rest(src, "humanoid", "stand")[-1]
    assert st["hold_s"] == CFG["stand_hold_s"] == 3.0 and "window_s" not in st and st["max_mps"] == 0.15


def test_legged_stop_window_spans_a_stride():
    # Task 31: legged families judge rest over gait_cycle_s (at least one stride), others keep stop_window_s.
    # A base swaying 6 cm sideways at the g1 (1.5 Hz) or h1 (1.25 Hz) stride fails a 0.5 s window and passes the
    # family window; the same sway on top of a 0.2 m/s drift fails both
    from spec2mpc.rubric.v2.predicates import stopped
    from spec2mpc.tasks.goals import CFG, stop_at_rest
    src = [{"pred": "in_region", "args": ["base", "goal"]}]
    win = {fam: stop_at_rest(src, fam)[-1]["window_s"] for fam in ("humanoid", "quadruped", "kart", "rover2d")}
    assert win["humanoid"] >= 1 / 1.25 and win["quadruped"] >= 0.67
    assert win["kart"] == win["rover2d"] == CFG["stop_window_s"] == 0.5
    w, short = win["humanoid"], {"max_mps": 0.15, "window_s": CFG["stop_window_s"]}
    for hz in (1.5, 1.25):
        end = 0.25 + 10 / hz  # the last 0.5 s is centred on a sway extreme-to-extreme crossing: its largest stroke
        t = np.linspace(0.0, end, round(end / 0.002) + 1)
        for drift, ok in ((0.0, True), (0.2, False)):
            base = np.zeros((len(t), 7)); base[:, 3] = 1.0  # [T, 7] xyz + upright wxyz
            base[:, 0], base[:, 1] = drift * t, 0.06 * np.sin(2 * np.pi * hz * t)
            tr = {"t_s": t, "entity_pose/base": base}
            assert not stopped(tr, ["base"], short)[-1], (hz, drift)
            assert bool(stopped(tr, ["base"], {**short, "window_s": w})[t >= w].all()) == ok, (hz, drift)


def test_through_goal_source_cards_do_not_stop():
    # Task 20c: highway-v0 (lane_follow, "keep going along the motorway") is a through-goal and gets no stop;
    # the other highway goals end at a destination and do
    from spec2mpc.tasks import source_available, source_cards
    if not source_available("highway"):
        pytest.skip("highway assets not available")
    src = source_cards(["highway"], n=30)
    goals = {c.public.goal: any(d["pred"] == "stopped" for d in c.test.predicates) for c in src}
    assert goals.get("lane_follow") is False and goals.get("drive_to") is True, goals


def test_legged_goal_regions_at_base_height():
    # UNTIL dist_below is 3D: a legged goal region's centre sits at the robot's standing base height, so a robot
    # standing at the centre is at distance 0; ground robots use the layout base height; others keep floor + 1 m
    from spec2mpc.tasks.sources._legged import stand_height_m
    for fam, name, goal, rid in (("quadruped", "go2", "walk_to", "goal_0"), ("humanoid", "g1", "walk_to", "goal_0"),
                                 ("quadruped", "go2", "follow_course", "finish_0"), ("humanoid", "h1", "climb", "top_0")):
        r = load_robot(fam, name, 0)
        _, s = build_scene(make_card(goal, r, 0, "neutral", "train").public)
        e, h = s.get(rid), stand_height_m(fam, name)
        floor = s.get("platform_0").pose[2] + s.get("platform_0").extent[2] if rid == "top_0" else 0.0
        assert e.pose[2] == pytest.approx(floor + h, abs=1e-6), (name, goal)
        assert e.extent[2] == pytest.approx(1.0)  # half-height unchanged: the base stays inside
    for fam, goal, rid, z in (("mobile_base", "go_to", "goal_0", 0.1), ("rover2d", "drive_lap", "finish_0", 0.1),
                              ("kart", "lane_follow", "finish_0", 0.16), ("kart", "park", "slot_0", 0.16),
                              ("mobile_manipulator", "go_to", "goal_0", 0.1)):
        _, s = build_scene(make_card(goal, robot(fam), 0, "neutral", "train").public)
        assert s.get(rid).pose[2] == pytest.approx(z), (fam, goal)


def test_manipulation_scenes_clear_of_robot_at_start():
    # Task 19: no robot contact with a scattered object or placed fixture at the start pose (iiwa14's wrist and
    # sawyer's hang over the table); furniture the robot is built against is out of scope
    from types import SimpleNamespace
    from spec2mpc.mpc.sampling.env import MjSimEnv
    for f in ("arm", "mobile_manipulator"):
        for i, name in enumerate(list_robots(f)):
            r = robot(f, i)
            for kind in ("tabletop", "shelf", "kitchen"):
                for seed in (0, 1):
                    env = MjSimEnv(r, kind)
                    env.mpc = SimpleNamespace(dt=0.02)  # reset_world reads only the planner's dt
                    env.reset_world(*make_scene(kind, r, seed), seed)
                    hits = set()
                    for c in env.d.contact[:env.d.ncon]:
                        a, b = sorted(env._entity_of_geom(int(g)) for g in (c.geom1, c.geom2))
                        furniture = {"floor", "world", "table_0", "counter_0", "cabinet_0"}
                        if a.startswith("robot:") != b.startswith("robot:") and not {a, b} & furniture:
                            hits.add((a, b))
                    assert not hits, (name, kind, seed, hits)


def test_drawer_handle_gap_fits_open_finger():
    # Task 19: an open panda finger (about 2 cm thick) fits between the drawer face and the handle back
    from spec2mpc.tasks.scenes import DRAWER_HANDLE_GAP_M
    for f in ("arm", "mobile_manipulator"):
        for seed in (0, 1):
            x, _ = make_scene("drawer_cabinet", robot(f), seed)
            m = mujoco.MjModel.from_xml_string(x)
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            for k in (0, 1):
                face, hd = m.geom(f"drawer_{k}_g2").id, m.geom(f"drawer_{k}_handle_g0").id
                ax = d.geom_xmat[face].reshape(3, 3)[:, 0]  # the drawer's x axis (stretch layouts are turned, T29)
                gap = (d.geom_xpos[face] - d.geom_xpos[hd]) @ ax - m.geom_size[face, 0] - m.geom_size[hd, 0]
                assert gap >= DRAWER_HANDLE_GAP_M - 1e-9 >= 0.04 - 1e-9, (f, seed, k, gap)


def test_task35_careful_speed_and_gentle_peak():
    # Task 35: a careful run at full speed scores 0 on the careful speed term (peak window-smoothed speed of the
    # subject on [1, 2] v_nom); a gentle 70 s lap that cruises smoothly but surges for 1 s at the finish scores 0 on
    # accel (peak, gentle_pct 100), where the old p95 measure graded it 1
    from spec2mpc.rubric.v2.graded import GRADED
    from spec2mpc.tasks.goals import CFG
    r = robot("rover2d")
    vn = CFG["families"]["rover2d"]["v_nom_mps"]
    t = np.arange(0.0, 70.0, 0.02)

    def trace(v):  # base moving along x at speed v(t), m/s
        base = np.zeros((len(t), 7)); base[:, 3] = 1.0  # [T, 7] xyz + upright wxyz
        base[:, 0] = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
        return {"t_s": t, "entity_pose/base": base}

    def terms(card, tr):
        return {d["term"]: GRADED[d["term"]](tr, d["args"], d, card.test.predicates)
                for d in card.test.graded if d["term"] in ("speed", "accel", "jerk")}

    careful = make_card("follow_course", r, 0, "careful", "train")
    (sp,) = [d for d in careful.test.graded if d["term"] == "speed"]
    assert sp["args"] == ["base"] and [sp["good"], sp["bad"]] == pytest.approx([vn, 2 * vn])
    assert terms(careful, trace(np.full_like(t, 2.1 * vn)))["speed"] == 0.0
    assert terms(careful, trace(np.full_like(t, 0.9 * vn)))["speed"] == 1.0
    gentle = make_card("drive_lap", r, 0, "gentle", "train")
    assert all(d.get("pct") == 100.0 for d in gentle.test.graded if d["term"] in ("accel", "jerk"))
    v = 0.4 + np.clip(np.minimum(t - 68.0, 69.8 - t) / 0.4, 0.0, 1.0)  # +1 m/s in 0.4 s, held 1 s, and back
    g = terms(gentle, trace(v))
    assert g["accel"] == 0.0
    old = {d["term"]: GRADED[d["term"]](trace(v), d["args"], {**d, "pct": 95.0}, [])
           for d in gentle.test.graded if d["term"] in ("accel", "jerk")}
    assert old == {"accel": 1.0, "jerk": 1.0}


def test_c2_composed_style_is_conjunction():
    # C2: a composed style "a+b" keeps the predicates (handle speed bound: the stricter part), grades the goal terms
    # plus both parts' style terms unchanged, and states one phrase of each part
    r = robot("arm")
    for goal in ("reach", "open_drawer"):
        a, b = (make_card(goal, r, 0, s, "train") for s in ("gentle", "careful"))
        c = make_card(goal, r, 0, "gentle+careful", "train")
        sa = [d for d in a.test.graded if d not in b.test.graded]
        sb = [d for d in b.test.graded if d not in a.test.graded]
        shared = [d for d in a.test.graded if d in b.test.graded]
        assert c.test.graded == shared + sa + sb
        assert c.test.predicates == b.test.predicates  # careful has the stricter (or the same) handle bound
        assert any(p in c.public.command for p in STYLES["gentle"]) and " and " in c.public.command
        assert c.public.task_id.split("-")[1] == "gentle+careful"
    with pytest.raises(ValueError):
        make_card("reach", r, 0, "gentle+bogus", "train")

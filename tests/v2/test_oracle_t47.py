"""Task 47: oracle search levers (seed gating, shaped progress, same-goal warm index). No rollouts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from spec2mpc.core import Program, Stage, TaskCard, TaskPublic, TaskTest, Term

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "v2"))
import run_oracle  # noqa: E402


def _card(task_id: str = "reach-neutral-panda-t47-s0", goal: str = "reach") -> TaskCard:
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks import GOALS, make_card
    robot = load_robot("arm", "panda", None)
    c = make_card(GOALS[goal], robot, 0, "neutral", "train")
    return TaskCard(TaskPublic(task_id, c.public.family, c.public.robot, c.public.scene_seed, c.public.command,
                               c.public.goal), TaskTest(task_id, c.test.predicates, c.test.graded, c.test.horizon_s),
                    "train", "generated")


def _pose(xyz) -> np.ndarray:
    return np.array([[*xyz, 1.0, 0.0, 0.0, 0.0]])


def test_shaped_progress_ranks_nearer_failures_higher():
    from spec2mpc.core import TaskTest
    from spec2mpc.oracle import shaping
    test = TaskTest("t", [{"pred": "at_pose", "args": ["ee", "goal"], "tol_m": 0.02}, {"pred": "stopped"}], [], 5.0)

    def prog(d: float, ok=(False, True)) -> float:
        tr = {"entity_pose/ee": _pose([d, 0, 0]), "entity_pose/goal": _pose([0, 0, 0])}
        s = {"progress": 0.5, "per_predicate": {"0:at_pose": ok[0], "1:stopped": ok[1]}}
        return shaping.progress(test, tr, s, 0.1)
    near, far = prog(0.05), prog(0.5)
    assert 0.5 < far < near < 0.5 + shaping.FALSE_CAP / 2  # a false predicate never counts as true
    assert prog(0.0, (True, True)) == 0.5  # every predicate true: score's own progress


def _stub_search(monkeypatch, card, passes):
    # rollouts stubbed: an episode succeeds iff passes(program, seed); returns the per-seed episode counter
    import importlib
    import spec2mpc.rubric.v2 as rv2
    S = importlib.import_module("spec2mpc.oracle.search")
    calls: list[int] = []

    class _B:
        def __init__(self, *a, **k):
            pass
    monkeypatch.setattr(S, "Batcher", _B)
    monkeypatch.setattr(S, "start_scene", lambda pub, seed, b: S.ground_truth_scene(card))
    monkeypatch.setattr(S, "obstacle_contact_steps", lambda tr: 0)

    def run(pub, p, sd, horizon, b, **kw):
        calls.append(sd)
        return {"ok": passes(p, sd)}, "done", 1.0
    monkeypatch.setattr(S, "run_episode", run)
    monkeypatch.setattr(rv2, "score", lambda test, tr: {"success": tr["ok"], "score": float(tr["ok"]),
                                                        "progress": float(tr["ok"]), "per_predicate": {}})
    return calls


def test_gate_seeds_runs_more_candidates_in_the_same_rollouts(monkeypatch):
    from spec2mpc.oracle.search import search
    card = _card()
    calls = _stub_search(monkeypatch, card, lambda p, sd: False)
    old = search(card, 12, 0, 4, n_seeds=3)
    n_old = len(calls)
    calls.clear()
    new = search(card, 12, 0, 4, n_seeds=3, gate_seeds=True)
    assert len(old.tried) == 4 and n_old == 12 + 1  # + the zero program
    assert len(new.tried) == 12 and len(calls) == 12 + 1 and set(calls) == {0}
    assert all(r["n_seeds"] == 3 and r["n_success"] == 0 for _, r in new.tried)


def test_gate_seeds_still_needs_every_seed(monkeypatch):
    from spec2mpc.oracle.search import search
    card = _card()
    _stub_search(monkeypatch, card, lambda p, sd: sd != 1)  # seed 0 passes, seed 1 fails
    res = search(card, 12, 0, 2, n_seeds=3, gate_seeds=True)
    assert not res.best_score["success"]
    assert all(len(r["per_seed"]) == 3 and r["n_success"] == 2 for _, r in res.tried)
    _stub_search(monkeypatch, card, lambda p, sd: True)
    res = search(card, 12, 0, 2, n_seeds=3, gate_seeds=True)
    assert res.best_score["success"] and res.best_score["n_success"] == 3


def test_warm_index_maps_sibling_ids(tmp_path):
    card = _card()
    mine = [dict(d) for d in card.test.predicates]
    ids = sorted({a for d in mine for a in d.get("args", []) if a != "ee"})
    assert ids, mine
    alias = {a: f"sib_{a}" for a in ids}
    sib = [[d["pred"], [alias.get(a, a) for a in d.get("args", [])]] for d in mine]
    prog = Program([Stage([Term("pose_to", ["ee", alias[ids[0]]], {"z_offset_m": 0.1})],
                          Term("timeout", [], {"t_s": 1.0}))])
    rows = [{"task_id": "reach-careful-ur5e-x-s0", "goal": "reach", "style": "careful", "robot": "ur5e",
             "approved": False, "preds": sib, "program_json": prog.to_json()},
            {"task_id": card.public.task_id, "goal": "reach", "style": "neutral", "robot": "panda",
             "approved": True, "preds": sib, "program_json": prog.to_json()},  # the card itself: skipped
            {"task_id": "pick-neutral-panda-x-s0", "goal": "pick", "style": "neutral", "robot": "panda",
             "approved": True, "preds": sib, "program_json": prog.to_json()}]  # another goal: skipped
    idx = tmp_path / "idx.jsonl"
    idx.write_text("\n".join(json.dumps(r) for r in rows))
    out = run_oracle.warm_index_programs(card, str(idx), 6)
    assert len(out) == 1 and out[0].stages[0].terms[0].args == ["ee", ids[0]]


def test_max_wall_s_stops_new_candidates(monkeypatch):
    from spec2mpc.oracle.search import search
    card = _card()
    _stub_search(monkeypatch, card, lambda p, sd: False)
    res = search(card, 48, 0, 1, n_seeds=3, gate_seeds=True, max_wall_s=1e-9)
    assert len(res.tried) <= 1


def test_release_clr_m_fails_rubric_passes_below_the_floor(monkeypatch):
    from spec2mpc.oracle.search import search
    card = _card()
    calls = _stub_search(monkeypatch, card, lambda p, sd: True)
    import importlib
    S = importlib.import_module("spec2mpc.oracle.search")
    run = S.run_episode

    def low(pub, p, sd, horizon, b, **kw):
        tr, st, t = run(pub, p, sd, horizon, b, **kw)
        return {**tr, "min_clearance_m": [0.5, 0.15, 0.3]}, st, t
    monkeypatch.setattr(S, "run_episode", low)
    assert search(card, 4, 0, 1, n_seeds=1).best_score["success"]  # off: the rubric pass counts
    res = search(card, 4, 0, 1, n_seeds=1, release_clr_m=0.2)
    assert not res.best_score["success"] and calls
    assert all(abs(r["min_clearance_m"] - 0.15) < 1e-9 and 0 < r["score"] < 0.5 for _, r in res.tried)
    assert search(card, 4, 0, 1, n_seeds=1, release_clr_m=0.1).best_score["success"]


def _post(i: str, x: float, y: float):
    from spec2mpc.core import Entity
    return Entity(i, i, "fixture", np.array([x, y, 0.5, 1.0, 0.0, 0.0, 0.0]), np.array([0.075, 0.075, 0.5]), None, None)


def test_corridor_path_takes_the_wide_gap_and_none_when_all_gaps_are_narrow():
    from spec2mpc.core import Scene
    from spec2mpc.oracle.seeds import _box_field, corridor_path
    # a wall of posts across y = 2: a gap 0.375 m from its posts on the straight line (x = 0), 0.875 m at x = 2
    xs = [x for x in np.arange(-3.0, 4.01, 0.15) if abs(x) > 0.4 and abs(x - 2.0) > 0.85]
    scene = Scene([_post(f"p{k}", x, 2.0) for k, x in enumerate(xs)], None, 0.0)
    lo, hi = np.array([-3.0, 0.0]), np.array([4.0, 4.0])
    path = corridor_path(scene, np.array([0.0, 0.5]), np.array([0.0, 3.5]), 0.526, lo, hi)
    assert path is not None
    assert np.min(_box_field(scene, path[1:-1])) >= 0.526 - 1e-9
    assert abs(path[np.argmin(np.abs(path[:, 1] - 2.0)), 0] - 2.0) < 0.3  # through the wide gap
    assert corridor_path(scene, np.array([0.0, 0.5]), np.array([0.0, 3.5]), 0.9, lo, hi) is None


def test_barn_corridor_seed_waypoints_keep_the_planner_margin():
    # T47: BARN world_104's route passes 0.375 m from a post, under the planner margin (0.417 m with the box pad)
    from spec2mpc.core import load_json
    from spec2mpc.mpc.sampling.stages import footprint_circles
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    card = localize_card(load_json(ROOT / "data/v2/cards/train/barn__world_104__1909212377.json"))
    scene = ground_truth_scene(card)
    margin = card.public.robot.floors["min_clearance_m"] + footprint_circles(card.public.robot)[1]
    progs = seeds.library(card.public.goal or "", card, scene)
    corr = [p for p in progs if len(p.stages) > 4 and all(st.terms[0].type == "pose_to"
                                                          and st.until.type == "dist_below" for st in p.stages[:-2])]
    assert len(corr) == 2 and progs[:2] == corr
    p = corr[0]
    wps = np.array([np.asarray(scene.get(st.terms[0].args[1]).pose[:2])
                    + [st.terms[0].params["x_offset_m"], st.terms[0].params["y_offset_m"]] for st in p.stages[:-2]])
    assert len(wps) > 10 and np.min(seeds._box_field(scene, wps)) >= margin - 1e-9
    assert all(any(t.type == "clearance" for t in st.terms) for st in p.stages)


def _rot2(a):
    return np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)


def test_rect_dist_matches_sampled_rectangle_geometry():
    # the exact rectangle distance behind the wheeled min_clearance against densely sampled edges
    from spec2mpc.oracle.batch import _rect_dist
    rng = np.random.default_rng(0)
    u = np.linspace(-1.0, 1.0, 101)
    edge = np.r_[np.c_[u, np.ones_like(u)], np.c_[u, -np.ones_like(u)], np.c_[np.ones_like(u), u], np.c_[-np.ones_like(u), u]]
    for _ in range(200):
        ca, cb = rng.uniform(-1.5, 1.5, (2, 2))
        ya, yb = rng.uniform(-np.pi, np.pi, 2)
        ha, hb = rng.uniform(0.05, 0.8, (2, 2))
        d = _rect_dist(ca[None], _rot2(ya)[None], ha[None], cb[None], _rot2(yb)[None], hb[None])[0]
        A, B = ca + (edge * ha) @ _rot2(ya).T, cb + (edge * hb) @ _rot2(yb).T
        inside = lambda P, c, y, h: np.all(np.abs((P - c) @ _rot2(y)) <= h, 1).any()
        if inside(A, cb, yb, hb) or inside(B, ca, ya, ha) or \
                np.min(np.linalg.norm(A[:, None] - B[None], axis=-1)) < 1e-9:
            assert d <= 1e-9
        else:
            bf = np.min(np.linalg.norm(A[:, None] - B[None], axis=-1))
            assert bf - 0.02 <= d <= bf + 1e-9


def test_box_pad_never_under_reports_clearance():
    # user-approved 2026-11-08: the planner's cover circles (centre distance - r) never exceed the true distance
    # from the footprint box to a box, for every footprint_pad family, and the rubric min_clearance is that distance
    import jax.numpy as jnp
    from spec2mpc.core import Entity, Scene
    from spec2mpc.mpc.sampling.costs import box_dist
    from spec2mpc.mpc.sampling.solver import load_cfg
    from spec2mpc.mpc.sampling.stages import footprint_box, footprint_circles
    from spec2mpc.oracle.batch import min_clearance
    from spec2mpc.robots.v2 import load_robot
    rng = np.random.default_rng(1)
    for fam, name in (("rover2d", "rover2d"), ("mobile_base", "diffdrive"), ("mobile_base", "omni"), ("kart", "kart")):
        assert load_cfg(fam).get("footprint_pad")
        rb = load_robot(fam, name, 0)
        bc, bh = footprint_box(rb)
        pts, r = footprint_circles(rb)
        T = 400
        yaw, ob_yaw = rng.uniform(-np.pi, np.pi, (2, T))
        base = np.c_[np.zeros((T, 2)), np.full(T, 0.1), np.cos(yaw / 2), np.zeros((T, 2)), np.sin(yaw / 2)]
        ext = np.array([0.15, 0.1, 1.0])  # taller than every body: only xy matters
        obs = np.c_[rng.uniform(-2.0, 2.0, (T, 2)), np.full(T, 0.5), np.cos(ob_yaw / 2), np.zeros((T, 2)),
                    np.sin(ob_yaw / 2)]
        tr = {"t_s": np.arange(T) * 0.02, "entity_pose/base": base, "entity_pose/o": obs}
        sc = Scene([Entity("o", "o", "fixture", obs[0], ext, None, None)], None, 0.0)
        true = min_clearance(tr, rb, sc)
        Rb, Ro = np.zeros((T, 3, 3)), np.zeros((T, 3, 3))
        Rb[:, :2, :2], Rb[:, 2, 2] = _rot2(yaw), 1.0
        Ro[:, :2, :2], Ro[:, 2, 2] = _rot2(ob_yaw), 1.0
        c = base[:, None, :3] + np.einsum("tij,nj->tni", Rb, pts)  # [T, n, 3]
        est = np.min(np.asarray(box_dist(jnp.asarray(c), jnp.asarray(obs[:, None, :3]), jnp.asarray(Ro[:, None]),
                                         jnp.asarray(ext))), 1) - r
        apart = true > 0.0
        assert apart.sum() > 100 and np.all(est[apart] <= true[apart] + 1e-6)
        assert np.max(true[apart] - est[apart]) < r  # and no worse than the circle radius


def test_world_104_stall_gap_has_positive_margin_with_the_box_pad():
    # T47 barn_stall_debug: the robot stalled at (-2.82, 4.82); the widest passage from there to the route beyond
    # the gap keeps 0.43 m from every post, under the old 0.526 m margin and over the box pad's 0.417 m
    from spec2mpc.core import load_json
    from spec2mpc.mpc.sampling.stages import footprint_circles, footprint_radius
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    card = localize_card(load_json(ROOT / "data/v2/cards/train/barn__world_104__1909212377.json"))
    scene, rb = ground_truth_scene(card), card.public.robot
    floor = rb.floors["min_clearance_m"]
    stall, ahead = np.array([-2.82, 4.82]), np.asarray(scene.get("route").points)[6, :2]
    lo, hi = np.minimum(stall, ahead) - 0.8, np.maximum(stall, ahead) + 0.8
    assert seeds.corridor_path(scene, stall, ahead, floor + footprint_radius(rb), lo, hi) is None
    new = floor + footprint_circles(rb)[1]
    path = seeds.corridor_path(scene, stall, ahead, new, lo, hi)
    assert path is not None and float(np.min(seeds._box_field(scene, path[1:-1]))) - new > 0.0


def test_search_seed_seeds_candidates_not_episodes(monkeypatch):
    # Task 52: search_seed seeds the candidate stream; episodes keep the release-rule seeds 0, 1, 2
    import importlib
    S = importlib.import_module("spec2mpc.oracle.search")
    card = _card()
    calls = _stub_search(monkeypatch, card, lambda p, sd: sd != 1)  # seed 0 passes, so every seed runs
    rngs: list[int] = []
    real = np.random.default_rng

    def rec(sd=None):  # only search()'s own candidate-stream generator
        if sys._getframe(1).f_code.co_name == "search":
            rngs.append(sd)
        return real(sd)
    monkeypatch.setattr(S.np.random, "default_rng", rec)
    for kw in ({}, {"search_seed": 52}):
        S.search(card, 12, 0, 2, n_seeds=3, gate_seeds=True, **kw)
    assert rngs == [0, 52] and set(calls) == {0, 1, 2}

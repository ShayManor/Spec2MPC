"""Task 8: oracle program search. Fast tests stub the search or skip rollouts; the rollout test is slow (GPU)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import Program, Stage, TaskCard, TaskPublic, TaskTest, Term

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "v2"))
import run_oracle  # noqa: E402
import scholar_pool  # noqa: E402


def _card(task_id: str = "reach-neutral-panda-test-s0", goal: str = "reach") -> TaskCard:
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks import GOALS, make_card
    robot = load_robot("arm", "panda", None)
    c = make_card(GOALS[goal], robot, 0, "neutral", "train")
    return TaskCard(TaskPublic(task_id, c.public.family, c.public.robot, c.public.scene_seed, c.public.command,
                               c.public.goal), TaskTest(task_id, c.test.predicates, c.test.graded, c.test.horizon_s),
                    "train", "generated")


def _write_cards(root: Path, cards: list[TaskCard]) -> None:
    from spec2mpc.core import save_json
    (root / "train").mkdir(parents=True, exist_ok=True)
    for c in cards:
        save_json(c, root / "train" / f"{run_oracle.safe(c.public.task_id)}.json")


class _Stub:
    # search stand-in: a fixed best program and two tried entries; counts calls
    def __init__(self):
        self.calls = []

    def __call__(self, card, budget, seed, workers, **kw):
        from spec2mpc.oracle.search import OracleResult
        self.calls.append(card.public.task_id)
        p = Program([Stage([Term("pose_to", ["ee", "block_0"], {"z_offset_m": 0.1})], Term("timeout", [], {"t_s": 1.0}))])
        z = Program([Stage([], Term("timeout", [], {"t_s": 1.0}))])
        ok, bad = {"success": True, "score": 0.9, "status": "done"}, {"success": False, "score": 0.1, "status": "done"}
        return OracleResult(p, ok, [(z, bad), (p, ok)], bad)


def _args(tmp: Path, **kw) -> list[str]:
    a = ["run", "--out", str(tmp / "oracle"), "--round", "rt", "--budget", "4", "--workers", "2"]
    for k, v in kw.items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return a


@pytest.fixture()
def cards(tmp_path, monkeypatch):
    cs = [_card(f"reach-neutral-panda-test-s{i}") for i in range(3)]
    _write_cards(tmp_path / "cards", cs)
    monkeypatch.setattr(run_oracle, "CARDS", tmp_path / "cards")
    return cs


def test_oracle_resumes(tmp_path, cards):
    stub = _Stub()
    run_oracle.cmd_run(run_oracle.parser().parse_args(_args(tmp_path)), search_fn=stub)
    assert sorted(stub.calls) == sorted(c.public.task_id for c in cards)
    stub2 = _Stub()
    run_oracle.cmd_run(run_oracle.parser().parse_args(_args(tmp_path)), search_fn=stub2)
    assert stub2.calls == []  # finished tasks do no rollouts
    for c in cards:
        rec = json.loads((tmp_path / "oracle" / "rt" / f"{c.public.task_id}.json").read_text())
        assert rec["status"] == "ok" and rec["best_score"]["success"]


def test_tried_logged(tmp_path, cards):
    import pyarrow.parquet as pq
    run_oracle.cmd_run(run_oracle.parser().parse_args(_args(tmp_path)), search_fn=_Stub())
    run_oracle.cmd_merge(run_oracle.parser().parse_args(["merge", "--out", str(tmp_path / "oracle"), "--round", "rt"]))
    t = pq.read_table(tmp_path / "oracle" / "rt" / "rollouts.parquet").to_pylist()
    assert len(t) == 2 * len(cards)
    for c in cards:
        rows = [r for r in t if r["task_id"] == c.public.task_id]
        assert [r["i"] for r in rows] == [0, 1]
        assert sum(r["is_best"] for r in rows) == 1 and rows[1]["is_best"] and rows[1]["success"]
        Program.from_text(rows[1]["program"])  # stored as parseable program text


def test_failed_after_max_attempts(tmp_path, cards):
    out = tmp_path / "oracle" / "rt"
    (out / "attempts").mkdir(parents=True)
    tid = cards[0].public.task_id
    (out / "attempts" / tid).write_text("3")
    stub = _Stub()
    run_oracle.cmd_run(run_oracle.parser().parse_args(_args(tmp_path)), search_fn=stub)
    assert tid not in stub.calls
    assert json.loads((out / f"{tid}.json").read_text())["status"] == "failed"


def test_seed_library_valid_per_goal():
    # every runnable generated goal binds to seeds that pass program validation on its ground-truth scene
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    from spec2mpc.program import validate
    for goal in ("reach", "pick", "place", "push", "open_drawer", "rearrange", "handover"):
        c = localize_card(_card(f"{goal}-neutral-panda-test-s0", goal))
        scene = ground_truth_scene(c)
        lib = seeds.library(goal, c, scene)
        assert lib, goal
        for p in lib:
            assert not validate(p, c.public.robot, scene), (goal, validate(p, c.public.robot, scene), p.to_text())
        assert _valid(seeds.zero_program(c.test.horizon_s), c, scene)


def test_proposer_tries_the_seeds_first():
    # the seeds themselves come out first, in order (they were once marked seen at init and always skipped, so every
    # rollout was a jittered copy)
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _Proposer, ground_truth_scene, localize_card
    c = localize_card(_card())
    scene = ground_truth_scene(c)
    init = seeds.library("reach", c, scene)
    assert len(init) >= 2
    prop = _Proposer(c, scene, init, np.random.default_rng(0), wave=4)
    assert [prop.next().to_text() for _ in init] == [p.to_text() for p in init]


def test_anchors_and_mutations_only_task_relevant():
    # seed anchors and repointed args of a manipulation card come from what the test names (not its undisturbed
    # bystanders), the robot frames, and the support surface (Task 17: no arbitrary hole_0 or plate_0 anchors)
    from spec2mpc.oracle import mutate, seeds
    from spec2mpc.oracle.search import _Proposer, ground_truth_scene, localize_card
    for goal in ("reach", "pick", "slide", "open_drawer"):
        c = localize_card(_card(f"{goal}-neutral-panda-test-s0", goal))
        scene = ground_truth_scene(c)
        ok = seeds.relevant(c, scene)
        bystanders = {a for d in c.test.predicates if d["pred"] == "undisturbed" for a in d["args"]}
        assert bystanders and not bystanders & ok, goal
        assert ok & {"table_0", "cabinet_0"}, goal  # the support surface
        # T53: an at_pose target held above a named object is anchored on that object (the command names it)
        ok = ok | {seeds._over(scene, np.asarray(d["pose"][:3], np.float64), set(d["args"][:1]))
                   for d in c.test.predicates if d["pred"] == "at_pose" and "pose" in d} - {None}
        lib = seeds.library(goal, c, scene)
        prop = _Proposer(c, scene, lib, np.random.default_rng(0), wave=4)
        rng = np.random.default_rng(0)
        progs = list(lib) + [mutate.structure(lib[0], rng, scene, c.public.robot, prop.allowed) for _ in range(300)]
        for p in progs:
            for st in p.stages:
                for t in st.terms + [st.until]:
                    if t.type in ("pose_to", "approach_axis", "contact", "dist_below", "at_pose"):
                        assert set(t.args[:2]) <= ok, (goal, t.to_text())


def test_mutations_keep_param_ranges():
    from spec2mpc.oracle import mutate
    p = Program([Stage([Term("pose_to", ["ee", "block_0"], {"z_offset_m": 0.1, "w": 1.0}),
                        Term("limit", ["speed"], {"value": 0.95})], Term("timeout", [], {"t_s": 1.0}))])
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = mutate.sample_params(p, mutate.get_params(p), np.full(4, 5.0), rng)
        v = mutate.get_params(q)
        assert 0.0 <= v[2] <= 1.0 and v[1] >= 0.0
        mutate.structure(q, rng)  # never raises



def test_eval_replay_takes_next_candidate_that_reproduces():
    # Task 20c: search winners are replayed alone on every seed; the first of the REPLAY_K best search successes
    # to pass on every seed wins, else the best is kept and marked unsolved
    from spec2mpc.oracle.search import REPLAY_K, _eval_replay
    progs = [Program([Stage([], Term("timeout", [], {"t_s": float(k + 1)}))]) for k in range(5)]
    res = [{"success": k != 3, "score": 1.0 - 0.1 * k, "progress": 1.0} for k in range(5)]
    tried = list(zip(progs, res))

    def alone(passes):
        def run(p, sd):
            ok = progs.index(p) in passes or (progs.index(p), sd) in passes
            return {"success": ok, "score": 1.0 if ok else 0.0, "status": "done", "sim_s": 1.0,
                    "per_predicate": {"0:in_region": ok, "1:stopped": True}}
        return run
    p, r = _eval_replay(tried[0], tried, alone({1}), 0, 3, None, "t")
    assert p is progs[1] and r["success"] and [x["rank"] for x in r["eval_replay"]] == [0, 1]
    assert r["eval_replay"][0]["per_seed"][2] == {"seed": 2, "success": False, "score": 0.0, "status": "done",
                                                  "sim_s": 1.0, "failed": ["0:in_region"]}
    p, r = _eval_replay(tried[0], tried, alone({(0, 0), (0, 1), 4}), 0, 3, None, "t")  # 4 is past REPLAY_K
    assert REPLAY_K == 3 and p is progs[0] and not r["success"] and r["search_success"]
    assert [x["ok"] for x in r["eval_replay"]] == [False, False, False]

# ---- pool: a worker killed mid-task ----

STUB_RUNNER = textwrap.dedent("""
    import os, signal, sys
    sys.path.insert(0, {scripts!r})
    import run_oracle
    from spec2mpc.oracle.search import OracleResult
    from spec2mpc.core import Program, Stage, Term
    KILL = {kill!r}
    def stub(card, budget, seed, workers, **kw):
        flag = KILL + ".done"
        if card.public.task_id.endswith("s1") and not os.path.exists(flag):
            open(flag, "w").close()
            os.kill(os.getpid(), signal.SIGSEGV)  # the worker dies mid-task
        p = Program([Stage([], Term("timeout", [], {{"t_s": 1.0}}))])
        s = {{"success": True, "score": 1.0, "status": "done"}}
        return OracleResult(p, s, [(p, s)], s)
    run_oracle.CARDS = __import__("pathlib").Path({cards!r})
    sys.exit(run_oracle.cmd_run(run_oracle.parser().parse_args(sys.argv[1:]), search_fn=stub))
""")


def test_pool_worker_killed_mid_task(tmp_path, cards, monkeypatch):
    pool = tmp_path / "pool"
    monkeypatch.setattr(scholar_pool, "POOL", pool)
    scholar_pool._init()
    runner = tmp_path / "stub_runner.py"
    runner.write_text(STUB_RUNNER.format(scripts=str(ROOT / "scripts" / "v2"), kill=str(tmp_path / "kill"),
                                         cards=str(tmp_path / "cards")))
    # two items over the same cards (shards 0/2 and 1/2), so a restart must neither lose nor repeat a task
    for i in range(2):
        cmd = f"{sys.executable} {runner} " + " ".join(_args(tmp_path, shard=f"{i}/2"))
        item = {"id": f"t{i}", "cmd": cmd, "cwd": str(ROOT), "env": {}, "gpu": False, "max_retries": 3,
                "priority": "normal", "retries": 0, "interrupts": 0}
        scholar_pool._write(pool / "pending" / f"5-0-t{i}.json", item)
    env = dict(os.environ, LS_POOL=str(pool))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "v2" / "scholar_pool.py"), "serve", "--gpus", "",
                        "--cpus", "2", "--idle-exit-min", "0.05", "--poll-s", "0.2"], env=env, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    done = sorted(x.name for x in (pool / "done").glob("*.json"))
    assert done == ["5-0-t0.json", "5-0-t1.json"], (done, p.stdout)
    items = [json.loads((pool / "done" / d).read_text()) for d in done]
    assert sum(i["retries"] for i in items) == 1  # exactly one attempt died
    out = tmp_path / "oracle" / "rt"
    recs = sorted(x.name for x in out.glob("*.json"))
    assert recs == sorted(f"{c.public.task_id}.json" for c in cards)  # none lost, none duplicated
    assert all(json.loads((out / r).read_text())["status"] == "ok" for r in recs)


def test_pool_sigterm_returns_items(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    monkeypatch.setattr(scholar_pool, "POOL", pool)
    scholar_pool._init()
    item = {"id": "slow", "cmd": "sleep 60", "cwd": "", "env": {}, "gpu": False, "max_retries": 1,
            "priority": "normal", "retries": 0, "interrupts": 0}
    scholar_pool._write(pool / "pending" / "5-0-slow.json", item)
    env = dict(os.environ, LS_POOL=str(pool))
    env.pop("SLURM_JOB_ID", None)
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "v2" / "scholar_pool.py"), "serve", "--gpus", "",
                          "--cpus", "1", "--poll-s", "0.2", "--grace-s", "5"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while not list((pool / "running").glob("*.json")) and time.time() - t0 < 30:
        time.sleep(0.2)
    p.terminate()
    p.wait(60)
    back = list((pool / "pending").glob("*.json"))
    assert len(back) == 1
    it = json.loads(back[0].read_text())
    assert it["interrupts"] == 1 and it["retries"] == 0


@pytest.mark.slow
def test_oracle_beats_zero_program():
    from spec2mpc.oracle import search
    card = _card("reach-neutral-panda-test-s0", "reach")
    res = search(card, 64, 0, 16, stop_score=0.0, backend="cpu")
    assert res.best_score["success"]
    assert res.best_score["score"] > res.zero_score["score"]
    assert len(res.tried) <= 64


@pytest.mark.slow
def test_batched_cost_matches_solver():
    # with zero sampling noise both planners score {nominal, hold}; the batched cost must equal Task 2's cost
    from spec2mpc.core import Scene
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    from spec2mpc.core import Entity
    from spec2mpc.robots.v2 import load_robot
    robot = load_robot("arm", "panda", None)
    b = Batcher(robot, plan_coarse=True)
    ref = SamplingMPC(robot, model=b.m, n_samples=8)
    orc = OracleMPC(robot, b, n_samples=8)
    scene = Scene([Entity("goal", "goal", "region", np.r_[0.4, 0.1, 0.4, 1.0, 0, 0, 0], None, None, None)], None, 0.0)
    prog = Program([Stage([Term("pose_to", ["ee", "goal"], {"z_offset_m": 0.05, "w": 2.0}), Term("smooth", [], {})],
                          Term("timeout", [], {"t_s": 5.0}))])
    costs = []
    for mpc in (ref, orc):
        mpc.cfg = dict(mpc.cfg, noise_frac=0.0)
        mpc.set_program(prog, scene)
        q = b.m.key_qpos[0].copy() if b.m.nkey else b.m.qpos0.copy()
        with b.cv:
            b.active = 1
        mpc.step(q, np.zeros(b.m.nv), scene)
        mpc.step(q, np.zeros(b.m.nv), scene)  # a warm nominal that differs from hold
        costs.append(mpc.info["cost"])
    assert abs(costs[0] - costs[1]) <= 1e-3 * max(1.0, abs(costs[0])), costs


def test_eval_planner_seeded_like_oracle():
    # Task 20c: the eval env's planner (eval_solver, built in reset_world) draws the same noise for episode seed s
    # as the oracle's run_episode planner (OracleMPC(seed=s)); before, every eval seed planned with seed 0
    import jax
    from spec2mpc.core import Scene
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import OracleMPC, eval_plan
    from spec2mpc.robots.v2 import load_robot
    flat = ('<mujoco model="flat"><worldbody><body name="floor"><geom name="floor_g0" type="plane" '
            'size="100 100 0.1"/></body></worldbody></mujoco>')
    robot = load_robot("arm", "panda", None)
    draws = {}
    for s in (0, 3):
        env = MjSimEnv(robot)
        env.reset_world(flat, Scene([], None, 0.0), s)
        orc = OracleMPC(robot, env.mpc.batcher, replan_every=eval_plan(robot)["replan_every"], seed=s)
        assert np.array_equal(jax.random.key_data(env.mpc.key), jax.random.key_data(orc.key)), s
        draws[s] = env.mpc.rng.random(4)
        assert np.array_equal(draws[s], orc.rng.random(4)), s
    assert not np.array_equal(draws[0], draws[3])


def test_batched_plan_skips_nan_candidates():
    # a diverged planning rollout costs NaN; np.argmin would pick it (the first NaN), so the plan must not
    from spec2mpc.core import Entity, Scene
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    from spec2mpc.robots.v2 import load_robot
    robot = load_robot("arm", "panda", None)
    b = Batcher(robot, plan_coarse=True, backend="cpu")
    make = b._cost_fn

    def nan_first_fn(m0):
        fn = make(m0)

        def g(*a):
            c = np.array(fn(*a))
            c[:, 0] = np.nan
            return c
        return g
    b._cost_fn = nan_first_fn
    orc = OracleMPC(robot, b, n_samples=8)
    scene = Scene([Entity("goal", "goal", "region", np.r_[0.4, 0.1, 0.4, 1.0, 0, 0, 0], None, None, None)], None, 0.0)
    orc.set_program(Program([Stage([Term("pose_to", ["ee", "goal"], {}), Term("smooth", [], {})],
                                   Term("timeout", [], {"t_s": 5.0}))]), scene)
    q = b.m.key_qpos[0].copy() if b.m.nkey else b.m.qpos0.copy()
    with b.cv:
        b.active = 1
    orc.step(q, np.zeros(b.m.nv), scene)
    assert np.isfinite(orc.info["cost"])


def test_kart_seeds_add_slow_approach():
    # kart region goals keep the generic ground seeds and add the slow region entry, the slot heading and the lane
    # turn-in seeds
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    root = Path(__file__).parent.parent.parent / "data" / "v2" / "cards" / "train"
    paths = [p for g in ("drive_lap", "park") for p in sorted(root.glob(f"{g}-neutral-kart-*-s0.json"))[:1]]
    if len(paths) < 2:
        pytest.skip("no generated kart drive_lap/park train cards")
    for path in paths:
        card = localize_card(load_json(path))
        scene = ground_truth_scene(card)
        lib = seeds.library(card.public.goal, card, scene)
        heading = card.public.goal == "park"
        slow, rot, lane4, lane5 = lib[-16:-12] if heading else lib[-4:]
        assert [st.until.type for st in slow.stages] == ["dist_below", "contact", "dist_below", "timeout"]
        assert all(("limit", 0.15) in [(t.type, t.params.get("value")) for t in st.terms] for st in slow.stages[1:3])
        assert [t.params.get("w_rot") for t in rot.stages[1].terms if t.type == "pose_to"] == [seeds.W_ROT]
        # every kart seed arrives slowly, then brakes to rest (a kart coasts once its program ends); T52b: the park
        # turn-in seeds (the last 12) hold the slot pose closed-loop instead
        for i, p in enumerate(lib):
            *_, arr, hold = p.stages
            end = ["pose_to", "limit", "clearance"] if heading and i >= len(lib) - 12 else ["velocity_to", "clearance"]
            assert [t.type for t in hold.terms] == end and hold.until.type == "timeout"
            # Task 20: the planner sees curbs, cars and walls only through clearance, so every stage carries one
            assert all(any(t.type == "clearance" and t.args == ["robot", "scene"] for t in st.terms) for st in p.stages)
            assert any(t.type == "limit" and t.params["value"] <= 0.15 for t in arr.terms)
        # park: follow the lane to 4 or 5 m (xy) from the slot, then turn in at 1 m/s into the slot's heading
        for p, d in ((lane4, seeds.KART_SWITCH_D), (lane5, 5.0)):
            assert p.stages[0].terms[0].type == "follow_path" and p.stages[0].until.params["d"] == d
            assert ("limit", 0.04) in [(t.type, t.params.get("value")) for t in p.stages[1].terms]
            assert p.stages[1].until.type == ("at_pose" if heading else "dist_below")
        # Task 20: the capped follow and pose_to seeds brake before the slow arrive; park adds two diagonal entries
        capped = lib[6:8]
        assert all(("limit", seeds.KART_CAP) in [(t.type, t.params.get("value")) for t in p.stages[0].terms]
                   and [t.type for t in p.stages[1].terms] == ["velocity_to", "clearance"] for p in capped)
        for p in lib[-12:-10] if heading else []:
            assert [t.type for t in p.stages[1].terms] == ["velocity_to", "clearance"]
            assert "w_rot" not in p.stages[2].terms[0].params and p.stages[3].until.type == "at_pose"
        # park: then a scripted S-turn, two timed velocity_to arcs of opposite yaw rate, the first toward the slot
        for p in lib[-10:] if heading else []:
            a0, a1 = (st.terms[0] for st in p.stages[3:5])
            assert a0.type == a1.type == "velocity_to" and a0.params["wz_radps"] == -a1.params["wz_radps"] < 0
            assert p.stages[3].until.type == "timeout" and p.stages[-2].until.type == "at_pose"
        # Task 20 (t20n): the last eight hold the lane during the crawl; two reverse straight before the correction
        for p in lib[-8:] if heading else []:
            assert all(t.params["w_contour"] == seeds.KART_LANE_HOLD for st in (p.stages[0], p.stages[2])
                       for t in st.terms if t.type == "follow_path")
        assert [p.stages[5].terms[0].params.get("vx_mps") for p in lib[-8:] if heading] == ([None, None, -seeds.KART_ARC_V, None] * 2 if heading else [])
        assert len(lib) == (24 if heading else 12) and all(_valid(p, card, scene) for p in lib), path.name


def test_go_to_detour_seeds_round_blocking_box():
    # T52b: a go_to with no route whose straight line misses the planner margin starts with two seeds that drive to
    # each corridor corner first. Every pointer is a region (perception drops a fixture out of view, which ends the
    # program as invalid_reference); the open-ground first corner is a velocity_to turn then a straight leg, and the
    # pose_to corner keeps the margin from every box
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    path = Path(__file__).parent.parent.parent / "data/v2/cards/train/go_to-neutral-diffdrive-80103f-s0.json"
    if not path.exists():
        pytest.skip("no go_to-neutral-diffdrive-80103f-s0 train card")
    card = localize_card(load_json(path))
    scene = ground_truth_scene(card)
    lib = seeds.library(card.public.goal, card, scene)
    det = lib[:2]
    assert len(det[0].stages) == len(det[1].stages) > 2 and all(_valid(p, card, scene) for p in det)
    kinds = {e.id: e.kind for e in scene.entities}
    ptrs = [t.args[1] for p in det for st in p.stages for t in st.terms + [st.until]
            if t.type in ("pose_to", "dist_below")]
    assert ptrs and all(kinds[i] == "region" for i in ptrs)
    assert [t.type for t in det[0].stages[0].terms][:1] == ["velocity_to"]
    assert det[0].stages[1].terms[0].params.get("vx_mps", 0.0) > 0.0
    ws = np.array([seeds._pos(scene, st.terms[0].args[1])[:2] + [st.terms[0].params["x_offset_m"],
                                                                  st.terms[0].params["y_offset_m"]]
                   for st in det[0].stages[:-2] if st.terms[0].type == "pose_to"])
    assert len(ws) and float(np.min(seeds._box_field(scene, ws))) > 0.4


def test_legged_seeds_end_with_goal_hold():
    # Task 21: legged ground seeds arrive within the goal's xy half-extent (0.3 m at most) and then hold the goal
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    root = Path(__file__).parent.parent.parent / "data" / "v2" / "cards" / "train"
    paths = [p for g in ("walk_to-neutral-g1-*-s0", "walk_to-neutral-go2-*-s0", "locomujoco__*_onesteplong__*")
             for p in sorted(root.glob(f"{g}.json"))[:1]]
    if len(paths) < 3:
        pytest.skip("no generated g1/go2 walk_to or onesteplong train cards")
    halves = []
    for path in paths:
        card = localize_card(load_json(path))
        scene = ground_truth_scene(card)
        lib = seeds.library(card.public.goal, card, scene)
        g = seeds.bind(card, scene).goals[0]
        half = float(np.min(seeds._ext(scene, g.anchor)[:2]))
        halves.append(half)
        for p in lib[:2]:
            arr, hold = p.stages[-2:]
            assert arr.until.type == "dist_below" and arr.until.params["d"] == min(0.3, half)
            assert hold.until.params == {"t_s": seeds.LEGGED_HOLD_S} and hold.terms[0].type == "pose_to"
            assert [t.type for t in hold.terms][-2:] == ["balance", "gait"]
        assert all(_valid(p, card, scene) for p in lib), path.name
    assert min(halves) < 0.3 <= max(halves)  # onesteplong goals are smaller than the 0.3 m default


def test_legged_route_seeds_follow_progress():
    # Task 27: a legged route that ends at its goal is followed (w_contour LEGGED_W_CONTOUR) until path_progress
    # reaches the arrive distance from the end, not on a timer; one seed tracks v_ref_frac LEGGED_VREF throughout and
    # one LEGGED_CORNER_VREF through the corners only
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    path = ROOT / "data" / "v2" / "cards" / "train" / "locomujoco__UnitreeG1_lafan1_walk1_subject5__376807921.json"
    if not path.exists():
        pytest.skip("no G1 walk1_subject5 follow_course train card")
    card = localize_card(load_json(path))
    scene = ground_truth_scene(card)
    lib = seeds.library(card.public.goal, card, scene)
    b = seeds.bind(card, scene)
    pts = np.asarray(scene.get(b.path).points)[:, :2]
    length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    routed = [p for p in lib if any(t.type == "follow_path" for st in p.stages for t in st.terms)]
    assert len(routed) >= 4
    sectioned = tracked = 0
    for p in routed:
        fol = [st for st in p.stages if any(t.type == "follow_path" for t in st.terms)]
        arr = p.stages[len(fol)]
        assert all(st.until.type == "path_progress" and st.until.args == ["base", b.path] for st in fol)
        fr = [st.until.params["s_frac"] for st in fol]
        assert fr == sorted(fr) and fr[-1] * length >= length - arr.until.params["d"] - 1e-6
        assert all(t.params["w_contour"] == seeds.LEGGED_W_CONTOUR for st in fol for t in st.terms
                   if t.type == "follow_path")
        vref = [[t.params.get("v_ref_frac") for t in st.terms if t.type == "follow_path"][0] for st in fol]
        sectioned += seeds.LEGGED_CORNER_VREF in vref and None in vref
        tracked += vref == [seeds.LEGGED_VREF]
    assert sectioned == 1 and tracked == 1
    assert all(_valid(p, card, scene) for p in lib)


def test_careful_legged_route_seed_walks_mid_band():
    # Task 27 (t27q): only a careful legged route card gets the seed whose limit(speed) walks mid careful band (g1:
    # the limit caps the joystick command, which hier.CALIB maps to 0.3 m/s of body speed)
    from spec2mpc.core import load_json
    from spec2mpc.mpc.sampling.hier import CALIB
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    from spec2mpc.oracle.style import card_style
    cards = ROOT / "data" / "v2" / "cards" / "train"
    paths = [cards / "locomujoco__Apollo_lafan1_walk2_subject3__1275194774.json",
             cards / "locomujoco__UnitreeG1_lafan1_walk1_subject5__376807921.json"]
    if not all(p.exists() for p in paths):
        pytest.skip("no careful and neutral G1 route train cards")
    for path, careful in zip(paths, (True, False)):
        card = localize_card(load_json(path))
        assert (card_style(card) == "careful") == careful and card.public.robot.name == "g1"
        scene = ground_truth_scene(card)
        lib = seeds.library(card.public.goal, card, scene)
        x = seeds._careful_speed(card.public.robot)
        mid = [p for p in lib if any(t.type == "limit" and t.params["value"] == x for st in p.stages for t in st.terms)]
        assert len(mid) == int(careful), path.name
        if careful:
            cmd, body = CALIB["g1"]["vx"]
            assert abs(float(np.interp(x * 0.97, cmd, body)) - 0.3) < 1e-6
            assert all(any(t.type == "limit" for t in st.terms) for st in mid[0].stages[:-1])
            assert _valid(mid[0], card, scene)


def test_pool_gpu_items_run_deterministic(tmp_path, monkeypatch):
    # Task 20: every GPU item runs with deterministic XLA kernels (oracle search, B=1 replay and eval); CPU items not
    monkeypatch.setattr(scholar_pool, "POOL", tmp_path / "pool")
    scholar_pool._init()
    envs = []
    monkeypatch.setattr(scholar_pool.subprocess, "Popen", lambda *a, **kw: envs.append(kw["env"]))
    for i, gpu in enumerate(("0", None)):
        item = {"id": f"d{i}", "cmd": "true", "env": {}}
        scholar_pool._start(scholar_pool.Slot(f"s{i}", gpu), tmp_path / "pool" / "running" / f"d{i}.json", item)
    assert scholar_pool.DETERMINISTIC in envs[0]["XLA_FLAGS"].split()
    assert scholar_pool.DETERMINISTIC not in envs[1].get("XLA_FLAGS", "").split()


def test_pool_remote_forwards_ls_pool(monkeypatch):
    # Task 30: LS_POOL set on the client selects the remote queue (the Gautschi pool); unset, the remote default holds
    calls = []
    monkeypatch.setattr(scholar_pool.subprocess, "run",
                        lambda args, **kw: calls.append(args) or subprocess.CompletedProcess(args, 0, "{}", ""))
    monkeypatch.setenv("LS_POOL", "/scratch/gautschi/x/pool")
    scholar_pool._remote("print(1)", "gautschi")
    monkeypatch.delenv("LS_POOL")
    scholar_pool._remote("print(1)", "scholar")
    assert calls[0][-4:] == ["env", "LS_POOL=/scratch/gautschi/x/pool", "python3", "-"]
    assert calls[1][-3:] == ["scholar", "python3", "-"]


def test_pool_claim_quarantines_unparsable(tmp_path, monkeypatch, capsys):
    # Task 28: a pending file that does not parse goes to bad/ with a log line, instead of being skipped forever
    pool = tmp_path / "pool"
    monkeypatch.setattr(scholar_pool, "POOL", pool)
    scholar_pool._init()
    (pool / "pending" / "0-0-broken.json").write_text('{"id": "broken", "gpu": false}\n  "stale": 1}\n')
    scholar_pool._write(pool / "pending" / "5-0-ok.json", {"id": "ok", "cmd": "true", "gpu": False})
    path, item = scholar_pool._claim(False)
    assert item["id"] == "ok" and path == pool / "running" / "5-0-ok.json"
    assert not (pool / "pending" / "0-0-broken.json").exists()
    assert (pool / "bad" / "0-0-broken.json").exists()
    out = capsys.readouterr().out
    assert "0-0-broken.json" in out and "Extra data" in out


def test_pool_concurrent_writes_stay_whole(tmp_path):
    # Task 28: two nodes rewriting one item file at once must not share a temp file (a shared one left a stale tail
    # behind a shorter rewrite, or vanished under the other writer's os.replace)
    target = tmp_path / "item.json"
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ROOT / "scripts" / "v2")!r})
        import scholar_pool
        from pathlib import Path
        n = int(sys.argv[1])
        for i in range(300):
            scholar_pool._write(Path({str(target)!r}), {{"id": "x", "pad": "y" * (n * 100 + i % 7)}})
    """)
    ps = [subprocess.Popen([sys.executable, "-c", code, str(n)], stderr=subprocess.PIPE, text=True) for n in range(4)]
    errs = [p.communicate(timeout=120)[1] for p in ps]
    assert all(p.returncode == 0 for p in ps), errs
    assert json.loads(target.read_text())["id"] == "x"
    assert not list(tmp_path.glob(".*tmp"))


def test_pool_only_rank0_recovers_cut_off_items(tmp_path):
    # Task 28: every node of a requeued job starts serve at the same second. A node that recovered "cut off" items
    # could move an item another node had just claimed (its file still shows the old epoch until _start rewrites
    # it), so one item ran twice. Only rank 0 recovers; the other ranks wait for its marker before claiming.
    pool = tmp_path / "pool"
    for s in ("pending", "running"):
        (pool / s).mkdir(parents=True)
    old = {"id": "old", "cmd": "true", "gpu": False, "retries": 0, "interrupts": 0,
           "history": [{"start": 0.0, "slot": "cpu0", "host": "h", "epoch": "77.3"}]}
    (pool / "running" / "5-0-old.json").write_text(json.dumps(old))
    (pool / "pending" / "5-0-new.json").write_text(json.dumps({"id": "new", "cmd": "true", "gpu": False}))
    base = dict(os.environ, LS_POOL=str(pool), SLURM_JOB_ID="77", SLURM_RESTART_COUNT="4")
    base.pop("SLURM_JOB_NAME", None)
    cmd = [sys.executable, str(ROOT / "scripts" / "v2" / "scholar_pool.py"), "serve", "--gpus", "", "--cpus", "1",
           "--idle-exit-min", "0.02", "--poll-s", "0.1", "--recover-wait-s", "1"]
    p = subprocess.run(cmd, env=dict(base, SLURM_PROCID="1"), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (pool / "running" / "5-0-old.json").exists()  # rank 1 leaves the cut-off item alone
    assert (pool / "done" / "5-0-new.json").exists()  # and still serves after the wait for rank 0 times out
    p = subprocess.run(cmd, env=dict(base, SLURM_PROCID="0"), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (pool / "done" / "5-0-old.json").exists()  # rank 0 recovered it, then ran it
    assert json.loads((pool / "done" / "5-0-old.json").read_text())["interrupts"] == 1


B1_REPLAY = textwrap.dedent("""
    import sys
    import numpy as np
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.batch import Batcher, eval_plan, run_episode
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    card = localize_card(load_json(sys.argv[1]))
    pub = card.public_view()
    prog = seeds.library(card.public.goal, card, ground_truth_scene(card))[0]
    ep = eval_plan(pub.robot)
    poses = []
    for _ in range(2):
        b = Batcher(pub.robot, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])
        tr, _, _ = run_episode(pub, prog, 3, 2.5, b, replan_every=ep["replan_every"])
        poses.append(np.asarray(tr["entity_pose/base"]))
    assert len(poses[0]) > 10 and np.array_equal(poses[0], poses[1]), np.abs(poses[0] - poses[1]).max()
""")


@pytest.mark.slow
def test_b1_replays_bit_identical():
    # Task 20: two B=1 replays of one kart program (fresh batcher each, eval planner, same seed) agree bit for bit
    # under the pool's deterministic XLA flag; with default GPU kernels they split after about 1.5 s
    paths = sorted((ROOT / "data" / "v2" / "cards" / "train").glob("lane_follow-neutral-kart-*-s0.json"))[:1]
    if not paths:
        pytest.skip("no generated kart lane_follow train card")
    env = dict(os.environ, XLA_FLAGS=scholar_pool.DETERMINISTIC)
    p = subprocess.run([sys.executable, "-c", B1_REPLAY, str(paths[0])], env=env, cwd=ROOT, capture_output=True,
                       text=True, timeout=1800)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]


def test_search_cache_key_tracks_the_card():
    # a re-search after a rubric or scene change must not reuse cached episodes of the old card
    import dataclasses
    from spec2mpc.oracle.search import card_fingerprint, localize_card
    c = _card()
    fp = card_fingerprint(c)
    assert card_fingerprint(localize_card(c)) == fp  # checkout location does not matter
    rubric = dataclasses.replace(c, test=dataclasses.replace(c.test, predicates=c.test.predicates + [{"type": "x"}]))
    scene = dataclasses.replace(c, public=dataclasses.replace(c.public, scene_seed=c.public.scene_seed + 1))
    assert len({fp, card_fingerprint(rubric), card_fingerprint(scene)}) == 3


def test_wheeled_nav_seeds_carry_clearance():
    # Task 24: a rover2d or mobile_base planner sees curbs, walls, cars and obstacles only through clearance(robot,
    # scene), so every stage of every nav seed carries one, BARN included (kart seeds get theirs from the Task 20 block)
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    root = Path(__file__).parent.parent.parent / "data" / "v2" / "cards" / "train"
    paths = [p for g in ("go_to", "lane_follow", "follow_course", "drive_lap")
             for p in sorted(root.glob(f"{g}-neutral-*.json")) if "rover2d" in p.name or "diffdrive" in p.name]
    paths += sorted(root.glob("barn__*.json"))[:1]
    if len(paths) < 5:
        pytest.skip("no generated wheeled nav train cards")
    for path in paths:
        card = localize_card(load_json(path))
        assert card.public.family in seeds.NAV_CLEAR_FAMILIES, path.name
        scene = ground_truth_scene(card)
        lib = seeds.library(card.public.goal or "", card, scene)
        assert lib, path.name
        for p in lib:
            assert _valid(p, card, scene), (path.name, p.to_text())
            for st in p.stages:
                assert any(t.type == "clearance" and t.args == ["robot", "scene"] for t in st.terms), \
                    (path.name, p.to_text())


def test_legged_seeds_carry_clearance():
    # Task 27: a legged seed on a scene with walls, rocks or obstacles carries clearance(robot, scene) in every stage
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    root = Path(__file__).parent.parent.parent / "data" / "v2" / "cards" / "train"
    paths = [p for g in ("follow_course-careful", "walk_to-neutral", "carry-careful")
             for p in sorted(root.glob(f"{g}-*.json")) if any(r in p.name for r in ("go2", "spot", "g1", "h1"))]
    if len(paths) < 4:
        pytest.skip("no generated legged train cards")
    for path in paths:
        card = localize_card(load_json(path))
        assert card.public.family in ("quadruped", "humanoid"), path.name
        scene = ground_truth_scene(card)
        lib = seeds.library(card.public.goal or "", card, scene)
        assert lib, path.name
        for p in lib:
            assert _valid(p, card, scene), (path.name, p.to_text())
            for st in p.stages:
                assert any(t.type == "clearance" and t.args == ["robot", "scene"] for t in st.terms), \
                    (path.name, p.to_text())
                assert any(t.type == "gait" for t in st.terms), (path.name, p.to_text())  # _legged ran after


def test_mobile_base_lane_seeds_pass_the_cone_on_the_right():
    # Task 32: a diffdrive lane_follow card gets lane-hold seeds that sidestep MB_BYPASS_M right of the on-lane cone
    # and pass it between waypoints MB_BYPASS_S before and past it; kart lane_follow seeds are unchanged
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import _valid, ground_truth_scene, localize_card
    root = Path(__file__).parent.parent.parent / "data" / "v2" / "cards" / "train"
    dd, kart = (sorted(root.glob(f"lane_follow-neutral-{r}-*.json"))[:1] for r in ("diffdrive", "kart"))
    if not dd or not kart:
        pytest.skip("no generated lane_follow train cards")
    card = localize_card(load_json(dd[0]))
    scene = ground_truth_scene(card)
    lib = seeds.library("lane_follow", card, scene)
    lane, cone = np.asarray(scene.get("lane_0").points)[:, :2], np.asarray(scene.get("cone_0").pose[:2])
    k = int(np.argmin(np.linalg.norm(lane - cone, axis=1)))
    tg = (lane[k + 1] - lane[k]) / np.linalg.norm(lane[k + 1] - lane[k])
    # T47: with the box footprint pad the corridor seeds also reach past the cone; they start with a pose_to
    byp = [p for p in lib if any(t.type == "pose_to" and t.args[1] == "cone_0" for st in p.stages for t in st.terms)
           and p.stages[0].terms[0].type == "follow_path"]
    assert len(byp) == len(seeds.MB_BYPASS_M)
    for p, m in zip(byp, seeds.MB_BYPASS_M):
        assert _valid(p, card, scene), p.to_text()
        hold = p.stages[0].terms[0]
        assert hold.type == "follow_path" and hold.params["w_contour"] == seeds.MB_LANE_HOLD
        for st, s in zip(p.stages[1:3], (-seeds.MB_BYPASS_S, seeds.MB_BYPASS_S)):
            o = np.array([st.terms[0].params["x_offset_m"], st.terms[0].params["y_offset_m"]])
            assert o @ np.array([-tg[1], tg[0]]) == pytest.approx(-m, abs=0.05)  # right of the travel direction
            assert o @ tg == pytest.approx(s, abs=0.05)
    card = localize_card(load_json(kart[0]))
    scene = ground_truth_scene(card)
    assert not any(t.type == "pose_to" and t.args[1] == "cone_0" for p in seeds.library("lane_follow", card, scene)
                   for st in p.stages for t in st.terms)

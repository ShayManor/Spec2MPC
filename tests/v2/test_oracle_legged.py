"""Task 16: legged robots in the batched oracle (PD rollouts, fall stop, seeds) and the planned legged hold."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import Program, Scene, Stage, TaskTest, Term

ROOT = Path(__file__).parent.parent.parent
CARDS = ROOT / "data" / "v2" / "cards" / "train"


def _robot(family: str, name: str):
    from spec2mpc.robots.v2 import load_robot
    try:
        r = load_robot(family, name, None)
        from spec2mpc.robots.v2 import build_model
        build_model(r)
    except Exception as e:  # noqa: BLE001 (menagerie missing on this machine)
        pytest.skip(f"robot {family}/{name} unavailable: {e}")
    return r


def _test(preds: list[dict]) -> TaskTest:
    return TaskTest("t", preds, [], 10.0)


def test_fall_rule_reads_not_fallen():
    from spec2mpc.oracle.batch import fall_rule
    assert fall_rule(_test([{"pred": "not_fallen", "args": ["robot"]}]), "arm") is None
    assert fall_rule(_test([]), "quadruped") == {"frac": 0.7}
    r = fall_rule(_test([{"pred": "not_fallen", "args": ["robot"], "min_height_m": 0.3, "max_tilt_rad": 0.7}]),
                  "humanoid")
    assert r == {"frac": 0.7, "min_height_m": 0.3, "max_tilt_rad": 0.7}


def test_fallen_matches_not_fallen_predicate():
    # the episode stops at the first step where the rubric's not_fallen turns false, never earlier
    from spec2mpc.oracle.batch import _fallen
    from spec2mpc.rubric.v2.predicates import not_fallen
    up, tilted = [1.0, 0, 0, 0], [np.cos(0.5), np.sin(0.5), 0, 0]  # tilted: 1.0 rad about x
    hs = [0.30, 0.28, 0.20, 0.14, 0.10]
    quats = [up, up, up, up, tilted]
    for p in ({"frac": 0.7}, {"frac": 0.7, "min_height_m": 0.25}, {"frac": 0.7, "max_tilt_rad": 0.8}):
        log = {"h": [], "base": []}
        stop = None
        for k, (h, q) in enumerate(zip(hs, quats)):
            log["h"].append(h)
            log["base"].append(np.r_[0, 0, h, q])
            if stop is None and _fallen(log, p):
                stop = k
        tr = {"robot_base_height": np.array(hs), "robot_base_pose": np.array(log["base"])}
        ok = not_fallen(tr, ["robot"], {k: v for k, v in p.items() if k != "frac"})
        assert stop == int(np.argmin(ok)), (p, stop, ok)


def test_legged_seeds_balance_and_gait():
    from spec2mpc.core import load_json
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    path = next(iter(sorted(CARDS.glob("walk_to-*-go2-*.json"))), None)
    if path is None:
        pytest.skip("no generated go2 walk_to train card")
    _robot("quadruped", "go2")
    card = localize_card(load_json(path))
    progs = seeds.library(card.public.goal, card, ground_truth_scene(card))
    assert progs
    for p in progs:
        for st in p.stages:
            types = [t.type for t in st.terms]
            assert "balance" in types and ("gait", ["trot"]) in [(t.type, t.args) for t in st.terms], types


def test_stand_targets_cover_position_servos():
    # spot and g1 drive their joints with position servos: holding still means the standing keyframe, not zero
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    for fam, name in (("quadruped", "spot"), ("humanoid", "g1")):
        mpc = SamplingMPC(_robot(fam, name))
        m = mpc.m
        assert m.nkey and np.all(mpc._pos_act)
        want = m.key_qpos[0][m.jnt_qposadr[m.actuator_trnid[:, 0]]]
        np.testing.assert_allclose(mpc._stand, want)


def test_planning_model_legged_contacts():
    # feet touch the floor (g1 names its feet by sites); self-collision skips meshes (g1's exhaust MJX memory)
    import mujoco
    from spec2mpc.mpc.sampling.solver import planning_model
    for fam, name in (("humanoid", "g1"), ("humanoid", "h1"), ("quadruped", "go2")):
        m = planning_model(_robot(fam, name))
        floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        touch = [g for g in range(m.ngeom) if g not in floor
                 and (m.geom_contype[g] & m.geom_conaffinity[floor[0]] or m.geom_conaffinity[g] & m.geom_contype[floor[0]])]
        assert touch, f"{name}: no geom touches the floor"
        on = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        assert not any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in on if g not in touch), name


def test_legged_hold_keeps_planning(monkeypatch):
    # after the last stage of a legged program the stop command keeps planning HOLD_STAGE; the status stands
    from spec2mpc.mpc.sampling import solver
    robot = _robot("quadruped", "go2")
    calls = []

    def stub(self, fns):
        def plan(qpos, qvel, t, nominal, *a):
            calls.append(self._until.term.params.get("t_s"))
            return nominal, 0.0
        return plan
    monkeypatch.setattr(solver.SamplingMPC, "_build_plan", stub)
    mpc = solver.SamplingMPC(robot)
    scene = Scene([], None, 0.0)
    mpc.set_program(Program([Stage([Term("balance", [], {})], Term("timeout", [], {"t_s": 0.0}))]), scene)
    q = mpc.m.key_qpos[0].copy()
    lo, hi = mpc.lo * float(robot.floors["max_force_frac"]), mpc.hi * float(robot.floors["max_force_frac"])
    for _ in range(3 * mpc._psub):
        u = mpc.step(q, np.zeros(mpc.m.nv), scene)
        assert np.all(np.isfinite(u)) and np.all(u >= lo - 1e-9) and np.all(u <= hi + 1e-9)
    assert mpc.status == "timeout" and mpc._holding  # the last stage ended on its timeout
    assert [t.type for t in solver.HOLD_STAGE.terms] == ["velocity_to", "balance", "gait"]
    assert calls and all(c == 1e9 for c in calls) and len(calls) == 3  # one plan per planning period


def test_batcher_legged_rollout_step():
    # legged episodes step at the plant timestep (the PD rate); plan_dt coarsens only the planning rollouts
    from spec2mpc.oracle.batch import Batcher
    robot = _robot("quadruped", "go2")
    b = Batcher(robot, plan_coarse=True, plan_dt=0.004)
    assert b.pd and b.k == 1
    assert b.m.opt.timestep == pytest.approx(0.002) and b._mp.opt.timestep == pytest.approx(0.004)


@pytest.mark.slow
def test_batched_pd_cost_matches_solver():
    # with zero sampling noise both planners score {nominal, hold}: the batched PD rollout cost equals Task 2's
    from spec2mpc.core import Entity
    from spec2mpc.mpc.sampling.solver import SamplingMPC
    from spec2mpc.oracle.batch import Batcher, OracleMPC
    robot = _robot("quadruped", "go2")
    b = Batcher(robot, plan_coarse=False)
    ref = SamplingMPC(robot, model=b.m, n_samples=8)
    orc = OracleMPC(robot, b, n_samples=8)
    scene = Scene([Entity("goal", "goal", "region", np.r_[1.0, 0.0, 0.27, 1.0, 0, 0, 0], None, None, None)], None,
                  0.0)
    prog = Program([Stage([Term("pose_to", ["base", "goal"], {}), Term("balance", [], {}),
                           Term("gait", ["trot"], {})], Term("timeout", [], {"t_s": 5.0}))])
    costs = []
    for mpc in (ref, orc):
        mpc.pd = dict(mpc.pd, noise_rad=0.0)
        mpc.set_program(prog, scene)
        q = b.m.key_qpos[0].copy()
        with b.cv:
            b.active = 1
        for _ in range(mpc._psub + 1):  # two plans: the second from a warm nominal
            mpc.step(q, np.zeros(b.m.nv), scene)
        costs.append(mpc.info["cost"])
    assert abs(costs[0] - costs[1]) <= 1e-3 * max(1.0, abs(costs[0])), costs



def test_carried_payload_is_no_obstacle():
    # Task 27: the payload on a quadruped's back counts in min_clearance and the planner's scene cloud only once it
    # lies on the floor; an obstacle always counts
    from spec2mpc.core import Entity, RobotSpec, Term
    from spec2mpc.mpc.sampling.costs import Ctx, _clearance, carried
    from spec2mpc.mpc.sampling.solver import load_cfg
    from spec2mpc.oracle.batch import min_clearance
    q0, ext = [1.0, 0.0, 0.0, 0.0], np.array([0.08, 0.06, 0.04])
    pay = lambda z: Entity("payload_0", "payload box", "object", np.r_[0.0, 0.0, z, q0], ext, None, None)
    rock = Entity("obstacle_0", "obstacle", "fixture", np.r_[1.2, 0.0, 0.2, q0], np.array([0.2, 0.2, 0.2]), None, None)
    assert list(carried("payload_0", np.array([0.4, 0.04]), ext)) == [True, False]
    assert not carried("obstacle_0", 0.4, ext).any()
    r = RobotSpec(family="quadruped", name="q", mjcf_path="x.xml", params={}, frames=["base"], actuators=[],
                  limits={}, floors={}, runtime={}, perception={})
    base = np.tile([0.0, 0.0, 0.3] + q0, (2, 1))
    tr = {"t_s": np.arange(2) * 0.02, "entity_pose/base": base, "entity_pose/obstacle_0": np.tile(rock.pose, (2, 1)),
          "entity_pose/payload_0": np.array([[0.0, 0.0, 0.4] + q0, [0.3, 0.0, 0.04] + q0])}  # carried, then dropped
    c = min_clearance(tr, r, Scene([pay(0.4), rock], None, 0.0))
    assert np.isclose(c[0], 1.0) and np.isclose(c[1], np.hypot(0.3 - 0.08, 0.3 - 0.04 - 0.04))
    assert np.all(min_clearance({k: v for k, v in tr.items() if "obstacle" not in k}, r, Scene([pay(0.4)], None,
                                                                                               0.0))[:1] == 10.0)

    p0 = np.array([0.0, 0.0, 0.3])

    def src(*ents):  # the scene cloud's box source for a stage entered with these entities perceived
        sc = Scene([Entity("base", "base", "robot_frame", np.r_[p0, q0], None, None, None), *ents], None, 0.0)
        ctx = Ctx(["base"], sc, p0[None], np.eye(3)[None], load_cfg("kart"), 0.02, [], True, 0.3)
        return _clearance(Term("clearance", ["robot", "scene"], {"margin_m": 0.1}), ctx)[1][0]
    assert src(pay(0.4), rock).skip == {"payload_0"} and src(pay(0.04), rock).skip == set()
    # payload missed by perception at stage entry, perceived on a later replan: still no slot while carried
    s = src(rock)

    def slotted(z):
        d = s.dyn(Scene([Entity("base", "base", "robot_frame", np.r_[p0, q0], None, None, None), pay(z), rock], None,
                        0.0))
        return {tuple(np.round(x, 3)) for x, on in zip(d["ext"], d["on"]) if on}
    assert slotted(0.4) == {(0.2, 0.2, 0.2)} and (0.08, 0.06, 0.04) in slotted(0.04)

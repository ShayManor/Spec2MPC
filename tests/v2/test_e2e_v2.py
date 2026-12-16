"""Task 15: end-to-end smoke on every robot type.

Slow tests (GPU box, `pytest tests/v2/test_e2e_v2.py -m slow`):
  test_e2e_family[family]: one generated go-to card -> oracle (budget 32) -> LLM-program executor through the
    orchestrator's run_command in MjSimEnv -> Task 4 score. Families data/v2/smoke.json marks dropped are skipped.
  test_e2e_vla_stub, test_e2e_benchmarks_stub[bench]: skipped when their module or simulator env is missing.
CLI (scripts/v2/smoke_all.sh runs it): the per-family go-to go/no-go in MjSimEnv on many seeds, smoke.json, figure.
  python tests/v2/test_e2e_v2.py goto FAMILY SEED [SEED ...]   one JSON per seed in data/v2/smoke/goto (resumable)
  python tests/v2/test_e2e_v2.py prewarm [FAMILY ...]          LLM-program cache for the e2e cards (needs the key)
  python tests/v2/test_e2e_v2.py summarize                     data/v2/smoke.json + data/previews/v2_smoke.png
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))  # script use: the go-to setup of the Task 2 tests
from test_sampling_mpc import FLAT, GOTO, _ent, _robot  # noqa: E402

from spec2mpc.core import Episode, Program, Scene, Stage, TaskCard, Term  # noqa: E402
from spec2mpc.mpc.sampling.env import MjSimEnv  # noqa: E402
from spec2mpc.mpc.sampling.solver import TERMINAL  # noqa: E402

ROOT = Path(__file__).parent.parent.parent
SMOKE = ROOT / "data" / "v2" / "smoke"
SMOKE_JSON = ROOT / "data" / "v2" / "smoke.json"
FIGURE = ROOT / "data" / "previews" / "v2_smoke.png"
FAMILIES = list(GOTO)
DROPPABLE = ("quadruped", "humanoid", "quadrotor")  # plan Global Constraints: only these may be dropped
KEEP_RATE = 0.7  # go-to success rate a droppable family needs to stay
FALL_FRAC = {"quadruped": 0.5, "humanoid": 0.6}  # base below this fraction of its start height = fallen
# e2e card per family: (robot, go-to-type goal); the arm's go-to is reach, the kart's is follow_course
E2E = {"arm": ("panda", "reach"), "mobile_manipulator": ("stretch", "go_to"), "mobile_base": ("diffdrive", "go_to"),
       "rover2d": ("rover2d", "go_to"), "kart": ("kart", "follow_course"), "quadruped": ("go2", "walk_to"),
       "humanoid": ("h1", "walk_to"), "quadrotor": ("skydio_x2", "fly_to")}
ORACLE_BUDGET = 32
# go-to robot per family: the Task 2 GOTO set, except tiago, whose Menagerie home keyframe (base z = -0.985) spawns
# it inside the floor of the eval plant, where it is launched upward; stretch stands in for mobile_manipulator
SMOKE_GOTO = {**GOTO, "mobile_manipulator": ("stretch", "base")}


# ---- go-to go/no-go: 1 m (arm 0.29 m) go-to in the eval plant, one seed ----

def _goto_program(family: str, frame: str) -> Program:
    # the Task 2 slow go-to program
    if family in FALL_FRAC:
        terms = [Term("pose_to", [frame, "goal"], {"w_pos": 1.0}), Term("balance", [], {}),
                 Term("gait", ["trot" if family == "quadruped" else "walk"], {})]
    else:
        terms = [Term("pose_to", [frame, "goal"], {})]
    tol = 0.02 if family == "arm" else 0.15
    return Program([Stage(terms, Term("dist_below", [frame, "goal"], {"d": tol}))])


def go_to_seed(family: str, seed: int, max_s: float = 10.0, hold_s: float = 1.0, every: int = 5) -> dict:
    """MjSimEnv (composed world, all contacts, perception noise) go-to on a flat floor. Seed: perception noise and
    MPC sampling. Ends at done, timeout, or a fall; after done the stop command runs for hold_s."""
    from spec2mpc.robots.v2 import frame_pose, frame_ref
    name, frame = SMOKE_GOTO[family]
    robot = _robot(family, name)
    env = MjSimEnv(robot, mpc_kw={"seed": seed}, seed=seed)
    start = env.reset_world(FLAT, Scene([], None, 0.0), seed).get(frame).pose[:3]
    off = np.array([0.15, 0.2, -0.15]) if family == "arm" else np.array([1.0, 0.0, 0.0])
    goal = _ent("goal", start + off, "region")
    scene = env.reset_world(FLAT, Scene([goal], None, 0.0), seed)
    env.mpc.set_program(_goto_program(family, frame), scene)
    pose = lambda f: frame_pose(env.m, env.d, *frame_ref(robot, f))  # noqa: E731
    h0 = float(pose("base")[2])
    floor = FALL_FRAC.get(family)
    t0, k, status, fell, t_done = time.perf_counter(), 0, "timeout", False, None
    ser: dict[str, list[float]] = {"t": [], "h": [], "d": [], "self_n": []}
    self_pairs: dict[str, float] = {}  # robot-robot contact pair -> first time seen, s

    def rec() -> tuple[float, float]:
        h, d = float(pose("base")[2]), float(np.linalg.norm(pose(frame)[:3] - goal.pose[:3]))
        if k % every == 0:
            n = 0
            for c in env.d.contact[:env.d.ncon]:  # self-contacts in the plant (planner/plant gap diagnosis)
                b1, b2 = int(env.m.geom_bodyid[c.geom1]), int(env.m.geom_bodyid[c.geom2])
                if b1 in env.map.bodies and b2 in env.map.bodies:
                    n += 1
                    self_pairs.setdefault("|".join(sorted((env.m.body(b1).name, env.m.body(b2).name))),
                                          round(float(env.d.time), 3))
            ser["t"].append(round(float(env.d.time), 4))
            ser["h"].append(round(h, 4))
            ser["d"].append(round(d, 4))
            ser["self_n"].append(n)
        return h, d

    min_h = h0
    while env.d.time < max_s - 1e-9:
        if k % env.perc_every == 0:
            scene = env.observe()
        u = env.mpc.step(env.qpos(), env.qvel(), scene)
        if t_done is None and env.mpc.status in TERMINAL:
            status, t_done = env.mpc.status, float(env.d.time)
            if status != "done":
                break
            max_s = min(max_s, t_done + hold_s)  # hold: the stop command keeps running
        env._apply(u)
        k += 1
        h, d = rec()
        min_h = min(min_h, h)
        if floor is not None and h < floor * h0:
            fell = True
            status = status if t_done is not None else "fell"
            break
    reached = status == "done"
    wall = time.perf_counter() - t0
    return {"family": family, "robot": name, "seed": seed, "status": status, "success": bool(reached),
            "fell": fell, "stood_hold": bool(reached and not fell), "t_done_s": t_done, "h0": h0, "min_h": min_h,
            "final_d": ser["d"][-1] if ser["d"] else None, "sim_s": float(env.d.time), "wall_s": wall,
            "wall_s_per_step": wall / max(k, 1), "floor_clips": int(getattr(env.mpc, "info", {}).get("floor_clips", 0)),
            "self_contacts": self_pairs, "series": ser}


def run_goto(family: str, seeds: list[int], out: Path = SMOKE / "goto", tag: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        p = out / f"{family}{tag}_s{s}.json"
        if p.exists():  # resumable: finished seeds are skipped
            continue
        r = go_to_seed(family, s)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(r))
        tmp.replace(p)
        print("GOTO", family, s, r["status"], "success" if r["success"] else "FAIL", f"fell={r['fell']}",
              f"t_done={r['t_done_s']} wall={r['wall_s']:.0f}s", flush=True)


# ---- summary: smoke.json and the figure ----

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    # 95% Wilson score interval of a binomial rate
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def _goto_stats(goto_dir: Path, family: str, tag: str) -> dict | None:
    rs = [json.loads(p.read_text()) for p in sorted(goto_dir.glob(f"{family}{tag}_s*.json"))]
    rs = [r for r in rs if r["robot"] == SMOKE_GOTO[family][0]]
    if not rs:
        return None
    k, n = sum(r["success"] for r in rs), len(rs)
    return {"n": n, "success": k, "rate": k / n, "ci95": list(wilson(k, n)), "fell": sum(r["fell"] for r in rs),
            "stood_hold": sum(r["stood_hold"] for r in rs), "seeds": sorted(r["seed"] for r in rs),
            "wall_s_per_step": float(np.median([r["wall_s_per_step"] for r in rs]))}


def summarize(goto_dir: Path = SMOKE / "goto", e2e_dir: Path = SMOKE / "e2e", fix_tag: str = "_fix") -> dict:
    """Per family: go-to stats (and after the one fix attempt, when its seeds exist), e2e result, verdict. A
    droppable family is kept when its go-to rate (after the fix, if one was tried) reaches KEEP_RATE and its e2e
    oracle (when run) succeeded."""
    fams: dict = {}
    for f in FAMILIES:
        g = _goto_stats(goto_dir, f, "")
        if g is None:
            continue
        fix = _goto_stats(goto_dir, f, fix_tag)
        rate = (fix or g)["rate"]
        verdict = "dropped" if f in DROPPABLE and rate < KEEP_RATE else "kept"
        e2e = json.loads((e2e_dir / f"{f}.json").read_text()) if (e2e_dir / f"{f}.json").exists() else None
        if e2e is not None and f in DROPPABLE and not e2e.get("oracle_success"):
            verdict = "dropped"
        fams[f] = {"robot": SMOKE_GOTO[f][0], "go_to": g, **({"go_to_after_fix": fix} if fix else {}),
                   "e2e": e2e, "verdict": verdict}
    return {"keep_rate": KEEP_RATE, "droppable": list(DROPPABLE), "families": fams}


def figure(summary: dict, path: Path = FIGURE) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [f for f in FAMILIES if f in summary["families"]]
    fig, ax = plt.subplots(figsize=(6.8, 3.3))

    def dot(x: float, g: dict, c: str, hollow: bool) -> None:
        err = [[max(0.0, g["rate"] - g["ci95"][0])], [max(0.0, g["ci95"][1] - g["rate"])]]  # float round-off at 0, 1
        ax.errorbar(x, g["rate"], yerr=err, fmt="o", color=c,
                    mfc="white" if hollow else c, ms=7, capsize=4, lw=1.6)
        ax.text(x, -0.12, f"{g['success']}/{g['n']}", ha="center", va="top", fontsize=7.5, color="0.35")

    for i, f in enumerate(fams):
        v = summary["families"][f]
        c = "#c0392b" if v["verdict"] == "dropped" else "#2471a3"
        if "go_to_after_fix" in v:  # hollow: before the fix, filled: after
            dot(i - 0.18, v["go_to"], c, True)
            dot(i + 0.18, v["go_to_after_fix"], c, False)
        else:
            dot(i, v["go_to"], c, False)
    ax.axhline(KEEP_RATE, color="0.6", lw=0.8, ls="--")
    ax.set_xticks(range(len(fams)), [f"{f.replace('_', chr(10))}\n({summary['families'][f]['robot']})" for f in fams],
                  fontsize=7.5)
    ax.set_ylim(-0.25, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("go-to success")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def smoke_verdict(family: str) -> str | None:
    if not SMOKE_JSON.exists():
        return None
    return json.loads(SMOKE_JSON.read_text())["families"].get(family, {}).get("verdict")


# ---- e2e: card -> oracle -> LLM-program executor through the orchestrator -> score ----

def e2e_card(family: str, n_seeds: int = 8) -> TaskCard:
    """The family's go-to card with the shortest horizon among scene seeds 0..n_seeds-1 (nominal robot)."""
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks.cards import make_card
    name, goal = E2E[family]
    robot = load_robot(family, name, None)
    cards = [make_card(goal, robot, s, "neutral", "train") for s in range(n_seeds)]
    return min(cards, key=lambda c: (c.test.horizon_s, c.public.scene_seed))


class _Fell(Exception):
    pass


class FallStopEnv(MjSimEnv):
    """MjSimEnv that ends a legged episode once the base drops below FALL_FRAC of its start height (status "fell"),
    instead of simulating a fallen robot to the card horizon. The trace up to the fall is kept and scored."""

    def reset_world(self, world_xml: str, gt: Scene, seed: int) -> Scene:
        s = super().reset_world(world_xml, gt, seed)
        self._h0 = float(s.get("base").pose[2])
        return s

    def _log_init(self) -> dict:
        self._cur = super()._log_init()
        return self._cur

    def _log(self, log: dict) -> None:
        super()._log(log)
        if log["h"][-1] < FALL_FRAC[self.robot.family] * self._h0:
            raise _Fell

    def run_program(self, program: Program, max_s: float) -> Episode:
        t0 = time.perf_counter()
        try:
            return super().run_program(program, max_s)
        except _Fell:
            info = getattr(self.mpc, "info", {})
            return Episode(self.task_id, "", [program], self._log_done(self._cur, info), "fell",
                           time.perf_counter() - t0)


def make_e2e_env(card: TaskCard, seed: int = 0) -> MjSimEnv:
    cls = FallStopEnv if card.public.family in FALL_FRAC else MjSimEnv
    return cls(card.public.robot, seed=seed)


def stable_scene(scene: Scene, nd: int = 4) -> Scene:
    # the executor's view with poses rounded to 0.1 mm, so LLM cache keys match across machines (x86, aarch64)
    r = lambda a: None if a is None else np.round(np.asarray(a, np.float64), nd)  # noqa: E731
    return Scene([dataclasses.replace(e, pose=r(e.pose), extent=r(e.extent), points=r(e.points))
                  for e in scene.entities], scene.image, round(float(scene.t_s), nd))


def _legged_terms(p: Program, family: str) -> Program:
    # the legged go-to recipe: every stage also balances and gaits (oracle seeds are written for wheeled bases)
    if family not in FALL_FRAC:
        return p
    extra = [Term("balance", [], {}), Term("gait", ["trot" if family == "quadruped" else "walk"], {})]
    return Program([Stage(list(st.terms) + extra, st.until) for st in p.stages])


def seq_oracle(card: TaskCard, budget: int, seed: int = 0) -> tuple[Program, dict, int]:
    """Families the batched oracle does not run (legged, kart): the same seed library, one MjSimEnv episode per
    program, stop at the first success scoring >= 0.9. -> (best program, its score, rollouts)."""
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.search import ground_truth_scene
    from spec2mpc.program import validate
    from spec2mpc.rubric.v2 import score
    pub, test = card.public_view(), card.test
    env = make_e2e_env(card, seed)
    obs = env.reset(pub, seed)
    progs = [_legged_terms(p, pub.family)
             for p in seeds.library(pub.goal or "", card, ground_truth_scene(card), {e.id for e in obs.entities})]
    progs = [p for p in progs if not validate(p, pub.robot, obs)][:budget]
    # path-following seeds first: on a course, a straight pose_to runs into the walls until the horizon
    progs.sort(key=lambda p: not any(t.type == "follow_path" for st in p.stages for t in st.terms))
    best: tuple[Program, dict] | None = None
    for i, p in enumerate(progs):
        env.reset(pub, seed)
        ep = env.run_program(p, test.horizon_s)
        s = {**score(test, ep.trace), "status": ep.status, "sim_s": float(ep.trace["t_s"][-1]), "wall_s": ep.wall_s}
        print("ORACLE", pub.family, i, s["success"], f"{s['score']:.3f}", ep.status, f"{s['wall_s']:.0f}s", flush=True)
        if best is None or (s["success"], s["score"]) > (best[1]["success"], best[1]["score"]):
            best = (p, s)
        if s["success"] and s["score"] >= 0.9:
            return p, s, i + 1
    assert best is not None, f"no valid seed program for {pub.task_id}"
    return best[0], best[1], len(progs)


def llm_executor():
    """LLM-program executor (Task 11). Without OPENAI_API_KEY it answers from the cache only; a miss skips."""
    from types import SimpleNamespace

    from spec2mpc.baselines.llm_program import LLMProgramExecutor
    if os.environ.get("OPENAI_API_KEY"):
        return LLMProgramExecutor()

    def miss(**kw):
        pytest.skip("LLM-program cache miss and no OPENAI_API_KEY (run `test_e2e_v2.py prewarm` with the key)")
    return LLMProgramExecutor(client=SimpleNamespace(responses=SimpleNamespace(create=miss)))


def run_e2e(family: str, out: Path = SMOKE / "e2e") -> dict:
    from spec2mpc.oracle.search import UNSUPPORTED, search
    from spec2mpc.orchestrator import run_command
    from spec2mpc.rubric.v2 import score
    t0 = time.perf_counter()
    card = e2e_card(family)
    pub, test = card.public_view(), card.test
    if family in UNSUPPORTED:
        best, bs, n = seq_oracle(card, ORACLE_BUDGET)
    else:
        from spec2mpc.mpc.sampling.solver import mjx_supported
        r = search(card, ORACLE_BUDGET, 0, 8, backend="mjx" if mjx_supported(pub.robot) else "cpu")
        best, bs, n = r.best, r.best_score, len(r.tried)
    t_oracle = time.perf_counter() - t0
    env = make_e2e_env(card)
    scene = env.reset(pub, 0)
    ep = run_command(pub.command, env, "", "llm_program", robot=pub.robot, scene=stable_scene(scene),
                     max_s=test.horizon_s, task_id=pub.task_id, executor=llm_executor())
    s = score(test, ep.trace) if ep.trace and len(ep.trace.get("t_s", [])) else None
    res = {"family": family, "task_id": pub.task_id, "command": pub.command, "horizon_s": test.horizon_s,
           "oracle_success": bool(bs["success"]), "oracle_score": float(bs["score"]), "oracle_rollouts": n,
           "oracle_status": bs.get("status"), "oracle_wall_s": t_oracle, "oracle_program": best.to_json(),
           "llm_status": ep.status, "llm_success": bool(s["success"]) if s else False,
           "llm_score": float(s["score"]) if s else 0.0, "llm_program": ep.programs[0].to_json() if ep.programs else None,
           "llm_sim_s": float(ep.trace["t_s"][-1]) if s else 0.0, "wall_s": time.perf_counter() - t0}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".{family}.tmp{os.getpid()}"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(out / f"{family}.json")
    res["_episode"], res["_score"] = ep, s
    return res


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_e2e_family(family):
    if smoke_verdict(family) == "dropped":
        pytest.skip(f"{family} dropped by the go-to go/no-go (data/v2/smoke.json)")
    res = run_e2e(family)
    ep, s = res["_episode"], res["_score"]
    assert isinstance(ep, Episode) and ep.task_id == res["task_id"] and ep.executor == "llm_program"
    assert s is None or ({"success", "score"} <= set(s) and np.isfinite(s["score"]))
    assert ep.status.startswith("executor_error") or s is not None  # a program ran and was scored
    assert res["oracle_success"], f"{family}: oracle best {res['oracle_score']:.3f} ({res['oracle_status']})"


@pytest.mark.slow
def test_e2e_vla_stub():
    try:
        from spec2mpc.baselines.vla_v2 import VLAExecutor, dataset  # Task 12
    except ImportError as e:
        pytest.skip(f"Task 12 VLAExecutor not available yet: {e}")
    from spec2mpc.orchestrator import run_command

    class RandomPolicy:  # stands in for an untrained pi0.5: fixed random weights from state to an action chunk
        def __init__(self, seed: int = 0):
            self.W = np.random.default_rng(seed).normal(0.0, 0.05, (dataset.HORIZON, dataset.ACTION_DIM,
                                                                   dataset.STATE_DIM))
            self.calls = 0

        def infer(self, obs: dict) -> dict:
            self.calls += 1
            return {"actions": np.tanh(self.W @ np.asarray(obs["observation/state"], np.float64))}  # [H, 32]

    card = e2e_card("arm")
    pub = card.public_view()
    env = make_e2e_env(card)
    scene = env.reset(pub, 0)
    rng = np.random.default_rng(0)
    q0, u0 = env.qpos(), np.asarray(env.d.ctrl[env.map.act], np.float64)
    stats = {dataset.embodiment(pub.robot): dataset.fit_stats(q0 + rng.normal(0, 0.01, (64, q0.size)),
                                                              u0 + rng.normal(0, 0.01, (64, u0.size)))}
    pol = RandomPolicy()
    ep = run_command(pub.command, env, "", "vla", robot=pub.robot, scene=scene, max_s=1.0, task_id=pub.task_id,
                     executor=VLAExecutor(pol, stats))
    assert isinstance(ep, Episode) and ep.executor == "vla" and ep.status == "done"
    assert len(ep.trace["t_s"]) > 0 and np.isfinite(ep.trace["entity_pose/ee"]).all() and pol.calls >= 1


# ---- benchmarks: one task each with the LLM-program executor behind the executor server ----

def _bench(name: str):
    if name == "humanoidbench":
        from spec2mpc.bench import humanoidbench as hb
        return hb.installed(), lambda **kw: hb.HumanoidBenchAdapter("llm_program", render=True, **kw), "walk"
    if name == "libero":
        from spec2mpc.bench import libero as lb
        return lb.installed(), lambda **kw: lb.LiberoAdapter("llm_program", img=128, **kw), "libero_spatial/0"
    try:
        import robolab  # noqa: F401  (RoboLab runs only inside its Isaac Lab container)
        ok = True
    except ImportError:
        ok = False
    from spec2mpc.bench import robolab as rl
    from spec2mpc.robots.v2 import load_robot
    return ok, lambda **kw: rl.RoboLabAdapter("llm_program", load_robot("arm", "panda", None), **kw), \
        "BananaInBowlTask"


class _GoalAsCommand:
    # orchestrator agent for the stub: the benchmark's goal text as one atomic command, then DONE
    def next(self, goal: str, image, history: list) -> str:
        from spec2mpc.orchestrator.agent import DONE
        return DONE if history else goal


@pytest.mark.slow
@pytest.mark.parametrize("bench", ["robolab", "libero", "humanoidbench"])
def test_e2e_benchmarks_stub(bench, tmp_path):
    import threading

    from werkzeug.serving import make_server

    from spec2mpc.bench.client import HoldController
    from spec2mpc.executor import create_app
    from spec2mpc.robots.v2 import robot_frames_as_entities
    ok, make, task = _bench(bench)
    if not ok:
        pytest.skip(f"{bench} env not installed on this machine")
    srv = make_server("127.0.0.1", 0, create_app({"llm_program": llm_executor()}))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def perceive(obs, robot) -> Scene:  # robot frames and the camera image (no detector in the stub)
        return Scene(robot_frames_as_entities(robot, obs.qpos), obs.rgb, obs.t_s)

    try:
        ad = make(results_dir=tmp_path, perceive=perceive, agent=_GoalAsCommand(), max_command_s=1.0,
                  make_controller=lambda r: HoldController(r, 0.02))
        out = ad.run(task, f"http://127.0.0.1:{srv.server_port}", 0)
    finally:
        srv.shutdown()
    assert set(out) == {"success", "score", "info"} and np.isfinite(out["score"])
    assert out["info"]["n_commands"] == 1
    print("BENCH", bench, json.dumps(out, default=str))


# ---- fast ----

def test_wilson_and_summary(tmp_path):
    lo, hi = wilson(20, 20)
    assert hi == 1.0 and 0.8 < lo < 0.85
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.18
    g = tmp_path / "goto"
    g.mkdir()
    for fam, ok in [("humanoid", [1, 0, 0, 1]), ("arm", [1, 1, 0, 1])]:
        for s, o in enumerate(ok):
            (g / f"{fam}_s{s}.json").write_text(json.dumps(
                {"robot": SMOKE_GOTO[fam][0], "seed": s, "success": bool(o), "fell": not o, "stood_hold": bool(o),
                 "wall_s_per_step": 0.1}))
    sm = summarize(g, tmp_path / "e2e")
    assert sm["families"]["humanoid"]["verdict"] == "dropped"  # 2/4 < 0.7 on a droppable family
    assert sm["families"]["arm"]["verdict"] == "kept" and sm["families"]["arm"]["go_to"]["success"] == 3
    for s in range(4):  # the one fix attempt: the after-fix seeds decide
        (g / f"humanoid_fix_s{s}.json").write_text(json.dumps(
            {"robot": "h1", "seed": s, "success": True, "fell": False, "stood_hold": True, "wall_s_per_step": 0.1}))
    sm = summarize(g, tmp_path / "e2e")
    assert sm["families"]["humanoid"]["verdict"] == "kept" and sm["families"]["humanoid"]["go_to"]["success"] == 2
    assert figure(sm, tmp_path / "f.png").stat().st_size > 0


def main(argv: list[str]) -> None:
    cmd = argv[0]
    if cmd == "goto":
        tag = os.environ.get("SMOKE_TAG", "")
        run_goto(argv[1], [int(s) for s in argv[2:]], tag=tag)
    elif cmd == "prewarm":
        from spec2mpc.baselines.llm_program import LLMProgramExecutor
        ex = LLMProgramExecutor()
        for f in argv[1:] or FAMILIES:
            card = e2e_card(f)
            pub = card.public_view()
            scene = make_e2e_env(card).reset(pub, 0)
            p = ex.act(pub.command, pub.robot, stable_scene(scene), None)
            print("PREWARM", f, pub.task_id, repr(pub.command), json.dumps(p.to_json())[:300], flush=True)
    elif cmd == "e2e":
        for f in argv[1:]:
            r = run_e2e(f)
            print("E2E", f, {k: v for k, v in r.items() if not k.startswith("_") and "program" not in k}, flush=True)
    elif cmd == "summarize":
        sm = summarize()
        SMOKE_JSON.write_text(json.dumps(sm, indent=1))
        print(json.dumps({f: (v["go_to"]["success"], v["go_to"]["n"], v["verdict"])
                          for f, v in sm["families"].items()}))
        print(figure(sm))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

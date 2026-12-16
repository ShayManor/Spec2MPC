"""Oracle program search: seed skeletons, LLM drafts, structure mutations, and CEM over continuous params,
scored by true closed-loop rollouts and the hidden test (the oracle is allowed to read card.test).

Episodes run as a stream on `workers` threads that share one Batcher, so the GPU plans every running episode
in one batch; a thread that finishes an episode takes the next candidate at once.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from spec2mpc.core import Program, RobotSpec, Scene, TaskCard
from spec2mpc.core.io import to_jsonable
from spec2mpc.oracle import mutate, seeds, shaping, style
from spec2mpc.oracle.batch import EVAL_PLAN_HZ, Batcher, eval_plan, fall_rule, run_episode

UNSUPPORTED = ("quadruped", "humanoid")  # legged: the Task 16 sample solves too few cards (kart runs the sampling MPC)
# planning fidelity per family (Task 8 report, success vs speed): ground robots plan with a 0.02 s (or control
# period) step; legged robots plan at the plant timestep, where their PD torque runs (Task 16)
PLAN = {"quadruped": (False, None), "humanoid": (False, None)}
PLAN_GROUND = (True, 0.02)
# Task 19: arms (Task 20: and karts) search with the eval's planner (batch.eval_plan) to the card horizon, and a
# program is accepted only if it succeeds on N_SEEDS evaluation seeds
EVAL_FAMILIES = ("arm", "mobile_manipulator", "kart")
N_SEEDS = 3
# Task 20c: the search batches many episodes, the eval runs one (eval_solver), and batch composition changes the
# plans; a winner counts as solved only if it also succeeds on every seed replayed alone (B=1). If not, the next
# best candidates that succeeded in the search are replayed, up to REPLAY_K in all
REPLAY_K = 3
# Task 15b: wheeled nav robots succeed only with zero obstacle contact steps on top of the rubric (the record filter,
# executor.sft.oracle_to_sft, applies the same rule to stored records)
NAV_FAMILIES = ("rover2d", "mobile_base")


# Task 27: not obstacles: the floor, which source scenes (no "floor" entity) log as "world", and the quadruped's
# payload_0 riding on its back (scenes.py)
NOT_OBSTACLES = ("floor", "world", "payload_0")


def obstacle_contact_steps(trace: dict) -> int:
    # trace steps where a robot geom touches a scene geom other than the floor
    return sum(any(("robot:" in a) != ("robot:" in b) and a not in NOT_OBSTACLES and b not in NOT_OBSTACLES
                   for a, b, *_ in cs)
               for cs in trace.get("contacts", []))


# C1 (2026-11-30): the release check's arm rule (scripts/v2/harness/eval2/check.py, whose names these mirror)
RELEASE_TARGET_PREDS = ("in_region", "at", "kept_on", "held", "on", "open_frac", "at_pose")
RELEASE_ARM_SUPPORTS = ("table_0", "floor")


def release_targets(trace: dict, preds: list[dict], scene: Scene) -> set[str]:
    # entities the robot may touch: every subject of a RELEASE_TARGET_PREDS predicate with its attached children,
    # and what a subject rests on at the first step (a board it starts on, like table_0)
    subj = {p["args"][0] for p in preds if p["pred"] in RELEASE_TARGET_PREDS and p["args"]}
    out = set().union(*(scene.attached(s) for s in subj)) if subj else set()
    cs = trace.get("contacts")
    for c in (cs[0] if cs is not None and len(cs) else []):
        for a, b in ((c[0], c[1]), (c[1], c[0])):
            if a.split(":")[0] in subj and not b.startswith("robot"):
                out.add(b.split(":")[0])
    return out


def arm_release(trace: dict, preds: list[dict], scene: Scene) -> tuple[dict[str, int], float]:
    # -> (contact events with entities other than the target, its attached children and the supports; min
    # clearance_m/<entity> over the entities release_clearance_exempt does not skip), as check.py computes them
    from collections import Counter
    from spec2mpc.rubric.v2.graded import release_clearance_exempt
    targets = release_targets(trace, preds, scene)
    subj = release_clearance_exempt(preds) | targets  # what the robot may touch needs no clearance
    logged = [k for k in trace if k.startswith("clearance_m/")]
    per = {k.split("/", 1)[1]: trace[k] for k in logged if k.split("/", 1)[1] not in subj}
    # every logged entity exempt: nothing left to keep clear of (min_clearance_m would count the held subject)
    clr = min(float(np.min(v)) for v in per.values()) if per else float("inf") if logged else \
        float(np.min(trace["min_clearance_m"]))
    ev, prev = Counter(), set()
    for stp in trace.get("contacts", []):
        cur = {o for c in stp for r_, o in ((c[0], c[1]), (c[1], c[0]))
               if r_.startswith("robot") and not o.startswith("robot") and o not in targets}
        for o in cur - prev:
            ev[o] += 1
        prev = cur
    return {o: n for o, n in ev.items() if o not in RELEASE_ARM_SUPPORTS}, clr


@dataclass
class OracleResult:
    best: Program
    best_score: dict
    tried: list[tuple[Program, dict]] = field(default_factory=list)
    zero_score: dict | None = None


def localize(robot: RobotSpec) -> RobotSpec:
    # cards store the generating machine's absolute MJCF path; map it onto this machine's checkouts
    from spec2mpc.robots.v2.registry import resolve_mjcf_path
    return dataclasses.replace(robot, mjcf_path=resolve_mjcf_path(robot.mjcf_path))


def localize_card(card: TaskCard) -> TaskCard:
    return dataclasses.replace(card, public=dataclasses.replace(card.public, robot=localize(card.public.robot)))


def card_fingerprint(card: TaskCard) -> str:
    # search cache keys carry it, so a re-search after a rubric or scene change misses the cache; the MJCF path
    # enters by file name only, so the same card in another checkout keeps its cache
    rob = dataclasses.replace(card.public.robot, mjcf_path=Path(card.public.robot.mjcf_path).name)
    d = to_jsonable(dataclasses.replace(card, public=dataclasses.replace(card.public, robot=rob)))
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def ground_truth_scene(card: TaskCard) -> Scene:
    from spec2mpc.mpc.sampling.env import MjSimEnv
    return MjSimEnv(card.public.robot).world_of(card.public)[1]


def start_scene(pub, seed: int, batcher: Batcher) -> Scene:
    # the perceived scene an episode with this seed starts from
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.batch import OracleMPC
    env = MjSimEnv(pub.robot, seed=seed)
    env.mpc = OracleMPC(pub.robot, batcher, seed=seed)
    return env.reset(pub, seed)


def _key(s: dict) -> tuple[float, float, float, float]:
    # fraction of evaluation seeds solved, then (Task 27: among candidates that succeed on every seed) the mean
    # style value (style.py; legged only), then the mean score, then the mean fraction of predicates true (a
    # failed episode scores 0)
    frac = s["n_success"] / s["n_seeds"] if "n_seeds" in s else (1.0 if s.get("success") else 0.0)
    sty = float(s["style"]) if s.get("success") and "style" in s else 0.0
    return (frac, sty, float(s.get("score", 0.0)), float(s.get("progress", 0.0)))


def _valid(p: Program, card: TaskCard, scene: Scene) -> bool:
    from spec2mpc.program import validate
    return not validate(p, card.public.robot, scene)


class _Proposer:
    """Candidate stream: seeds and drafts first (with param jitter to fill the first wave), then CEM around the
    elites of each structure plus structure mutations of the elites."""

    def __init__(self, card: TaskCard, scene: Scene, init: list[Program], rng: np.random.Generator, wave: int,
                 p_struct: float = 0.25, xy_std_m: float | None = None):
        self.card, self.scene, self.rng, self.wave, self.p_struct = card, scene, rng, wave, p_struct
        self.xy_std_m = xy_std_m  # Task 47: CEM std of x/y offsets (None: mutate.STD_ABS, sized for manipulation)
        # manipulation cards repoint only to task-relevant ids (seeds.relevant)
        self.allowed = seeds.relevant(card, scene) if card.public.family in seeds.ARM_LIKE else None
        self.queue = list(init)
        self.init = list(init)
        self.seen: set[str] = set()  # seeds are deduplicated when queued; marking them seen here skipped every seed
        self.done: list[tuple[Program, dict]] = []

    def _mult(self, p: Program) -> np.ndarray:
        # per-param multiplier on the CEM std: xy_std_m over STD_ABS for the x/y offsets, 1 elsewhere
        return np.array([self.xy_std_m / mutate.STD_ABS[k] if self.xy_std_m and k in ("x_offset_m", "y_offset_m")
                         else 1.0 for _, _, k in mutate.param_slots(p)])

    def _jitter(self, p: Program, scale: float) -> Program:
        x = mutate.get_params(p)
        return mutate.sample_params(p, x, scale * self._mult(p), self.rng)

    def _cem(self, p: Program) -> Program:
        # mean and per-param scale from the elites sharing p's structure
        struct = mutate.set_params(p, np.zeros(len(mutate.get_params(p)))).to_text()
        same = [q for q, _ in self._elites(len(self.done)) if
                mutate.set_params(q, np.zeros(len(mutate.get_params(q)))).to_text() == struct]
        xs = np.array([mutate.get_params(q) for q in same]) if same else mutate.get_params(p)[None]
        mean = xs[0] if len(xs) < 3 else xs.mean(0)
        n = len(self.done)
        scale = np.full(xs.shape[1], max(0.25, 1.0 / (1.0 + n / max(self.wave, 1)))) * self._mult(p)
        return mutate.sample_params(p, mean, scale, self.rng)

    def _elites(self, n: int) -> list[tuple[Program, dict]]:
        k = max(2, min(n, self.wave) // 4)
        return sorted(self.done, key=lambda r: _key(r[1]), reverse=True)[:k]

    def next(self) -> Program | None:
        for _ in range(50):
            if self.queue:
                p = self.queue.pop(0)
            elif len(self.done) < 1 and self.init:  # the first wave: jittered seeds
                p = self._jitter(self.init[int(self.rng.integers(len(self.init)))], 1.0)
            elif not self.done:
                p = self._jitter(self.init[int(self.rng.integers(len(self.init)))], 1.0) if self.init else None
            else:
                el = self._elites(len(self.done))
                base = el[int(self.rng.integers(len(el)))][0]
                if self.rng.random() < self.p_struct:
                    p = self._jitter(mutate.structure(base, self.rng, self.scene, self.card.public.robot,
                                                      self.allowed), 0.5)
                else:
                    p = self._cem(base)
            if p is None:
                return None
            t = p.to_text()
            if t in self.seen or not _valid(p, self.card, self.scene):
                self.seen.add(t)
                continue
            self.seen.add(t)
            return p
        return None


def search(card: TaskCard, budget: int, seed: int, workers: int, *, drafts: list[Program] | None = None,
           plan_coarse: bool | None = None, plan_hz: float = 50.0, plan_dt: float | None = -1.0, backend: str = "mjx",
           nthread: int | None = None, max_s: float | None = None, stall_s: float = 1.0,
           stop_score: float | None = None, patience: int | None = None, batcher: Batcher | None = None,
           n_seeds: int | None = None, min_gain: float = 1e-3, log=None, cache: str | None = None,
           gate_seeds: bool = False, shape: bool = False, xy_std_m: float | None = None,
           max_wall_s: float | None = None, release_clr_m: float | None = None,
           search_seed: int | None = None, style_gate: bool = False, release_check: bool = False) -> OracleResult:
    """Search programs for one card. budget: rollouts (episodes), not counting the zero program. Every episode
    uses the same seed (common random numbers), so candidates differ only by their program. Stops early once a
    success is found and either scores >= stop_score or `patience` (default: workers) more rollouts brought no
    better score. plan_hz: planning rate (the MPC follows its shifted nominal between plans; 0 plans every
    control step). plan_coarse, plan_dt: rollout timestep of the plans (None and -1: the family default in PLAN;
    plan_dt None: the control period, or the plant timestep without plan_coarse). backend: "mjx" (GPU) or "cpu"
    (multithreaded MuJoCo rollouts, nthread threads). max_s: cap on each episode's sim time (None: the card's
    horizon).
    EVAL_FAMILIES (Task 19): the defaults plan as eval_solver does (batch.eval_plan), episodes run to the card
    horizon (max_s ignored, as the eval does), and every candidate runs on n_seeds (default N_SEEDS) seeds
    seed, seed+1, ... (common random numbers within each seed; the rollouts count against budget). A candidate
    succeeds only if it succeeds on every seed; score is the mean over seeds; "fallback" marks n_seeds - 1 of
    n_seeds. The search stops only once the best candidate succeeds on every seed and `patience` more candidates
    did not raise its score by min_gain (stop_score, default off here, also stops it).
    cache: JSONL file of finished episodes; a restarted search reads its earlier episodes from it (mid-card resume).
    Task 47: gate_seeds runs seed `seed` first and the other seeds only if it succeeds (a candidate must pass every
    seed, so a failed first seed settles it; a candidate is charged the seeds it ran). shape ranks failed
    candidates by shaping.progress (distance to each false predicate) instead of the fraction of true predicates.
    xy_std_m: CEM std of x/y offsets (_Proposer). max_wall_s: no new candidate starts after this wall time.
    release_clr_m: an episode succeeds only with no obstacle contact and logged min clearance >= this (the
    release rule's floor plus a margin; None: off).
    Task 52: search_seed seeds the candidate stream only (None: seed), so a re-search can explore new candidates
    while its episodes keep the release-rule seeds seed, seed+1, ...
    Task 54: style_gate makes a rubric pass that moves against the command's style unsolved (style.gate).
    C1 (2026-11-30): release_check makes a rubric pass unsolved unless it also passes the release check's arm rule
    (arm_release: no non-target contact, min non-exempt clearance >= the family floor)."""
    from spec2mpc.rubric.v2 import score
    card = localize_card(card)
    if card.public.family in UNSUPPORTED:
        raise NotImplementedError(f"oracle does not run family {card.public.family!r} yet")
    pub, test = card.public_view(), card.test
    sty = style.card_style(card) if pub.family in style.STYLE_FAMILIES else None
    gst = style.gate_style(card) if style_gate else None
    scene = ground_truth_scene(card)
    rng = np.random.default_rng(seed if search_seed is None else search_seed)
    robust = pub.family in EVAL_FAMILIES
    ep = eval_plan(pub.robot) if robust else None
    dc, dd = (ep["plan_coarse"], ep["plan_dt"]) if robust else PLAN.get(pub.family, PLAN_GROUND)
    plan_coarse = dc if plan_coarse is None else plan_coarse
    plan_dt = dd if plan_dt is not None and plan_dt < 0 else plan_dt
    if robust and backend == "mjx":
        backend = ep["backend"]  # CPU where MJX cannot run the robot, as eval_solver
    batcher = batcher or Batcher(pub.robot, plan_coarse=plan_coarse, plan_dt=plan_dt, backend=backend,
                                 nthread=nthread)
    rate = float(pub.robot.runtime.get("control_rate_hz", 50.0))
    replan_every = max(1, round(rate / plan_hz)) if plan_hz else 1
    if robust and plan_hz == EVAL_PLAN_HZ:
        replan_every = ep["replan_every"]
    n_seeds = (N_SEEDS if robust else 1) if n_seeds is None else n_seeds
    stop_score = (float("inf") if robust else 0.9) if stop_score is None else stop_score
    # programs may point only at what perception reports at the start (set_program validates against it)
    obs = start_scene(pub, seed, batcher)
    init = [p for p in seeds.library(pub.goal or "", card, scene, {e.id for e in obs.entities}) + list(drafts or [])
            if _valid(p, card, obs)]
    horizon = min(test.horizon_s, max_s) if max_s and not robust else test.horizon_s
    fall = fall_rule(test, pub.family)
    workers = max(1, min(workers, budget // (1 if gate_seeds else n_seeds)))
    prop = _Proposer(card, obs, init, rng, workers, xy_std_m=xy_std_m)
    shape_m = 0.1 if pub.family in seeds.ARM_LIKE else 1.0  # shaping length scale: manipulation vs ground
    patience = workers if patience is None else patience
    step = 1 if gate_seeds else n_seeds  # rollouts reserved per candidate
    lock = threading.Lock()
    state = {"used": 0, "best": None, "best_at": 0, "stop": False, "t0": time.perf_counter()}
    tried: list[tuple[Program, dict]] = []

    fp = card_fingerprint(card)
    cached, cache_lock = {}, threading.Lock()
    if cache and Path(cache).exists():
        for line in Path(cache).read_text().splitlines():
            try:
                k, r = json.loads(line)
            except ValueError:  # a line cut short by a kill
                continue
            cached[k] = r

    def evaluate_one(p: Program, sd: int, b: Batcher | None = None) -> dict:
        key = f"{fp}|{sd}|{'alone' if b else 'batch'}|{p.to_text()}"
        if key in cached and not (sty and cached[key]["success"] and "style" not in cached[key]):
            return cached[key]  # Task 27: a success cached before the style rank runs again for its style value
        r = _evaluate_one(p, sd, b)
        if cache and r["status"] != "error":
            with cache_lock, open(cache, "a") as fh:
                fh.write(json.dumps([key, r]) + "\n")
        return r

    def _evaluate_one(p: Program, sd: int, b: Batcher | None = None) -> dict:
        t0, hits, clr = time.perf_counter(), 0, float("inf")
        try:
            trace, status, sim_s = run_episode(pub, p, sd, horizon, b or batcher, replan_every=replan_every,
                                               stall_s=stall_s, fall=fall)
            s = score(test, trace)
            hits = obstacle_contact_steps(trace)
            if "min_clearance_m" in trace:
                clr = float(np.min(np.asarray(trace["min_clearance_m"], np.float64), initial=np.inf))
            if sty and s["success"]:
                s["style"] = style.style_value(sty, trace, test, pub.family)
        except Exception as e:  # noqa: BLE001 (a broken candidate scores zero; the search goes on)
            s, status, sim_s = {"success": False, "score": 0.0, "error": repr(e)[:300]}, "error", 0.0
        ok = bool(s["success"]) and not (hits and pub.family in NAV_FAMILIES)
        if release_clr_m is not None and ok and (hits or clr < release_clr_m):
            # a rubric pass that breaks the release rule: unsolved, ranked by its clearance (more is closer)
            ok, s = False, {**s, "score": 0.0 if hits else 0.5 * float(s["score"]) * max(clr, 0.0) / release_clr_m}
        pf = 1.0  # release_check: progress factor of a rubric pass that breaks the rule (fewer contacts rank higher)
        if release_check and ok:
            bad, rclr = arm_release(trace, test.predicates, scene)
            floor = float(pub.robot.floors["min_clearance_m"])
            if bad or rclr < floor:
                pf = 0.5 / (1.0 + sum(bad.values()))
                ok, s = False, {**s, "score": 0.0 if bad else 0.5 * float(s["score"]) * max(rclr, 0.0) / floor}
        if gst and ok and not style.gate(gst, s, trace, p, test, pub.family, clr):
            ok, s = False, {**s, "score": 0.5 * float(s["score"])}  # T54: unsolved, ranked by its score
        prog = shaping.progress(test, trace, s, shape_m) if shape and "error" not in s else s.get("progress", 0.0)
        prog *= pf
        return {"success": ok, "score": float(s["score"]), "progress": float(prog),
                "status": status, "sim_s": sim_s, "obstacle_contacts": hits,
                **({"min_clearance_m": clr} if release_clr_m is not None else {}),
                "wall_s": time.perf_counter() - t0, **({"error": s["error"]} if "error" in s else {}),
                **({"style": s["style"]} if "style" in s else {}),
                "per_predicate": {k: bool(v) for k, v in s.get("per_predicate", {}).items()}}

    def evaluate(p: Program) -> dict:
        if n_seeds == 1:
            return evaluate_one(p, seed)
        # the seeds run as concurrent episodes in the shared lockstep batch (gate_seeds: the first one alone)
        t0, rs = time.perf_counter(), [None] * n_seeds
        if gate_seeds:
            rs[0] = evaluate_one(p, seed)
            if not rs[0]["success"]:
                r = rs[0]
                return {**r, "wall_s": time.perf_counter() - t0, "n_success": 0, "n_seeds": n_seeds,
                        "fallback": False, "rollouts": 1,
                        "per_seed": [{"seed": seed, **{q: r[q] for q in ("success", "score", "status", "sim_s")}}]}
        th = [threading.Thread(target=lambda k: rs.__setitem__(k, evaluate_one(p, seed + k)), args=(k,))
              for k in range(1 if gate_seeds else 0, n_seeds)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        n_ok = sum(r["success"] for r in rs)
        bad = next((r for r in rs if not r["success"]), rs[0])
        return {"success": n_ok == n_seeds, "score": float(np.mean([r["score"] for r in rs])),
                "progress": float(np.mean([r["progress"] for r in rs])),
                "status": bad["status"], "sim_s": sum(r["sim_s"] for r in rs), "wall_s": time.perf_counter() - t0,
                "obstacle_contacts": sum(r.get("obstacle_contacts", 0) for r in rs),
                **({"error": bad["error"]} if "error" in bad else {}),
                **({"style": float(np.mean([r["style"] for r in rs]))} if all("style" in r for r in rs) else {}),
                "per_predicate": {k: all(r["per_predicate"].get(k, False) for r in rs)
                                  for k in rs[0]["per_predicate"]},
                "n_success": n_ok, "n_seeds": n_seeds, "fallback": n_seeds > 1 and n_ok == n_seeds - 1,
                "per_seed": [{"seed": seed + k, **{q: r[q] for q in ("success", "score", "status", "sim_s")}}
                             for k, r in enumerate(rs)]}

    def take() -> Program | None:
        with lock:
            if state["stop"] or state["used"] + step > budget or \
                    (max_wall_s and time.perf_counter() - state["t0"] > max_wall_s):
                return None
            p = prop.next()
            if p is not None:
                state["used"] += step
            return p

    def worker() -> None:
        while (p := take()) is not None:
            r = evaluate(p)
            with lock:
                state["used"] += r.get("rollouts", n_seeds) - step  # gate_seeds: charge the seeds that ran
                tried.append((p, r))
                prop.done.append((p, r))
                if state["best"] is None or _key(r) > _key(state["best"][1]):
                    # patience counts from the last gain of at least min_gain (or of one more solved seed)
                    if state["best"] is None or _key(r)[0] > _key(state["best"][1])[0] or \
                            r["score"] - state["best"][1]["score"] >= min_gain or \
                            (r["success"] and _key(r)[1] - _key(state["best"][1])[1] >= min_gain):
                        state["best_at"] = len(tried)
                    state["best"] = (p, r)
                b = state["best"][1]
                if b["success"] and (b["score"] >= stop_score or len(tried) - state["best_at"] >= patience):
                    state["stop"] = True
                if log:
                    log(f"{pub.task_id} {len(tried)}/{budget} success={r['success']} score={r['score']:.3f} "
                        f"status={r['status']} sim={r['sim_s']:.1f}s wall={r['wall_s']:.0f}s best={_key(b)}"
                        + (f" seeds={r['n_success']}/{n_seeds}" if n_seeds > 1 else ""))

    def zero_worker(out: dict) -> None:
        out["s"] = evaluate_one(seeds.zero_program(horizon), seed)

    zero: dict = {}
    threads = [threading.Thread(target=zero_worker, args=(zero,))] + \
        [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if state["best"] is None:
        zp = seeds.zero_program(test.horizon_s)
        return OracleResult(zp, zero.get("s", {"success": False, "score": 0.0}), tried, zero.get("s"))
    best = state["best"]
    if robust and best[1]["success"]:
        # each replay episode plans in its own Batcher with eval_solver's settings
        best = _eval_replay(best, tried, lambda p, sd: evaluate_one(p, sd, Batcher(
            pub.robot, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])),
            seed, n_seeds, log, pub.task_id)
    return OracleResult(best[0], best[1], tried, zero.get("s"))


def _eval_replay(best: tuple[Program, dict], tried: list[tuple[Program, dict]], run_alone, seed: int,
                 n_seeds: int, log, task_id: str) -> tuple[Program, dict]:
    # REPLAY_K: the best candidates that succeeded in the search, in _key order, each replayed on seeds seed ...
    # seed + n_seeds - 1, every episode alone in a fresh Batcher; the first to succeed on every seed wins. None:
    # the search's best, marked unsolved (search_success keeps the search verdict). eval_replay holds the replays
    cands = sorted([pr for pr in tried if pr[1]["success"]], key=lambda pr: _key(pr[1]), reverse=True)[:REPLAY_K]
    info: list[dict] = []
    for rank, (p, r) in enumerate(cands):
        t0, rs = time.perf_counter(), [None] * n_seeds
        th = [threading.Thread(target=lambda k: rs.__setitem__(k, run_alone(p, seed + k)), args=(k,))
              for k in range(n_seeds)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        ok = all(x["success"] for x in rs)
        info.append({"rank": rank, "ok": ok, "search_score": r["score"], "wall_s": time.perf_counter() - t0,
                     "program": p.to_text(),  # Task 27: run_oracle.py distinct skips programs that failed here
                     "per_seed": [{"seed": seed + k, "success": x["success"], "score": x["score"],
                                   "status": x["status"], "sim_s": x["sim_s"],
                                   "failed": sorted(q for q, v in x["per_predicate"].items() if not v)}
                                  for k, x in enumerate(rs)]})
        if log:
            log(f"{task_id} eval replay rank {rank}: {sum(x['success'] for x in rs)}/{n_seeds} "
                f"scores={[round(x['score'], 3) for x in rs]}")
        if ok:
            return p, {**r, "eval_replay": info}
    return best[0], {**best[1], "success": False, "search_success": True, "eval_replay": info}

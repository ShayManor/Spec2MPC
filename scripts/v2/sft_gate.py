"""Phase 2 SFT gate: zero-shot Qwen3.8-27B on R0 train cards, scored in sim by the hidden test.

Steps (each resumable, outputs under data/v2/sft_gate/):
  prompts  pick cards stratified by family and goal, build each card's initial perceived scene (public view only)
           -> prompts.jsonl {task_id, family, source, goal, command, robot, scene, seed}
  (generate on Modal: scripts/v2/sft_gate_modal.py -> programs.jsonl)
  score    replay cached programs through the eval harness (run_suite, orchestrator run_command, true sim,
           true test) -> eval/<shard>/qwen27b_zeroshot_train.parquet
  report   merge shards -> summary.json and data/previews/v2_sft_gate.png

Usage: python scripts/v2/sft_gate.py prompts --per-family 40
       python scripts/v2/sft_gate.py score --shard 0 --n-shards 8
       python scripts/v2/sft_gate.py report
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spec2mpc.core import Entity, ExecutorError, Program, Scene, from_jsonable, to_jsonable

ROOT = Path(__file__).resolve().parent.parent.parent
CARDS = ROOT / "data" / "v2" / "cards" / "train"
OUT = ROOT / "data" / "v2" / "sft_gate"
FAMILIES = ("arm", "mobile_manipulator", "mobile_base", "rover2d", "kart", "quadrotor")
SKIP_SOURCES = ("robocasa", "metaworld", "robosuite")  # no MjSimEnv for these yet
EXECUTOR = "qwen27b_zeroshot"
GATE = 0.2
# robots whose planning model MJX cannot load (put_model): stretch (empty mesh hull graph), sawyer (cylinder-box
# collision pair); their cards are generated and reported but not scored
NO_MJX = ("stretch", "sawyer")


def remap_robot(robot):
    # cards carry absolute mjcf paths from the machine that generated them; point them at this machine's copies
    p = robot.mjcf_path
    men = os.environ.get("MENAGERIE_PATH")
    if men and "/mujoco_menagerie/" in p:
        p = str(Path(men) / p.split("/mujoco_menagerie/", 1)[1])
    elif "/spec2mpc/robots/v2/models/" in p:
        p = str(ROOT / "spec2mpc" / "robots" / "v2" / "models" / p.split("/spec2mpc/robots/v2/models/", 1)[1])
    return dataclasses.replace(robot, mjcf_path=p)


def scene_sha(scene) -> str:
    return hashlib.sha1(json.dumps(to_jsonable(scene), sort_keys=True).encode()).hexdigest()[:12]


def select(per_family: int, seed: int = 0) -> list[tuple[dict, str, str]]:
    # (public dict, source, split) per picked card; reads only the public part of each card file
    by_fam: dict[str, dict[tuple[str, str], list]] = defaultdict(lambda: defaultdict(list))
    for f in sorted(CARDS.glob("*.json")):
        d = json.loads(f.read_text())
        pub = d["public"]
        if pub["family"] in FAMILIES and d["source"] not in SKIP_SOURCES:
            by_fam[pub["family"]][(d["source"], pub["goal"] or "")].append((pub, d["source"], d["split"]))
    rng = random.Random(seed)
    out = []
    for fam in FAMILIES:
        groups = [g for _, g in sorted(by_fam[fam].items())]
        for g in groups:
            rng.shuffle(g)
        k = 0
        while groups and k < per_family:  # round-robin over (source, goal) groups
            for g in list(groups):
                if k >= per_family:
                    break
                if not g:
                    groups.remove(g)
                    continue
                out.append(g.pop())
                k += 1
    return out


def initial_scene(pub, seed: int = 0):
    # the scene run_suite's env.reset(pub, seed) returns, without building the MPC (no JAX compile)
    from spec2mpc.mpc.sampling.env import make_env

    env = make_env(pub)
    env.mpc = SimpleNamespace(dt=0.02)  # only sets substeps and perception rate; the t=0 scene does not depend on it
    return env.reset(pub, seed)


def cmd_prompts(a: argparse.Namespace) -> None:
    out = OUT / "prompts.jsonl"
    done = {json.loads(l)["task_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    out.parent.mkdir(parents=True, exist_ok=True)
    picked = select(a.per_family, a.seed)
    print(f"picked {len(picked)} cards")
    with out.open("a") as fo:
        for pub_d, source, split in picked:
            pub = from_jsonable(pub_d)
            if pub.task_id in done:
                continue
            pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
            try:
                scene = initial_scene(pub, 0)
            except Exception as e:  # noqa: BLE001  a card whose world fails to build is logged and skipped
                print(f"skip {pub.task_id}: {type(e).__name__}: {e}")
                continue
            fo.write(json.dumps({"task_id": pub.task_id, "family": pub.family, "source": source, "goal": pub.goal,
                                 "command": pub.command, "robot": to_jsonable(pub.robot),
                                 "scene": to_jsonable(scene), "seed": 0, "scene_sha": scene_sha(scene)}) + "\n")
            fo.flush()
            print(pub.family, pub.task_id, len(scene.entities))


class Replay:
    """Executor that returns the cached zero-shot program of one task, or ExecutorError if it was invalid."""

    name = EXECUTOR

    def __init__(self, rec: dict | None):
        self.rec = rec

    def act(self, command, robot, scene, feedback) -> Program:
        if self.rec is None or self.rec.get("program") is None:
            raise ExecutorError("invalid_program", (self.rec or {}).get("error", "missing"))
        return Program.from_json(self.rec["program"])


def cmd_score(a: argparse.Namespace) -> None:
    from spec2mpc.core import load_json
    from spec2mpc.eval.v2 import run_suite
    from spec2mpc.mpc.sampling.env import make_env
    from spec2mpc.orchestrator import run_command

    progs = {r["task_id"]: r for r in map(json.loads, Path(a.programs).read_text().splitlines()) if r}
    pr = [json.loads(l) for l in (OUT / "prompts.jsonl").read_text().splitlines() if l.strip()]
    shas = {r["task_id"]: r["scene_sha"] for r in pr}
    robot_of = {r["task_id"]: r["robot"]["name"] for r in pr}
    ids = sorted(progs)
    if a.only_valid:
        ids = [i for i in ids if progs[i].get("program") is not None]
    ids = [i for i in ids if robot_of.get(i) not in NO_MJX]
    ids = (a.ids.split(",") if a.ids else ids)[a.shard::a.n_shards][: a.limit]
    cards = []
    for i in ids:
        c = load_json(CARDS / f"{i.replace('/', '__')}.json")
        pub = dataclasses.replace(c.public, robot=remap_robot(c.public.robot))
        cards.append(dataclasses.replace(c, public=pub))
    mism = Path(a.root) / f"shard{a.shard}" / "scene_mismatch.jsonl"
    mism.parent.mkdir(parents=True, exist_ok=True)

    def rc(command, env, url, name, *, task_id, scene, **kw):
        if scene_sha(scene) != shas.get(task_id):  # the program was written for a different initial scene
            with mism.open("a") as f:
                f.write(json.dumps({"task_id": task_id, "want": shas.get(task_id), "got": scene_sha(scene)}) + "\n")
        step, n, t0 = env.mpc.step, [0], time.perf_counter()

        def timed(*args, **kws):  # progress and wall per control step, to the shard log
            n[0] += 1
            if n[0] % 250 == 0:
                print(f"{task_id} steps={n[0]} wall={time.perf_counter() - t0:.0f}s "
                      f"s_per_step={(time.perf_counter() - t0) / n[0]:.3f}", flush=True)
            return step(*args, **kws)

        env.mpc.step = timed
        ep = run_command(command, env, url, name, task_id=task_id, scene=scene, executor=Replay(progs.get(task_id)),
                         **kw)
        with (Path(a.root) / f"shard{a.shard}" / "steps.jsonl").open("a") as f:
            f.write(json.dumps({"task_id": task_id, "steps": n[0], "wall_s": time.perf_counter() - t0,
                                "status": ep.status}) + "\n")
        print(f"{task_id} done steps={n[0]} wall={time.perf_counter() - t0:.0f}s status={ep.status}", flush=True)
        return ep

    out = run_suite("train", EXECUTOR, "", workers=1, cards=cards, make_env=make_env, run_command=rc,
                    root=Path(a.root), round_name=f"shard{a.shard}")
    print(out)


def tolerant_scene_clearance() -> None:
    """Diagnostic variant of the sim, never the headline number: clearance(.., scene) keeps the obstacle boxes it
    saw at stage entry at their last perceived pose when perception drops one (FOV, range, track hold), instead of
    counting them as referenced entities whose loss stops the episode with invalid_reference. Entities a program
    names directly stay strict."""
    from spec2mpc.mpc.sampling import costs, solver

    class _SceneBoxes(costs._Boxes):
        def __init__(self, ids: list[str]):
            super().__init__(ids)
            self.all, self.last = ids, {}

        def dyn(self, scene: Scene) -> dict:
            if not self.all:
                return super().dyn(scene)
            seen = {e.id: e for e in scene.entities}
            self.last.update({i: seen[i] for i in self.all if i in seen})
            es = [self.last[i] for i in self.all if i in self.last]
            if len(es) < len(self.all):  # never seen at all: keep the box count fixed with a far-away box
                far = Entity("far", "far", "fixture", np.r_[1e3, 1e3, 1e3, 1.0, 0, 0, 0], np.zeros(3), None, None)
                es += [far] * (len(self.all) - len(es))
            return {"pos": np.stack([e.pose[:3] for e in es]).astype(np.float64),
                    "mat": np.stack([costs.quat_to_mat(e.pose[3:]) for e in es]),
                    "ext": np.stack([np.zeros(3) if e.extent is None else e.extent for e in es]).astype(np.float64)}

    strict = costs._clearance

    def clearance(t, c):
        fn, srcs = strict(t, c)
        return (fn, [_SceneBoxes(srcs[0].ids)]) if t.args[1] == "scene" else (fn, srcs)

    def referenced_ids(self, scene: Scene) -> list[str]:  # as SamplingMPC._referenced_ids, minus scene boxes
        ids = [i for srcs in self._srcs for s in srcs if not isinstance(s, _SceneBoxes) for i in costs.entity_ids(s)]
        return ids + self._until.entity_ids(scene)

    costs._clearance = clearance
    costs.BUILDERS["clearance"] = clearance
    solver.SamplingMPC._referenced_ids = referenced_ids


def cmd_score_batched(a: argparse.Namespace) -> None:
    """Same episodes as `score`, with the oracle's lockstep Batcher (spec2mpc.oracle.batch) in its exact setting
    (plan every control step, planning timestep and model as SamplingMPC): the planning rollouts of every card
    that shares a robot instance run as one batch. Ends an episode early only when the world is still for good
    (run_episode's stall rule). Rows append to <root>/<name>.partial.jsonl; a rerun skips finished task ids."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from spec2mpc.core import load_json
    from spec2mpc.oracle.batch import Batcher, run_episode
    from spec2mpc.rubric.v2 import score

    if a.tolerant_scene:
        tolerant_scene_clearance()
    progs = {r["task_id"]: r for r in map(json.loads, Path(a.programs).read_text().splitlines()) if r}
    pr = {r["task_id"]: r for r in map(json.loads, (OUT / "prompts.jsonl").read_text().splitlines()) if r}
    out = Path(a.root) / f"{a.name}.partial.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows0 = []
    for f in [out] + [Path(a.root) / f"{n}.partial.jsonl" for n in filter(None, a.also_done.split(","))]:
        rows0 += [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    done = {r["task_id"] for r in rows0 if r["status"] != "error"}  # crashed episodes run again
    fams = a.families.split(",")
    ids = [i for i in sorted(progs) if progs[i].get("program") is not None and pr[i]["family"] in fams
           and pr[i]["robot"]["name"] not in NO_MJX][a.shard::a.n_shards]  # stable shard split
    ids = [i for i in ids if i not in done][: a.max]
    groups: dict[str, list] = defaultdict(list)
    for i in ids:
        c = load_json(CARDS / f"{i.replace('/', '__')}.json")
        c = dataclasses.replace(c, public=dataclasses.replace(c.public, robot=remap_robot(c.public.robot)))
        groups[json.dumps(to_jsonable(c.public.robot), sort_keys=True)].append(c)
    print(f"{len(ids)} episodes in {len(groups)} robot groups ({len(done)} done before)", flush=True)
    lock = threading.Lock()

    def run_group(cards: list) -> None:
        batcher = Batcher(cards[0].public.robot, plan_coarse=False, plan_dt=None, backend=a.backend)
        with batcher.cv:
            batcher.active += len(cards)

        def one(c) -> None:
            t0 = time.perf_counter()
            pub = c.public
            try:
                trace, status, sim_s = run_episode(pub, Program.from_json(progs[pub.task_id]["program"]), 0,
                                                   c.test.horizon_s, batcher, registered=True)
                sc = score(c.test, trace)
                row = {"success": bool(sc["success"]), "score": float(sc["score"])}
            except Exception as e:  # noqa: BLE001  a crashed episode is a failure with its error kept
                status, sim_s, row = "error", 0.0, {"success": False, "score": 0.0, "error": repr(e)[:300]}
            row = {"task_id": pub.task_id, "executor": EXECUTOR, "seed": 0, "family": pub.family,
                   "goal": pub.goal or "", **row, "status": status, "sim_s": sim_s,
                   "wall_s": time.perf_counter() - t0, "scorer": f"oracle_batch_{a.backend}" + ("+tolerant_scene" if a.tolerant_scene else "")}
            with lock, out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

        with ThreadPoolExecutor(len(cards)) as ex:
            list(ex.map(one, cards))
        print(f"group done: {len(cards)} episodes, batcher stats {batcher.stats}", flush=True)

    with ThreadPoolExecutor(max(1, a.group_workers)) as ex:
        list(ex.map(run_group, sorted(groups.values(), key=len, reverse=True)))


def gate_summary(rows: list[dict], progs: list[dict]) -> dict:
    # rows: scored episodes of one sim variant; progs: the gate set (invalid programs count as failures)
    from spec2mpc.eval.v2 import pooled

    scored = {r["task_id"] for r in rows}
    rows = rows + [{"task_id": p["task_id"], "family": p["family"], "success": False, "score": 0.0,
                    "status": "executor_error:invalid_program", "wall_s": 0.0}
                   for p in progs if p["program"] is None and p["task_id"] not in scored]
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    per = {}
    for f in [f for f in FAMILIES if f in by]:
        st: dict[str, int] = defaultdict(int)
        for r in by[f]:
            st[r["status"]] += 1
        per[f] = {**pooled(by[f]), "status_counts": dict(st),
                  "valid_rate": sum(p["program"] is not None for p in progs if p["family"] == f)
                  / max(1, sum(p["family"] == f for p in progs))}
    allp = pooled(rows)
    st = defaultdict(int)
    for r in rows:
        st[r["status"]] += 1
    return {"n_tasks": len(rows), "success_rate": allp["success_rate"],
            "success_ci95": [allp["success_rate_lo"], allp["success_rate_hi"]], "mean_score": allp["score"],
            "per_family": per, "status_counts": dict(st), "sim_wall_s": sum(r.get("wall_s", 0.0) for r in rows),
            "unscored_valid": sorted(p["task_id"] for p in progs if p["program"] is not None
                                     and p["task_id"] not in scored)}


def cmd_report(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    progs_all = [json.loads(l) for l in Path(a.programs).read_text().splitlines() if l.strip()]
    robot_of = {r["task_id"]: r["robot"]["name"] for r in map(json.loads, (OUT / "prompts.jsonl").read_text().splitlines())}
    no_mjx = [p for p in progs_all if robot_of[p["task_id"]] in NO_MJX]
    raw = []
    for p in sorted(Path(a.eval_dir).glob("**/*.partial.jsonl")):
        raw += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    raw = [r for r in raw if robot_of[r["task_id"]] not in NO_MJX and r["status"] != "error"]
    tol = lambda r: "tolerant" in r.get("scorer", "")  # noqa: E731
    # kart runs the v1 MPCC, which never reads clearance(.., scene): its episodes serve both variants
    variants = {"as_is": [r for r in raw if not tol(r)],
                "tolerant_scene": [r for r in raw if tol(r) or r["family"] == "kart"]}
    out = {}
    for v, rs in variants.items():
        rs = list({r["task_id"]: r for r in rs}.values())
        scored_ids = {r["task_id"] for r in rs}
        # the gate set of a variant: sim-runnable cards with an invalid program or a scored episode
        progs = [p for p in progs_all if robot_of[p["task_id"]] not in NO_MJX
                 and (p["program"] is None or p["task_id"] in scored_ids)]
        out[v] = gate_summary(rs, progs)
    head = out["as_is"]
    summary = {"model": progs_all[0]["model"], "revision": progs_all[0]["revision"], "n_programs": len(progs_all),
               "validity_rate_all": sum(p["valid"] for p in progs_all) / len(progs_all),
               "retried": sum(p["attempts"] > 1 for p in progs_all), "gate": GATE,
               "decision": "skip_sft_go_grpo" if head["success_rate"] >= GATE else "run_sft_first",
               "no_mjx": {"robots": list(NO_MJX), "n": len(no_mjx), "valid": sum(p["valid"] for p in no_mjx)},
               "not_scored": {v: sorted(p["task_id"] for p in progs_all if p["program"] is not None
                                        and robot_of[p["task_id"]] not in NO_MJX
                                        and p["task_id"] not in {r["task_id"] for r in rs})
                              for v, rs in variants.items()},
               **out}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in variants and k != "not_scored"}, indent=1))
    print("not scored:", {v: len(ids) for v, ids in summary["not_scored"].items()})
    for v in variants:
        o = out[v]
        print(v, f"n={o['n_tasks']} success={o['success_rate']:.3f} ci={o['success_ci95']} "
                 f"unscored_valid={len(o['unscored_valid'])}", dict(o["status_counts"]))
        for f, d in o["per_family"].items():
            print("  ", f, d["n_tasks"], round(d["success_rate"], 3), round(d["score"], 3), d["status_counts"])

    fams = [f for f in FAMILIES if f in head["per_family"]] + ["pooled"]
    colors = {"as_is": "#4C72B0", "tolerant_scene": "#DD8452"}
    labels = {"as_is": "sim as is", "tolerant_scene": "scene clearance tolerant of perception drops (diagnostic)"}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x, wd = np.arange(len(fams)), 0.38
    for k, v in enumerate(variants):
        o = out[v]
        get = lambda f: o if f == "pooled" else o["per_family"].get(f)  # noqa: E731
        for xi, f in zip(x + (k - 0.5) * wd, fams):
            g = get(f)
            if g is None:
                continue
            y = g["success_rate"]
            lo, hi = g["success_ci95"] if f == "pooled" else (g["success_rate_lo"], g["success_rate_hi"])
            ax.bar(xi, y, width=wd, color=colors[v], label=labels[v] if f == fams[0] else None)
            ax.errorbar(xi, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor="#333333", lw=0.8, capsize=2)
            ns = round(y * g["n_tasks"])
            ax.text(xi, hi + 0.008, f"{ns}/{g['n_tasks']}", ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax.axhline(GATE, color="#C44E52", lw=1, ls="--")
    ax.text(len(fams) - 0.5, GATE, "gate 20%", color="#C44E52", va="bottom", ha="right", fontsize=8)
    ax.set_xticks(x, [f.replace("_", " ") for f in fams], fontsize=8)
    ax.set_ylim(0, 0.3)
    ax.set_ylabel("task success", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    dst = ROOT / "data" / "previews" / "v2_sft_gate.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=170)
    print(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--per-family", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--programs", default=str(OUT / "programs.jsonl"))
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--n-shards", type=int, default=1)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--only-valid", action="store_true")
    s.add_argument("--ids", default=None, help="comma-separated task ids (overrides the shard split)")
    s.add_argument("--root", default=str(OUT / "eval"))
    b = sub.add_parser("score-batched")
    b.add_argument("--programs", default=str(OUT / "programs.jsonl"))
    b.add_argument("--families", default="arm,mobile_base,rover2d")
    b.add_argument("--name", default="batched")
    b.add_argument("--root", default=str(OUT / "eval_gate" / "scholar"))
    b.add_argument("--backend", default="mjx", choices=("mjx", "cpu"))
    b.add_argument("--group-workers", type=int, default=4)
    b.add_argument("--max", type=int, default=None, help="at most this many episodes (smoke)")
    b.add_argument("--tolerant-scene", action="store_true", help="diagnostic sim variant (tolerant_scene_clearance)")
    b.add_argument("--also-done", default="", help="other run names whose finished episodes are skipped")
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--n-shards", type=int, default=1)
    r = sub.add_parser("report")
    r.add_argument("--programs", default=str(OUT / "programs.jsonl"))
    r.add_argument("--eval-dir", default=str(OUT / "eval_gate"))
    a = ap.parse_args()
    {"prompts": cmd_prompts, "score": cmd_score, "score-batched": cmd_score_batched, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

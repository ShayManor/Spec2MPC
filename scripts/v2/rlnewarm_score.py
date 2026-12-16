"""RL-NEWARM score worker (env side: reads the hidden test, as the oracle and the release check do).

Claims group files from <root>/score/pending (spec2mpc.executor.grpo_nodes), runs every program of the group in one
lockstep MJX batch on the group's condition seed (eval_solver planner settings, full card horizon, as
cov1/chk/replay_t24.py) and writes per-program rewards to <root>/score/done. A program passes when the rubric
succeeds, its min clearance to non-exempt entities is at least the family floor and the robot makes no new contact
with a non-target object (the arm rule of the release check cov1/chk/check.py, for one seed).
Reward: 0.5 * progress + pass + 0.5 * max(score, 0) * pass (progress: fraction of predicates true at the end).

  python scripts/v2/rlnewarm_score.py --root R [--idle-exit-min 30]     # cwd = code snapshot
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("SPEC2MPC_ROOT", Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(ROOT))

# grpo_nodes by path: the spec2mpc.executor package imports flask (server), which the MJX env lacks
_spec = importlib.util.spec_from_file_location("grpo_nodes", ROOT / "spec2mpc" / "executor" / "grpo_nodes.py")
_gn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gn)
Heartbeat, claim, write_json = _gn.Heartbeat, _gn.claim, _gn.write_json

TARGET_PREDS = ("in_region", "at", "kept_on", "held", "on", "open_frac")  # as check.py
ARM_SUPPORTS = ("table_0", "floor")


def release_terms(trace: dict, exempt: set[str], targets: set[str]) -> tuple[float, dict[str, int]]:
    """-> (min clearance over non-exempt entities, new-contact events per non-target non-support object)."""
    per = {e: np.asarray(v) for e, v in (trace.get("clearance_m") or {}).items() if e not in exempt}
    mc = min(float(np.min(v)) for v in per.values()) if per else float(np.min(trace["min_clearance_m"]))
    ev: collections.Counter = collections.Counter()
    prev: set[str] = set()
    for stp in trace.get("contacts", []):
        cur = {o for c in stp for r_, o in ((c[0], c[1]), (c[1], c[0]))
               if r_.startswith("robot") and not o.startswith("robot") and o not in targets}
        for o in cur - prev:
            ev[o] += 1
        prev = cur
    return mc, {o: n for o, n in ev.items() if o not in ARM_SUPPORTS}


def reward(progress: float, score: float, passed: bool) -> float:
    return 0.5 * float(progress) + (1.0 + 0.5 * max(float(score), 0.0) if passed else 0.0)


def score_group(g: dict) -> list[dict]:
    import yaml

    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher, eval_plan, fall_rule, run_programs
    from spec2mpc.oracle.search import ground_truth_scene, localize_card
    from spec2mpc.rubric.v2 import score
    from spec2mpc.rubric.v2.graded import release_clearance_exempt

    card = localize_card(load_json(ROOT / "data/v2/cards" / g["split"] / f"{g['task_id'].replace('/', '__')}.json"))
    pub, test = card.public_view(), card.test
    floor = float(yaml.safe_load((ROOT / "configs/v2/robots" / f"{pub.family}.yaml").read_text())
                  ["floors"]["min_clearance_m"])
    target = next((p["args"][0] for p in test.predicates if p["pred"] in TARGET_PREDS), None)
    targets = ground_truth_scene(card).attached(target) if target else set()
    exempt = release_clearance_exempt(test.predicates)

    def fn(tr: dict) -> dict:
        s = score(test, tr)
        mc, bad = release_terms(tr, exempt, targets)
        ok = bool(s["success"]) and mc >= floor and not bad
        return {"success": bool(s["success"]), "score": float(s["score"]), "progress": float(s["progress"]),
                "min_clear_m": mc, "bad_contacts": bad, "pass": ok,
                "reward": reward(s["progress"], s["score"], ok)}

    ep = eval_plan(pub.robot)
    b = Batcher(pub.robot, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])
    progs = [Program.from_json(p) for p in g["programs"]]
    rs = run_programs(pub, progs, [int(g["seed"])] * len(progs), test.horizon_s, b, fn,
                      replan_every=ep["replan_every"], stall_s=0.0, fall=fall_rule(test, pub.family))
    out = []
    for r in rs:
        if "reward" not in r:  # run_programs caught an exception: a broken program scores zero
            r = {**r, "pass": False, "progress": 0.0, "reward": 0.0}
        out.append({k: r.get(k) for k in ("success", "score", "progress", "min_clear_m", "bad_contacts", "pass",
                                          "reward", "status", "sim_s", "wall_s")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--idle-exit-min", type=float, default=30.0)
    a = ap.parse_args()
    root = Path(a.root)
    pend, run, done = (root / "score" / s for s in ("pending", "running", "done"))
    for d in (pend, run, done):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"{os.uname().nodename}.{os.getpid()}"
    idle0 = time.time()
    while not (root / "DONE").exists() and not (root / "STOP").exists():
        f = claim(pend, run, tag)
        if f is None:
            if time.time() - idle0 > a.idle_exit_min * 60:
                break
            time.sleep(5)
            continue
        hb = Heartbeat(f, 30.0)  # keeps the claim fresh; a dead worker's claim goes stale and is re-queued
        t0 = time.time()
        try:
            g = json.loads(f.read_text())
            res = score_group(g)
            write_json(done / f.name.split("@", 1)[0], {"round": g["round"], "task_id": g["task_id"],
                                                         "seed": g["seed"], "results": res,
                                                         "wall_s": time.time() - t0, "worker": tag})
            print(f"{time.strftime('%H:%M:%S')} {f.name} {[round(x['reward'], 2) for x in res]} "
                  f"{time.time() - t0:.0f}s", flush=True)
            hb.stop()
            f.unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001 (a group that cannot run scores zero; crashes of the process itself
            hb.stop()          # leave the claim to go stale and be retried elsewhere)
            g = json.loads(f.read_text())
            write_json(done / f.name.split("@", 1)[0], {"round": g["round"], "task_id": g["task_id"], "seed": g["seed"],
                                                         "results": [{"pass": False, "reward": 0.0, "error": repr(e)[:300]}
                                                                     for _ in g["programs"]],
                                                         "wall_s": time.time() - t0, "worker": tag})
            print(f"{f.name} failed {e!r}", flush=True)
            f.unlink(missing_ok=True)
        idle0 = time.time()


if __name__ == "__main__":
    main()

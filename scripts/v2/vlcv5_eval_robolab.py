"""Sharded MuJoCo rollout verifier & R=1 repair harvester for unused RoboLab quadruped/mobile_base/humanoid cards.

Runs on Scholar GB10 nodes via /scratch/scholar/manors/languagespec/arm/python on code_repo_head.
Keeps ONLY 0-collision, non-falling, clean 2-decimal passing programs + native R=1 repair rows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

L = Path("/scratch/scholar/manors/languagespec")
V5 = L / "vlc_v5"
SPEC_ROOT = Path(os.environ.get("SPEC2MPC_ROOT", str(L / "code_repo_head")))

os.environ.setdefault("LANGUAGESPEC_ASSETS", str(L / "assets"))
os.environ.setdefault("MENAGERIE_PATH", str(L / "assets/mujoco_menagerie"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(L / "jaxcache_aarch64"))

sys.path.insert(0, str(V5 / "scripts"))
sys.path.insert(0, str(SPEC_ROOT))

from spec2mpc.core import Program, from_jsonable  # noqa: E402
from spec2mpc.oracle.batch import Batcher, eval_plan, fall_rule, run_programs  # noqa: E402
from spec2mpc.rubric.v2 import score as score_episode  # noqa: E402
from spec2mpc.search.pgov import extract_scene_geometry, summarize_rollout  # noqa: E402


def make_trace_dict(tr: dict) -> dict:
    arr = {k: v for k, v in tr.items() if isinstance(v, np.ndarray) and v.dtype != object}
    for k, v in tr.items():
        if isinstance(v, dict):
            for e, x in v.items():
                if isinstance(x, np.ndarray) and x.dtype != object:
                    arr[f"{k}/{e}"] = np.asarray(x)
    if "contacts" in tr:
        arr["contacts_json"] = json.dumps([[list(c) for c in step] for step in tr["contacts"]])
    return arr


def format_repair_feedback(failed_prog: dict, pgov_sum: dict) -> str:
    diag = {
        "sim_time_s": pgov_sum.get("sim_time_s"),
        "fell": pgov_sum.get("fell", False),
        "min_clearance_m": pgov_sum.get("min_clr"),
        "non_support_contacts": pgov_sum.get("contacts", [])[:5],
        "end_speed_mps": pgov_sum.get("end_v"),
        "goal_regions": pgov_sum.get("goal_regions", {}),
        "routes": pgov_sum.get("routes", {}),
    }
    return (
        "Previous attempt program:\n"
        f"{json.dumps(failed_prog, separators=(',', ':'))}\n"
        "Observed planning dry-run physics measurements:\n"
        f"{json.dumps(diag, separators=(',', ':'))}\n"
        "Revise the program to safely accomplish the command without collisions or falls."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    a = ap.parse_args()
    sh_i, sh_n = (int(x) for x in a.shard.split("/"))

    ddir = V5 / "rft_robolab"
    prompts = {json.loads(l)["stem"]: json.loads(l) for l in (ddir / "prompts.jsonl").read_text().splitlines() if l.strip()}
    samples = [json.loads(l) for l in (ddir / "samples_all.jsonl").read_text().splitlines() if l.strip()]
    my_items = [s for idx, s in enumerate(samples) if idx % sh_n == sh_i]

    out_p = ddir / f"verified_sh{sh_i}.jsonl"
    out_rows = []
    t0 = time.time()
    n_pass, n_rep, n_eval = 0, 0, 0

    for idx, item in enumerate(my_items, 1):
        stem = item["stem"]
        progs = item.get("programs") or []
        if not progs or stem not in prompts:
            continue
        pr = prompts[stem]
        fam = pr["family"]
        card_p = ddir / "cards" / f"{stem}.json"
        if not card_p.exists():
            continue
        card = from_jsonable(json.loads(card_p.read_text()))
        pub, test = card.public, card.test
        ep = eval_plan(pub.robot)
        batcher = Batcher(pub.robot, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])

        reg_map, pts_map, _ = extract_scene_geometry(pr["scene"])

        def cb(tr):
            sc = score_episode(test, tr)
            pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
            coll = any((not v) for k, v in pp.items() if "no_contact" in k)
            pgov_s = summarize_rollout(make_trace_dict(tr), fam, reg_map=reg_map, pts_map=pts_map)
            fell = bool(pgov_s.get("fell", False))
            succ = bool(sc["success"]) and (not coll) and (not fell)
            return {
                "success": succ,
                "collision": bool(coll),
                "fell": fell,
                "score": float(sc["score"]),
                "min_clearance_m": float(pgov_s.get("min_clr", -1.0)),
                "pgov_sum": pgov_s,
            }

        p_objs = [Program.from_json(p) for p in progs]
        fall_kw = fall_rule(test, fam)
        try:
            res_list = run_programs(
                pub, p_objs, [0] * len(p_objs), test.horizon_s, batcher, cb,
                replan_every=ep["replan_every"], stall_s=2.0, fall=fall_kw,
            )
        except Exception as e:
            print(f"  [robolab sh{sh_i}] ERR {stem}: {e}", flush=True)
            continue

        passing = [(p, r) for p, r in zip(progs, res_list) if r["success"] and not r["collision"] and not r["fell"]]
        failing = [(p, r) for p, r in zip(progs, res_list) if not r["success"]]

        if passing:
            best_p, best_r = max(passing, key=lambda pr_: (pr_[1]["score"], pr_[1]["min_clearance_m"]))
            n_pass += 1
            out_rows.append({
                "task_id": pr["task_id"],
                "stem": stem,
                "family": fam,
                "source": pr.get("source", "robolab"),
                "origin": f"rft_robolab_{fam}",
                "is_repair": False,
                "metrics": {k: v for k, v in best_r.items() if k != "pgov_sum"},
                "command": pr["command"],
                "robot": pr["robot"],
                "scene": pr["scene"],
                "program": best_p,
                "rationale": None,
                "feedback": None,
            })

            if failing:
                fail_p, fail_r = sorted(
                    failing,
                    key=lambda fr: (0 if (fr[1]["collision"] or fr[1]["fell"]) else 1, fr[1]["score"]),
                )[0]
                n_rep += 1
                out_rows.append({
                    "task_id": pr["task_id"],
                    "stem": stem,
                    "family": fam,
                    "source": pr.get("source", "robolab"),
                    "origin": f"rft_robolab_{fam}_repair",
                    "is_repair": True,
                    "metrics": {k: v for k, v in best_r.items() if k != "pgov_sum"},
                    "command": pr["command"],
                    "robot": pr["robot"],
                    "scene": pr["scene"],
                    "program": best_p,
                    "rationale": None,
                    "feedback": format_repair_feedback(fail_p, fail_r["pgov_sum"]),
                })

        n_eval += 1
        if n_eval % 5 == 0 or idx == len(my_items):
            out_p.write_text("".join(json.dumps(x) + "\n" for x in out_rows))
            print(f"  [robolab sh{sh_i}] eval={n_eval} idx={idx}/{len(my_items)} pass={n_pass} repair={n_rep} ({time.time()-t0:.1f}s)", flush=True)

    out_p.write_text("".join(json.dumps(x) + "\n" for x in out_rows))
    print(f"[robolab sh{sh_i} DONE] {len(out_rows)} rows (pass={n_pass}, repair={n_rep}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

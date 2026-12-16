"""Sharded MuJoCo rollout verifier & R=1 repair harvester for BARN train (205 clean worlds x 3 styles).

Runs on Scholar GB10 nodes via /scratch/scholar/manors/languagespec/arm/python.
Uses MjSimEnv(rover2d, floor_m=0.04) on code_repo_head.
Outputs both clean N=1 passing rows and native R=1 rubric-free physics repair rows.
"""
from __future__ import annotations

import argparse
import dataclasses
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
from spec2mpc.oracle.batch import Batcher, eval_plan, run_programs  # noqa: E402
from spec2mpc.rubric.v2 import score as score_episode  # noqa: E402
from spec2mpc.search.pgov import extract_scene_geometry, summarize_rollout  # noqa: E402

FLOOR_M = 0.04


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


def barn_sim_time(tr: dict) -> float:
    t_arr = np.asarray(tr["t_s"], float) if "t_s" in tr and len(tr["t_s"]) else np.array([0.0])
    sim_s = float(t_arr[-1])
    if "entity_pose/base" in tr and "entity_pose/goal" in tr:
        d_g = np.linalg.norm(
            np.asarray(tr["entity_pose/base"])[:, :2] - np.asarray(tr["entity_pose/goal"])[:, :2],
            axis=1,
        )
        hits = np.flatnonzero(d_g <= 1.0)
        if len(hits):
            sim_s = float(t_arr[hits[0]])
    return sim_s


def format_repair_feedback(failed_prog: dict, pgov_sum: dict) -> str:
    """Rubric-free execution feedback string matching build_prompt(..., feedback=...)."""
    diag = {
        "sim_time_s": pgov_sum.get("sim_time_s"),
        "min_clearance_m": pgov_sum.get("min_clr"),
        "non_support_contacts": pgov_sum.get("contacts", [])[:5],
        "end_speed_mps": pgov_sum.get("end_v"),
        "p95_speed_mps": pgov_sum.get("p95_v"),
        "goal_regions": pgov_sum.get("goal_regions", {}),
        "routes": pgov_sum.get("routes", {}),
    }
    return (
        "Previous attempt program:\n"
        f"{json.dumps(failed_prog, separators=(',', ':'))}\n"
        "Observed planning dry-run physics measurements:\n"
        f"{json.dumps(diag, separators=(',', ':'))}\n"
        "Revise the program to safely and cleanly accomplish the command without collisions."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    a = ap.parse_args()
    sh_i, sh_n = (int(x) for x in a.shard.split("/"))

    ddir = V5 / "rft_barn"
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
        card_p = ddir / "cards" / f"{stem}.json"
        if not card_p.exists():
            continue
        card = from_jsonable(json.loads(card_p.read_text()))
        pub, test = card.public, card.test
        robot_use = dataclasses.replace(pub.robot, floors={**pub.robot.floors, "min_clearance_m": FLOOR_M})
        pub_use = dataclasses.replace(pub, robot=robot_use)

        ep = eval_plan(robot_use)
        batcher = Batcher(robot_use, plan_coarse=ep["plan_coarse"], plan_dt=ep["plan_dt"], backend=ep["backend"])

        reg_map, pts_map, _ = extract_scene_geometry(pr["scene"])
        ot_s = float(pr["ot_s"])
        style = pr["style"]

        def cb(tr):
            sc = score_episode(test, tr)
            pp = {k: bool(v) for k, v in sc.get("per_predicate", {}).items()}
            coll = any((not v) for k, v in pp.items() if "no_contact" in k)
            hit_s = barn_sim_time(tr)
            succ = bool(sc["success"]) and (not coll)
            bs = float(ot_s / np.clip(hit_s, 4.0 * ot_s, 8.0 * ot_s)) if succ else 0.0
            mc = float(np.min(tr["min_clearance_m"])) if len(tr.get("min_clearance_m", [])) else -1.0
            pgov_s = summarize_rollout(make_trace_dict(tr), "rover2d", floor_m=FLOOR_M, reg_map=reg_map, pts_map=pts_map)
            return {
                "success": succ,
                "collision": bool(coll),
                "score": float(sc["score"]),
                "barn_score": round(bs, 4),
                "hit_s": round(hit_s, 3),
                "min_clearance_m": round(mc, 4),
                "pgov_sum": pgov_s,
            }

        p_objs = [Program.from_json(p) for p in progs]
        try:
            res_list = run_programs(
                pub_use, p_objs, [0] * len(p_objs), test.horizon_s, batcher, cb,
                replan_every=ep["replan_every"], stall_s=1.0, fall=None,
            )
        except Exception as e:
            print(f"  [barn sh{sh_i}] ERR {stem}: {e}", flush=True)
            continue

        passing = [(p, r) for p, r in zip(progs, res_list) if r["success"] and not r["collision"] and r["min_clearance_m"] > 0.0]
        failing = [(p, r) for p, r in zip(progs, res_list) if not r["success"]]

        if passing:
            if style == "fast":
                best_p, best_r = min(passing, key=lambda pr_: (pr_[1]["hit_s"], -pr_[1]["min_clearance_m"]))
            elif style == "careful":
                best_p, best_r = max(passing, key=lambda pr_: (pr_[1]["min_clearance_m"], pr_[1]["barn_score"]))
            else:
                best_p, best_r = max(passing, key=lambda pr_: pr_[1]["barn_score"] + 0.5 * min(pr_[1]["min_clearance_m"], 0.25))

            n_pass += 1
            out_rows.append({
                "task_id": pr["task_id"],
                "stem": stem,
                "family": "rover2d",
                "source": "barn",
                "origin": "rft_barn",
                "is_repair": False,
                "style": style,
                "world_idx": pr["world_idx"],
                "metrics": {k: v for k, v in best_r.items() if k != "pgov_sum"},
                "command": pr["command"],
                "robot": pr["robot"],
                "scene": pr["scene"],
                "program": best_p,
                "rationale": None,
                "feedback": None,
            })

            if failing:
                # Prefer a collision or incomplete-progress failure for high-signal repair training
                fail_p, fail_r = sorted(
                    failing,
                    key=lambda fr: (0 if fr[1]["collision"] else 1, fr[1]["score"]),
                )[0]
                n_rep += 1
                out_rows.append({
                    "task_id": pr["task_id"],
                    "stem": stem,
                    "family": "rover2d",
                    "source": "barn",
                    "origin": "rft_barn_repair",
                    "is_repair": True,
                    "style": style,
                    "world_idx": pr["world_idx"],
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
            print(f"  [barn sh{sh_i}] eval={n_eval} idx={idx}/{len(my_items)} pass={n_pass} repair={n_rep} ({time.time()-t0:.1f}s)", flush=True)

    out_p.write_text("".join(json.dumps(x) + "\n" for x in out_rows))
    print(f"[barn sh{sh_i} DONE] {len(out_rows)} rows (pass={n_pass}, repair={n_rep}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

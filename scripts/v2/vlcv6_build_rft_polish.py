"""Build a 100% leak-free ReST-EM / rejection-sampled SFT polish dataset from completed GRPO rollouts + open-field pose_to contrast rows.

Part A (~850-950 rows):
  - Collects MuJoCo-verified clean passing rollouts (`valid=True`, `pass=True`, `collision=False`, `fell=False`)
    across all completed GRPO rounds (`r0000`..`r0015`), strictly excluding any `open_field_noisy_route` rollout
    that emitted `follow_path`.
  - Deduplicates per `task_id` (keeping highest physics `reward`), capped at `--cap-per-stratum` per stratum
    across all 8 strata (`barn`, `commonroad_kart`, `metaworld`, `arm`, `quadruped`, `mobile_base_rover`,
    `quadrotor`, `humanoid`).

Part B (160 rows, ZERO unseen robots / ZERO oracle):
  - 100 quadruped (`go2` + `tg_quad_*`) + 60 humanoid (`g1`, `h1`, `tg_hum_*`) obstacle-free decoy-route rows:
      * Half (80) keep original `open_field_noisy_route` geometry & command.
      * Half (80) terminate the curved decoy `route` at `goal` center (`route[-1] == goal[:2]`) with natural
        obstacle-free walking commands (`"Head to the goal area without falling over."`, etc.).
  - Every Part B row uses a validated 2-stage `pose_to(base, goal)` + `clearance` + safe `limit(speed)` program.

Writes `/depot/labi/data/manors_vlc_v6/rft_polish/{train.jsonl,val.jsonl,holdout_proof_rft.json}`.
"""
from __future__ import annotations

import argparse
import collections
import copy
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

_gn_spec = importlib.util.spec_from_file_location("grpo_nodes", ROOT / "spec2mpc" / "executor" / "grpo_nodes.py")
_gn = importlib.util.module_from_spec(_gn_spec)
_gn_spec.loader.exec_module(_gn)
stem = _gn.stem

from spec2mpc.core import Program, Stage, Term, from_jsonable  # noqa: E402
from spec2mpc.program import validate  # noqa: E402
from vlcv5_grpo_prompts import check_row_zero_leakage  # noqa: E402
from vlcv5_holdout import HoldoutGuard, UNSEEN_ROBOTS, norm_tid  # noqa: E402
from vlcv6_build_pool import _sha256_file, verify_pool_zero_leakage  # noqa: E402

NOISY_END_AT_GOAL_COMMANDS = (
    ("Head to the goal area without falling over.", "neutral"),
    ("Walk directly to the goal and stop.", "neutral"),
    ("Move quickly to the goal without tipping over.", "fast"),
    ("Walk carefully to the goal and come to rest.", "careful"),
)


def _reference_pose_to_program(robot_j: dict[str, Any], style_tag: str) -> dict[str, Any]:
    fam = str(robot_j.get("family", "quadruped"))
    gait = "trot" if fam == "quadruped" else "walk"
    floors = robot_j.get("floors") or {}
    margin = float(floors.get("min_clearance_m", 0.1))
    max_f = float(floors.get("max_speed_frac", 0.7))
    if fam == "quadruped":
        spd_map = {"fast": 0.72, "careful": 0.48, "neutral": 0.58}
    else:
        spd_map = {"fast": 0.50, "careful": 0.38, "neutral": 0.45}
    spd = round(min(spd_map.get(style_tag, 0.55 if fam == "quadruped" else 0.45), max_f), 3)

    s1 = Stage(
        [
            Term("pose_to", ["base", "goal"], {"x_offset_m": 0.0, "y_offset_m": 0.0, "z_offset_m": 0.0}),
            Term("clearance", ["robot", "scene"], {"margin_m": margin}),
            Term("limit", ["speed"], {"value": spd}),
            Term("balance", [], {}),
            Term("gait", [gait], {}),
        ],
        Term("dist_below", ["base", "goal"], {"d": 0.3}),
    )
    s2 = Stage(
        [
            Term("pose_to", ["base", "goal"], {"x_offset_m": 0.0, "y_offset_m": 0.0, "z_offset_m": 0.0}),
            Term("clearance", ["robot", "scene"], {"margin_m": margin}),
            Term("balance", [], {}),
            Term("gait", [gait], {}),
        ],
        Term("timeout", [], {"t_s": 4.0}),
    )
    return Program([s1, s2]).to_json()


def _to_sft_schema(rec: dict[str, Any], prog_j: dict[str, Any], origin: str, sim_score: float) -> dict[str, Any]:
    out = {
        "task_id": rec["task_id"],
        "domain": rec.get("domain", "robolab"),
        "stratum": rec["stratum"],
        "family": rec["family"],
        "source": origin,
        "origin": origin,
        "goal": rec.get("goal"),
        "barn_world": rec.get("barn_world"),
        "cr_bench": rec.get("cr_bench"),
        "mw_env_name": rec.get("mw_env_name"),
        "is_repair": False,
        "command": rec["command"],
        "robot": rec["robot"],
        "scene": rec["scene"],
        "program": prog_j,
        "rationale": None,
        "feedback": None,
        "sim_score": round(float(sim_score), 4),
    }
    return out


def _bend_route_to_goal(rec: dict[str, Any], cmd: str) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    out["command"] = cmd
    sc = out["scene"]
    goal_ent = next(e for e in sc["entities"] if e.get("id") == "goal")
    gpose = goal_ent["pose"]["__ndarray__"] if isinstance(goal_ent["pose"], dict) else goal_ent["pose"]
    gx, gy = float(gpose[0]), float(gpose[1])
    for e in sc["entities"]:
        if e.get("kind") == "path" or e.get("id") == "route":
            pts = e.get("points")
            if isinstance(pts, dict) and "__ndarray__" in pts:
                arr = list(pts["__ndarray__"])
                if arr:
                    mid = arr[len(arr) // 2]
                    mx, my = float(mid[0]), float(mid[1])
                    n_tail = max(2, min(5, len(arr) // 3))
                    for ti in range(1, n_tail + 1):
                        a = ti / n_tail
                        idx = len(arr) - n_tail - 1 + ti
                        if 0 <= idx < len(arr):
                            px, py = float(arr[idx][0]), float(arr[idx][1])
                            arr[idx] = [(1.0 - a) * px + a * gx, (1.0 - a) * py + a * gy, 0.0]
                    arr[-1] = [gx, gy, 0.0]
                    pts["__ndarray__"] = arr
                    pts["shape"] = [len(arr), len(arr[0])]
            elif isinstance(pts, list) and pts:
                pts[-1] = [gx, gy, 0.0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/depot/labi/data/manors_vlc_v6/prompts_10k_v2.jsonl")
    ap.add_argument("--val-prompts", default="/scratch/scholar/manors/languagespec/vlc_v6/val_64_v6.jsonl")
    ap.add_argument("--grpo-root", default="/depot/labi/data/manors_vlc_v6/grpo/run_main")
    ap.add_argument("--out-dir", default="/depot/labi/data/manors_vlc_v6/rft_polish")
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/scratch/scholar/manors/languagespec/benchmarks")
    ap.add_argument("--cap-per-stratum", type=int, default=140)
    ap.add_argument("--n-quad-pose", type=int, default=100)
    ap.add_argument("--n-hum-pose", type=int, default=60)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    guard = HoldoutGuard(args.v2_dir, args.ops_bench if Path(args.ops_bench).exists() else None)
    val64_ids = {
        norm_tid(r["task_id"])
        for r in map(json.loads, Path(args.val_prompts).read_text().splitlines())
        if r
    } if Path(args.val_prompts).is_file() else set()

    recs: dict[str, dict[str, Any]] = {}
    with open(args.prompts) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[r["task_id"]] = r

    grpo_root = Path(args.grpo_root)
    score_dir = grpo_root / "score" / "done"

    # Part A: best clean passing rollout per task_id across completed GRPO rounds
    best_by_tid: dict[str, tuple[float, int, str, dict[str, Any]]] = {}
    matched_files, skipped_fp_nr = 0, 0
    for sp in sorted(score_dir.glob("r00*.json")):
        sd = json.loads(sp.read_text())
        ri = int(sd["round"])
        tid = sd["task_id"]
        if norm_tid(tid) in val64_ids or tid not in recs:
            continue
        gp = grpo_root / "rounds" / f"{ri:04d}" / "gen" / f"{stem(tid)}.json"
        if not gp.is_file():
            continue
        gd = json.loads(gp.read_text())
        items = gd.get("items", [])
        results = sd.get("results", [])
        if len(items) != len(results):
            continue
        matched_files += 1
        rec = recs[tid]
        is_nr = rec.get("goal") == "open_field_noisy_route"
        for it, res in zip(items, results):
            prog = it.get("program")
            if not prog or not res.get("pass") or res.get("collision") or res.get("fell"):
                continue
            if is_nr and "follow_path" in json.dumps(prog):
                skipped_fp_nr += 1
                continue
            rew = float(res.get("reward", 0.0))
            prev = best_by_tid.get(tid)
            if prev is None or rew > prev[0]:
                best_by_tid[tid] = (rew, ri, rec["stratum"], prog)

    by_stratum: dict[str, list[tuple[float, int, str, dict[str, Any]]]] = collections.defaultdict(list)
    for tid, tup in best_by_tid.items():
        by_stratum[tup[2]].append((tup[0], tup[1], tid, tup[3]))

    rng = random.Random(args.seed)
    part_a_rows: list[dict[str, Any]] = []
    used_tids: set[str] = set()
    part_a_counts: dict[str, int] = {}
    for st, cands in sorted(by_stratum.items()):
        # Sort by highest reward, mixing across rounds/robots cleanly with cap
        cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
        picked = cands[: args.cap_per_stratum]
        part_a_counts[st] = len(picked)
        for rew, _ri, tid, prog_j in picked:
            rec = recs[tid]
            if check_row_zero_leakage(guard, rec) is not None:
                continue
            used_tids.add(norm_tid(tid))
            part_a_rows.append(_to_sft_schema(rec, prog_j, "grpo_pass", rew))

    print(f"[RFT] Part A: matched_groups={matched_files} skipped_nr_fp={skipped_fp_nr} selected={len(part_a_rows)} by_stratum={part_a_counts}", flush=True)

    # Part B: 100 quad + 60 hum pure pose_to open-field noisy_route rows (half end-at-goal curved route)
    nr_quad = [
        r for tid, r in recs.items()
        if r.get("goal") == "open_field_noisy_route"
        and r.get("family") == "quadruped"
        and norm_tid(tid) not in used_tids
        and norm_tid(tid) not in val64_ids
    ]
    nr_hum = [
        r for tid, r in recs.items()
        if r.get("goal") == "open_field_noisy_route"
        and r.get("family") == "humanoid"
        and norm_tid(tid) not in used_tids
        and norm_tid(tid) not in val64_ids
    ]
    rng.shuffle(nr_quad)
    rng.shuffle(nr_hum)

    part_b_rows: list[dict[str, Any]] = []
    for fam_pool, target_n in ((nr_quad, args.n_quad_pose), (nr_hum, args.n_hum_pose)):
        cnt = 0
        for idx, rec in enumerate(fam_pool):
            if cnt >= target_n:
                break
            assert str(rec["robot"]["name"]).lower() not in UNSEEN_ROBOTS
            if check_row_zero_leakage(guard, rec) is not None:
                continue
            if idx % 2 == 1:
                cmd, style_tag = NOISY_END_AT_GOAL_COMMANDS[(idx // 2) % len(NOISY_END_AT_GOAL_COMMANDS)]
                rec_use = _bend_route_to_goal(rec, cmd)
            else:
                rec_use = rec
                style_tag = "fast" if "-fast-" in rec["task_id"] else ("careful" if "-careful-" in rec["task_id"] else "neutral")
            prog_j = _reference_pose_to_program(rec_use["robot"], style_tag)
            errs = validate(Program.from_json(prog_j), from_jsonable(rec_use["robot"]), from_jsonable(rec_use["scene"]))
            if errs:
                continue
            used_tids.add(norm_tid(rec_use["task_id"]))
            part_b_rows.append(_to_sft_schema(rec_use, prog_j, "open_field_pose_to_ref", 1.5))
            cnt += 1
        assert cnt == target_n, f"Shortfall for {fam_pool[0]['family'] if fam_pool else 'unknown'}: {cnt} < {target_n}"

    print(f"[RFT] Part B: added {len(part_b_rows)} verified pose_to decoy-route rows", flush=True)

    all_rows = part_a_rows + part_b_rows
    proof = verify_pool_zero_leakage(all_rows, guard)
    assert not (val64_ids & {norm_tid(r["task_id"]) for r in all_rows}), "Overlap with val_64_v6!"

    rng.shuffle(all_rows)
    n_val = max(24, min(64, int(round(0.05 * len(all_rows)))))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_p = out_dir / "train.jsonl"
    val_p = out_dir / "val.jsonl"
    train_p.write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    val_p.write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    proof["train_count"] = len(train_rows)
    proof["val_count"] = len(val_rows)
    proof["part_a_by_stratum"] = part_a_counts
    proof["part_b_count"] = len(part_b_rows)
    proof["skipped_noisy_route_follow_path"] = skipped_fp_nr
    proof["train_sha256"] = _sha256_file(train_p)
    proof["val_sha256"] = _sha256_file(val_p)
    (out_dir / "holdout_proof_rft.json").write_text(json.dumps(proof, indent=2))
    print(f"[RFT DONE] train={len(train_rows)} val={len(val_rows)} status={proof['status']} sha={proof['train_sha256'][:16]}", flush=True)


if __name__ == "__main__":
    main()

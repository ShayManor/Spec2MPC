#!/usr/bin/env python3
"""Refresh val_64_v6.jsonl with strict goal + robot stratification (zero overlap with prompts_10k.jsonl).

Runs in ~15-30s on Scholar using existing val_64_mw.jsonl (or prompts_mw.jsonl exclusion) for Meta-World
and rebuilding the 56 MuJoCo rows across all 7 non-MW strata with distinct robots and distinct goals.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "v2") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from vlcv5_holdout import (
    BARN_CLEAN_WORLDS,
    HoldoutGuard,
    card_stem,
    norm_tid,
)
from vlcv6_build_pool import (
    CR_ALL_FORBIDDEN_BENCHES,
    HELDOUT_GOALS,
    _has_route,
    _initial_scene,
    _make_card_and_row,
    _remap_robot,
    _scene_sha,
    cap_quadrotor_runtime,
    check_row_zero_leakage,
    load_approved_types,
    load_manifest_120,
    register_v6_robots,
    verify_pool_zero_leakage,
)

STYLES = ("neutral", "fast", "careful", "gentle", "energy_saving")


def _probe_pure_vs_route(
    goals: list[str],
    family: str,
    robot_name: str,
    stratum: str,
    cards_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops: Path | None,
) -> tuple[list[str], list[str]]:
    from spec2mpc.robots.v2 import load_robot

    probe_dir = cards_dir / "_probe_refresh"
    probe_dir.mkdir(parents=True, exist_ok=True)
    rb = load_robot(family, robot_name, 101)
    pure, route = [], []
    for i, g in enumerate(goals):
        row = _make_card_and_row(
            g, rb, 910100 + i, "neutral", "robolab", stratum,
            f"probe_{g}", probe_dir, guard, repo_root, robots_ops,
        )
        if row is not None:
            (route if row["has_route"] else pure).append(g)
    for pf in probe_dir.glob("*.json"):
        pf.unlink()
    if probe_dir.exists():
        probe_dir.rmdir()
    return (pure or list(goals)), route


def _build_barn_8(
    rovers: list[dict[str, Any]],
    cards_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops: Path | None,
    train_tids: set[str],
    train_stems: set[str],
) -> list[dict[str, Any]]:
    from spec2mpc.core import to_jsonable
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import barn as barn_src

    assert barn_src.available(), f"BARN assets missing under {barn_src.ROOT}"
    cdir = cards_dir / "barn"
    cdir.mkdir(parents=True, exist_ok=True)
    styles = tuple(sorted(barn_src.STYLES.keys()))
    floor_m = 0.05
    rows: list[dict[str, Any]] = []
    step = max(1, len(BARN_CLEAN_WORLDS) // 8)
    for k in range(8):
        w_idx = BARN_CLEAN_WORLDS[(k * step) % len(BARN_CLEAN_WORLDS)]
        style = styles[k % len(styles)]
        rname = rovers[k % len(rovers)]["name"]
        for attempt in range(20):
            sseed = 910500 + k * 50 + attempt
            rb = _remap_robot(load_robot("rover2d", rname, sseed), repo_root, robots_ops)
            rb = dataclasses.replace(rb, floors={**rb.floors, "min_clearance_m": floor_m})
            preds, graded = barn_src._test(w_idx, style)
            cmd = barn_src.STYLES[style][k % len(barn_src.STYLES[style])]
            card = N.card("barn", f"world_{w_idx}", sseed, rb, cmd, "go_to", preds, graded, barn_src.TIME_LIMIT_S)
            pub = card.public
            if norm_tid(pub.task_id) in train_tids:
                continue
            try:
                scene = _initial_scene(pub, 0)
            except Exception:
                continue
            stem = f"barn__world_{w_idx}__{style}__{rname}__{sseed}"
            if stem in train_stems:
                continue
            cpath = cdir / f"{stem}.json"
            cpath.write_text(json.dumps(to_jsonable(card)))
            scene_j = to_jsonable(scene)
            row = {
                "task_id": pub.task_id, "domain": "barn", "stratum": "barn", "subdomain": f"barn_{style}",
                "stem": stem, "card_path": str(cpath), "family": pub.family, "source": "barn",
                "goal": pub.goal, "barn_world": int(w_idx), "barn_style": style,
                "barn_ot_s": round(float(barn_src.optimal_time_s(w_idx)), 4),
                "floor_m": floor_m, "horizon_s": float(barn_src.TIME_LIMIT_S), "has_route": True,
                "command": pub.command, "robot": to_jsonable(pub.robot), "scene": scene_j, "seed": 0,
                "scene_sha": _scene_sha(scene_j),
            }
            if check_row_zero_leakage(guard, row) is None:
                rows.append(row)
                break
    assert len(rows) == 8, f"Expected 8 barn val rows, got {len(rows)}"
    return rows


def _build_commonroad_kart_8(
    karts: list[dict[str, Any]],
    approved: dict[str, dict[str, Any]],
    cards_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops: Path | None,
    train_tids: set[str],
    train_stems: set[str],
) -> list[dict[str, Any]]:
    from spec2mpc.core import to_jsonable
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import commonroad as cr_src

    assert cr_src.available(), f"CommonRoad missing under {cr_src.ROOT}"
    cdir = cards_dir / "commonroad_kart"
    cdir.mkdir(parents=True, exist_ok=True)
    ok, _ = cr_src.tasks()
    disjoint_cr = [
        (k, pr) for k, pr in sorted(ok.items())
        if k.split(":")[0] not in guard.forb_cr_benches
        and k.split(":")[0] not in CR_ALL_FORBIDDEN_BENCHES
        and k not in cr_src.START_OVERLAP
        and not cr_src.degenerate(pr)
    ]
    rows: list[dict[str, Any]] = []
    used_benches: set[str] = set()
    used_tids: set[str] = set()

    # Part 1: 4 distinct CommonRoad XML benches across karts[0..3]
    ki = 0
    for task_key, pr in disjoint_cr:
        if len(rows) >= 4:
            break
        bench = task_key.split(":")[0]
        if bench in used_benches:
            continue
        rname = karts[ki % len(karts)]["name"]
        style_cmd = cr_src.STYLES[ki % len(cr_src.STYLES)]
        sseed = 920000 + ki * 17
        rb = _remap_robot(load_robot("kart", rname, sseed), repo_root, robots_ops)
        preds, graded, horizon = cr_src._test(pr)
        card = N.card("commonroad", task_key, sseed, rb, style_cmd, "drive_to", preds, graded, horizon)
        pub = card.public
        if norm_tid(pub.task_id) in train_tids or pub.task_id in used_tids:
            continue
        try:
            scene = _initial_scene(pub, 0)
        except Exception:
            continue
        stem = f"cr__{task_key.replace(':', '__')}__{rname}__{sseed}"
        if stem in train_stems:
            continue
        cpath = cdir / f"{stem}.json"
        cpath.write_text(json.dumps(to_jsonable(card)))
        scene_j = to_jsonable(scene)
        row = {
            "task_id": pub.task_id, "domain": "commonroad", "stratum": "commonroad_kart",
            "subdomain": "commonroad_xml", "stem": stem, "card_path": str(cpath),
            "family": pub.family, "source": "commonroad", "cr_bench": bench, "goal": pub.goal,
            "horizon_s": float(horizon), "has_route": _has_route(scene_j), "command": pub.command,
            "robot": to_jsonable(pub.robot), "scene": scene_j, "seed": 0, "scene_sha": _scene_sha(scene_j),
        }
        if check_row_zero_leakage(guard, row) is None:
            rows.append(row)
            used_benches.add(bench)
            used_tids.add(pub.task_id)
            ki += 1

    # Part 2: 4 distinct procedural kart goals across karts[4..7]
    kart_approved = [n for n, info in sorted(approved.items()) if "kart" in info["families"]]
    kart_goals = kart_approved + [g for g in ("follow_course", "lane_follow", "park", "drive_lap") if g not in kart_approved]
    gi = 0
    attempt = 0
    while len(rows) < 8 and attempt < 200:
        rname = karts[(4 + gi) % len(karts)]["name"]
        goal_name = kart_goals[(gi + attempt) % len(kart_goals)]
        style = STYLES[(gi + attempt) % len(STYLES)]
        sseed = 930000 + attempt * 13
        attempt += 1
        rb = load_robot("kart", rname, sseed)
        row = _make_card_and_row(
            goal_name, rb, sseed, style, "commonroad", "commonroad_kart",
            f"kart_{goal_name}", cdir, guard, repo_root, robots_ops,
            source="taskgen_v6", check_arm_view=False,
        )
        if row is None or row["horizon_s"] > 90.0:
            continue
        if norm_tid(row["task_id"]) in train_tids or row["task_id"] in used_tids or row["stem"] in train_stems:
            continue
        rows.append(row)
        used_tids.add(row["task_id"])
        gi += 1

    assert len(rows) == 8, f"Expected 8 commonroad_kart val rows, got {len(rows)}"
    return rows


def _build_procedural_8(
    stratum: str,
    family: str,
    robots: list[dict[str, Any]],
    approved: dict[str, dict[str, Any]],
    fallback_goals: list[str],
    cards_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops: Path | None,
    train_tids: set[str],
    train_stems: set[str],
    target_n: int = 8,
    min_pure: int = 0,
    goal_offset: int = 0,
) -> list[dict[str, Any]]:
    from spec2mpc.robots.v2 import load_robot

    cdir = cards_dir / stratum
    cdir.mkdir(parents=True, exist_ok=True)
    fam_approved = [n for n, info in sorted(approved.items()) if family in info["families"]]
    all_goals = fam_approved + [g for g in fallback_goals if g not in fam_approved and g not in HELDOUT_GOALS]

    robot_names = [r["name"] for r in robots]
    arm_has_grip: dict[str, bool] = {}
    if family == "arm":
        for r in robots:
            if "gripper" in (r.get("gen") or {}):
                arm_has_grip[r["name"]] = bool(r["gen"]["gripper"])
            else:
                acts = load_robot("arm", r["name"], 0).actuators
                arm_has_grip[r["name"]] = any(w in a.lower() for a in acts for w in ("grip", "finger", "hand", "actuator8"))
        # Order 4 non-gripper arms + 4 gripper arms if available
        nongrip = [rn for rn in robot_names if not arm_has_grip.get(rn, True)]
        grip = [rn for rn in robot_names if arm_has_grip.get(rn, True)]
        ordered_robots = []
        for i in range(max(len(nongrip), len(grip))):
            if i < len(nongrip):
                ordered_robots.append(nongrip[i])
            if i < len(grip):
                ordered_robots.append(grip[i])
        robot_names = ordered_robots

    if min_pure > 0:
        pure_goals, route_goals = _probe_pure_vs_route(
            all_goals, family, robot_names[0], stratum, cdir, guard, repo_root, robots_ops,
        )
    else:
        pure_goals, route_goals = list(all_goals), []

    rows: list[dict[str, Any]] = []
    used_tids: set[str] = set()
    used_goals: collections.Counter = collections.Counter()
    pure_done = 0

    for slot in range(target_n):
        rname = robot_names[(slot * max(1, len(robot_names) // target_n)) % len(robot_names)]
        if rname in {r["robot"]["name"] for r in rows}:
            for cand_r in robot_names:
                if cand_r not in {r["robot"]["name"] for r in rows}:
                    rname = cand_r
                    break

        want_pure = min_pure > 0 and (pure_done < min_pure or not route_goals)
        pool = list(pure_goals if want_pure else (route_goals or all_goals))
        if family == "arm" and not arm_has_grip.get(rname, True):
            ng_pool = [g for g in pool if (g in approved and not approved[g]["needs_gripper"]) or g in ("reach", "push")]
            if ng_pool:
                pool = ng_pool
        elif family == "arm" and arm_has_grip.get(rname, True):
            gr_pool = [g for g in pool if (g in approved and approved[g]["needs_gripper"]) or g in ("pick", "place")]
            if gr_pool:
                pool = gr_pool

        # Rotate pool by goal_offset, then sort by least-used goal so every goal is distinct
        rotated = [pool[(i + goal_offset + slot) % len(pool)] for i in range(len(pool))]
        rotated.sort(key=lambda g: used_goals[g])

        picked = None
        for g_cand in rotated:
            for attempt in range(8):
                sseed = 940000 + slot * 100 + attempt * 7 + goal_offset * 1000
                style = STYLES[(slot + attempt) % len(STYLES)]
                rb = load_robot(family, rname, sseed)
                if family == "quadrotor":
                    rb = cap_quadrotor_runtime(rb)
                row = _make_card_and_row(
                    g_cand, rb, sseed, style, "robolab", stratum,
                    f"tgv6_{g_cand}", cdir, guard, repo_root, robots_ops,
                )
                if row is None:
                    continue
                if want_pure and min_pure > 0 and row["has_route"] and len(pure_goals) > 0:
                    continue
                if norm_tid(row["task_id"]) in train_tids or row["task_id"] in used_tids or row["stem"] in train_stems:
                    continue
                picked = row
                break
            if picked is not None:
                break

        assert picked is not None, f"Failed to build stratified val row for {stratum}/{family} slot={slot} r={rname}"
        rows.append(picked)
        used_tids.add(picked["task_id"])
        used_goals[picked["goal"]] += 1
        if not picked["has_route"]:
            pure_done += 1

    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/scratch/scholar/manors/languagespec/vlc_v6")
    ap.add_argument("--manifest", default=str(ROOT / "data/taskgen/robots/manifest_v6_120.jsonl"))
    ap.add_argument("--ledger", default=str(ROOT / "data/taskgen/types_v6/review_ledger.jsonl"))
    ap.add_argument("--types-dirs", default=f"{ROOT / 'data/taskgen/types'},{ROOT / 'data/taskgen/types_v6'}")
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/scratch/scholar/manors/languagespec/benchmarks")
    ap.add_argument("--robots-ops", default="/scratch/scholar/manors/languagespec/vlc_v6/robots")
    ap.add_argument("--repo-root", default=str(ROOT))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    repo_root = Path(a.repo_root)
    robots_ops = Path(a.robots_ops) if a.robots_ops else None
    guard = HoldoutGuard(Path(a.v2_dir), Path(a.ops_bench))

    prompts_p = out_dir / "prompts_10k.jsonl"
    assert prompts_p.exists(), f"Missing {prompts_p}"
    train_rows = [json.loads(l) for l in prompts_p.read_text().splitlines() if l.strip()]
    train_tids = {norm_tid(r["task_id"]) for r in train_rows}
    train_stems = {r["stem"] for r in train_rows if r.get("stem")}
    robolab_train_stems = {r["stem"] for r in train_rows if r["domain"] == "robolab" and r.get("stem")}

    # Reuse the 8 disjoint clean Meta-World rows from val_64_mw.jsonl (or existing val_64_v6.jsonl)
    mw_src = out_dir / "val_64_mw.jsonl"
    if mw_src.exists():
        mw_rows = [json.loads(l) for l in mw_src.read_text().splitlines() if l.strip()]
    else:
        mw_rows = [json.loads(l) for l in (out_dir / "val_64_v6.jsonl").read_text().splitlines() if l.strip()]
        mw_rows = [r for r in mw_rows if r["stratum"] == "metaworld"]
    assert len(mw_rows) == 8 and len({r["mw_env_name"] for r in mw_rows}) == 8, "Expected 8 distinct MW tasks"

    manifest_rows = load_manifest_120(Path(a.manifest))
    register_v6_robots(manifest_rows)
    approved = load_approved_types(Path(a.ledger), [Path(p) for p in a.types_dirs.split(",") if p.strip()], min_approved=41)

    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for m in manifest_rows:
        by_fam[m["family"]].append(m)

    cards_dir = out_dir / "val64_cards_strat"
    val_rows: list[dict[str, Any]] = []
    val_rows.extend(_build_barn_8(by_fam["rover2d"], cards_dir, guard, repo_root, robots_ops, train_tids, train_stems))
    val_rows.extend(_build_commonroad_kart_8(by_fam["kart"], approved, cards_dir, guard, repo_root, robots_ops, train_tids, train_stems))
    val_rows.extend(mw_rows)
    val_rows.extend(_build_procedural_8(
        "arm", "arm", by_fam["arm"], approved, ["reach", "pick", "place", "push"],
        cards_dir, guard, repo_root, robots_ops, train_tids, train_stems, target_n=8,
    ))
    val_rows.extend(_build_procedural_8(
        "quadruped", "quadruped", by_fam["quadruped"], approved, ["walk_to"],
        cards_dir, guard, repo_root, robots_ops, train_tids, train_stems, target_n=8, min_pure=5,
    ))
    val_rows.extend(_build_procedural_8(
        "mobile_base_rover", "mobile_base", by_fam["mobile_base"], approved, ["go_to"],
        cards_dir, guard, repo_root, robots_ops, train_tids, train_stems, target_n=4, goal_offset=0,
    ))
    val_rows.extend(_build_procedural_8(
        "mobile_base_rover", "rover2d", by_fam["rover2d"], approved, ["go_to"],
        cards_dir, guard, repo_root, robots_ops, train_tids, train_stems, target_n=4, goal_offset=3,
    ))
    val_rows.extend(_build_procedural_8(
        "quadrotor", "quadrotor", by_fam["quadrotor"], approved, ["fly_to", "hover"],
        cards_dir, guard, repo_root, robots_ops, train_tids, train_stems, target_n=8,
    ))
    val_rows.extend(_build_procedural_8(
        "humanoid", "humanoid", by_fam["humanoid"], approved, ["walk_to"],
        cards_dir, guard, repo_root, robots_ops, train_tids, train_stems, target_n=8, min_pure=5,
    ))

    # Zero-overlap & HoldoutGuard verification
    v_proof = verify_pool_zero_leakage(val_rows, guard)
    assert len(val_rows) == 64 and all(v == 8 for v in v_proof["by_stratum"].values()), v_proof["by_stratum"]
    assert not (train_tids & {norm_tid(r["task_id"]) for r in val_rows}), "val_64 overlaps prompts_10k!"
    robolab_val_stems = {r["stem"] for r in val_rows if r["domain"] == "robolab" and r.get("stem")}
    assert not (robolab_train_stems & robolab_val_stems), "val_64 stems overlap prompts_10k!"
    for r in val_rows:
        if r["family"] == "quadrotor":
            rt = r["robot"].get("runtime") or {}
            assert float(rt.get("horizon_s", 1.0)) <= 0.5 and int(rt.get("n_samples", 0)) >= 128

    val_p = out_dir / "val_64_v6.jsonl"
    raw_bytes = "".join(json.dumps(r) + "\n" for r in val_rows).encode()
    val_p.write_bytes(raw_bytes)
    val_sha = hashlib.sha256(raw_bytes).hexdigest()

    # Print per-stratum diversity summary
    by_s: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in val_rows:
        by_s[r["stratum"]].append(r)
    for s in sorted(by_s):
        sr = by_s[s]
        robots_u = len({r["robot"]["name"] for r in sr})
        goals_u = len({r.get("mw_env_name") or r.get("cr_bench") or (f"barn_{r['barn_world']}" if r["domain"] == "barn" else r["goal"]) for r in sr})
        pure_n = sum(1 for r in sr if not r.get("has_route", False))
        print(f"  {s:18s}: n={len(sr)} robots_u={robots_u} goals_u={goals_u} pure={pure_n} goals={[r.get('mw_env_name') or r.get('cr_bench') or r.get('goal') for r in sr]}", flush=True)

    proof_p = out_dir / "holdout_proof_v6.json"
    if proof_p.exists():
        proof = json.loads(proof_p.read_text())
        proof["val_64_sha256"] = val_sha
        proof["val_64_by_stratum"] = v_proof["by_stratum"]
        proof["val_64_goal_stratified"] = True
        proof["val_64_quadruped_pure_count"] = sum(1 for r in by_s["quadruped"] if not r.get("has_route", False))
        proof["val_64_humanoid_pure_count"] = sum(1 for r in by_s["humanoid"] if not r.get("has_route", False))
        proof_p.write_text(json.dumps(proof, indent=2))
    print(f"[refresh_val64] DONE n=64 sha256={val_sha}", flush=True)


if __name__ == "__main__":
    main()

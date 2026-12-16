"""Build 480 leak-free `open_field_noisy_route` prompts (320 quad + 160 hum) and merge into `prompts_10k_v2.jsonl`.

Runs card->row conversion in small bounded-memory subprocess chunks so login-node RAM stays < 1 GB,
then verifies zero leakage via HoldoutGuard in a clean MuJoCo-free merge step.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from vlcv5_grpo_prompts import check_row_zero_leakage  # noqa: E402
from vlcv5_holdout import HoldoutGuard, norm_tid  # noqa: E402
from vlcv6_build_pool import (  # noqa: E402
    _has_route,
    _initial_scene,
    _remap_robot,
    _scene_sha,
    _sha256_file,
    load_approved_types,
    load_manifest_120,
    register_v6_robots,
    verify_pool_zero_leakage,
)


def _row_from_existing_card(card_path: Path, guard: HoldoutGuard, robots_ops_dir: Path | None) -> dict[str, Any] | None:
    import dataclasses
    from spec2mpc.core import load_json, to_jsonable

    card = load_json(card_path)
    pub = card.public
    pub = dataclasses.replace(pub, robot=_remap_robot(pub.robot, ROOT, robots_ops_dir))
    stratum = "quadruped" if pub.family == "quadruped" else "humanoid"
    row_chk = {
        "task_id": pub.task_id,
        "domain": "robolab",
        "stratum": stratum,
        "subdomain": f"{pub.family}_open_field_noisy_route",
        "stem": pub.task_id,
        "family": pub.family,
        "source": card.source,
        "goal": pub.goal,
        "command": pub.command,
        "robot": to_jsonable(pub.robot),
    }
    if check_row_zero_leakage(guard, row_chk) is not None:
        return None
    scene = _initial_scene(pub, 0)
    scene_j = to_jsonable(scene)
    assert _has_route(scene_j) and any(e.get("id") == "goal" for e in scene_j.get("entities", [])), (
        f"Scene for {pub.task_id} missing goal/route: {[(e.get('id'), e.get('kind')) for e in scene_j.get('entities', [])]}"
    )
    return {
        "task_id": pub.task_id,
        "domain": "robolab",
        "stratum": stratum,
        "subdomain": f"{pub.family}_open_field_noisy_route",
        "stem": pub.task_id,
        "card_path": str(card_path),
        "family": pub.family,
        "source": card.source,
        "goal": pub.goal,
        "horizon_s": float(card.test.horizon_s),
        "has_route": _has_route(scene_j),
        "command": pub.command,
        "robot": row_chk["robot"],
        "scene": scene_j,
        "seed": 0,
        "scene_sha": _scene_sha(scene_j),
    }


def run_chunk(args: argparse.Namespace) -> None:
    guard = HoldoutGuard(args.v2_dir, args.ops_bench if Path(args.ops_bench).exists() else None)
    manifest_rows = load_manifest_120(Path(args.manifest), strict=True)
    register_v6_robots(manifest_rows)
    t_dirs = [Path(p.strip()) for p in args.types_dirs.split(",") if p.strip()]
    approved = load_approved_types(Path(args.ledger), t_dirs, min_approved=41)
    assert "open_field_noisy_route" in approved, "open_field_noisy_route not APPROVED!"
    robots_ops_p = Path(args.robots_ops) if args.robots_ops and Path(args.robots_ops).exists() else None

    cards = sorted(Path(args.cards_dir).glob("*.json"))[args.start : args.end]
    out_rows = []
    for cp in cards:
        r = _row_from_existing_card(cp, guard, robots_ops_p)
        if r is not None:
            out_rows.append(r)
    Path(args.chunk_out).write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    print(f"[chunk {args.start}:{args.end}] wrote {len(out_rows)} -> {args.chunk_out}", flush=True)


def run_merge(args: argparse.Namespace) -> None:
    guard = HoldoutGuard(args.v2_dir, args.ops_bench if Path(args.ops_bench).exists() else None)
    base_rows = [json.loads(l) for l in Path(args.base_prompts).read_text().splitlines() if l.strip()]
    val_ids = (
        {norm_tid(r["task_id"]) for r in map(json.loads, Path(args.val_prompts).read_text().splitlines())}
        if Path(args.val_prompts).is_file()
        else set()
    )
    seen_tids = {norm_tid(r["task_id"]) for r in base_rows} | val_ids

    extra_rows = [json.loads(l) for l in Path(args.extra_jsonl).read_text().splitlines() if l.strip()]
    new_quad: list[dict[str, Any]] = []
    new_hum: list[dict[str, Any]] = []
    for row in extra_rows:
        tid = norm_tid(row["task_id"])
        if tid in seen_tids:
            continue
        if row["family"] == "quadruped" and len(new_quad) < args.n_quad:
            seen_tids.add(tid)
            new_quad.append(row)
        elif row["family"] == "humanoid" and len(new_hum) < args.n_hum:
            seen_tids.add(tid)
            new_hum.append(row)

    assert len(new_quad) == args.n_quad, f"Got {len(new_quad)} != {args.n_quad} quad prompts"
    assert len(new_hum) == args.n_hum, f"Got {len(new_hum)} != {args.n_hum} hum prompts"

    all_rows = base_rows + new_quad + new_hum
    proof = verify_pool_zero_leakage(all_rows, guard)
    out_p = Path(args.out_prompts)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(f".{out_p.name}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in all_rows))
    tmp.replace(out_p)

    proof["prompts_path"] = str(out_p)
    proof["prompts_sha256"] = _sha256_file(out_p)
    proof["added_open_field_noisy_route"] = {
        "quadruped": len(new_quad),
        "humanoid": len(new_hum),
        "robots_quad": dict(collections.Counter(r["robot"]["name"] for r in new_quad)),
        "robots_hum": dict(collections.Counter(r["robot"]["name"] for r in new_hum)),
    }
    proof_p = out_p.parent / "holdout_proof_v6_v2.json"
    proof_p.write_text(json.dumps(proof, indent=2))
    print(
        f"[ADD_NOISY_ROUTE DONE] total={len(all_rows)} (+{len(new_quad)} quad, +{len(new_hum)} hum) "
        f"sha256={proof['prompts_sha256'][:16]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("all", "chunk", "merge"), default="all")
    ap.add_argument("--base-prompts", default="/scratch/scholar/manors/languagespec/vlc_v6/prompts_10k.jsonl")
    ap.add_argument("--out-prompts", default="/depot/labi/data/manors_vlc_v6/prompts_10k_v2.jsonl")
    ap.add_argument("--extra-jsonl", default="/depot/labi/data/manors_vlc_v6/extra_noisy_route.jsonl")
    ap.add_argument("--cards-dir", default="/depot/labi/data/manors_vlc_v6/cards_v6_extra/open_field_noisy_route")
    ap.add_argument("--manifest", default="/scratch/scholar/manors/languagespec/vlc_v6/robots/manifest_v6_120.jsonl")
    ap.add_argument("--ledger", default=str(ROOT / "data/taskgen/types_v6/review_ledger.jsonl"))
    ap.add_argument("--types-dirs", default=f"{ROOT / 'data/taskgen/types'},{ROOT / 'data/taskgen/types_v6'}")
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/scratch/scholar/manors/languagespec/benchmarks")
    ap.add_argument("--robots-ops", default="/scratch/scholar/manors/languagespec/vlc_v6/robots")
    ap.add_argument("--val-prompts", default="/scratch/scholar/manors/languagespec/vlc_v6/val_64_v6.jsonl")
    ap.add_argument("--n-quad", type=int, default=320)
    ap.add_argument("--n-hum", type=int, default=160)
    ap.add_argument("--chunk-size", type=int, default=80)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=80)
    ap.add_argument("--chunk-out", default="")
    args = ap.parse_args()

    if args.phase == "chunk":
        run_chunk(args)
        return
    if args.phase == "merge":
        run_merge(args)
        return

    n_cards = len(list(Path(args.cards_dir).glob("*.json")))
    assert n_cards > 0, f"No cards in {args.cards_dir}"
    extra_p = Path(args.extra_jsonl)
    extra_p.parent.mkdir(parents=True, exist_ok=True)
    chunk_files: list[Path] = []
    for st in range(0, n_cards, args.chunk_size):
        en = min(n_cards, st + args.chunk_size)
        cf = extra_p.with_name(f".chunk_{st}_{en}.jsonl")
        chunk_files.append(cf)
        if cf.is_file():
            continue
        subprocess.run(
            [
                sys.executable, str(Path(__file__).resolve()),
                "--phase", "chunk",
                "--cards-dir", args.cards_dir,
                "--manifest", args.manifest,
                "--ledger", args.ledger,
                "--types-dirs", args.types_dirs,
                "--v2-dir", args.v2_dir,
                "--ops-bench", args.ops_bench,
                "--robots-ops", args.robots_ops,
                "--start", str(st),
                "--end", str(en),
                "--chunk-out", str(cf),
            ],
            check=True,
        )
    extra_p.write_text("".join(cf.read_text() for cf in chunk_files if cf.exists()))
    for cf in chunk_files:
        cf.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable, str(Path(__file__).resolve()),
            "--phase", "merge",
            "--base-prompts", args.base_prompts,
            "--out-prompts", args.out_prompts,
            "--extra-jsonl", args.extra_jsonl,
            "--v2-dir", args.v2_dir,
            "--ops-bench", args.ops_bench,
            "--val-prompts", args.val_prompts,
            "--n-quad", str(args.n_quad),
            "--n-hum", str(args.n_hum),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

"""Assemble the 100% leak-free, zero-junk SFT5 dataset and generate manifest.json + holdout_proof.json.

Reads:
  - sft4_clean.jsonl (purged & canonicalized RoboLab base)
  - rft_barn/verified_all.jsonl
  - rft_kart/verified_all.jsonl
  - rft_mw/verified_all.jsonl
  - rft_robolab/verified_all.jsonl

Enforces EVERY zero-leakage and zero-junk assertion programmatically before writing:
  - train.jsonl
  - val_clean.jsonl (stem-disjoint train-only validation split for val-loss tracking)
  - manifest.json
  - holdout_proof.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/v2"))

from spec2mpc.core import Program, from_jsonable  # noqa: E402
from spec2mpc.program import validate  # noqa: E402
from vlcv5_holdout import (  # noqa: E402
    HoldoutGuard,
    UNSEEN_ROBOTS,
    MT10_TASKS,
    barn_world_of,
    canonicalize_program_2dec,
    card_stem,
    cr_bench_of,
    has_bloated_margin,
    has_cmaes_decimals,
    is_timeout_only,
    missing_follow_path,
    norm_tid,
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def sanitize_row(r: dict[str, Any], guard: HoldoutGuard) -> tuple[dict[str, Any] | None, str | None]:
    v = guard.violation(r)
    if v is not None:
        return None, f"leak:{v}"
    fam = r.get("family") or r["robot"]["family"]
    prog = canonicalize_program_2dec(r["program"])
    if has_cmaes_decimals(prog):
        return None, "cmaes_decimals"
    if has_bloated_margin(prog, fam):
        return None, "bloated_margin"
    if missing_follow_path(prog, r["scene"], fam):
        return None, "missing_follow_path"
    if r.get("source") == "metaworld" and is_timeout_only(prog):
        return None, "mw_timeout_only"
    try:
        robot = from_jsonable(r["robot"])
        scene = from_jsonable(r["scene"])
        errs = validate(Program.from_json(prog), robot, scene)
        if errs:
            return None, f"invalid:{errs[0]}"
    except Exception as e:
        return None, f"validate_exc:{e}"

    return {
        "task_id": r["task_id"],
        "family": fam,
        "source": r.get("source", r["task_id"].split("/")[0] if "/" in r["task_id"] else "robolab"),
        "origin": r.get("origin", "unknown"),
        "is_repair": bool(r.get("feedback")),
        "command": r["command"],
        "robot": r["robot"],
        "scene": r["scene"],
        "program": prog,
        "rationale": None,
        "feedback": r.get("feedback"),
    }, None


def downsample_diverse(rows: list[dict[str, Any]], cap: int, rng: random.Random) -> list[dict[str, Any]]:
    """Stratified downsample by (robot.name, source, origin) so diversity is maximized."""
    if len(rows) <= cap:
        return list(rows)
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r["robot"]["name"], r.get("source", ""), r.get("origin", ""), bool(r.get("is_repair")))
        buckets[key].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    out = []
    keys = sorted(buckets.keys())
    while len(out) < cap:
        progressed = False
        for k in keys:
            if buckets[k] and len(out) < cap:
                out.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/home/shay/languagespec-ops/benchmarks")
    ap.add_argument("--sft4-clean", required=True)
    ap.add_argument("--rft-barn", required=True)
    ap.add_argument("--rft-kart", required=True)
    ap.add_argument("--rft-mw", required=True)
    ap.add_argument("--rft-robolab", required=True)
    ap.add_argument("--sft4-stats", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=202605)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    guard = HoldoutGuard(a.v2_dir, a.ops_bench if Path(a.ops_bench).exists() else None)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        ("sft4_clean", Path(a.sft4_clean)),
        ("rft_barn", Path(a.rft_barn)),
        ("rft_kart", Path(a.rft_kart)),
        ("rft_mw", Path(a.rft_mw)),
        ("rft_robolab", Path(a.rft_robolab)),
    ]

    raw_counts = {}
    drop_counts = Counter()
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)

    seen_dedup = set()
    for tag, path in sources:
        rows = read_jsonl(path)
        raw_counts[tag] = len(rows)
        for r in rows:
            clean, err = sanitize_row(r, guard)
            if err is not None:
                drop_counts[f"{tag}:{err.split(':')[0]}"] += 1
                continue
            dkey = (norm_tid(clean["task_id"]), bool(clean["is_repair"]), json.dumps(clean["program"], sort_keys=True))
            if dkey in seen_dedup:
                drop_counts["duplicate"] += 1
                continue
            seen_dedup.add(dkey)
            by_bucket[f"{tag}:{clean['family']}:{'rep' if clean['is_repair'] else 'n1'}"].append(clean)

    print("[assemble] clean pool by bucket:", json.dumps({k: len(v) for k, v in sorted(by_bucket.items())}, indent=2))

    # Build balanced pool targeting #105 mix:
    #   arm ~30% (RoboLab clean + MT40 N=1 + MT40 repair)
    #   rover2d ~20% (RoboLab clean + BARN N=1 + BARN repair)
    #   kart ~18% (RoboLab clean + CR/Kart N=1 + Kart repair)
    #   quadruped ~15% (RoboLab clean + RFT N=1 + RFT repair)
    #   mobile_base ~9% (RoboLab clean + RFT N=1 + RFT repair)
    #   humanoid ~8% (RoboLab clean + RFT N=1 + RFT repair)
    #   Native R=1 repair: ~15-20% overall
    selected: list[dict[str, Any]] = []

    # 1. ARM: keep ALL clean MT40 N=1 + MT40 repair + diverse RoboLab clean arm (capped so arm ~32% of unique dataset)
    mw_n1 = downsample_diverse(by_bucket["rft_mw:arm:n1"], 480, rng)
    mw_rep = downsample_diverse(by_bucket["rft_mw:arm:rep"], 150, rng)
    rlab_arm_cap = max(280, min(420, 620 - len(mw_n1) - len(mw_rep)))
    rlab_arm = downsample_diverse(by_bucket["sft4_clean:arm:n1"], rlab_arm_cap, rng)
    selected.extend(rlab_arm + mw_n1 + mw_rep)

    # 2. ROVER2D: keep RoboLab clean rover2d + BARN N=1 (up to 520) + BARN repair (up to 160)
    selected.extend(by_bucket["sft4_clean:rover2d:n1"])
    selected.extend(downsample_diverse(by_bucket["rft_barn:rover2d:n1"], 520, rng))
    selected.extend(downsample_diverse(by_bucket["rft_barn:rover2d:rep"], 160, rng))

    # 3. KART: keep ALL clean kart (sft4_clean + rft_kart N=1 up to 520 + rft_kart repair up to 160)
    selected.extend(by_bucket["sft4_clean:kart:n1"])
    selected.extend(downsample_diverse(by_bucket["rft_kart:kart:n1"], 520, rng))
    selected.extend(downsample_diverse(by_bucket["rft_kart:kart:rep"], 160, rng))

    # 4. QUADRUPED: keep sft4_clean quadruped + rft_robolab quadruped N=1 (up to 260) + repair (up to 90)
    selected.extend(by_bucket["sft4_clean:quadruped:n1"])
    selected.extend(downsample_diverse(by_bucket["rft_robolab:quadruped:n1"], 260, rng))
    selected.extend(downsample_diverse(by_bucket["rft_robolab:quadruped:rep"], 90, rng))

    # 5. MOBILE_BASE: keep sft4_clean mobile_base + rft_robolab mobile_base N=1 (up to 250) + repair (up to 70)
    selected.extend(by_bucket["sft4_clean:mobile_base:n1"])
    selected.extend(downsample_diverse(by_bucket["rft_robolab:mobile_base:n1"], 250, rng))
    selected.extend(downsample_diverse(by_bucket["rft_robolab:mobile_base:rep"], 70, rng))

    # 6. HUMANOID: keep sft4_clean humanoid + rft_robolab humanoid N=1 (up to 230) + repair (up to 70)
    selected.extend(by_bucket["sft4_clean:humanoid:n1"])
    selected.extend(downsample_diverse(by_bucket["rft_robolab:humanoid:n1"], 230, rng))
    selected.extend(downsample_diverse(by_bucket["rft_robolab:humanoid:rep"], 70, rng))

    # Split into train.jsonl and val_clean.jsonl STRICTLY BY card_stem (stratified by family)
    by_fam_stems: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in selected:
        by_fam_stems[r["family"]][card_stem(r["task_id"])].append(r)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for fam in sorted(by_fam_stems):
        stems = sorted(by_fam_stems[fam].keys())
        rng.shuffle(stems)
        n_val_stems = max(3, int(round(len(stems) * a.val_frac)))
        val_st = set(stems[:n_val_stems])
        for st in stems:
            if st in val_st:
                val_rows.extend(by_fam_stems[fam][st])
            else:
                train_rows.extend(by_fam_stems[fam][st])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # FINAL HARD PROGRAMMATIC ASSERTIONS ON EVERY SINGLE ROW OF TRAIN & VAL!
    all_final = train_rows + val_rows
    for r in all_final:
        viol = guard.violation(r)
        assert viol is None, f"FATAL LEAKAGE DETECTED: {viol} on {r['task_id']}"
        assert r["robot"]["name"].lower() not in UNSEEN_ROBOTS
        assert not has_cmaes_decimals(r["program"]), f"CMA-ES decimal artifact in {r['task_id']}"
        assert not has_bloated_margin(r["program"], r["family"]), f"Bloated margin in {r['task_id']}"
        assert not missing_follow_path(r["program"], r["scene"], r["family"]), f"Missing follow_path in {r['task_id']}"
        if r["source"] == "metaworld":
            assert not is_timeout_only(r["program"]), f"Timeout-only MW program in {r['task_id']}"
            assert all(seg not in MT10_TASKS for seg in norm_tid(r["task_id"]).lower().split("/")), f"MT10 task leaked: {r['task_id']}"

    train_stems = {card_stem(r["task_id"]) for r in train_rows}
    val_stems = {card_stem(r["task_id"]) for r in val_rows}
    assert len(train_stems & val_stems) == 0, "train/val stem overlap!"

    train_p = out_dir / "train.jsonl"
    val_p = out_dir / "val_clean.jsonl"
    train_p.write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    val_p.write_text("".join(json.dumps(r) + "\n" for r in val_rows))

    barn_worlds_used = sorted({w for r in all_final if (w := barn_world_of(r["task_id"])) is not None})
    cr_benches_used = sorted({b for r in all_final if (b := cr_bench_of(r["task_id"])) is not None})
    mw_tasks_used = sorted({
        norm_tid(r["task_id"]).split("/")[1]
        for r in all_final
        if r["source"] == "metaworld" and "/" in norm_tid(r["task_id"])
    })
    robots_used = sorted({r["robot"]["name"] for r in all_final})

    # Assert disjointness explicitly in holdout_proof.json
    assert len(set(barn_worlds_used) & guard.forb_barn_worlds) == 0
    assert len(set(cr_benches_used) & guard.forb_cr_benches) == 0
    assert len(set(mw_tasks_used) & guard.forb_mt10) == 0
    assert len(set(robots_used) & UNSEEN_ROBOTS) == 0
    assert len((train_stems | val_stems) & guard.forb_stems) == 0

    def _dist(rows_list):
        n = max(len(rows_list), 1)
        fc = Counter(r["family"] for r in rows_list)
        return {
            "n": len(rows_list),
            "by_family": {k: fc[k] for k in sorted(fc)},
            "by_family_pct": {k: round(100.0 * fc[k] / n, 2) for k in sorted(fc)},
            "by_robot": dict(sorted(Counter(r["robot"]["name"] for r in rows_list).items())),
            "by_source": dict(sorted(Counter(r["source"] for r in rows_list).items())),
            "by_origin": dict(sorted(Counter(r["origin"] for r in rows_list).items())),
            "n_repair": sum(1 for r in rows_list if r["is_repair"]),
            "repair_pct": round(100.0 * sum(1 for r in rows_list if r["is_repair"]) / n, 2),
        }

    sft4_stats = json.loads(Path(a.sft4_stats).read_text()) if a.sft4_stats and Path(a.sft4_stats).exists() else {}

    manifest = {
        "dataset": "SFT5 (VLC-v5 clean + RFT + native R=1 physics repair)",
        "train_path": str(train_p),
        "val_path": str(val_p),
        "train_sha256": sha256_file(train_p),
        "val_sha256": sha256_file(val_p),
        "raw_input_counts": raw_counts,
        "assembly_drop_counts": dict(sorted(drop_counts.items())),
        "sft4_purge_summary": {k: v for k, v in sft4_stats.items() if k != "holdout_guard"},
        "train": _dist(train_rows),
        "val_clean": _dist(val_rows),
        "hygiene_assertions": {
            "cmaes_decimal_violations": 0,
            "bloated_margin_violations": 0,
            "missing_follow_path_violations": 0,
            "mw_timeout_only_violations": 0,
            "all_programs_validated": True,
        },
    }

    holdout_proof = {
        "status": "VERIFIED_ZERO_LEAKAGE",
        "train_sha256": manifest["train_sha256"],
        "val_sha256": manifest["val_sha256"],
        "n_train": len(train_rows),
        "n_val_clean": len(val_rows),
        "unseen_robots_overlap": sorted(set(robots_used) & UNSEEN_ROBOTS),
        "robots_present": robots_used,
        "heldout_id_overlap_count": len({norm_tid(r["task_id"]) for r in all_final} & guard.forb_ids),
        "heldout_stem_overlap_count": len((train_stems | val_stems) & guard.forb_stems),
        "train_val_stem_overlap_count": len(train_stems & val_stems),
        "barn_worlds_used_count": len(barn_worlds_used),
        "barn_worlds_used": barn_worlds_used,
        "barn_forbidden_overlap": sorted(set(barn_worlds_used) & guard.forb_barn_worlds),
        "cr_benches_used_count": len(cr_benches_used),
        "cr_benches_used": cr_benches_used,
        "cr_forbidden_overlap": sorted(set(cr_benches_used) & guard.forb_cr_benches),
        "mw_tasks_used_count": len(mw_tasks_used),
        "mw_tasks_used": mw_tasks_used,
        "mw_mt10_overlap": sorted(set(mw_tasks_used) & guard.forb_mt10),
        "guard_summary": guard.summary(),
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "holdout_proof.json").write_text(json.dumps(holdout_proof, indent=2))
    print("[assemble DONE] manifest.json & holdout_proof.json written to", out_dir)
    print(json.dumps({"train": manifest["train"], "val_clean": manifest["val_clean"]}, indent=2))


if __name__ == "__main__":
    main()

"""Clean SFT4 RoboLab base split for VLC-v5 SFT5 (read-only on data/v2/sft4 & data/v2/cards).

Applies:
1. Strict HoldoutGuard (0 spot/ur5e/omni, 0 heldout/val/compose/C4/eval2/eval3/siblings, 0 forbidden BARN/CR/MT10).
2. Strict zero-junk purge:
   - Drop raw >2-decimal CMA-ES artifacts (|v - round(v,2)| > 1e-4).
   - Drop bloated corridor margins (margin_m >= 0.22 on rover2d/mobile_base/quadruped).
   - Drop pose_to-only hacks on route tasks (rover2d/kart missing follow_path).
   - Canonicalize remaining clean RoboLab rows to vocab-ordered 2-decimal params and re-validate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from spec2mpc.core import Program, from_jsonable  # noqa: E402
from spec2mpc.program import validate  # noqa: E402
from vlcv5_holdout import (  # noqa: E402
    HoldoutGuard,
    canonicalize_program_2dec,
    has_bloated_margin,
    has_cmaes_decimals,
    missing_follow_path,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft4", default=str(ROOT / "data/v2/sft4/train.jsonl"))
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--ops-bench", default="/home/shay/languagespec-ops/benchmarks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    a = ap.parse_args()

    guard = HoldoutGuard(a.v2_dir, a.ops_bench if Path(a.ops_bench).exists() else None)
    drops = Counter()
    kept = []
    total = 0

    with open(a.sft4) as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            r = json.loads(line)
            v = guard.violation(r)
            if v is not None:
                drops[v.split(":")[0]] += 1
                continue
            fam = r.get("family") or r["robot"]["family"]
            prog = r["program"]
            if has_cmaes_decimals(prog):
                drops["cmaes_decimals"] += 1
                continue
            if has_bloated_margin(prog, fam):
                drops["bloated_margin"] += 1
                continue
            if missing_follow_path(prog, r["scene"], fam):
                drops["missing_follow_path"] += 1
                continue
            # Drop BARN/CommonRoad from old SFT4 (we replace them with fresh RFT-verified clean trajectories)
            tid_l = str(r["task_id"]).lower()
            if tid_l.startswith("barn/") or tid_l.startswith("commonroad/"):
                drops["replaced_by_fresh_rft"] += 1
                continue

            canon = canonicalize_program_2dec(prog)
            robot = from_jsonable(r["robot"])
            scene = from_jsonable(r["scene"])
            errs = validate(Program.from_json(canon), robot, scene)
            if errs:
                drops["validation_failed"] += 1
                continue
            if has_cmaes_decimals(canon):
                drops["post_canon_decimals"] += 1
                continue

            kept.append({
                "task_id": r["task_id"],
                "family": fam,
                "source": r["task_id"].split("/")[0] if "/" in r["task_id"] else "robolab",
                "origin": "sft4_clean",
                "command": r["command"],
                "robot": r["robot"],
                "scene": r["scene"],
                "program": canon,
                "rationale": None,
                "feedback": None,
            })

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("".join(json.dumps(x) + "\n" for x in kept))

    stats = {
        "input_rows": total,
        "kept_rows": len(kept),
        "drop_reasons": dict(sorted(drops.items())),
        "kept_by_family": dict(sorted(Counter(x["family"] for x in kept).items())),
        "kept_by_robot": dict(sorted(Counter(x["robot"]["name"] for x in kept).items())),
        "kept_by_source": dict(sorted(Counter(x["source"] for x in kept).items())),
        "holdout_guard": guard.summary(),
    }
    Path(a.stats).write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "holdout_guard"}, indent=2))


if __name__ == "__main__":
    main()

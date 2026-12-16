"""EVAL3 (NAV) label yield: cards generated / oracle success / released / approved per family, for the NAV cards
(~/languagespec-ops/nav/new/index.jsonl, oracle round r1_nav) and the orphaned CARDS records released by the fixed
collector (r1_cards, review batch b132). Writes data/previews/v2_eval3/yield.png and data/v2/eval3/yield.json.

Usage: PYTHONPATH=. .venv/bin/python scripts/v2/eval3_yield.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v2"))
from sft0 import latest_verdicts  # noqa: E402

OPS = Path.home() / "languagespec-ops"
FAMS = ["humanoid", "kart", "mobile_base", "quadruped", "rover2d"]
TARGET = {"quadruped": 100, "rover2d": 100, "humanoid": 60, "kart": 40, "mobile_base": 40}


def main() -> None:
    lv = latest_verdicts()
    idx = [json.loads(l) for l in (OPS / "nav/new/index.jsonl").read_text().splitlines() if l.strip()]
    fam = {r["task_id"]: r["family"] for r in idx}
    gen = Counter(fam.values())
    succ = Counter()
    for f in (OPS / "nav/oracle/r1_nav").glob("*.json"):
        r = json.loads(f.read_text())
        if (r.get("best_score") or {}).get("success") and r.get("status") != "failed":
            succ[r["family"]] += 1
    rel, appr = Counter(), Counter()
    for f in (ROOT / "data/v2/oracle/r1_nav").glob("*.json"):
        t = json.loads(f.read_text())["task_id"]
        rel[fam[t]] += 1
        v = lv.get(t, ({}, None))[0]
        appr[fam[t]] += v.get("verdict") == "approve"
    b132 = json.loads((OPS / "r3/batches/b132.json").read_text())
    snap = {o["stem"]: o for o in json.loads((OPS / "r3/batches/b132.snap.json").read_text())}
    orel, oappr = Counter(), Counter()
    for s, v in b132.items():
        orel[snap[s]["family"]] += 1
        oappr[snap[s]["family"]] += v[0] == "approve"
    out = {f: {"generated": gen[f], "oracle_success": succ[f], "released": rel[f], "approved": appr[f],
               "orphan_released": orel[f], "orphan_approved": oappr[f], "target": TARGET[f]} for f in FAMS}
    (ROOT / "data/v2/eval3").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/v2/eval3/yield.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

    stages = [("generated", "#cbd5e0"), ("oracle_success", "#90cdf4"), ("released", "#3182ce"), ("approved", "#2c5282")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / (len(stages) + 1)
    for i, (k, c) in enumerate(stages):
        xs = [j + (i - len(stages) / 2) * w for j in range(len(FAMS))]
        ys = [out[f][k] for f in FAMS]
        ax.bar(xs, ys, w, color=c, label=k.replace("_", " ") + " (NAV cards)")
        for x, y in zip(xs, ys):
            ax.text(x, y, str(y), ha="center", va="bottom", fontsize=6)
    xs = [j + (len(stages) / 2) * w for j in range(len(FAMS))]
    ax.bar(xs, [out[f]["orphan_released"] for f in FAMS], w, color="#fbd38d", label="released (orphan CARDS)")
    ax.bar(xs, [out[f]["orphan_approved"] for f in FAMS], w, color="#dd6b20", label="approved (orphan CARDS)")
    for x, f in zip(xs, FAMS):
        if out[f]["orphan_released"]:
            ax.text(x, out[f]["orphan_released"], str(out[f]["orphan_approved"]), ha="center", va="bottom", fontsize=6)
    for j, f in enumerate(FAMS):
        ax.hlines(TARGET[f], j - 0.45, j + 0.45, color="#e53e3e", lw=1, ls="--", label="target approved" if j == 0 else None)
    ax.set_xticks(range(len(FAMS)))
    ax.set_xticklabels(FAMS)
    ax.set_ylabel("cards")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    (ROOT / "data/previews/v2_eval3").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "data/previews/v2_eval3/yield.png", dpi=150)


if __name__ == "__main__":
    main()

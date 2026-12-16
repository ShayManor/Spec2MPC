"""RoboLab-120 results: success rate with a Wilson 95% CI, per-category and per-difficulty rates, wall-clock per
episode, and the leaderboard figure. Categories and difficulty come from RoboLab's task_table.csv (attributes ->
competency via robolab.constants.BENCHMARK_TASK_CATEGORIES, copied below).
usage: python report.py --rows R/robolab/spec2mpc.jsonl --traces R/trace --table task_table.csv --out fig.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# overall success rate (%) from https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html, 2026-11-18
LEADERBOARD = {"AMP1": 86.0, "SenseNova-RoboRSI": 57.1, "Lakeside": 51.0, "BiMind v0.5": 49.2, "Praxis-1": 46.2,
               "pi0.5": 28.0, "GR00T N1.6": 7.2}
COMPETENCY = {"Visual": {"color", "semantics", "size"},
              "Relational": {"spatial", "conjunction", "counting"},
              "Procedural": {"affordance", "reorientation", "stacking", "sorting"}}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True)
    p.add_argument("--traces", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = {}
    for x in Path(a.rows).read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            rows[r["task"]] = r
    meta = {r["task_name"].split(" ")[0]: r for r in csv.DictReader(open(a.table))}
    k, n = sum(bool(r["success"]) for r in rows.values()), len(rows)
    lo, hi = wilson(k, n)
    print(f"overall {k}/{n} = {100 * k / max(n, 1):.1f}% (Wilson 95% CI {100 * lo:.1f} to {100 * hi:.1f})")
    groups: dict[str, list[bool]] = {}
    for t, r in rows.items():
        attrs = {s.strip() for s in meta[t]["attributes"].split(",") if s.strip()}
        for c, keys in COMPETENCY.items():
            if attrs & keys:
                groups.setdefault(c, []).append(bool(r["success"]))
        groups.setdefault(meta[t]["difficulty_label"], []).append(bool(r["success"]))
    for g, v in groups.items():
        print(f"{g}: {sum(v)}/{len(v)} = {100 * sum(v) / len(v):.1f}%")
    walls = [json.loads(f.read_text())["wall_s"] for f in Path(a.traces).glob("*.json")]
    if walls:
        walls.sort()
        print(f"wall per episode: mean {sum(walls) / len(walls):.0f} s, median {walls[len(walls) // 2]:.0f} s")
    ours = 100 * k / max(n, 1)
    ent = sorted({**LEADERBOARD, "Spec2MPC (ours)": ours}.items(), key=lambda e: e[1])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    cols = ["#d95f02" if name.startswith("Spec2MPC") else "#9e9e9e" for name, _ in ent]
    ax.barh([e[0] for e in ent], [e[1] for e in ent], color=cols)
    i = [e[0] for e in ent].index("Spec2MPC (ours)")
    ax.errorbar([ours], [i], xerr=[[ours - 100 * lo], [100 * hi - ours]], color="black", capsize=3, lw=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("RoboLab-120 success rate (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)


if __name__ == "__main__":
    main()

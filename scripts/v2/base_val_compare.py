"""Val pass rate by family for the baselines, SFT1, SFT2 and the oracle on the 40 SFT1 val cards (same closed-loop check).

Each input is a summ.py json {family: {n, pass, rows}}; a missing file leaves that method's slot empty (SFT2 until its
check lands). Prints totals with Wilson 95% CIs and writes data/previews/v2_baselines/val_compare.png.

Usage: python scripts/v2/base_val_compare.py [--sft2 data/v2/sft2/val_check_model.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
B, S1 = ROOT / "data/v2/baselines", ROOT / "data/v2/sft1"
METHODS = [  # (label, default json, color)
    ("default", B / "val_check_default.json", "#cbd5e0"),
    ("nn_retrieval", B / "val_check_nn.json", "#a0aec0"),
    ("zero_shot", B / "val_check_zero_shot.json", "#718096"),
    ("SFT1", S1 / "val_check_model.json", "#2b6cb0"),
    ("SFT2", None, "#805ad5"),
    ("oracle", S1 / "val_check_oracle.json", "#38a169"),
]
FAMS = ["kart", "humanoid", "quadruped", "rover2d"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft2", default="")
    ap.add_argument("--out", default=str(ROOT / "data/previews/v2_baselines/val_compare.png"))
    a = ap.parse_args()
    res = {}
    for name, path, _ in METHODS:
        path = Path(a.sft2) if name == "SFT2" and a.sft2 else path
        if path is not None and path.exists():
            res[name] = json.loads(path.read_text())
    n = {f: next(r[f]["n"] for r in res.values()) for f in FAMS}
    groups = FAMS + ["all"]
    tot = {}
    for name, r in res.items():
        k, m = sum(r[f]["pass"] for f in FAMS), sum(r[f]["n"] for f in FAMS)
        assert all(r[f]["n"] == n[f] for f in FAMS), name
        tot[name] = (k, m, *wilson(k, m))
        print(f"{name:13s} {k:2d}/{m}  {k / m:.0%}  Wilson95 [{tot[name][2]:.2f}, {tot[name][3]:.2f}]  " +
              " ".join(f"{f} {r[f]['pass']}/{r[f]['n']}" for f in FAMS))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / len(METHODS)
    for i, (name, _, col) in enumerate(METHODS):
        xs = [g + (i - (len(METHODS) - 1) / 2) * w for g in range(len(groups))]
        if name not in res:
            continue  # slot kept empty (not run yet / not available)
        r = res[name]
        ys = [r[f]["pass"] / r[f]["n"] for f in FAMS] + [tot[name][0] / tot[name][1]]
        ax.bar(xs, ys, w, color=col, label=name)
        for x, y in zip(xs, ys):
            if y == 0:  # a zero bar is invisible; mark it so it reads as "ran, 0 passes"
                ax.text(x, 0.01, "0", ha="center", va="bottom", fontsize=7, color=col)
        lo, hi = tot[name][2], tot[name][3]
        ax.errorbar(xs[-1], ys[-1], yerr=[[ys[-1] - lo], [hi - ys[-1]]], color="#2d3748", lw=1, capsize=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{f}\nn={n[f]}" for f in FAMS] + [f"all\nn={sum(n.values())}"])
    ax.set_ylabel("val pass rate")
    ax.set_ylim(0, 1.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=len(res), loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()

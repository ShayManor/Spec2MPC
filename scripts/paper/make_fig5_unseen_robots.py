"""Generate Figure 5: Zero-Shot Embodiment Generalization (SFT-HR, 0 Training Episodes) (300 DPI PNG + PDF)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VLC_GREEN = "#16a34a"
VLC_GREEN_DARK = "#14532d"


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bar_color(lbl: str) -> str:
    lo = lbl.lower()
    if "adaptive vlc" in lo or "sft-hr" in lo or "sfthr" in lo:
        return VLC_GREEN
    if "oap" in lo or "few-shot" in lo or "gpt" in lo or "qwen" in lo:
        return "#dc2626"
    if "nn-hr" in lo or "nn " in lo:
        return "#f59e0b"
    return "#3b82f6"


def render_fig5(spec: dict[str, Any], out_stem: str = "fig5_unseen_robots"):
    """spec = {'robots': [{'title', 'subtitle', 'entries': [{'label','pass','n','rate','coll'}], 'seen_ref': float|None}]}"""
    robots = spec["robots"]
    fig, axes = plt.subplots(1, len(robots), figsize=(10.8, 3.85), dpi=300, sharey=True)
    if len(robots) == 1:
        axes = [axes]

    for idx, (ax, rob) in enumerate(zip(axes, robots)):
        entries = rob["entries"]
        labels = [e["label"] for e in entries]
        rates = [100.0 * (e["pass"] / e["n"] if "pass" in e and e.get("n") else e["rate"]) for e in entries]
        yerr_lo, yerr_hi = [], []
        for e, r in zip(entries, rates):
            if "pass" in e and e.get("n"):
                lo, hi = wilson_ci(int(e["pass"]), int(e["n"]))
                lo, hi = 100.0 * lo, 100.0 * hi
            else:
                lo, hi = r, r
            yerr_lo.append(max(0.0, r - lo))
            yerr_hi.append(max(0.0, hi - r))

        x = np.arange(len(entries))
        cols = [bar_color(l) for l in labels]
        bars = ax.bar(x, rates, width=0.62, color=cols, edgecolor="#0f172a", lw=0.75, zorder=3)
        ax.errorbar(x, rates, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#334155",
                    elinewidth=1.0, capsize=2.8, capthick=0.9, zorder=4)

        for bar, lbl in zip(bars, labels):
            if "sft-hr" in lbl.lower() or "adaptive vlc" in lbl.lower():
                bar.set_edgecolor(VLC_GREEN_DARK)
                bar.set_linewidth(1.6)

        if rob.get("seen_ref") is not None:
            sr = 100.0 * float(rob["seen_ref"])
            ax.axhline(sr, color="#475569", linestyle="--", lw=1.1, zorder=2)
            ax.text(len(entries) - 0.55, sr + 1.5, f"Seen-robot ref: {sr:.1f}%",
                    ha="right", va="bottom", fontsize=6.6, color="#334155", style="italic")

        for xi, r, hi, e in zip(x, rates, yerr_hi, entries):
            is_v = ("sft-hr" in e["label"].lower()) or ("adaptive vlc" in e["label"].lower())
            txt = f"{r:.1f}%"
            if e.get("coll") is not None:
                txt += f"\n({e['coll']}c)"
            ax.text(xi, r + hi + 1.6, txt, ha="center", va="bottom",
                    fontsize=6.8 if not is_v else 7.2,
                    fontweight="bold" if is_v else "normal",
                    color=VLC_GREEN_DARK if is_v else "#1e293b", linespacing=1.05, zorder=5)

        ax.set_ylim(0, 114)
        ax.grid(axis="y", linestyle=":", lw=0.6, color="#cbd5e1", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.3)
        for tick, lbl in zip(ax.get_xticklabels(), labels):
            if "sft-hr" in lbl.lower() or "adaptive vlc" in lbl.lower():
                tick.set_fontweight("bold")
                tick.set_color(VLC_GREEN_DARK)
        ax.set_title(f"({chr(97 + idx)}) {rob['title']}\n{rob.get('subtitle', '')}",
                     fontsize=8.9, fontweight="bold", color="#0f172a", pad=6, loc="left")
        if idx == 0:
            ax.set_ylabel("Zero-Shot Success Rate (% ± 95% CI)", fontsize=8.4, fontweight="bold", color="#0f172a")
        ax.tick_params(axis="y", labelsize=7.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.suptitle(
        "Zero-Shot Transfer to Unseen Robots Within Seen Families (SFT-HR: 0 Spot, 0 UR5e, 0 Omni Training Episodes)",
        fontsize=9.8, fontweight="bold", color="#0f172a", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"{out_stem}.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=str, required=True)
    ap.add_argument("--out-stem", type=str, default="fig5_unseen_robots")
    args = ap.parse_args()
    render_fig5(json.loads(Path(args.spec).read_text()), args.out_stem)

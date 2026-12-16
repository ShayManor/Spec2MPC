"""Generate Figure 3: Headline External Benchmark Results & Paired Speed Ratios (300 DPI PNG + vector PDF).

Data-driven: reads audited benchmark summary JSONs, computes exact 95% Wilson CIs,
highlights Adaptive VLC in vivid green (#16a34a), and plots SOTA baselines in distinct
slate/amber/crimson palettes with collision count badges and a paired speed-ratio inset.
"""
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


def bar_color(label: str) -> str:
    lo = label.lower()
    if "adaptive vlc" in lo or lo.startswith("vlc"):
        return VLC_GREEN
    if "oap" in lo or "languagempc" in lo or "l2r" in lo or "few-shot" in lo:
        return "#dc2626"
    if "ppo" in lo or "dqn" in lo or "td-mpc2" in lo or "pi0" in lo or "sac" in lo:
        return "#f59e0b"
    if "route-mpc" in lo or "oracle" in lo:
        return "#64748b"
    return "#3b82f6"  # Classical robotics planners (APPLD, DWA, Nav2-MPPI, CR-RP, IDM)


def render_fig3(spec: dict[str, Any], out_stem: str = "fig3_benchmarks_headline"):
    """spec = {'benchmarks': [{'title', 'subtitle', 'entries': [{'label','pass','n','coll','rate'}], 'paired_speed': [...]}]}"""
    benches = spec["benchmarks"]
    n_b = len(benches)
    has_speed = any(b.get("paired_speed") for b in benches)

    fig = plt.figure(figsize=(11.2, 4.35 if not has_speed else 4.85), dpi=300)
    gs = fig.add_gridspec(1, n_b, wspace=0.28)

    for idx, b in enumerate(benches):
        ax = fig.add_subplot(gs[0, idx])
        entries = b["entries"]
        labels = [e["label"] for e in entries]
        rates = [100.0 * (e["pass"] / e["n"] if "pass" in e and e.get("n") else e["rate"]) for e in entries]
        yerr_lo, yerr_hi = [], []
        for e, r in zip(entries, rates):
            if "ci95" in e and e["ci95"]:
                lo, hi = 100.0 * e["ci95"][0], 100.0 * e["ci95"][1]
            elif "pass" in e and e.get("n"):
                lo, hi = wilson_ci(int(e["pass"]), int(e["n"]))
                lo, hi = 100.0 * lo, 100.0 * hi
            else:
                lo, hi = r, r
            yerr_lo.append(max(0.0, r - lo))
            yerr_hi.append(max(0.0, hi - r))

        x = np.arange(len(entries))
        colors = [bar_color(lbl) for lbl in labels]
        bars = ax.bar(x, rates, width=0.64, color=colors, edgecolor="#0f172a", linewidth=0.75, zorder=3)
        ax.errorbar(x, rates, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#334155",
                    elinewidth=1.0, capsize=2.8, capthick=0.9, zorder=4)

        # Highlight Adaptive VLC bar with bolder border
        for bar, lbl in zip(bars, labels):
            if "adaptive vlc" in lbl.lower():
                bar.set_edgecolor(VLC_GREEN_DARK)
                bar.set_linewidth(1.6)

        ymax = max(108.0, max([r + hi for r, hi in zip(rates, yerr_hi)], default=100.0) + 14.0)
        ax.set_ylim(0, min(118.0, ymax))
        ax.grid(axis="y", linestyle=":", linewidth=0.6, color="#cbd5e1", zorder=0)

        for xi, r, hi, e in zip(x, rates, yerr_hi, entries):
            coll = e.get("coll")
            txt = f"{r:.1f}%"
            if coll is not None:
                txt += f"\n({coll}c)"
            is_v = "adaptive vlc" in e["label"].lower()
            ax.text(xi, r + hi + 1.8, txt, ha="center", va="bottom",
                    fontsize=6.6 if not is_v else 7.0,
                    fontweight="bold" if is_v else "normal",
                    color=VLC_GREEN_DARK if is_v else "#1e293b",
                    linespacing=1.05, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=7.2, color="#1e293b")
        for tick, lbl in zip(ax.get_xticklabels(), labels):
            if "adaptive vlc" in lbl.lower():
                tick.set_fontweight("bold")
                tick.set_color(VLC_GREEN_DARK)
        if idx == 0:
            ax.set_ylabel("Task Success Rate (% ± 95% Wilson CI)", fontsize=8.4, fontweight="bold", color="#0f172a")
        ax.set_title(f"({chr(97 + idx)}) {b['title']}\n{b.get('subtitle', '')}",
                     fontsize=8.8, fontweight="bold", color="#0f172a", pad=7, loc="left")
        ax.tick_params(axis="y", labelsize=7.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        # Optional paired speed callout pill inside top-left or top-right if present
        if b.get("paired_note"):
            ax.text(0.03, 0.96, b["paired_note"], transform=ax.transAxes, ha="left", va="top",
                    fontsize=6.8, fontweight="bold", color=VLC_GREEN_DARK,
                    bbox=dict(boxstyle="round,pad=0.22", fc="#dcfce7", ec=VLC_GREEN, lw=0.8), zorder=6)

    # Compact legend bar at top
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=VLC_GREEN, edgecolor=VLC_GREEN_DARK, lw=1.4, label="Adaptive VLC (Ours, $0 API)"),
        Patch(facecolor="#3b82f6", edgecolor="#0f172a", lw=0.7, label="Classical Planners"),
        Patch(facecolor="#f59e0b", edgecolor="#0f172a", lw=0.7, label="Learned RL / World-Model / VLA"),
        Patch(facecolor="#dc2626", edgecolor="#0f172a", lw=0.7, label="LLM/VLM Planners (OaP / LangMPC / Few-Shot)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, frameon=False, fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"{out_stem}.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=str, required=True)
    ap.add_argument("--out-stem", type=str, default="fig3_benchmarks_headline")
    args = ap.parse_args()
    render_fig3(json.loads(Path(args.spec).read_text()), args.out_stem)

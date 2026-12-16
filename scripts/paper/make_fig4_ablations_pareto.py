"""Generate Figure 4: 6-Axis Component Ablations & 1x H200 Modal Latency Pareto Frontier (300 DPI PNG + PDF)."""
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


def render_fig4(spec: dict[str, Any], out_stem: str = "fig4_ablations_pareto"):
    """spec = {'ablation_rows': [...], 'pareto_points': [...], 'pareto_subtitle': str}"""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.4, 4.65), dpi=300,
                                     gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})

    # ==================================================================
    # Panel (a): 6-Axis Component Ablations (Grouped Horizontal Bars)
    # ==================================================================
    rows = spec["ablation_rows"]
    # Each row: {'axis': str, 'label': str, 'rate': float (0..100), 'ci': [lo, hi]|None, 'highlight': bool, 'sep_after': bool}
    y_pos = []
    cur_y = 0.0
    sep_ys = []
    axis_spans: list[tuple[str, float, float]] = []
    cur_axis = None
    ax_start = 0.0

    for i, r in enumerate(rows):
        if r["axis"] != cur_axis:
            if cur_axis is not None:
                axis_spans.append((cur_axis, ax_start, y_pos[-1]))
                sep_ys.append(y_pos[-1] + 0.65)
                cur_y += 0.65
            cur_axis = r["axis"]
            ax_start = cur_y
        y_pos.append(cur_y)
        cur_y += 1.0
    if cur_axis is not None:
        axis_spans.append((cur_axis, ax_start, y_pos[-1]))

    for yi, r in zip(y_pos, rows):
        val = float(r["rate"])
        is_hi = bool(r.get("highlight", False))
        is_bad = bool(r.get("negative", False))
        col = VLC_GREEN if is_hi else ("#dc2626" if is_bad else "#64748b")
        if r.get("color"):
            col = r["color"]
        ax_a.barh(yi, val, height=0.68, color=col, edgecolor=VLC_GREEN_DARK if is_hi else "#1e293b",
                  linewidth=1.3 if is_hi else 0.65, alpha=0.95 if is_hi else 0.86, zorder=3)
        if r.get("ci"):
            lo, hi = float(r["ci"][0]), float(r["ci"][1])
            ax_a.errorbar(val, yi, xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                          fmt="none", ecolor="#1e293b", elinewidth=0.9, capsize=2.2, zorder=4)
        extra = f" ({r['note']})" if r.get("note") else ""
        x_txt = (float(r["ci"][1]) if r.get("ci") else val) + 1.2
        val_disp = math.floor(val * 10.0 + 0.500001) / 10.0
        ax_a.text(x_txt, yi, f"{val_disp:.1f}%{extra}", va="center", ha="left",
                  fontsize=6.7 if not is_hi else 7.0,
                  fontweight="bold" if is_hi else "normal",
                  color=VLC_GREEN_DARK if is_hi else "#1e293b", zorder=5)

    for sy in sep_ys:
        ax_a.axhline(sy, color="#cbd5e1", linestyle="--", linewidth=0.8, zorder=1)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r["label"] for r in rows], fontsize=7.0, color="#1e293b")
    for tick, r in zip(ax_a.get_yticklabels(), rows):
        if r.get("highlight"):
            tick.set_fontweight("bold")
            tick.set_color(VLC_GREEN_DARK)

    # Axis group tags cleanly along right margin (zero overlap with bars/labels)
    for aname, y0, y1 in axis_spans:
        ym = 0.5 * (y0 + y1)
        ax_a.text(142.0, ym, aname, ha="right", va="center", fontsize=6.4, fontweight="bold",
                  color="#475569", style="italic",
                  bbox=dict(boxstyle="round,pad=0.14", fc="#f1f5f9", ec="#cbd5e1", lw=0.6), zorder=5)

    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 145)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Held-Out Task Pass Rate (% ± 95% CI, Strictly Seed-Disjoint)", fontsize=8.0, fontweight="bold", color="#0f172a")
    ax_a.text(0.0, -0.145, "*6-task greedy fallback (matching GPT-4.1); 86.7% strict no-fallback bound.",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=6.4, style="italic", color="#475569")
    ax_a.set_title(spec.get("left_title", "(a) Component Ablations (C4 Disjoint {s1,s2})"), fontsize=9.2, fontweight="bold", color="#0f172a", loc="left", pad=7)
    ax_a.grid(axis="x", linestyle=":", lw=0.6, color="#cbd5e1", zorder=0)
    ax_a.tick_params(axis="x", labelsize=7.4)
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)

    # ==================================================================
    # Panel (b): Pass Rate vs 1x H200 Modal Planning Latency Pareto Frontier
    # ==================================================================
    pts = spec["pareto_points"]
    ax_b.set_facecolor("#fafafa")
    ax_b.grid(True, which="both", linestyle=":", lw=0.55, color="#cbd5e1", zorder=0)

    # Draw Pareto frontier polyline first
    frontier = sorted([p for p in pts if p.get("on_frontier")], key=lambda p: p["latency_s"])
    if len(frontier) >= 2:
        fx = [p["latency_s"] for p in frontier]
        fy = [p["pass_pct"] for p in frontier]
        ax_b.plot(fx, fy, color=VLC_GREEN, linestyle="--", linewidth=1.8, alpha=0.85, label="Pareto frontier", zorder=3)

    style_map = {
        "adaptive_vlc": (VLC_GREEN, "*", 210, VLC_GREEN_DARK, 1.3),
        "adaptive_vlc_sub": ("#15803d", "P", 72, VLC_GREEN_DARK, 1.0),
        "vlc_greedy": ("#0d9488", "o", 72, "#115e59", 1.0),
        "vlc_always_on": ("#2563eb", "s", 66, "#1e3a8a", 1.0),
        "heuristic": ("#64748b", "D", 56, "#334155", 0.9),
        "oap_red": ("#dc2626", "^", 80, "#7f1d1d", 1.0),
        "oap_api": ("#ffffff", "^", 82, "#dc2626", 1.5),
    }

    for p in pts:
        cat = p.get("category", "heuristic")
        col, mk, sz, ec, lw = style_map.get(cat, style_map["heuristic"])
        x, y = float(p["latency_s"]), float(p["pass_pct"])
        if p.get("ci"):
            lo, hi = float(p["ci"][0]), float(p["ci"][1])
            err_col = ec if cat == "oap_api" else col
            ax_b.errorbar(x, y, yerr=[[max(0.0, y - lo)], [max(0.0, hi - y)]],
                          fmt="none", ecolor=err_col, elinewidth=1.0, capsize=2.5, alpha=0.65, zorder=4)
        if cat == "adaptive_vlc":
            ax_b.scatter([x], [y], marker="o", s=310, color="#bbf7d0", edgecolor="none", alpha=0.75, zorder=4)
        ax_b.scatter([x], [y], marker=mk, s=sz, color=col, edgecolor=ec, linewidth=lw, zorder=6)

        dx, dy = p.get("offset", [6, 5])
        ha = p.get("ha", "left")
        va = p.get("va", "bottom")
        is_v = cat in ("adaptive_vlc", "adaptive_vlc_sub")
        ax_b.annotate(
            p["label"],
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha, va=va,
            fontsize=7.4 if cat == "adaptive_vlc" else 7.0,
            fontweight="bold" if is_v else "normal",
            color=VLC_GREEN_DARK if is_v else ("#991b1b" if cat in ("oap_red", "oap_api") else "#1e293b"),
            bbox=dict(boxstyle="round,pad=0.16", fc="#dcfce7", ec=VLC_GREEN, lw=0.9) if cat == "adaptive_vlc" else None,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7) if abs(dx) > 12 or abs(dy) > 12 else None,
            zorder=7,
        )

    # Optional vertical reference lines for sequential OaP measured 1x H200 / API latencies
    for vline in spec.get("vertical_refs", []):
        vx = float(vline["latency_s"])
        vcol = vline.get("color", "#dc2626")
        ax_b.axvline(vx, color=vcol, linestyle=":", linewidth=1.35, alpha=0.85, zorder=2)
        ax_b.text(vx * 0.96, float(vline.get("y", 74.0)), vline["label"],
                  rotation=90, ha="right", va="bottom", fontsize=6.9, fontweight="bold",
                  color=vcol, bbox=dict(boxstyle="round,pad=0.12", fc="#fef2f2", ec="none", alpha=0.85), zorder=5)

    ax_b.set_xscale("log")
    ax_b.set_xlabel("Planning Latency per Task on 1× NVIDIA H200 (s, log scale)", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax_b.set_ylabel("Held-Out Pass Rate (%)", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax_b.set_title(spec.get("right_title", "(b) 1× H200 Latency–Accuracy Trade-Off (Disjoint {s1,s2}, $0 Local)"),
                   fontsize=9.1, fontweight="bold", color="#0f172a", loc="left", pad=7)
    if spec.get("ylim"):
        ax_b.set_ylim(*spec["ylim"])
    if spec.get("xlim"):
        ax_b.set_xlim(*spec["xlim"])
    ax_b.tick_params(labelsize=7.4)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)

    # Better direction indicator in top-left corner of Panel (b)
    ax_b.text(0.03, 0.96, "↖ Better (Faster & Higher Pass Rate)", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=7.0, fontweight="bold", color=VLC_GREEN_DARK,
              bbox=dict(boxstyle="round,pad=0.20", fc="#f0fdf4", ec="#86efac", lw=0.8), zorder=6)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"{out_stem}.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=str, required=True)
    ap.add_argument("--out-stem", type=str, default="fig4_ablations_pareto")
    args = ap.parse_args()
    render_fig4(json.loads(Path(args.spec).read_text()), args.out_stem)

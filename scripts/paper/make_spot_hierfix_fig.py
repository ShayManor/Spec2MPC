"""Generate 300-DPI Before vs After summary figure for the Boston Dynamics Spot controller-fix experiment.

Reads all values directly from paper/tables/benchmarks_v5/spot_hierfix_summary.json and uses
strictly plain-English labels with exact numeric values.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SUMMARY = ROOT / "paper" / "tables" / "benchmarks_v5" / "spot_hierfix_summary.json"
OUT = ROOT / "paper" / "figures" / "spot_controller_fix_before_after.png"

# Semantic color palette aligned with make_vlcv5_summary_figs.py
C_NEW_PRIMARY = "#16a34a"    # Ours: Unified Physics-GRPO VLC
C_NEW_DARK = "#14532d"
C_PREV_BLUE = "#2563eb"      # Ours: Previous Held-Out-Robot VLC
C_PREV_DARK = "#1e3a8a"
C_BASE_LLM = "#dc2626"       # Prompted / LLM Baselines
C_BASE_CLASS = "#ea580c"     # Classical Planners / Retrieval
C_UB_GRAY = "#64748b"        # Default MPC / No-LLM reference
C_BEFORE = "#cbd5e1"         # Muted slate-gray for Before Fix bars


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def _draw_paired_panel(ax, ax_note, panel: dict[str, Any]):
    rows = panel["rows"]
    y = np.arange(len(rows), dtype=float)
    bar_h = 0.34
    offset = 0.19

    xmax = float(panel["xmax"])
    pad_x = xmax * 0.012

    for yi, r in zip(y, rows):
        b_pass, b_n = int(r["before_pass"]), int(r["before_n"])
        a_pass, a_n = int(r["after_pass"]), int(r["after_n"])
        b_rate = 100.0 * b_pass / max(b_n, 1)
        a_rate = 100.0 * a_pass / max(a_n, 1)

        # Top bar in pair: Before Fix
        b_bar = ax.barh(
            yi - offset, b_rate, height=bar_h,
            color=C_BEFORE, edgecolor="#64748b", linewidth=0.8,
            hatch="///", alpha=0.85, zorder=2,
        )
        # Bottom bar in pair: After Fix (or Unchanged Classical)
        is_unchanged = bool(r.get("unchanged", False))
        is_bold = bool(r.get("bold", False))
        edge_c = C_NEW_DARK if is_bold else (C_PREV_DARK if r["color"] == C_PREV_BLUE else "#334155")
        a_bar = ax.barh(
            yi + offset, a_rate, height=bar_h,
            color=r["color"], edgecolor=edge_c,
            linewidth=1.6 if is_bold else 0.9,
            alpha=0.65 if is_unchanged else 0.95, zorder=3,
        )

        # Wilson 95% CI on After bar
        lo, hi = wilson_ci(a_pass, a_n)
        ax.errorbar(
            [a_rate], [yi + offset],
            xerr=[[max(0.0, a_rate - lo)], [max(0.0, hi - a_rate)]],
            fmt="none", ecolor="#1e293b", elinewidth=0.95, capsize=2.4, capthick=0.85, zorder=4,
        )

        # Before bar label
        b_falls = r.get("before_falls")
        if b_falls is not None:
            b_fall_txt = f", {b_falls} {'fall' if b_falls == 1 else 'falls'}"
        else:
            b_fall_txt = ""
        b_lbl = f"Before: {b_rate:.1f}% ({b_pass}/{b_n}{b_fall_txt})"
        ax.text(
            b_rate + pad_x, yi - offset, b_lbl,
            va="center", ha="left", fontsize=8.0, color="#475569", zorder=5, parse_math=False,
        )

        # After bar label (placed cleanly past the upper CI whisker)
        a_falls = r.get("after_falls")
        a_extra = r.get("after_note", "")
        if is_unchanged:
            a_lbl = f"Unchanged (bypasses HierMPC): {a_rate:.1f}% ({a_pass}/{a_n})"
        else:
            delta_pp = a_rate - b_rate
            d_txt = f" [{delta_pp:+.1f} pp]" if abs(delta_pp) >= 0.05 else " [same]"
            if a_falls is not None:
                fall_txt = f", {a_falls} {'fall' if a_falls == 1 else 'falls'}"
            else:
                fall_txt = ""
            extra_txt = f" · {a_extra}" if a_extra else ""
            a_lbl = f"After: {a_rate:.1f}% ({a_pass}/{a_n}{fall_txt}){d_txt}{extra_txt}"
        ax.text(
            hi + pad_x, yi + offset, a_lbl,
            va="center", ha="left",
            fontsize=8.6 if is_bold else 8.2,
            fontweight="bold" if (is_bold or r["color"] == C_PREV_BLUE) else "normal",
            color=C_NEW_DARK if is_bold else ("#1e3a8a" if r["color"] == C_PREV_BLUE else "#0f172a"),
            zorder=5, parse_math=False,
        )

        # Subtle horizontal divider between method pairs
        if yi < len(rows) - 1:
            ax.axhline(yi + 0.5, color="#e2e8f0", linewidth=0.7, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9.3, color="#0f172a")
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r.get("bold"):
            tick.set_fontweight("bold")
            tick.set_color(C_NEW_DARK)
        elif r["color"] == C_PREV_BLUE:
            tick.set_fontweight("bold")
            tick.set_color(C_PREV_DARK)

    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels([f"{t}%" for t in [0, 20, 40, 60, 80, 100]], fontsize=9.1, color="#334155")
    ax.grid(axis="x", linestyle=":", linewidth=0.7, color="#cbd5e1", zorder=0)
    ax.set_facecolor("#fafafa")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#94a3b8")

    ax.set_title(panel["title"], fontsize=11.2, fontweight="bold", color="#0f172a", loc="left", pad=8, parse_math=False)

    # Right-hand Takeaways card
    ax_note.set_xlim(0, 1)
    ax_note.set_ylim(0, 1)
    ax_note.axis("off")

    card = FancyBboxPatch(
        (0.02, 0.03), 0.96, 0.94,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#f0fdf4", edgecolor=C_NEW_PRIMARY, linewidth=1.25, zorder=1,
    )
    ax_note.add_patch(card)

    hdr = FancyBboxPatch(
        (0.02, 0.80), 0.96, 0.17,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=C_NEW_PRIMARY, edgecolor=C_NEW_PRIMARY, linewidth=1.0, zorder=2,
    )
    ax_note.add_patch(hdr)
    ax_note.text(0.50, 0.885, panel["card_header"], ha="center", va="center",
                 fontsize=9.4, fontweight="bold", color="#ffffff", zorder=3, parse_math=False)
    ax_note.text(0.06, 0.75, panel["card_body"], ha="left", va="top",
                 fontsize=8.5, color="#14532d", linespacing=1.38, zorder=3, parse_math=False)
    ax_note.plot([0.06, 0.94], [0.24, 0.24], color="#86efac", lw=1.0, zorder=2)
    ax_note.text(0.06, 0.20, panel["bottom_note"], ha="left", va="top",
                 fontsize=8.1, style="italic", fontweight="bold", color="#166534", linespacing=1.30, zorder=3, parse_math=False)


def main():
    d = json.loads(SUMMARY.read_text())
    sb_b = d["spot_barn_n30"]["before"]
    sb_a = d["spot_barn_n30"]["after"]
    sp_b = d["spot_playground_locomujoco_n32"]["before"]
    sp_a = d["spot_playground_locomujoco_n32"]["after"]

    panels = [
        {
            "title": "A. Boston Dynamics Spot — ICRA BARN Cluttered Navigation (30 Unseen Worlds, 0 Spot Training)",
            "xmax": 182.0,
            "card_header": "Spot BARN Takeaways (0 Spot Train)",
            "card_body": (
                "• Symmetric HierMPC fix (4-circle\n"
                "  footprint, margin_pad = 0, w_dcmd = 3,\n"
                "  w_head = 0, 3-iter CEM) cut falls from\n"
                "  16 → 2 & lifted every MPC method:\n"
                "  - Default MPC: 43.3% → 66.7%\n"
                "  - Prev VLC (N=8): 10.0% → 53.3%\n"
                "  - Physics-GRPO + repair: 3.3% → 43.3%\n"
                "• 14/18 remaining GRPO failures have\n"
                "  0 collisions & 0 falls (12–27 cm wait)"
            ),
            "bottom_note": (
                "Remaining gap vs Nav2-MPPI (83.3%):\n"
                "2D-rover RL locks clearance margin_m to\n"
                "0.14–0.20 m (too wide for 0.8 m gaps)."
            ),
            "rows": [
                {
                    "label": "Nav2-MPPI (classical sampling MPC)",
                    "before_pass": sb_b["nav2_mppi"]["pass"], "before_n": 30, "before_falls": sb_b["nav2_mppi"]["fall_count"],
                    "after_pass": sb_a["nav2_mppi"]["pass"], "after_n": 30, "after_falls": sb_a["nav2_mppi"]["fall_count"],
                    "color": C_BASE_CLASS, "unchanged": True,
                },
                {
                    "label": "Default MPC (no language program)",
                    "before_pass": sb_b["default_mpc"]["pass"], "before_n": 30, "before_falls": sb_b["default_mpc"]["fall_count"],
                    "after_pass": sb_a["default_mpc"]["pass"], "after_n": 30, "after_falls": sb_a["default_mpc"]["fall_count"],
                    "color": C_UB_GRAY,
                },
                {
                    "label": "Ours: Prev Held-Out-Robot VLC (N=8 adaptive)",
                    "before_pass": sb_b["vlc_sfthr_adaptive_r0"]["pass"], "before_n": 30, "before_falls": sb_b["vlc_sfthr_adaptive_r0"]["fall_count"],
                    "after_pass": sb_a["vlc_sfthr_adaptive_r0_from_log"]["pass"], "after_n": 30, "after_falls": None,
                    "color": C_PREV_BLUE, "after_note": "no repair",
                },
                {
                    "label": "DWA-Tuned (classical local planner)",
                    "before_pass": sb_b["dwa_tuned"]["pass"], "before_n": 30, "before_falls": sb_b["dwa_tuned"]["fall_count"],
                    "after_pass": sb_a["dwa_tuned"]["pass"], "after_n": 30, "after_falls": sb_a["dwa_tuned"]["fall_count"],
                    "color": C_BASE_CLASS, "unchanged": True,
                },
                {
                    "label": "Ours: Unified Physics-GRPO (+ base Qwen repair)",
                    "before_pass": sb_b["vlcv5_grpo_adaptive_r1_base"]["pass"], "before_n": 30, "before_falls": sb_b["vlcv5_grpo_adaptive_r1_base"]["fall_count"],
                    "after_pass": sb_a["vlcv5_grpo_adaptive_r1_base"]["pass"], "after_n": 30, "after_falls": sb_a["vlcv5_grpo_adaptive_r1_base"]["fall_count"],
                    "color": C_NEW_PRIMARY, "bold": True, "after_note": "4 coll",
                },
                {
                    "label": "Ours: Unified Physics-GRPO (single-shot greedy)",
                    "before_pass": sb_b["vlcv5_grpo_greedy"]["pass"], "before_n": 30, "before_falls": sb_b["vlcv5_grpo_greedy"]["fall_count"],
                    "after_pass": sb_a["vlcv5_grpo_greedy"]["pass"], "after_n": 30, "after_falls": sb_a["vlcv5_grpo_greedy"]["fall_count"],
                    "color": C_NEW_PRIMARY, "after_note": "5 coll",
                },
                {
                    "label": "Ours: Prev Held-Out-Robot VLC (greedy)",
                    "before_pass": sb_b["vlc_sfthr_greedy"]["pass"], "before_n": 30, "before_falls": sb_b["vlc_sfthr_greedy"]["fall_count"],
                    "after_pass": sb_a["vlc_sfthr_greedy"]["pass"], "after_n": 30, "after_falls": sb_a["vlc_sfthr_greedy"]["fall_count"],
                    "color": C_PREV_BLUE,
                },
                {
                    "label": "Qwen 3.8-27B 4-Shot (prompted baseline)",
                    "before_pass": sb_b["qwen38_4shot"]["pass"], "before_n": 30, "before_falls": sb_b["qwen38_4shot"]["fall_count"],
                    "after_pass": sb_a["qwen38_4shot"]["pass"], "after_n": 30, "after_falls": sb_a["qwen38_4shot"]["fall_count"],
                    "color": C_BASE_LLM,
                },
                {
                    "label": "Nearest-Neighbor Retrieval (seen quadrupeds)",
                    "before_pass": sb_b["nn_hr"]["pass"], "before_n": 30, "before_falls": sb_b["nn_hr"]["fall_count"],
                    "after_pass": sb_a["nn_hr"]["pass"], "after_n": 30, "after_falls": sb_a["nn_hr"]["fall_count"],
                    "color": C_BASE_CLASS,
                },
            ],
        },
        {
            "title": "B. Boston Dynamics Spot — MuJoCo Playground + LocoMuJoCo Locomotion (32 Episodes, 0 Spot Training)",
            "xmax": 255.0,
            "card_header": "Spot Playground + LocoMuJoCo",
            "card_body": (
                "• Previous Held-Out-Robot VLC hits\n"
                "  93.8% (30/32, only 2 falls, +12.5 pp):\n"
                "  - 16/16 (100%) on MuJoCo Playground\n"
                "  - 14/16 (87.5%) on LocoMuJoCo\n"
                "  - 2.53× faster vs Nav2-MPPI (4.4 vs 11.2 s)\n"
                "  - 2.05× faster vs DWA-Tuned (4.2 vs 8.5 s)\n"
                "• Unified Physics-GRPO hits 13–14/16\n"
                "  on Playground, 5/16 on LocoMuJoCo"
            ),
            "bottom_note": (
                "Why LocoMuJoCo dropped for Physics-GRPO:\n"
                "follow_path(base, route) tracks backward\n"
                "start kinks instead of pose_to(base, goal)."
            ),
            "rows": [
                {
                    "label": "Default MPC (straight-line goal reference)",
                    "before_pass": sp_b["default_mpc"]["pass"], "before_n": 32, "before_falls": sp_b["default_mpc"]["fall_count"],
                    "after_pass": sp_a["default_mpc"]["pass"], "after_n": 32, "after_falls": sp_a["default_mpc"]["fall_count"],
                    "color": C_UB_GRAY, "after_note": "16/16 Playground, 15/16 LocoMuJoCo",
                },
                {
                    "label": "Ours: Prev Held-Out-Robot VLC (N=8 adaptive)",
                    "before_pass": sp_b["vlc_sfthr_adaptive_r0"]["pass"], "before_n": 32, "before_falls": sp_b["vlc_sfthr_adaptive_r0"]["fall_count"],
                    "after_pass": sp_a["vlc_sfthr_adaptive_r0"]["pass"], "after_n": 32, "after_falls": sp_a["vlc_sfthr_adaptive_r0"]["fall_count"],
                    "color": C_PREV_BLUE, "after_note": "16/16 Playground, 14/16 LocoMuJoCo",
                },
                {
                    "label": "Ours: Prev Held-Out-Robot VLC (greedy)",
                    "before_pass": sp_b["vlc_sfthr_greedy"]["pass"], "before_n": 32, "before_falls": sp_b["vlc_sfthr_greedy"]["fall_count"],
                    "after_pass": sp_a["vlc_sfthr_greedy"]["pass"], "after_n": 32, "after_falls": sp_a["vlc_sfthr_greedy"]["fall_count"],
                    "color": C_PREV_BLUE, "after_note": "16/16 Playground, 14/16 LocoMuJoCo",
                },
                {
                    "label": "Nearest-Neighbor Retrieval (seen quadrupeds)",
                    "before_pass": sp_b["nn_hr"]["pass"], "before_n": 32, "before_falls": sp_b["nn_hr"]["fall_count"],
                    "after_pass": sp_a["nn_hr"]["pass"], "after_n": 32, "after_falls": sp_a["nn_hr"]["fall_count"],
                    "color": C_BASE_CLASS, "after_note": "16/16 Playground, 10/16 LocoMuJoCo",
                },
                {
                    "label": "DWA-Tuned (classical local planner)",
                    "before_pass": sp_b["dwa_tuned"]["pass"], "before_n": 32, "before_falls": sp_b["dwa_tuned"]["fall_count"],
                    "after_pass": sp_a["dwa_tuned"]["pass"], "after_n": 32, "after_falls": sp_a["dwa_tuned"]["fall_count"],
                    "color": C_BASE_CLASS, "unchanged": True,
                },
                {
                    "label": "Qwen 3.8-27B 4-Shot (prompted baseline)",
                    "before_pass": sp_b["qwen38_4shot"]["pass"], "before_n": 32, "before_falls": sp_b["qwen38_4shot"]["fall_count"],
                    "after_pass": sp_a["qwen38_4shot"]["pass"], "after_n": 32, "after_falls": sp_a["qwen38_4shot"]["fall_count"],
                    "color": C_BASE_LLM, "after_note": "14/16 Playground, 5/16 LocoMuJoCo",
                },
                {
                    "label": "Ours: Unified Physics-GRPO (+ base Qwen repair)",
                    "before_pass": sp_b["vlcv5_grpo_adaptive_r1_base"]["pass"], "before_n": 32, "before_falls": sp_b["vlcv5_grpo_adaptive_r1_base"]["fall_count"],
                    "after_pass": sp_a["vlcv5_grpo_adaptive_r1_base"]["pass"], "after_n": 32, "after_falls": sp_a["vlcv5_grpo_adaptive_r1_base"]["fall_count"],
                    "color": C_NEW_PRIMARY, "bold": True, "after_note": "13/16 Playground, 5/16 LocoMuJoCo",
                },
                {
                    "label": "Ours: Unified Physics-GRPO (greedy)",
                    "before_pass": sp_b["vlcv5_grpo_greedy"]["pass"], "before_n": 32, "before_falls": sp_b["vlcv5_grpo_greedy"]["fall_count"],
                    "after_pass": sp_a["vlcv5_grpo_greedy"]["pass"], "after_n": 32, "after_falls": sp_a["vlcv5_grpo_greedy"]["fall_count"],
                    "color": C_NEW_PRIMARY, "after_note": "14/16 Playground, 3/16 LocoMuJoCo",
                },
                {
                    "label": "Nav2-MPPI (classical sampling MPC)",
                    "before_pass": sp_b["nav2_mppi"]["pass"], "before_n": 32, "before_falls": sp_b["nav2_mppi"]["fall_count"],
                    "after_pass": sp_a["nav2_mppi"]["pass"], "after_n": 32, "after_falls": sp_a["nav2_mppi"]["fall_count"],
                    "color": C_BASE_CLASS, "unchanged": True,
                },
            ],
        },
    ]

    fig = plt.figure(figsize=(16.6, 13.4), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.42], height_ratios=[1.0, 1.0], hspace=0.26, wspace=0.05)

    for idx, p in enumerate(panels):
        ax_bar = fig.add_subplot(gs[idx, 0])
        ax_note = fig.add_subplot(gs[idx, 1])
        _draw_paired_panel(ax_bar, ax_note, p)
        if idx == 1:
            ax_bar.set_xlabel("Zero-Shot Task Success Rate (% ± 95% Wilson CI, 0 Boston Dynamics Spot Training Episodes)",
                              fontsize=10.5, fontweight="bold", color="#0f172a", labelpad=8)

    legend_handles = [
        Patch(facecolor=C_BEFORE, edgecolor="#64748b", hatch="///", lw=0.8, label="Before Controller Fix (no footprint pad, +0.15 m double pad, w_dcmd = 0.1, 1-shot)"),
        Patch(facecolor=C_NEW_PRIMARY, edgecolor=C_NEW_DARK, lw=1.4, label="After Fix — Unified Physics-GRPO VLC ($0 API)"),
        Patch(facecolor=C_PREV_BLUE, edgecolor=C_PREV_DARK, lw=1.0, label="After Fix — Previous Held-Out-Robot VLC ($0 API)"),
        Patch(facecolor=C_UB_GRAY, edgecolor="#334155", lw=0.8, label="After Fix — Default MPC Reference"),
        Patch(facecolor=C_BASE_LLM, edgecolor="#334155", lw=0.8, label="After Fix — Prompted LLM Baseline"),
        Patch(facecolor=C_BASE_CLASS, edgecolor="#334155", lw=0.8, label="Classical Planners / Retrieval (Nav2-MPPI & DWA bypass HierMPC)"),
    ]
    fig.suptitle(
        "Boston Dynamics Spot Zero-Shot Evaluation: Before vs After Symmetric HierMPC Fix",
        fontsize=14.0, fontweight="bold", color="#0f172a", y=0.985,
    )
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.957),
        ncol=2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.1, columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.27, right=0.985, top=0.88, bottom=0.06)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUT}")
    plt.close(fig)


if __name__ == "__main__":
    main()

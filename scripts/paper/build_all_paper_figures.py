"""Build publication-grade Figures 1, 3, and 5 directly from audited benchmark JSONs.

Reads strictly from paper/tables/benchmarks/*_final_paper_results.json and *_hero_trajectories.json.
Generates 300 DPI PNG + vector PDF in paper/figures/:
  - fig1_hero_overlays.{png,pdf}  (2x2 Green-vs-Red real closed-loop trajectories)
  - fig3_benchmarks_headline.{png,pdf}  (3-benchmark headline grouped bars + 95% Wilson CIs + paired speedups)
  - fig5_unseen_robots.{png,pdf}  (Zero-shot SFT-HR transfer across Spot, UR5e, Omni)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
BENCH = ROOT / "paper" / "tables" / "benchmarks"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

VLC_GREEN = "#16a34a"
VLC_GREEN_DARK = "#14532d"

RED_PALETTE = [
    ("#dc2626", "--", 1.9),             # Vivid crimson dashed
    ("#991b1b", "-.", 1.85),            # Deep dark red dash-dot
    ("#ef4444", ":", 2.0),              # Bright coral-red dotted
    ("#b91c1c", (0, (4, 1.8, 1.2, 1.8)), 1.75),  # Dark crimson dash-dot-dot
    ("#f87171", "--", 1.65),            # Rose-red dashed
    ("#7f1d1d", ":", 1.8),              # Maroon dotted
]


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# =====================================================================
# FIGURE 1: 2x2 HERO GREEN-VS-RED REAL CLOSED-LOOP TRAJECTORY OVERLAYS
# =====================================================================
def _draw_barn_panel(ax, barn_hero: dict[str, Any]):
    # Select world_2 (fast): rotated horizontally (forward y along x-axis, lateral -x along y-axis)
    # so the full dense BARN corridor from START (left) to GOAL (right) fills the panel cleanly!
    w = next(x for x in barn_hero["worlds"] if x["world_idx"] == 2)
    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle=":", lw=0.5, color="#cbd5e1", alpha=0.8, zorder=0)

    r_obs = float(w.get("obstacle_radius_m", 0.075))
    for ox, oy in w["obstacles_xy"]:
        ax.add_patch(Circle((oy, -ox), r_obs, facecolor="#64748b", edgecolor="#334155", lw=0.45, alpha=0.82, zorder=2))

    # Faint reference path
    rxy = np.asarray(w["route_xy"], float)
    if len(rxy) >= 2:
        ax.plot(rxy[:, 1], -rxy[:, 0], color="#94a3b8", lw=0.95, ls=":", alpha=0.6, zorder=2)

    # Goal circle
    gx, gy = w["goal_xy"][:2]
    gr = float(w.get("goal_radius_m", 0.65))
    ax.add_patch(Circle((gy, -gx), gr, facecolor="#bbf7d0", edgecolor=VLC_GREEN, lw=1.4, alpha=0.55, zorder=2))
    ax.text(gy, -gx + gr + 0.18, "GOAL", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=VLC_GREEN_DARK, zorder=9)

    order = [
        ("DWA-Tuned", "DWA-Tuned"),
        ("Nav2-MPPI-Fast", "Nav2-MPPI"),
        ("Log-MPPI", "Log-MPPI"),
        ("OaP (gpt-6.1-sol)", "OaP gpt-6.1-sol"),
        ("APPLR (Pretrained RL)", "APPLR-SAC"),
        ("APPLD (Official Cls)", "APPLD-Cls"),
    ]
    trajs = w["trajectories"]
    sx, sy = w["start_xy"][:2]
    ax.scatter([sy], [-sx], marker="s", s=40, color="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=10)
    ax.text(sy - 0.15, -sx - 0.35, "START", ha="center", va="top", fontsize=6.2, fontweight="bold", color="#0f172a", zorder=10)

    for i, (k, short_lbl) in enumerate(order):
        if k not in trajs:
            continue
        m = trajs[k]
        xy = np.asarray(m["xy"], float)
        col, ls, lw = RED_PALETTE[i % len(RED_PALETTE)]
        succ = bool(m["success"])
        if succ:
            lbl = f"{short_lbl} ({m['hit_s']:.1f}s, {m['min_clearance_m']*100:.0f}cm)"
        else:
            lbl = f"{short_lbl} (✕ stall)"
        ax.plot(xy[:, 1], -xy[:, 0], color=col, ls=ls, lw=lw, alpha=0.88, label=lbl, zorder=4)
        if not succ:
            mx, my = (m["marker_xy"] if m.get("marker_xy") else xy[-1])[:2]
            ax.scatter([my], [-mx], marker="X", s=66, color=col, edgecolor="#ffffff", lw=0.8, zorder=7)

    # Adaptive VLC on top in vivid green with white halo
    vlc = trajs["Adaptive VLC"]
    vxy = np.asarray(vlc["xy"], float)
    ax.plot(vxy[:, 1], -vxy[:, 0], color="#ffffff", ls="-", lw=4.5, alpha=0.88, zorder=8)
    ax.plot(vxy[:, 1], -vxy[:, 0], color=VLC_GREEN, ls="-", lw=2.8,
            label=f"Adaptive VLC ({vlc['hit_s']:.1f}s ✓, {vlc['min_clearance_m']*100:.0f}cm)", zorder=9)
    ax.scatter([vxy[-1, 1]], [-vxy[-1, 0]], marker="*", s=145, color=VLC_GREEN, edgecolor="#ffffff", lw=0.9, zorder=10)

    ax.set_xlim(-0.4, 14.3)
    ax.set_ylim(-0.5, 8.2)
    ax.set_title("(a) ICRA BARN (Unseen World #2, Fast Command)", fontsize=9.8, fontweight="bold", color="#0f172a", loc="left", pad=6)
    ax.set_xlabel("Corridor progress y (m)", fontsize=8.4, color="#334155")
    ax.set_ylabel("Lateral −x (m)", fontsize=8.4, color="#334155")
    leg = ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, ncol=2, columnspacing=0.75, handlelength=1.8)
    for txt in leg.get_texts():
        if "Adaptive VLC" in txt.get_text():
            txt.set_fontweight("bold")
            txt.set_color(VLC_GREEN_DARK)
    ax.tick_params(labelsize=7.8, colors="#475569")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _draw_commonroad_panel(ax, cr_hero: dict[str, Any]):
    # DEU_Test-1_1_T-1:8/2127593904 — 6/6 audited outcome match: Adaptive VLC PASS vs 5/5 baselines CRASH!
    h = next(x for x in cr_hero["heroes"] if "Test-1" in x["task_id"])
    ax.set_facecolor("#f1f5f9")
    ax.grid(True, linestyle=":", lw=0.5, color="#cbd5e1", alpha=0.8, zorder=0)

    # Draw lanelets
    for ll in h["lanelets"]:
        lxy = np.asarray(ll["left_xy"], float)
        rxy = np.asarray(ll["right_xy"], float)
        poly = np.vstack([lxy, rxy[::-1]])
        ax.add_patch(Polygon(poly, closed=True, facecolor="#e2e8f0", edgecolor="none", alpha=0.75, zorder=1))
        ax.plot(lxy[:, 0], lxy[:, 1], color="#64748b", lw=0.9, ls="-", zorder=2)
        ax.plot(rxy[:, 0], rxy[:, 1], color="#64748b", lw=0.9, ls="-", zorder=2)

    # Goal polygon
    gp = np.asarray(h["goal_polygon_xy"], float)
    ax.add_patch(Polygon(gp, closed=True, facecolor="#bbf7d0", edgecolor=VLC_GREEN, lw=1.2, alpha=0.38, zorder=2))
    ax.text(65.0, 1.35, "GOAL ZONE", ha="center", va="center", fontsize=7.0, fontweight="bold", color=VLC_GREEN_DARK, zorder=3)

    # Moving traffic vehicle (ghost boxes along trajectory)
    for cname, car in h["moving_traffic"].items():
        cxy = np.asarray(car["xy"], float)
        cl, cw = car.get("size_xy", [4.5, 1.8])
        ax.plot(cxy[:, 0], cxy[:, 1], color="#475569", lw=1.1, ls=":", alpha=0.65, zorder=3)
        for frac, alpha in [(0.15, 0.25), (0.45, 0.42), (0.78, 0.62)]:
            idx = int(frac * (len(cxy) - 1))
            cx, cy = cxy[idx]
            ax.add_patch(Rectangle((cx - cl / 2, cy - cw / 2), cl, cw, facecolor="#94a3b8", edgecolor="#334155", lw=0.7, alpha=alpha, zorder=3))
        mid_c = cxy[int(0.45 * (len(cxy) - 1))]
        ax.annotate("Moving Traffic Vehicle →", xy=(mid_c[0], mid_c[1] + cw / 2 + 0.05),
                    xytext=(mid_c[0] - 4.0, 2.35), ha="center", va="bottom",
                    fontsize=7.0, fontweight="bold", color="#334155",
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85), zorder=6)

    # 5 competing baselines (ALL CRASH — truncate cleanly at crash time!)
    base_order = [
        ("official_commonroad_rp", "TUM CR-RP"),
        ("werling_lattice_cr_rp", "Werling Lattice"),
        ("idm_mobil", "IDM+MOBIL"),
        ("oap_gpt61sol", "OaP gpt-6.1"),
        ("languagempc_gpt61sol", "LanguageMPC"),
    ]
    for i, (mk, short_lbl) in enumerate(base_order):
        m = h["methods"][mk]
        xy = np.asarray(m["ego_xy"], float)
        ts = np.asarray(m["t_s"], float)
        cr = m.get("crash")
        col, ls, lw = RED_PALETTE[i % len(RED_PALETTE)]
        if cr is not None:
            t_cr = float(cr["t_s"])
            mask = ts <= t_cr + 1e-6
            xy_plot = xy[mask] if mask.sum() >= 2 else xy[:2]
            cx, cy = cr["xy"]
            lbl = f"{short_lbl} (✕ @{t_cr:.1f}s)"
        else:
            xy_plot = xy
            cx, cy = xy[-1]
            lbl = f"{short_lbl} (✕ fail)"
        ax.plot(xy_plot[:, 0], xy_plot[:, 1], color=col, ls=ls, lw=lw, alpha=0.90, label=lbl, zorder=5)
        ax.scatter([cx], [cy], marker="X", s=74, color=col, edgecolor="#ffffff", lw=0.9, zorder=8)

    # Adaptive VLC on top in vivid green
    vlc = h["methods"]["adaptive_vlc_r1"]
    vxy = np.asarray(vlc["ego_xy"], float)
    ax.scatter([vxy[0, 0]], [vxy[0, 1]], marker="s", s=40, color="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=10)
    ax.plot(vxy[:, 0], vxy[:, 1], color="#ffffff", ls="-", lw=4.5, alpha=0.88, zorder=9)
    ax.plot(vxy[:, 0], vxy[:, 1], color=VLC_GREEN, ls="-", lw=2.8,
            label=f"Adaptive VLC ({vlc['sim_time_s']:.1f}s ✓, {vlc['min_clearance_m']:.2f}m)", zorder=10)
    ax.scatter([vxy[-1, 0]], [vxy[-1, 1]], marker="*", s=145, color=VLC_GREEN, edgecolor="#ffffff", lw=0.9, zorder=11)

    ax.set_xlim(-4.0, 78.0)
    ax.set_ylim(-5.2, 6.2)
    ax.set_title("(b) CommonRoad Traffic (DEU_Test-1: 5/5 Baselines Crash)", fontsize=9.8, fontweight="bold", color="#0f172a", loc="left", pad=6)
    ax.set_xlabel("Longitudinal x (m)", fontsize=8.4, color="#334155")
    ax.set_ylabel("Lateral y (m)", fontsize=8.4, color="#334155")
    leg = ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, ncol=2, columnspacing=0.75, handlelength=1.8)
    for txt in leg.get_texts():
        if "Adaptive VLC" in txt.get_text():
            txt.set_fontweight("bold")
            txt.set_color(VLC_GREEN_DARK)
    ax.tick_params(labelsize=7.8, colors="#475569")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _draw_metaworld_panel(ax, mw_hero: dict[str, Any]):
    # door-open-v3 seed 0: Adaptive VLC opens & holds door cleanly (1.26s, final hold ✓),
    # while OaP gpt-6.1-sol, OaP Qwen3.8, L2R, Default MPC all FAIL and SmolVLA drifts off!
    h = next(x for x in mw_hero["heroes"] if x["task"] == "door-open-v3")
    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle=":", lw=0.5, color="#cbd5e1", alpha=0.8, zorder=0)

    vlc = h["methods"]["adaptive_vlc_r1"]
    goal_xyz = np.asarray(vlc["goal"], float)
    ax.add_patch(Circle((goal_xyz[0], goal_xyz[1]), 0.045, facecolor="#bbf7d0", edgecolor=VLC_GREEN, lw=1.4, alpha=0.55, zorder=2))
    ax.text(goal_xyz[0] + 0.03, goal_xyz[1] - 0.072, "DOOR OPEN GOAL", ha="center", va="top", fontsize=6.9, fontweight="bold", color=VLC_GREEN_DARK, zorder=9)

    base_order = [
        ("smolvla_metaworld", "SmolVLA (MT50)"),
        ("oap_gpt61_sol", "OaP gpt-6.1"),
        ("oap_qwen38", "OaP Qwen3.8"),
        ("l2r_gpt61_sol", "L2R gpt-6.1"),
        ("default_mpc", "Default MPC"),
    ]
    start_drawn = False
    for i, (mk, short_lbl) in enumerate(base_order):
        if mk not in h["methods"]:
            continue
        m = h["methods"][mk]
        ee = np.asarray(m["ee"], float)[:, :2]
        obj = np.asarray(m["obj"], float)[:, :2]
        col, ls, lw = RED_PALETTE[i % len(RED_PALETTE)]
        if m["success"] and not m["success_final_step"]:
            lbl = f"{short_lbl} (✕ drifts)"
        elif not m["success"]:
            lbl = f"{short_lbl} (✕ fail)"
        else:
            lbl = f"{short_lbl} ({m['first_success_time_s']:.2f}s ✓)"
        ax.plot(ee[:, 0], ee[:, 1], color=col, ls=ls, lw=lw, alpha=0.85, label=lbl, zorder=4)
        ax.scatter([ee[-1, 0]], [ee[-1, 1]], marker="X", s=68, color=col, edgecolor="#ffffff", lw=0.8, zorder=7)
        if not start_drawn:
            ax.scatter([ee[0, 0]], [ee[0, 1]], marker="s", s=40, color="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=10)
            ax.text(ee[0, 0] - 0.015, ee[0, 1] + 0.022, "EE START", ha="right", va="bottom", fontsize=6.8, fontweight="bold", color="#0f172a", zorder=10)
            ax.scatter([obj[0, 0]], [obj[0, 1]], marker="D", s=36, color="#475569", edgecolor="#ffffff", lw=0.8, zorder=10)
            ax.text(obj[0, 0] + 0.02, obj[0, 1] + 0.022, "Door Handle", ha="left", va="bottom", fontsize=6.8, fontweight="bold", color="#475569", zorder=10)
            start_drawn = True

    vee = np.asarray(vlc["ee"], float)[:, :2]
    vobj = np.asarray(vlc["obj"], float)[:, :2]
    ax.plot(vobj[:, 0], vobj[:, 1], color="#15803d", ls=":", lw=1.6, alpha=0.75, zorder=8)
    ax.plot(vee[:, 0], vee[:, 1], color="#ffffff", ls="-", lw=4.5, alpha=0.88, zorder=9)
    ax.plot(vee[:, 0], vee[:, 1], color=VLC_GREEN, ls="-", lw=2.8,
            label=f"Adaptive VLC ({vlc['first_success_time_s']:.2f}s ✓, holds)", zorder=10)
    ax.scatter([vee[-1, 0]], [vee[-1, 1]], marker="*", s=145, color=VLC_GREEN, edgecolor="#ffffff", lw=0.9, zorder=11)

    ax.set_title("(c) Meta-World MT10 (door-open-v3, Zero-Shot Transfer)", fontsize=9.8, fontweight="bold", color="#0f172a", loc="left", pad=6)
    ax.set_xlabel("Workspace x (m)", fontsize=8.4, color="#334155")
    ax.set_ylabel("Workspace y (m)", fontsize=8.4, color="#334155")
    ax.set_xlim(-0.82, 0.42)
    ax.set_ylim(0.32, 0.90)
    leg = ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, handlelength=1.8)
    for txt in leg.get_texts():
        if "Adaptive VLC" in txt.get_text():
            txt.set_fontweight("bold")
            txt.set_color(VLC_GREEN_DARK)
    ax.tick_params(labelsize=7.8, colors="#475569")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _draw_spot_panel(ax, spot_pivot_hero: dict[str, Any]):
    # Per coordinator #71/#83 & code-auditor #74: plot spot__locomujoco_BDSpot_velocity_rough_0_default
    # Passing OaP (8.4s ✓) drawn in distinct muted amber dashed (non-red!), failed/fallen baselines in red with X!
    h = next(x for x in spot_pivot_hero["heroes"] if "velocity_rough" in x["key"])
    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle=":", lw=0.5, color="#cbd5e1", alpha=0.8, zorder=0)
    ax.axhspan(-0.55, 3.10, facecolor="#f1f5f9", alpha=0.45, zorder=0)

    rxy = np.asarray(h["route_xy"], float)
    if len(rxy) >= 2:
        ax.plot(rxy[:, 0], rxy[:, 1], color="#94a3b8", lw=1.0, ls=":", alpha=0.65, zorder=2)

    gx, gy = h["goal_xy"][:2]
    gr = float(h.get("goal_r_m", 0.5))
    ax.add_patch(Circle((gx, gy), gr, facecolor="#bbf7d0", edgecolor=VLC_GREEN, lw=1.4, alpha=0.55, zorder=2))
    ax.text(gx, gy - gr - 0.08, "GOAL", ha="center", va="top", fontsize=7.0, fontweight="bold", color=VLC_GREEN_DARK, zorder=9)

    sx, sy = h["start_xy"][:2]
    ax.scatter([sx], [sy], marker="s", s=40, color="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=10)
    ax.text(sx + 0.02, sy - 0.14, "START", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#0f172a", zorder=10)

    # Passing baseline (OaP gpt-6.1) in muted amber dashed with checkmark per #83!
    oap = h["methods"]["oap_gpt61_sol"]
    oap_xy = np.asarray(oap["traj_txyzyaw"], float)[:, 1:3]
    ax.plot(oap_xy[:, 0], oap_xy[:, 1], color="#d97706", ls="--", lw=2.0, alpha=0.92,
            label=f"OaP gpt-6.1 ({oap['hit_s']:.1f}s ✓)", zorder=5)
    ax.scatter([oap_xy[-1, 0]], [oap_xy[-1, 1]], marker="o", s=34, color="#d97706", edgecolor="#ffffff", lw=0.7, zorder=6)

    # Failed/fallen baselines strictly in red shades with X markers
    fail_order = [
        ("dwa_tuned", "DWA-Tuned"),
        ("nav2_mppi", "Nav2-MPPI"),
        ("qwen38_4shot", "Qwen3.8 4-Shot"),
        ("nn_hr", "NN-HR Retrieval"),
    ]
    for i, (mk, short_lbl) in enumerate(fail_order):
        m = h["methods"][mk]
        arr = np.asarray(m["traj_txyzyaw"], float)
        xy = arr[:, 1:3]
        col, ls, lw = RED_PALETTE[i % len(RED_PALETTE)]
        fell = bool(m.get("fell", False))
        lbl = f"{short_lbl} (✕ fell)" if fell else f"{short_lbl} (✕ stall)"
        ax.plot(xy[:, 0], xy[:, 1], color=col, ls=ls, lw=lw, alpha=0.88, label=lbl, zorder=4)
        ax.scatter([xy[-1, 0]], [xy[-1, 1]], marker="X", s=70, color=col, edgecolor="#ffffff", lw=0.85, zorder=7)

    vlc = h["methods"]["adaptive_vlc_sfthr"]
    varr = np.asarray(vlc["traj_txyzyaw"], float)
    vxy = varr[:, 1:3]
    ax.plot(vxy[:, 0], vxy[:, 1], color="#ffffff", ls="-", lw=4.5, alpha=0.88, zorder=8)
    ax.plot(vxy[:, 0], vxy[:, 1], color=VLC_GREEN, ls="-", lw=2.8,
            label=f"Adaptive VLC SFT-HR ({vlc['hit_s']:.2f}s ✓)", zorder=9)
    ax.scatter([vxy[-1, 0]], [vxy[-1, 1]], marker="*", s=145, color=VLC_GREEN, edgecolor="#ffffff", lw=0.9, zorder=10)

    ax.set_xlim(-0.35, 3.65)
    ax.set_ylim(-0.48, 3.15)
    ax.set_title("(d) Zero-Shot Boston Dynamics Spot (LocoMuJoCo Rough)", fontsize=9.8, fontweight="bold", color="#0f172a", loc="left", pad=6)
    ax.set_xlabel("x (m)", fontsize=8.4, color="#334155")
    ax.set_ylabel("y (m)", fontsize=8.4, color="#334155")
    leg = ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95, ncol=2, columnspacing=0.75, handlelength=1.8)
    for txt in leg.get_texts():
        if "Adaptive VLC" in txt.get_text():
            txt.set_fontweight("bold")
            txt.set_color(VLC_GREEN_DARK)
    ax.tick_params(labelsize=7.8, colors="#475569")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def build_fig1():
    barn_hero = json.loads((BENCH / "barn_hero_trajectories.json").read_text())
    cr_hero = json.loads((BENCH / "commonroad_hero_trajectories.json").read_text())
    mw_hero = json.loads((BENCH / "metaworld_hero_trajectories.json").read_text())
    spot_pivot_hero = json.loads((BENCH / "spot_pivot_hero_trajectories.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), dpi=300)
    _draw_barn_panel(axes[0, 0], barn_hero)
    _draw_commonroad_panel(axes[0, 1], cr_hero)
    _draw_metaworld_panel(axes[1, 0], mw_hero)
    _draw_spot_panel(axes[1, 1], spot_pivot_hero)

    # No duplicate suptitle (IEEEtran caption carries it — saves vertical height & enlarges panel fonts!)
    plt.tight_layout(h_pad=1.35, w_pad=1.3)
    for ext in ("png", "pdf"):
        out_p = OUT / f"fig1_hero_overlays.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


# =====================================================================
# FIGURE 3: HEADLINE EXTERNAL BENCHMARKS (GROUPED BARS + WILSON CIs)
# =====================================================================
def _bar_col_fig3(cat: str) -> str:
    return {
        "vlc": VLC_GREEN,
        "classical": "#3b82f6",
        "rl_vla": "#f59e0b",
        "llm": "#dc2626",
        "ref": "#64748b",
    }[cat]


def build_fig3():
    barn = json.loads((BENCH / "barn_final_paper_results.json").read_text())
    cr = json.loads((BENCH / "commonroad_final_paper_results.json").read_text())
    mw = json.loads((BENCH / "metaworld_final_paper_results.json").read_text())

    # Helper lookups from audited JSONs
    bs = {r["method"]: r for r in barn["suite_table"]}
    cm = cr["methods"]
    mm = mw["methods"]

    panels = [
        {
            "title": "ICRA BARN Navigation",
            "subtitle": "80 episodes / 50 unseen worlds (MuJoCo rover)",
            "paired_note": "VLC (R=1): 0 coll, 1.35× faster & +68% clr vs APPLD-Cls;\n94.4% on n=36 OaP subset (1.87× vs OaP gpt-6.1)",
            "entries": [
                {"label": "Adaptive VLC\n(R=1, $0)", "pass": bs["adaptive_vlc_m2_R1"]["pass"], "n": bs["adaptive_vlc_m2_R1"]["n"], "coll": bs["adaptive_vlc_m2_R1"]["coll"], "cat": "vlc"},
                {"label": "APPLD-Cls", "pass": bs["appld_official_cls"]["pass"], "n": bs["appld_official_cls"]["n"], "coll": bs["appld_official_cls"]["coll"], "cat": "classical"},
                {"label": "APPLR-SAC\n(47/50 seen)", "pass": bs["applr_rl_sac"]["pass"], "n": bs["applr_rl_sac"]["n"], "coll": bs["applr_rl_sac"]["coll"], "cat": "rl_vla"},
                {"label": "OaP Qwen3.8\n(n=36)", "pass": bs["oap_qwen_B8_best"]["pass"], "n": bs["oap_qwen_B8_best"]["n"], "coll": bs["oap_qwen_B8_best"]["coll"], "cat": "llm"},
                {"label": "OaP gpt-6.1\n(n=36)", "pass": bs["oap_gpt61_B8_best"]["pass"], "n": bs["oap_gpt61_B8_best"]["n"], "coll": bs["oap_gpt61_B8_best"]["coll"], "cat": "llm"},
                {"label": "DWA-Tuned", "pass": bs["dwa_barn_tuned"]["pass"], "n": bs["dwa_barn_tuned"]["n"], "coll": bs["dwa_barn_tuned"]["coll"], "cat": "classical"},
                {"label": "Log-MPPI", "pass": bs["log_mppi_official"]["pass"], "n": bs["log_mppi_official"]["n"], "coll": bs["log_mppi_official"]["coll"], "cat": "classical"},
                {"label": "Nav2-MPPI\n(Fast)", "pass": bs["nav2_mppi_fast"]["pass"], "n": bs["nav2_mppi_fast"]["n"], "coll": bs["nav2_mppi_fast"]["coll"], "cat": "classical"},
            ],
        },
        {
            "title": "CommonRoad Dynamic Traffic",
            "subtitle": "53 tasks / 32 unseen scenarios (MuJoCo kart)",
            "paired_note": "Highest deployable (41.5%): 4.2× fewer coll.\nthan TUM CR-RP; +9.4 pp vs OaP gpt-6.1",
            "entries": [
                {"label": "Adaptive VLC\n(R=1, $0)", "pass": cm["adaptive_vlc_r1"]["pass"], "n": cm["adaptive_vlc_r1"]["n"], "coll": cm["adaptive_vlc_r1"]["collisions"], "cat": "vlc"},
                {"label": "OaP Qwen3.8\n(Local)", "pass": cm["oap_qwen38_local"]["pass"], "n": cm["oap_qwen38_local"]["n"], "coll": cm["oap_qwen38_local"]["collisions"], "cat": "llm"},
                {"label": "OaP gpt-6.1\n(53/53)", "pass": cm["oap_gpt61sol"]["pass"], "n": cm["oap_gpt61sol"]["n"], "coll": cm["oap_gpt61sol"]["collisions"], "cat": "llm"},
                {"label": "IDM+MOBIL", "pass": cm["idm_mobil"]["pass"], "n": cm["idm_mobil"]["n"], "coll": cm["idm_mobil"]["collisions"], "cat": "classical"},
                {"label": "Werling\nLattice", "pass": cm["werling_lattice_cr_rp_components"]["pass"], "n": cm["werling_lattice_cr_rp_components"]["n"], "coll": cm["werling_lattice_cr_rp_components"]["collisions"], "cat": "classical"},
                {"label": "LanguageMPC\n(gpt-6.1)", "pass": cm["languagempc_gpt61sol"]["pass"], "n": cm["languagempc_gpt61sol"]["n"], "coll": cm["languagempc_gpt61sol"]["collisions"], "cat": "llm"},
                {"label": "TUM\nCR-RP", "pass": cm["official_commonroad_rp"]["pass"], "n": cm["official_commonroad_rp"]["n"], "coll": cm["official_commonroad_rp"]["collisions"], "cat": "classical"},
            ],
        },
        {
            "title": "Meta-World MT10 (Final-Step Hold)",
            "subtitle": "50 eps (10 tasks × 5 seeds), zero-shot transfer",
            "paired_note": "60% final-step (+12 pp vs MT50 SmolVLA,\n+2 pp & 1.17× faster vs OaP gpt-6.1 at $0)",
            "entries": [
                {"label": "Adaptive VLC\n(R=1, $0)", "pass": mm["adaptive_vlc_r1"]["pass_final_step"], "n": mm["adaptive_vlc_r1"]["n"], "coll": None, "cat": "vlc"},
                {"label": "TD-MPC2\n(MT80 RL)", "pass": mm["tdmpc2_mt80_48m"]["pass_final_step"], "n": mm["tdmpc2_mt80_48m"]["n"], "coll": None, "cat": "rl_vla"},
                {"label": "Qwen3.8\n4-Shot", "pass": mm["few_shot_qwen_4shot"]["pass_final_step"], "n": mm["few_shot_qwen_4shot"]["n"], "coll": None, "cat": "llm"},
                {"label": "OaP gpt-6.1\n($1.78)", "pass": mm["oap_gpt61_sol"]["pass_final_step"], "n": mm["oap_gpt61_sol"]["n"], "coll": None, "cat": "llm"},
                {"label": "SmolVLA\n(MT50 VLA)", "pass": mm["smolvla_metaworld"]["pass_final_step"], "n": mm["smolvla_metaworld"]["n"], "coll": None, "cat": "rl_vla"},
                {"label": "OaP Qwen3.8\n(Local)", "pass": mm["oap_qwen38"]["pass_final_step"], "n": mm["oap_qwen38"]["n"], "coll": None, "cat": "llm"},
                {"label": "L2R gpt-6.1\n/ Default", "pass": mm["l2r_gpt61_sol"]["pass_final_step"], "n": mm["l2r_gpt61_sol"]["n"], "coll": None, "cat": "llm"},
            ],
        },
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.55), dpi=300)
    for idx, (ax, b) in enumerate(zip(axes, panels)):
        entries = b["entries"]
        x = np.arange(len(entries))
        rates = [100.0 * e["pass"] / e["n"] for e in entries]
        lo_e, hi_e = [], []
        for e, r in zip(entries, rates):
            lo, hi = wilson_ci(e["pass"], e["n"])
            lo_e.append(max(0.0, r - 100.0 * lo))
            hi_e.append(max(0.0, 100.0 * hi - r))

        cols = [_bar_col_fig3(e["cat"]) for e in entries]
        bars = ax.bar(x, rates, width=0.64, color=cols, edgecolor="#0f172a", lw=0.75, zorder=3)
        ax.errorbar(x, rates, yerr=[lo_e, hi_e], fmt="none", ecolor="#334155", elinewidth=0.95, capsize=2.5, capthick=0.85, zorder=4)
        bars[0].set_edgecolor(VLC_GREEN_DARK)
        bars[0].set_linewidth(1.65)

        ymax = 132.0 if idx != 1 else 78.0
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle=":", lw=0.6, color="#cbd5e1", zorder=0)

        for xi, r, hi, e in zip(x, rates, hi_e, entries):
            is_v = e["cat"] == "vlc"
            txt = f"{r:.1f}%"
            if e["coll"] is not None:
                txt += f"\n({e['coll']}c)"
            ax.text(xi, r + hi + (1.8 if idx != 1 else 1.2), txt, ha="center", va="bottom",
                    fontsize=6.8 if not is_v else 7.3,
                    fontweight="bold" if is_v else "normal",
                    color=VLC_GREEN_DARK if is_v else "#1e293b", linespacing=1.02, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels([e["label"] for e in entries], rotation=35 if len(entries) >= 8 else 28,
                           ha="right", fontsize=6.9 if len(entries) >= 8 else 7.3, color="#1e293b")
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.get_xticklabels()[0].set_color(VLC_GREEN_DARK)

        if idx == 0:
            ax.set_ylabel("Task Success Rate (% ± 95% Wilson CI)", fontsize=8.8, fontweight="bold", color="#0f172a")
        ax.set_title(f"({chr(97 + idx)}) {b['title']}\n{b['subtitle']}", fontsize=9.1, fontweight="bold", color="#0f172a", loc="left", pad=7)
        ax.tick_params(axis="y", labelsize=7.9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        ax.text(0.98, 0.97, b["paired_note"], transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5, fontweight="bold", color=VLC_GREEN_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdf4", ec=VLC_GREEN, lw=0.8), zorder=6)

    legend_handles = [
        Patch(facecolor=VLC_GREEN, edgecolor=VLC_GREEN_DARK, lw=1.4, label="Adaptive VLC (Ours, $0 API)"),
        Patch(facecolor="#3b82f6", edgecolor="#0f172a", lw=0.7, label="Classical Robotics Planners"),
        Patch(facecolor="#f59e0b", edgecolor="#0f172a", lw=0.7, label="Pretrained RL / World-Model / VLA"),
        Patch(facecolor="#dc2626", edgecolor="#0f172a", lw=0.7, label="LLM / VLM Planners (OaP / LangMPC / L2R / 4-Shot)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=8.2)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.2)
    for ext in ("png", "pdf"):
        out_p = OUT / f"fig3_benchmarks_headline.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


# =====================================================================
# FIGURE 5: ZERO-SHOT UNSEEN ROBOTS WITHIN SEEN FAMILIES (SFT-HR)
# =====================================================================
def build_fig5():
    u = json.loads((BENCH / "unseen_robots_final_paper_results.json").read_text())
    sp = u["spot_playground_locomujoco"]["methods"]
    ur = u["robot2_ur5e_official_robosuite_30"]["methods"]
    om = u["robot3_omni_official_barn_40"]["methods"]

    panels = [
        {
            "title": "Boston Dynamics Spot (0 Spot Train)",
            "subtitle": "MuJoCo Playground + LocoMuJoCo (n=32; BARN in text)",
            "seen_ref": None,
            "note": "16/16 (100%) on Playground; 2.64× faster\nvs Nav2, 1.97× vs DWA, 1.75× vs OaP",
            "entries": [
                {"label": "Adaptive VLC\nR=1 ($0)", "pass": sp["vlc_sfthr_adaptive_r1"]["pass"], "n": sp["vlc_sfthr_adaptive_r1"]["n"], "coll": None, "cat": "vlc"},
                {"label": "SFT-HR\nGreedy", "pass": sp["vlc_sfthr_greedy"]["pass"], "n": sp["vlc_sfthr_greedy"]["n"], "coll": None, "cat": "vlc"},
                {"label": "NN-HR\nRetrieval", "pass": sp["nn_hr"]["pass"], "n": sp["nn_hr"]["n"], "coll": None, "cat": "rl_vla"},
                {"label": "DWA-Tuned", "pass": sp["dwa_tuned"]["pass"], "n": sp["dwa_tuned"]["n"], "coll": None, "cat": "classical"},
                {"label": "Qwen3.8\n4-Shot", "pass": sp["qwen38_4shot"]["pass"], "n": sp["qwen38_4shot"]["n"], "coll": None, "cat": "llm"},
                {"label": "OaP gpt-6.1\n(n=12)", "pass": sp["oap_gpt61_sol"]["pass"], "n": sp["oap_gpt61_sol"]["n"], "coll": None, "cat": "llm"},
                {"label": "Nav2-MPPI", "pass": sp["nav2_mppi"]["pass"], "n": sp["nav2_mppi"]["n"], "coll": None, "cat": "classical"},
                {"label": "Default MPC\n(Open-Field UB)", "pass": sp["default_mpc"]["pass"], "n": sp["default_mpc"]["n"], "coll": None, "cat": "ref"},
            ],
        },
        {
            "title": "UR5e 6-DOF Arm (0 UR5e Train)",
            "subtitle": "Robosuite v1.4.0 (6 tasks × 5 seeds = 30)",
            "seen_ref": None,
            "note": "0% → 26.7% → 30.0% R=0\n→ 36.7% R=1 (in-suite 66.7%)",
            "entries": [
                {"label": "Adaptive VLC\nR=1 ($0)", "pass": ur["vlc_sfthr_adaptive_r1"]["pass_final"], "n": ur["vlc_sfthr_adaptive_r1"]["n"], "coll": None, "cat": "vlc"},
                {"label": "Adaptive VLC\nR=0 (SFT-HR)", "pass": ur["vlc_sfthr_adaptive_r0"]["pass_final"], "n": ur["vlc_sfthr_adaptive_r0"]["n"], "coll": None, "cat": "vlc"},
                {"label": "SFT-HR\nGreedy", "pass": ur["vlc_sfthr_greedy"]["pass_final"], "n": ur["vlc_sfthr_greedy"]["n"], "coll": None, "cat": "vlc"},
                {"label": "OaP gpt-6.1\n(n=12)", "pass": ur["oap_gpt61_sol"]["pass_final"], "n": ur["oap_gpt61_sol"]["n"], "coll": None, "cat": "llm"},
                {"label": "MoveIt-Style\n(8-Stage UB)", "pass": ur["moveit_style"]["pass_final"], "n": ur["moveit_style"]["n"], "coll": None, "cat": "ref"},
                {"label": "4-Shot / NN\n/ Default", "pass": ur["qwen38_4shot"]["pass_final"], "n": ur["qwen38_4shot"]["n"], "coll": None, "cat": "llm"},
            ],
        },
        {
            "title": "Holonomic Omni (0 Omni Train)",
            "subtitle": "ICRA BARN (40 unseen worlds, 0 coll)",
            "seen_ref": None,
            "note": "0 coll across 40 worlds;\n1.30× vs Nav2, 1.61× vs OaP",
            "entries": [
                {"label": "Adaptive VLC\nR=1 ($0)", "pass": om["vlc_sfthr_adaptive_r1"]["pass"], "n": om["vlc_sfthr_adaptive_r1"]["n"], "coll": om["vlc_sfthr_adaptive_r1"]["collision_count"], "cat": "vlc"},
                {"label": "Adaptive VLC\nR=0 (SFT-HR)", "pass": om["vlc_sfthr_adaptive_r0"]["pass"], "n": om["vlc_sfthr_adaptive_r0"]["n"], "coll": om["vlc_sfthr_adaptive_r0"]["collision_count"], "cat": "vlc"},
                {"label": "SFT-HR\nGreedy", "pass": om["vlc_sfthr_greedy"]["pass"], "n": om["vlc_sfthr_greedy"]["n"], "coll": om["vlc_sfthr_greedy"]["collision_count"], "cat": "vlc"},
                {"label": "OaP gpt-6.1\n(n=12)", "pass": om["oap_gpt61_sol"]["pass"], "n": om["oap_gpt61_sol"]["n"], "coll": om["oap_gpt61_sol"]["collision_count"], "cat": "llm"},
                {"label": "DWA-Tuned", "pass": om["dwa_tuned"]["pass"], "n": om["dwa_tuned"]["n"], "coll": om["dwa_tuned"]["collision_count"], "cat": "classical"},
                {"label": "Nav2-MPPI", "pass": om["nav2_mppi"]["pass"], "n": om["nav2_mppi"]["n"], "coll": om["nav2_mppi"]["collision_count"], "cat": "classical"},
                {"label": "Route/Default\nMPC (UB)", "pass": om["default_mpc"]["pass"], "n": om["default_mpc"]["n"], "coll": om["default_mpc"]["collision_count"], "cat": "ref"},
                {"label": "Qwen 4-Shot", "pass": om["qwen38_4shot"]["pass"], "n": om["qwen38_4shot"]["n"], "coll": om["qwen38_4shot"]["collision_count"], "cat": "llm"},
            ],
        },
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.15), dpi=300, sharey=True)
    for idx, (ax, rob) in enumerate(zip(axes, panels)):
        entries = rob["entries"]
        x = np.arange(len(entries))
        rates = [100.0 * e["pass"] / e["n"] for e in entries]
        lo_e, hi_e = [], []
        for e, r in zip(entries, rates):
            lo, hi = wilson_ci(e["pass"], e["n"])
            lo_e.append(max(0.0, r - 100.0 * lo))
            hi_e.append(max(0.0, 100.0 * hi - r))

        cols = []
        for e in entries:
            if e["cat"] == "vlc":
                cols.append(VLC_GREEN if ("R=1" in e["label"] or "Zero-Shot" in e["label"]) else ("#22c55e" if "R=0" in e["label"] else "#86efac"))
            else:
                cols.append(_bar_col_fig3(e["cat"]))
        bars = ax.bar(x, rates, width=0.64, color=cols, edgecolor="#0f172a", lw=0.75, zorder=3)
        ax.errorbar(x, rates, yerr=[lo_e, hi_e], fmt="none", ecolor="#334155", elinewidth=0.95, capsize=2.5, capthick=0.85, zorder=4)
        bars[0].set_edgecolor(VLC_GREEN_DARK)
        bars[0].set_linewidth(1.65)

        if rob.get("seen_ref") is not None:
            sr = 100.0 * float(rob["seen_ref"])
            ax.axhline(sr, color="#475569", ls="--", lw=1.1, zorder=2)
            ax.text(len(entries) - 0.5, sr + 2.0, f"Seen-robot SFT3 ref: {sr:.1f}%", ha="right", va="bottom",
                    fontsize=6.8, color="#334155", style="italic")

        for xi, r, hi, e in zip(x, rates, hi_e, entries):
            is_v = e["cat"] == "vlc" and xi == 0
            txt = f"{r:.1f}%"
            if e["coll"] is not None:
                txt += f"\n({e['coll']}c)"
            ax.text(xi, r + hi + 1.8, txt, ha="center", va="bottom",
                    fontsize=6.9 if not is_v else 7.4,
                    fontweight="bold" if is_v else "normal",
                    color=VLC_GREEN_DARK if is_v else "#1e293b", linespacing=1.02, zorder=5)

        ax.set_ylim(0, 128)
        ax.grid(axis="y", ls=":", lw=0.6, color="#cbd5e1", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([e["label"] for e in entries], rotation=35 if len(entries) >= 8 else 26,
                           ha="right", fontsize=6.8 if len(entries) >= 8 else 7.2, color="#1e293b")
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.get_xticklabels()[0].set_color(VLC_GREEN_DARK)

        ax.set_title(f"({chr(97 + idx)}) {rob['title']}\n{rob['subtitle']}", fontsize=9.0, fontweight="bold", color="#0f172a", loc="left", pad=6)
        if idx == 0:
            ax.set_ylabel("Zero-Shot Success Rate (% ± 95% Wilson CI)", fontsize=8.6, fontweight="bold", color="#0f172a")
        ax.tick_params(axis="y", labelsize=7.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        ax.text(0.03, 0.97, rob["note"], transform=ax.transAxes, ha="left", va="top",
                fontsize=6.6, fontweight="bold", color=VLC_GREEN_DARK,
                bbox=dict(boxstyle="round,pad=0.20", fc="#f0fdf4", ec=VLC_GREEN, lw=0.8), zorder=6)

    # No duplicate suptitle (IEEEtran caption carries it — saves vertical height for 6-page budget!)
    plt.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        out_p = OUT / f"fig5_unseen_robots.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1()
    build_fig3()
    build_fig5()

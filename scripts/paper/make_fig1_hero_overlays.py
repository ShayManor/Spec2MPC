"""Generate Figure 1: Hero Green-vs-Red Real Trajectory Overlays (300 DPI PNG + vector PDF).

CRITICAL VISUAL SPEC:
- Multi-panel 2x2 real trajectory overlay across the 3 winning external benchmarks + Zero-Shot Boston Dynamics Spot.
- Adaptive VLC: crisp vivid green (#16a34a), thick solid line (lw=2.8), green star arrival + time-to-goal callout.
- ALL competing baselines: distinct red/crimson shades (#dc2626, #ef4444, #991b1b, #b91c1c; dashed/dashdot/dotted)
  with bold 'X' crash/stall markers and time/failure callouts.
- Zero synthetic data: loads real closed-loop trajectories directly from audited *_hero_trajectories.json files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VLC_GREEN = "#16a34a"
VLC_GREEN_DARK = "#14532d"
VLC_GREEN_BG = "#dcfce7"

RED_STYLES = [
    ("#dc2626", "--", 2.0),   # Vivid crimson dashed
    ("#991b1b", "-.", 1.9),   # Dark red dash-dot
    ("#ef4444", ":", 2.0),    # Bright coral-red dotted
    ("#b91c1c", (0, (4, 2, 1, 2)), 1.8),  # Deep red dash-dot-dot
    ("#f87171", "--", 1.7),   # Light crimson dashed
]


def _extract_xy(traj: Any) -> np.ndarray:
    """Flexibly normalize trajectory array ([T,2], [T,3], or dict with x/y/xy/base_xy/ee_xyz) -> [T, 2]."""
    if isinstance(traj, dict):
        for k in ("xy", "base_xy", "ego_xy", "path_xy", "ee_xy", "traj_xy", "positions", "pos"):
            if k in traj and traj[k] is not None:
                a = np.asarray(traj[k], dtype=float)
                if a.ndim == 2 and a.shape[1] >= 2:
                    return a[:, :2]
        if "x" in traj and "y" in traj:
            return np.column_stack([np.asarray(traj["x"], float), np.asarray(traj["y"], float)])
        if "ee_xyz" in traj:
            a = np.asarray(traj["ee_xyz"], float)
            return a[:, [0, 2]]  # X-Z plane for manipulation clarity
    a = np.asarray(traj, dtype=float)
    if a.ndim == 2 and a.shape[1] >= 2:
        return a[:, :2]
    return np.zeros((0, 2), dtype=float)


def _is_vlc(name: str) -> bool:
    lo = name.lower()
    return ("adaptive" in lo and "vlc" in lo) or lo.startswith("vlc") or ("sfthr" in lo) or ("sft-hr" in lo)


def _draw_2d_nav_panel(ax, panel_data: dict[str, Any], panel_tag: str, title: str,
                       xlabel: str = "x (m)", ylabel: str = "y (m)", is_highway: bool = False):
    ax.set_facecolor("#f8fafc" if not is_highway else "#f1f5f9")
    ax.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", alpha=0.8, zorder=0)

    # 1. Road lanes (Highway / CommonRoad)
    for lane_y in panel_data.get("lane_y", []):
        ax.axhline(lane_y, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=1)
    for boundary_y in panel_data.get("road_bounds_y", []):
        ax.axhline(boundary_y, color="#475569", linestyle="-", linewidth=1.4, zorder=1)
    for poly_pts in panel_data.get("road_polygons", []):
        p = np.asarray(poly_pts, float)[:, :2]
        ax.add_patch(Polygon(p, closed=True, facecolor="#e2e8f0", edgecolor="#94a3b8", lw=0.8, zorder=1))

    # 2. Static obstacles (cylinders or polygons)
    cyl_r = float(panel_data.get("obstacle_radius_m", 0.075))
    obs_xy = panel_data.get("obstacles_xy") or panel_data.get("obs_xy") or []
    if len(obs_xy):
        obs_arr = np.asarray(obs_xy, float)
        for ox, oy in obs_arr[:, :2]:
            ax.add_patch(Circle((ox, oy), cyl_r, facecolor="#64748b", edgecolor="#334155", lw=0.6, alpha=0.85, zorder=2))
    for box in panel_data.get("obstacle_boxes", []):
        # box: [cx, cy, half_l, half_w] or polygon
        if len(box) == 4 and not isinstance(box[0], (list, tuple)):
            cx, cy, hl, hw = box
            ax.add_patch(Rectangle((cx - hl, cy - hw), 2 * hl, 2 * hw,
                                   facecolor="#94a3b8", edgecolor="#334155", lw=0.8, alpha=0.85, zorder=2))
        else:
            ax.add_patch(Polygon(np.asarray(box, float)[:, :2], closed=True,
                                 facecolor="#94a3b8", edgecolor="#334155", lw=0.8, alpha=0.85, zorder=2))

    # 3. Moving traffic (CommonRoad / Highway)
    for tr_idx, npc in enumerate(panel_data.get("traffic", [])):
        txy = _extract_xy(npc)
        if len(txy) >= 2:
            ax.plot(txy[:, 0], txy[:, 1], color="#64748b", lw=1.1, ls=":", alpha=0.65, zorder=2)
            # Ghost boxes along motion
            for k in np.linspace(0, len(txy) - 1, min(4, len(txy)), dtype=int):
                alpha = 0.20 + 0.50 * (k / max(len(txy) - 1, 1))
                ax.add_patch(Rectangle((txy[k, 0] - 1.8, txy[k, 1] - 0.85), 3.6, 1.7,
                                       facecolor="#94a3b8", edgecolor="#475569", lw=0.7, alpha=alpha, zorder=2))
            if len(txy) >= 2:
                dx, dy = txy[-1, 0] - txy[-2, 0], txy[-1, 1] - txy[-2, 1]
                if np.hypot(dx, dy) > 1e-3:
                    ax.annotate("", xy=txy[-1], xytext=txy[-2],
                                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0), zorder=3)

    # 4. Reference route (faint gray dotted)
    if panel_data.get("route_xy") is not None:
        rxy = np.asarray(panel_data["route_xy"], float)[:, :2]
        if len(rxy) >= 2:
            ax.plot(rxy[:, 0], rxy[:, 1], color="#94a3b8", lw=1.0, ls=":", alpha=0.65, label="Ref. route", zorder=2)

    # 5. Goal region / point
    if panel_data.get("goal_poly") is not None:
        gp = np.asarray(panel_data["goal_poly"], float)[:, :2]
        ax.add_patch(Polygon(gp, closed=True, facecolor="#bbf7d0", edgecolor=VLC_GREEN, lw=1.3, alpha=0.55, zorder=2))
        gc = gp.mean(axis=0)
        ax.text(gc[0], gc[1], "GOAL", ha="center", va="center", fontsize=6.5, fontweight="bold", color=VLC_GREEN_DARK, zorder=3)
    elif panel_data.get("goal_xy") is not None:
        gx, gy = panel_data["goal_xy"][:2]
        gr = float(panel_data.get("goal_radius_m", 0.65))
        ax.add_patch(Circle((gx, gy), gr, facecolor="#bbf7d0", edgecolor=VLC_GREEN, lw=1.3, alpha=0.55, zorder=2))
        ax.text(gx, gy, "GOAL", ha="center", va="center", fontsize=6.5, fontweight="bold", color=VLC_GREEN_DARK, zorder=3)

    # 6. Trajectories: baselines first (red shades), Adaptive VLC on top (vivid green)!
    methods = panel_data.get("methods", {})
    vlc_items = [(k, v) for k, v in methods.items() if _is_vlc(k)]
    base_items = [(k, v) for k, v in methods.items() if not _is_vlc(k)]

    start_drawn = False
    for idx, (mname, mdata) in enumerate(base_items):
        xy = _extract_xy(mdata)
        if len(xy) < 2:
            continue
        col, ls, lw = RED_STYLES[idx % len(RED_STYLES)]
        succ = bool(mdata.get("success", False))
        coll = bool(mdata.get("collision", False))
        t_s = mdata.get("sim_time_s", mdata.get("time_s"))
        status_str = "crash" if coll else ("stall/fail" if not succ else (f"{t_s:.1f}s" if t_s is not None else "pass"))
        lbl = f"{mname} ({status_str})"
        ax.plot(xy[:, 0], xy[:, 1], color=col, linestyle=ls, linewidth=lw, alpha=0.92, label=lbl, zorder=4)
        if not succ:
            ax.scatter([xy[-1, 0]], [xy[-1, 1]], marker="X", s=68, color=col, edgecolor="#ffffff", linewidth=0.8, zorder=6)
        else:
            ax.scatter([xy[-1, 0]], [xy[-1, 1]], marker="o", s=30, color=col, edgecolor="#ffffff", linewidth=0.6, zorder=5)
        if not start_drawn:
            ax.scatter([xy[0, 0]], [xy[0, 1]], marker="s", s=38, color="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=7)
            start_drawn = True

    for mname, mdata in vlc_items:
        xy = _extract_xy(mdata)
        if len(xy) < 2:
            continue
        t_s = mdata.get("sim_time_s", mdata.get("time_s"))
        t_lbl = f" ({t_s:.1f}s ✓)" if t_s is not None else " (✓)"
        # Subtle white halo behind vivid green trajectory so it pops cleanly over everything
        ax.plot(xy[:, 0], xy[:, 1], color="#ffffff", linestyle="-", linewidth=4.4, alpha=0.85, zorder=7)
        ax.plot(xy[:, 0], xy[:, 1], color=VLC_GREEN, linestyle="-", linewidth=2.9, label=f"{mname}{t_lbl}", zorder=8)
        ax.scatter([xy[-1, 0]], [xy[-1, 1]], marker="*", s=135, color=VLC_GREEN, edgecolor="#ffffff", linewidth=0.9, zorder=9)
        if not start_drawn:
            ax.scatter([xy[0, 0]], [xy[0, 1]], marker="s", s=38, color="#0f172a", edgecolor="#ffffff", lw=0.8, zorder=9)
            start_drawn = True

    ax.set_title(f"({panel_tag}) {title}", fontsize=9.5, fontweight="bold", color="#0f172a", pad=6, loc="left")
    ax.set_xlabel(xlabel, fontsize=8.0, color="#334155")
    ax.set_ylabel(ylabel, fontsize=8.0, color="#334155")
    ax.tick_params(labelsize=7.4, colors="#475569")
    if not is_highway:
        ax.set_aspect("equal", adjustable="datalim")
    leg = ax.legend(loc="best", fontsize=6.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.92)
    for txt in leg.get_texts():
        if "VLC" in txt.get_text() or "SFT-HR" in txt.get_text():
            txt.set_fontweight("bold")
            txt.set_color(VLC_GREEN_DARK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#94a3b8")


def render_hero_figure(panels: list[dict[str, Any]], out_stem: str = "fig1_hero_overlays"):
    """Render 2x2 publication-grade Green-vs-Red hero figure."""
    assert len(panels) == 4, f"Expected 4 panels, got {len(panels)}"
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6), dpi=300)
    tags = ["a", "b", "c", "d"]
    for ax, tag, p in zip(axes.flat, tags, panels):
        _draw_2d_nav_panel(
            ax, p["data"], tag, p["title"],
            xlabel=p.get("xlabel", "x (m)"),
            ylabel=p.get("ylabel", "y (m)"),
            is_highway=bool(p.get("is_highway", False)),
        )

    fig.suptitle(
        "Closed-Loop Trajectories: Adaptive VLC (Green) vs. Competing SOTA Baselines (Red, ✕ = Collision/Stall)",
        fontsize=11.0, fontweight="bold", color="#0f172a", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.968], h_pad=1.6, w_pad=1.6)
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"{out_stem}.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, required=True, help="Path to hero_panels_manifest.json")
    ap.add_argument("--out-stem", type=str, default="fig1_hero_overlays")
    args = ap.parse_args()
    panels = json.loads(Path(args.manifest).read_text())
    render_hero_figure(panels, args.out_stem)

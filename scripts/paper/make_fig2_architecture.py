"""Generate publication-grade Figure 2: Adaptive VLC System Architecture (300 DPI PNG + vector PDF)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, body="", fc="#f8fafc", ec="#475569", lw=1.35,
             title_color="#0f172a", body_color="#334155", title_size=10.0, body_size=8.4,
             radius=0.08, header_fc=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if header_fc:
        hh = min(0.35, h * 0.35)
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=header_fc, edgecolor=ec, linewidth=lw * 0.85, zorder=4,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#ffffff", zorder=5, family="DejaVu Sans")
        if body:
            ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, zorder=5, linespacing=1.22, family="DejaVu Sans")
    else:
        if body:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=5, family="DejaVu Sans")
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, zorder=5, linespacing=1.22, family="DejaVu Sans")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=5, family="DejaVu Sans")


def draw_diamond(ax, cx, cy, hw, hh, text, fc="#fefce8", ec="#ca8a04", lw=1.45, fontsize=8.8):
    pts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=4)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, fontweight="bold",
            color="#713f12", zorder=5, linespacing=1.12, family="DejaVu Sans")


def draw_arrow(ax, p0, p1, color="#334155", lw=1.45, style="-|>", rad=0.0, ls="-", zorder=4):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=style,
        mutation_scale=11.5,
        linewidth=lw,
        color=color,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(11.4, 4.55), dpi=300)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    # Background stage bands
    bands = [
        (0.06, 0.12, 1.98, 4.30, "#f8fafc", "#cbd5e1", "1. Task & Robot Inputs"),
        (2.18, 0.12, 6.42, 4.30, "#f0fdf4", "#bbf7d0", "2. Adaptive Physics-Verified Program Synthesis ($0 API, Zero Rubric Access)"),
        (8.74, 0.12, 2.58, 4.30, "#eff6ff", "#bfdbfe", "3. Safe MPC Execution"),
    ]
    for bx, by, bw, bh, fc, ec, lbl in bands:
        bg = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.10",
                            facecolor=fc, edgecolor=ec, linewidth=1.0, linestyle="--", zorder=1)
        ax.add_patch(bg)
        ax.text(bx + bw / 2, by + bh - 0.17, lbl, ha="center", va="center",
                fontsize=9.4, fontweight="bold", color="#334155", zorder=2, family="DejaVu Sans")

    # ---- Stage 1: Inputs ----
    draw_box(ax, 0.18, 3.06, 1.74, 0.96,
             "Language & Style",
             "Task intent + cues\n(fast / careful / gentle)",
             fc="#ffffff", ec="#64748b", header_fc="#475569")
    draw_box(ax, 0.18, 1.76, 1.74, 1.04,
             "Scene Graph P",
             "From perception: entities,\ngoals, routes & traffic",
             fc="#ffffff", ec="#64748b", header_fc="#475569")
    draw_box(ax, 0.18, 0.38, 1.74, 1.12,
             "Robot Spec",
             "MJCF / URDF kinematics,\nactuators & safety floors",
             fc="#ffffff", ec="#64748b", header_fc="#475569")

    # ---- Stage 2: Adaptive VLC Core ----
    # Top row (Fast path): y in [2.72, 4.02]
    draw_box(ax, 2.30, 2.72, 2.18, 1.30,
             "Grammar-Constrained VLC",
             "Qwen3.8-27B-FP8 + SFT LoRA\nGuided JSON → CostScript\n(stages, costs, until guards)",
             fc="#ffffff", ec="#15803d", lw=1.5, header_fc="#16a34a", title_size=9.4, body_size=8.2)

    draw_box(ax, 4.96, 2.82, 1.66, 1.10,
             "Greedy Dry-Run",
             "N=1, M=2 disjoint seeds\nMuJoCo rollouts\n(perceived scene)",
             fc="#ffffff", ec="#15803d", lw=1.35, header_fc="#15803d", title_size=9.6, body_size=8.1)

    draw_diamond(ax, 7.52, 3.37, 0.68, 0.58, "Clean\nPhysical\nPass?", fc="#fefce8", ec="#ca8a04", lw=1.5, fontsize=8.6)

    # Bottom row (Escalation + Repair): y in [0.36, 1.66]
    draw_box(ax, 2.30, 0.36, 2.66, 1.30,
             "Batched Parallel PGOV (N=8)",
             "1 GPU batch (1.67× N=1 on H200)\nM=2-seed batched MuJoCo dry-run\nLocal Qwen3.8 verifier (rubric-free)",
             fc="#ffffff", ec="#1d4ed8", lw=1.4, header_fc="#2563eb", title_size=9.5, body_size=8.2)

    draw_box(ax, 5.56, 0.36, 2.64, 1.30,
             "R=1 Local Physics Repair",
             "Trigger only if all N=8 fail dry-run\nDiagnose contact/stall snapshots\nPatch CostScript + M=2 verify",
             fc="#ffffff", ec="#b45309", lw=1.4, header_fc="#d97706", title_size=9.5, body_size=8.2)

    # ---- Stage 3: Safe MPC Execution ----
    draw_box(ax, 8.94, 2.72, 2.04, 1.30,
             "Safety-Floor Adapter",
             "Non-overridable clamping:\nmin clearance, speed limit,\nforce / torque bounds",
             fc="#ffffff", ec="#1d4ed8", lw=1.4, header_fc="#1e40af", title_size=9.5, body_size=8.2)

    draw_box(ax, 8.94, 0.36, 2.04, 1.60,
             "Universal MPC Controller",
             "Sampling / HierMPC\n(20–100+ Hz closed-loop)\nZero-shot across arms,\nrovers, karts & Spot",
             fc="#ffffff", ec="#15803d", lw=1.6, header_fc="#15803d", title_size=9.2, body_size=8.2)

    # ---- Arrows ----
    draw_arrow(ax, (1.94, 3.54), (2.28, 3.50), color="#475569")
    draw_arrow(ax, (1.94, 2.28), (2.28, 3.22), color="#475569")
    draw_arrow(ax, (1.94, 0.94), (2.28, 2.94), color="#475569")

    # VLC Policy -> Greedy Dry-Run
    draw_arrow(ax, (4.50, 3.37), (4.94, 3.37), color="#16a34a", lw=1.9)
    ax.text(4.72, 3.52, "N=1", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#15803d",
            bbox=dict(boxstyle="round,pad=0.10", fc="#dcfce7", ec="none"))

    # Greedy Dry-Run -> Decision Diamond
    draw_arrow(ax, (6.64, 3.37), (6.82, 3.37), color="#16a34a", lw=1.9)

    # Decision Diamond -> YES Early-Exit -> Safety-Floor Adapter
    draw_arrow(ax, (8.22, 3.37), (8.92, 3.37), color="#16a34a", lw=2.4)
    ax.text(8.56, 3.58, "YES\nEarly-Exit", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#15803d",
            bbox=dict(boxstyle="round,pad=0.10", fc="#dcfce7", ec="#16a34a", lw=0.8), zorder=6)

    # Decision Diamond -> NO -> Parallel PGOV (N=8) along clean upper corridor y=2.36
    ax.plot([7.52, 7.52, 3.50, 3.50], [2.78, 2.36, 2.36, 1.74], color="#2563eb", lw=1.7, zorder=3)
    draw_arrow(ax, (3.50, 1.80), (3.50, 1.69), color="#2563eb", lw=1.7)
    ax.text(5.48, 2.42, "NO (stall / contact / missed goal)  →  Escalate to Batched N=8",
            ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.14", fc="#dbeafe", ec="#3b82f6", lw=0.8), zorder=6)

    # Parallel PGOV (clean winner) -> Safety-Floor Adapter along clean lower corridor y=1.96
    ax.plot([4.52, 4.52, 8.40, 8.40], [1.68, 1.96, 1.96, 3.06], color="#2563eb", lw=1.45, ls="--", zorder=3)
    draw_arrow(ax, (8.40, 3.06), (8.92, 3.06), color="#2563eb", lw=1.55)
    ax.text(6.48, 2.00, "PGOV clean winner", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.10", fc="#eff6ff", ec="#93c5fd", lw=0.6), zorder=6)

    # Parallel PGOV -> R=1 Repair
    draw_arrow(ax, (4.98, 1.01), (5.54, 1.01), color="#d97706", lw=1.75)
    ax.text(5.26, 1.13, "if fail", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309",
            bbox=dict(boxstyle="round,pad=0.10", fc="#fef3c7", ec="none"))

    # R=1 Repair -> Safety-Floor Adapter
    ax.plot([8.22, 8.54, 8.54], [1.01, 1.01, 2.86], color="#d97706", lw=1.55, zorder=3)
    draw_arrow(ax, (8.54, 2.86), (8.92, 2.86), color="#d97706", lw=1.55)

    # Safety-Floor Adapter -> Universal MPC Controller
    draw_arrow(ax, (9.96, 2.70), (9.96, 1.98), color="#15803d", lw=2.1)
    ax.text(10.07, 2.34, "Verified\nCostScript", ha="left", va="center", fontsize=8.1, fontweight="bold", color="#15803d")

    # Closed-loop feedback arc cleanly OUTSIDE right side of Universal MPC Controller
    draw_arrow(ax, (11.01, 0.72), (11.01, 1.62), color="#15803d", lw=1.55, rad=0.30)
    ax.text(11.28, 1.17, "obs", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#15803d", rotation=90)

    plt.tight_layout(pad=0.12)
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"fig2_architecture.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    main()

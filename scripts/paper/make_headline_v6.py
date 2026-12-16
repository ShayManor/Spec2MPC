"""Headline figure: pass rate on three benchmarks and three robots absent from training.

Every value is read from paper/tables/{benchmarks,benchmarks_v5,benchmarks_v6}. Output: data/previews/headline/.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "paper" / "tables"
OUT = ROOT / "data" / "previews" / "headline"
ACCENT, GRAY, INK, MUTED = "#2a78d6", "#c3c2b7", "#0b0b0b", "#52514e"
METHODS = ["VLC (ours)", "OaP with GPT-6.1", "Qwen 3.8, 4-shot", "Default MPC, no LLM", "Best specialist"]


def load(p: str) -> dict:
    return json.loads((T / p).read_text())


def facets() -> tuple[list, list]:
    barn = {r["method"]: (r["pass"], r["n"]) for r in load("benchmarks/barn_final_paper_results.json")["suite_table"]}
    pn = lambda d, m: (d[m]["pass"], d[m]["n"])  # noqa: E731
    cr = load("benchmarks/commonroad_final_paper_results.json")["methods"]
    mw = load("benchmarks/metaworld_final_paper_results.json")["methods"]
    v_barn = load("benchmarks_v6/unified_barn_eval.json")["methods"]
    v_cr = load("benchmarks_v6/unified_cr_eval.json")["results"]
    v_mw = load("benchmarks_v6/unified_mt10_eval.json")["summaries"]
    v_un = load("benchmarks_v6/unified_unseen_nav_spot_eval.json")
    v_ur = load("benchmarks_v6/unified_ur5e_eval.json")
    un = load("benchmarks_v5/vlcv5_grpo_unseen_and_gen_eval.json")
    spot = load("benchmarks_v5/spot_hierfix_summary.json")
    walk, clut = spot["spot_playground_locomujoco_n32"]["after"], spot["spot_barn_n30"]["after"]
    ur = {k: (v["pass_final"], v["n"]) for k, v in un["robot2_ur5e_robosuite_n30"]["methods"].items()}
    om = un["robot3_omni_barn_n40"]["methods"]
    top = [
        ("BARN", "navigation, 80 episodes", [pn(v_barn, "unified_r1"), barn["oap_gpt61_B3_best"], barn["qwen_fs_f004"],
         barn["default_mpc_f004"], barn["appld_official_cls"]], "APPLD"),
        ("Meta-World MT10", "manipulation, 50 episodes", [pn(v_mw, "unified_r1_base"), pn(mw, "oap_gpt61_sol"),
         pn(mw, "few_shot_qwen_4shot"), pn(mw, "default_mpc"), pn(mw, "tdmpc2_mt80_48m")], "TD-MPC2"),
        ("CommonRoad", "driving in traffic, 53 tasks", [pn(v_cr, "unified_r1_k6_native"), pn(cr, "oap_gpt61sol"),
         pn(cr, "qwen38_4shot_upgraded"), pn(cr, "default_mpc_upgraded"), pn(cr, "idm_mobil")], "IDM+MOBIL"),
    ]
    bottom = [
        ("Spot", "open-field walking, 32 episodes", [pn(v_un["spot_pivot"], "unified_r0")] +
         [pn(walk, m) for m in ("oap_gpt61_sol", "qwen38_4shot", "default_mpc", "dwa_tuned")], "DWA"),
        ("UR5e", "pick, place and stack, 30 episodes", [(v_ur["methods"]["unified_r0"]["final"], v_ur["n"])] +
         [ur[m] for m in ("oap_gpt61_sol", "qwen38_4shot", "default_mpc", "moveit_style")], "MoveIt-style"),
        ("Omni base", "BARN navigation, 40 episodes", [pn(v_un["omni_barn"], "unified_r1")] +
         [pn(om, m) for m in ("oap_gpt61_sol", "qwen38_4shot", "default_mpc", "nav2_mppi")], "Nav2 MPPI"),
        ("Spot in clutter", "BARN navigation, 30 episodes", [pn(v_un["spot_barn"], "unified_r1")] +
         [pn(clut, m) for m in ("oap_gpt61_sol", "qwen38_4shot", "default_mpc", "nav2_mppi")], "Nav2 MPPI"),
    ]
    return top, bottom


def draw(ax, name: str, sub: str, vals: list, spec: str, n_full: int, labels: bool) -> None:
    y = range(len(vals))[::-1]
    for i, (yy, (k, n)) in enumerate(zip(y, vals)):
        p = 100.0 * k / n
        ax.barh(yy, p, height=0.62, color=ACCENT if i == 0 else GRAY)
        txt = f"{p:.0f}%" + ("*" if n < n_full else "") + (f"  {spec}" if i == len(vals) - 1 else "")
        ax.text(p + 2, yy, txt, va="center", fontsize=11.5 if i == 0 else 10,
                color=INK if i == 0 else MUTED, fontweight="bold" if i == 0 else "normal")
    ax.set(xlim=(0, 150), ylim=(-0.6, len(vals) - 0.4), xticks=[])
    ax.set_yticks(list(y), METHODS if labels else [""] * len(vals), fontsize=11, color=INK)
    if labels:
        ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.text(0, 1.14, name, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK)
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)


def main() -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig = plt.figure(figsize=(14.5, 7.4), facecolor="white")
    rows = facets()
    for r, (row, y0, head) in enumerate(zip(rows, (0.575, 0.095), ("Three benchmarks", "Three robots never seen in training"))):
        fig.text(0.015, y0 + 0.378, head, fontsize=16, fontweight="bold", color=ACCENT)
        left, gap = 0.155, 0.012
        w = (0.99 - left - gap * (len(row) - 1)) / len(row)
        for c, (name, sub, vals, spec) in enumerate(row):
            ax = fig.add_axes([left + c * (w + gap), y0, w, 0.29])
            draw(ax, name, sub, vals, spec, vals[0][1], c == 0)
    fig.text(0.015, 0.025, "Pass rate. * OaP ran on a subset: 36 BARN episodes, 12 per unseen-robot suite. "
             "Meta-World counts success at any step.", fontsize=9.5, color=MUTED)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"headline_v6.{ext}", dpi=200)
    for row in rows:
        for name, _, vals, spec in row:
            print(name, dict(zip(METHODS, vals)), spec)


if __name__ == "__main__":
    main()

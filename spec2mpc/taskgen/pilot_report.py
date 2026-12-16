"""Taskgen rollout pilot report: per-filter funnel and cost per accepted card from taskgen.run card JSONs, and a
top-down replay of a card's best program.

  python -m spec2mpc.taskgen.pilot_report funnel ~/languagespec-ops/taskgen/pilot/cards
  python -m spec2mpc.taskgen.pilot_report traj ~/languagespec-ops/taskgen/pilot/cards/<task_id>.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
LEDGER = ROOT / "data" / "taskgen" / "openai_ledger.jsonl"
AUTHOR_LOG = ROOT / "data" / "taskgen" / "author_log.jsonl"
PREVIEWS = ROOT / "data" / "previews" / "taskgen"
STAGES = ("static", "runs", "zero_fails", "solved", "not_dup")
ARM_FAMILIES = ("arm", "mobile_manipulator")


def type_cost() -> dict[str, float]:
    """OpenAI authoring USD per accepted type: ledger tags <domain>-<i>-<attempt> in author_log order."""
    log = [json.loads(s) for s in AUTHOR_LOG.read_text().splitlines() if s.strip()]
    out: dict[str, float] = defaultdict(float)
    for s in LEDGER.read_text().splitlines():
        if s.strip():
            d = json.loads(s)
            i = int(d["tag"].split("-")[1])
            out[log[i]["accepted"]] += float(d["usd"])
    return dict(out)


def stages(rec: dict, dup: dict) -> dict[str, bool]:
    # each filter conditional on the previous ones
    st = not (rec.get("runs") is False and "wall_s" not in rec)  # run_one: a static failure has no wall_s
    out = {"static": st, "runs": st and bool(rec.get("runs")), "zero_fails": False, "solved": False, "not_dup": False}
    out["zero_fails"] = out["runs"] and bool(rec.get("zero_fails"))
    out["solved"] = out["zero_fails"] and bool(rec.get("solved"))
    out["not_dup"] = out["solved"] and not dup[rec["task_id"]]["dup"]
    return out


def load(cards_dir: Path) -> tuple[list[dict], dict]:
    from spec2mpc.taskgen import dedup
    recs = [json.loads(f.read_text()) for f in sorted(cards_dir.glob("*.json"))]
    near = {r["task_id"]: r for r in dedup.nearest([r["card"] for r in recs])}
    return recs, near


def funnel(cards_dir: Path, workers: int, extra_core_h: float = 0.0) -> dict:
    recs, near = load(cards_dir)
    cost = type_cost()
    rows = []
    for r in recs:
        s = stages(r, near)
        rows.append({"task_id": r["task_id"], "type": r["type"], "family": r["family"], "robot": r["robot"],
                     "ref": not r["robot"].startswith("tg_"), "group": "arm" if r["family"] in ARM_FAMILIES else "driving",
                     **s, "wall_s": float(r.get("wall_s", 0.0)), "n_tried": r.get("n_tried"),
                     "best": (r.get("best_score") or {}).get("score"), "error": r.get("error"),
                     "false": [k for k, v in ((r.get("best_score") or {}).get("per_predicate") or {}).items() if not v],
                     "nn_cos": near[r["task_id"]]["cos"], "nn_text": near[r["task_id"]]["nn_text"]})
    gen = [x for x in rows if not x["ref"]]

    def count(xs):
        return {"n": len(xs), **{k: sum(x[k] for x in xs) for k in STAGES}}
    acc = sum(x["not_dup"] for x in gen)
    # extra_core_h: compute of killed processes that no card's wall_s records
    core_h = sum(x["wall_s"] for x in gen) * workers / 3600.0 + extra_core_h
    usd = sum(cost.get(t, 0.0) for t in {x["type"] for x in gen})
    summ = {"overall": count(gen), "arm": count([x for x in gen if x["group"] == "arm"]),
            "driving": count([x for x in gen if x["group"] == "driving"]),
            "per_type": {t: count([x for x in gen if x["type"] == t]) for t in sorted({x["type"] for x in gen})},
            "reference": {x["task_id"]: {k: x[k] for k in STAGES} for x in rows if x["ref"]},
            "type_usd": cost, "accepted": acc, "authoring_usd": usd, "core_h": core_h, "extra_core_h": extra_core_h, "workers": workers,
            "usd_per_accepted": usd / acc if acc else None, "core_h_per_accepted": core_h / acc if acc else None,
            "wall_h_sum": sum(x["wall_s"] for x in gen) / 3600.0}
    for g in ("arm", "driving"):
        xs = [x for x in gen if x["group"] == g]
        a = sum(x["not_dup"] for x in xs)
        summ[g]["usd_per_accepted"] = sum(cost.get(t, 0.0) for t in {x["type"] for x in xs}) / a if a else None
        summ[g]["core_h_per_accepted"] = sum(x["wall_s"] for x in xs) * workers / 3600.0 / a if a else None
    return {"summary": summ, "cards": rows}


def plot_funnel(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = res["summary"]
    cols = {"arm": "#d9822b", "driving": "#2b7bb9"}
    labels = ("built", "static", "runs", "zero fails", "solved", "not dup")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(len(labels))
    for j, g in enumerate(("arm", "driving")):
        y = [s[g]["n"]] + [s[g][k] for k in STAGES]
        bars = ax.bar(x + (j - 0.5) * 0.38, y, 0.38, color=cols[g], label=g)
        ax.bar_label(bars, fontsize=8, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("cards remaining")
    ax.set_ylim(0, max(s["arm"]["n"], s["driving"]["n"]) * 1.15)
    ax.legend(frameon=False, loc="upper right")
    # cost per accepted card: all generated-card compute (arm included) vs the driving cards' own compute
    acc = s["accepted"]
    if acc:
        names = ["all cards", "driving only"]
        v = [s["core_h_per_accepted"], s["driving"]["core_h_per_accepted"]]
        usd = [s["usd_per_accepted"], s["driving"]["usd_per_accepted"]]
        bars = bx.bar(names, v, color=["0.55", cols["driving"]], width=0.55)
        bx.bar_label(bars, [f"{a:.1f} core-h\n${u:.3f}" for a, u in zip(v, usd)], fontsize=8, padding=2)
        bx.set_ylim(0, max(v) * 1.3)
    else:
        bx.text(0.5, 0.5, "no accepted cards", ha="center", va="center", transform=bx.transAxes)
        bx.set_xticks([])
    bx.set_ylabel("CPU core-hours per accepted card")
    for a_ in (ax, bx):
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def traj(card_json: Path, out: Path, seed: int = 0) -> dict:
    """Replay the card's best program on one seed (CPU planner) and plot robot path and scene objects top-down."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from spec2mpc.core import Program
    from spec2mpc.mpc.sampling.env import MjSimEnv
    from spec2mpc.oracle.search import ground_truth_scene
    from spec2mpc.rubric.v2 import score
    from spec2mpc.taskgen import check, registry, robots as tgr
    rec = json.loads(card_json.read_text())
    registry.register_all()
    tgr.register_robots()
    tid = rec["task_id"]
    sd = int(tid.rsplit("-s", 1)[1])
    style = rec["card"]["public"]["task_id"].split("-")[1]
    rob = tgr.robot(rec["robot"], sd) if rec["robot"].startswith("tg_") else check.robot(rec["robot"], sd)
    card = check.make(rec["type"], rob, sd, style)
    assert card.public.task_id == tid, (card.public.task_id, tid)
    prog = Program.from_text(rec["best_program"])
    scene = ground_truth_scene(card)
    env = MjSimEnv(rob, seed=seed)
    env.mpc = tgr.cpu_mpc(rob, seed)
    env.reset(card.public, seed)
    ep = env.run_program(prog, card.test.horizon_s)
    sc = score(card.test, ep.trace)
    pose = {k.split("/", 1)[1]: np.asarray(v) for k, v in ep.trace.items() if k.startswith("entity_pose/")}
    arm = rec["family"] in ARM_FAMILIES
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    cmap = plt.get_cmap("tab10")
    k = 0
    for e in scene.entities:
        if e.kind == "path" and e.points is not None:
            ax.plot(e.points[:, 0], e.points[:, 1], "--", color="0.6", lw=1)
            continue
        if e.extent is None and e.points is not None and e.kind != "region":  # walls: point pairs per segment
            for a_, b_ in zip(e.points[0::2], e.points[1::2]):
                ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color="0.45", lw=2.5)
            continue
        if e.extent is None or e.id in ("floor",):
            continue
        hx, hy = float(e.extent[0]), float(e.extent[1])
        c = "0.75" if e.kind in ("fixture", "obstacle", "surface") else cmap(k % 10)
        if e.kind == "region":
            ax.add_patch(Rectangle((e.pose[0] - hx, e.pose[1] - hy), 2 * hx, 2 * hy, fc=(0.2, 0.6, 0.9, 0.15),
                                   ec=(0.2, 0.6, 0.9, 0.8), lw=1))
        else:
            ax.add_patch(Rectangle((e.pose[0] - hx, e.pose[1] - hy), 2 * hx, 2 * hy, fc=c, alpha=0.5, ec="none"))
        if e.kind not in ("fixture", "obstacle", "surface", "region"):
            k += 1
            if e.id in pose:  # moved objects: their path in the same colour, end marked
                p = pose[e.id]
                ax.plot(p[:, 0], p[:, 1], color=c, lw=1.5)
                ax.plot(p[-1, 0], p[-1, 1], "o", color=c, ms=4)
        if len(scene.entities) <= 20:  # crowded scenes (road patches) stay unlabelled
            ax.annotate(e.id, (e.pose[0], e.pose[1]), fontsize=6, ha="center", va="center", color="0.25")
    fr = "ee" if arm else "base"
    p = pose[fr]
    ax.plot(p[:, 0], p[:, 1], color="k", lw=1.6)
    ax.plot(p[0, 0], p[0, 1], "o", color="k", ms=5, mfc="w")
    ax.plot(p[-1, 0], p[-1, 1], "o", color="k", ms=5)
    ax.set_aspect("equal")
    ax.set_title(f"{rec['type']} on {rec['robot']}: {'pass' if sc.get('success') else 'FAIL'} (seed {seed})",
                 fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    return {"task_id": tid, "command": card.public.command, "success": bool(sc.get("success")),
            "per_predicate": sc.get("per_predicate"), "status": ep.status, "program": rec["best_program"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="op", required=True)
    f = sub.add_parser("funnel")
    f.add_argument("cards_dir")
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--extra-core-h", type=float, default=0.0, help="compute of killed processes, core-hours")
    f.add_argument("--out", default=str(ROOT / "data" / "taskgen" / "pilot_summary.json"))
    t = sub.add_parser("traj")
    t.add_argument("card_json")
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.op == "funnel":
        res = funnel(Path(a.cards_dir).expanduser(), a.workers, a.extra_core_h)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        plot_funnel(res, PREVIEWS / "pilot_funnel.png")
        print(json.dumps(res["summary"], indent=1, default=str))
    else:
        p = Path(a.card_json).expanduser()
        print(json.dumps(traj(p, PREVIEWS / f"traj_{p.stem}.png", a.seed), default=str, indent=1))


if __name__ == "__main__":
    main()

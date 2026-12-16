"""Oracle speed levers vs success: run every seed program of a few cards per family under each planning config.

  python scripts/v2/oracle_sweep.py run --family arm --config native_50 --cards 4 --out data/v2/oracle/sweep
  python scripts/v2/oracle_sweep.py figure --out data/v2/oracle/sweep    # -> sweep.png next to the JSONs

Configs (plan_coarse, plan_dt, plan_hz); "faithful" is the eval MPC: plant timestep, a plan every control step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CONFIGS = {"faithful": (False, None, 0.0), "native_50": (False, None, 50.0), "native_25": (False, None, 25.0),
           "ctrl_50": (True, None, 50.0), "dt02_50": (True, 0.02, 50.0), "dt05_25": (True, 0.05, 25.0)}


def cards_for(family: str, n: int, split: str = "train", goals: str = "", robots: str = "") -> list:
    import run_oracle
    cs = run_oracle.select_cards(split, [family], None, (0, 1), None, None)
    cs = [c for c in cs if c.source in ("generated", "barn")]
    if goals:
        cs = [c for c in cs if c.public.goal in goals.split(",")]
    if robots:
        cs = [c for c in cs if c.public.robot.name in robots.split(",")]
    by_goal: dict = {}
    for c in sorted(cs, key=lambda c: hashlib.sha1(c.public.task_id.encode()).hexdigest()):
        by_goal.setdefault(c.public.goal, []).append(c)
    out, goals = [], sorted(by_goal)
    while len(out) < n and any(by_goal.values()):  # round robin over goals
        for g in goals:
            if by_goal[g] and len(out) < n:
                out.append(by_goal[g].pop(0))
    return out


def cmd_run(a) -> int:
    from spec2mpc.oracle import seeds
    from spec2mpc.oracle.batch import Batcher, run_episode
    from spec2mpc.oracle.search import ground_truth_scene, localize_card, start_scene, _valid
    from spec2mpc.rubric.v2 import score
    import threading
    coarse, pdt, hz = CONFIGS[a.config]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.family}{a.tag}_{a.config}{'_cpu' if a.backend == 'cpu' else ''}.json"
    if path.exists():
        return 0
    rows = []
    for card in cards_for(a.family, a.cards, goals=a.goals, robots=a.robots):
        card = localize_card(card)
        pub = card.public_view()
        scene = ground_truth_scene(card)
        b = Batcher(pub.robot, plan_coarse=coarse, plan_dt=pdt, backend=a.backend, nthread=a.nthread or None)
        obs = start_scene(pub, 0, b)
        progs = [p for p in seeds.library(pub.goal or "", card, scene, {e.id for e in obs.entities})
                 if _valid(p, card, obs)][:a.max_programs]
        if not progs:
            continue
        rate = float(pub.robot.runtime.get("control_rate_hz", 50.0))
        rep = max(1, round(rate / hz)) if hz else 1
        pairs = [(p, k) for p in progs for k in range(a.seeds)]  # every seed program under a.seeds perception seeds
        res: list = [None] * len(pairs)
        t0 = time.perf_counter()

        def one(i: int) -> None:
            try:
                tr, st, sim = run_episode(pub, pairs[i][0], pairs[i][1], card.test.horizon_s, b, replan_every=rep)
                s = score(card.test, tr)
                res[i] = {"success": bool(s["success"]), "score": float(s["score"]), "status": st, "sim_s": sim}
            except Exception as e:  # noqa: BLE001
                res[i] = {"success": False, "score": 0.0, "status": "error", "sim_s": 0.0, "error": repr(e)[:200]}
        th = [threading.Thread(target=one, args=(i,)) for i in range(len(pairs))]
        [t.start() for t in th]
        [t.join() for t in th]
        wall = time.perf_counter() - t0
        rows.append({"task_id": pub.task_id, "goal": pub.goal, "robot": pub.robot.name, "wall_s": wall,
                     "rate_hz": rate, "episodes": res, "stats": dict(b.stats)})
        print(f"{a.family} {a.config} {pub.task_id} wall {wall:.0f}s success "
              f"{[r['success'] for r in res]} sim {[round(r['sim_s'], 1) for r in res]}", flush=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"family": a.family, "config": a.config, "rows": rows}, indent=1))
    tmp.replace(path)
    return 0


def cmd_figure(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out = Path(a.out)
    paths = sorted(out.glob("*_*.json"))
    recs = [json.loads(p.read_text()) for p in paths]
    for r, p in zip(recs, paths):
        r["config"] = r["config"] + ("_cpu" if p.stem.endswith("_cpu") else "")
        r["family"] = p.stem.split("_" + r["config"].split("_cpu")[0])[0]
    fams = sorted({r["family"] for r in recs})
    fig, axes = plt.subplots(1, len(fams), figsize=(3.2 * len(fams), 3.0), squeeze=False)
    names = sorted({r["config"] for r in recs})
    colors = dict(zip(names, plt.cm.viridis(np.linspace(0, 0.9, len(names)))))
    for ax, fam in zip(axes[0], fams):
        for r in (x for x in recs if x["family"] == fam):
            eps = [e for row in r["rows"] for e in row["episodes"]]
            if not eps:
                continue
            sim = sum(e["sim_s"] for e in eps)
            wall = sum(row["wall_s"] for row in r["rows"])
            best = np.mean([any(e["success"] for e in row["episodes"]) for row in r["rows"]])
            ax.scatter(sim / max(wall, 1e-9), best, color=colors[r["config"]], s=40, label=r["config"],
                       marker="s" if r["config"].endswith("_cpu") else "o")
        ax.set_title(fam, fontsize=9)
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("sim s per wall s (one process)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("cards solved by a seed program", fontsize=8)
    handles = {h.get_label(): h for ax in axes[0] for h in ax.collections}
    fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=min(len(handles), 6), fontsize=7,
               frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "sweep.png", dpi=150)
    print(out / "sweep.png")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)
    r = sub.add_parser("run")
    r.add_argument("--family", required=True)
    r.add_argument("--config", choices=sorted(CONFIGS), required=True)
    r.add_argument("--cards", type=int, default=4)
    r.add_argument("--max-programs", type=int, default=8)
    r.add_argument("--backend", choices=("mjx", "cpu"), default="mjx")
    r.add_argument("--seeds", type=int, default=4)
    r.add_argument("--goals", default="")
    r.add_argument("--robots", default="")
    r.add_argument("--tag", default="", help="suffix of the family in the output name")
    r.add_argument("--nthread", type=int, default=0)
    r.add_argument("--out", default=str(ROOT / "data" / "v2" / "oracle" / "sweep"))
    f = sub.add_parser("figure")
    f.add_argument("--out", default=str(ROOT / "data" / "v2" / "oracle" / "sweep"))
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts" / "v2"))
    return cmd_run(a) if a.op == "run" else cmd_figure(a)


if __name__ == "__main__":
    sys.exit(main())

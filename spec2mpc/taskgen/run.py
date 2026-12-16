"""Rollout filters for generated task types: build N cards per type, then per card run the oracle search
(scripts/v2/run_oracle.run_card, with the type's seed programs as drafts). One JSON per card under --out.

Filters recorded per card: runs (static check and episodes without error), zero_fails (the do-nothing program
fails the test), solved (rubric-aware search finds a program that passes on every evaluation seed).

  python -m spec2mpc.taskgen.run --types-dir data/taskgen/types --robots panda,kart --n 5 \
      --out ~/languagespec-ops/taskgen/pilot --shard 0/2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from spec2mpc.taskgen import check, registry

ROOT = Path(__file__).resolve().parent.parent.parent


def cards_for(name: str, robots: list[str], n: int) -> list:
    # n cards per type: robots of the type's families in turn, distinct scene seeds, styles in turn
    mod = registry.MODULES[name]
    usable = [r for r in robots if check.robot(r, 0).family in mod.FAMILIES]
    out = []
    for k in range(n * len(usable) if usable else 0):
        if len(out) >= n:
            break
        rob = check.robot(usable[k % len(usable)], 7000 + k)
        out.append(check.make(name, rob, 7000 + k, check.STYLE_CYCLE[k % len(check.STYLE_CYCLE)]))
    return out


def gen_cards_for(name: str, n: int) -> list:
    # n cards per type on distinct generated robots assigned the type (assignments.jsonl), families in turn
    from spec2mpc.taskgen import robots as tgr
    mod = registry.MODULES[name]
    rows = [r for r in tgr.read_jsonl(tgr.ASSIGN) if name in r["types"]]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    pools = [[r["robot"] for r in rows if r["family"] == f] for f in mod.FAMILIES]
    pools = [[p[i] for i in rng.permutation(len(p))] for p in pools if p]
    out = []
    for k in range(n):
        if not pools:
            break
        pool = pools[k % len(pools)]
        rob = tgr.robot(pool[(k // len(pools)) % len(pool)], 7000 + k)
        out.append(check.make(name, rob, 7000 + k, check.STYLE_CYCLE[k % len(check.STYLE_CYCLE)]))
    return out


def assigned_pairs(names: list[str]) -> list[tuple[int, str, str]]:
    # every (generated robot, type) pair of assignments.jsonl, in a fixed shuffled order so partial progress mixes
    # types and families: (index, robot, type); the card of index k gets seed 7000 + k and style k in turn
    from spec2mpc.taskgen import robots as tgr
    pairs = [(r["robot"], t) for r in tgr.read_jsonl(tgr.ASSIGN) for t in r["types"] if t in names]
    return [(k, *pairs[j]) for k, j in enumerate(np.random.default_rng(7000).permutation(len(pairs)))]


def assigned_card(k: int, rob_name: str, name: str):
    from spec2mpc.taskgen import robots as tgr
    return check.make(name, tgr.robot(rob_name, 7000 + k), 7000 + k, check.STYLE_CYCLE[k % len(check.STYLE_CYCLE)])


def cpu_eval_plan() -> None:
    # eval_solver's replay plans on MJX wherever MJX can hold the robot, many times slower on a CPU-only host: with
    # --backend cpu the replay keeps eval_solver's plan settings on the CPU batcher (robots.cpu_mpc)
    import importlib
    osearch = importlib.import_module("spec2mpc.oracle.search")  # the package re-exports the search() function
    orig = osearch.eval_plan
    osearch.eval_plan = lambda robot: {**orig(robot), "backend": "cpu"}


def oracle_args(a: argparse.Namespace, family: str) -> argparse.Namespace:
    sys.path.insert(0, str(ROOT / "scripts" / "v2"))
    import run_oracle
    argv = ["run", "--round", "taskgen", "--budget", str(a.budget), "--workers", str(a.workers),
            "--max-wall-s", str(a.max_wall_s), "--backend", a.backend, "--nthread", str(a.nthread)]
    if family in ("arm", "mobile_manipulator"):
        argv += ["--release-check"]
    else:
        argv += ["--gate-seeds", "--shape"]
    return run_oracle.parser().parse_args(argv)


def run_one(card, a: argparse.Namespace, out: Path) -> dict:
    sys.path.insert(0, str(ROOT / "scripts" / "v2"))
    import run_oracle
    from spec2mpc.core.io import to_jsonable
    from spec2mpc.oracle.search import search
    pub = card.public
    rec = {"task_id": pub.task_id, "type": pub.goal, "robot": pub.robot.name, "family": pub.family,
           "command": pub.command, "card": to_jsonable(card), "host": os.uname().nodename}
    errs = check.check_card(card)
    if errs:
        return {**rec, "runs": False, "error": "; ".join(errs)[:2000]}

    try:
        import pyarrow  # noqa: F401
    except ImportError:  # hosts whose venv lacks pyarrow (ideas10): the rollout rows go to JSONL
        run_oracle._write_rollouts = lambda path, rows: path.with_suffix(".jsonl").write_text(
            "".join(json.dumps(r, default=str) + "\n" for r in rows))

    def search_fn(c, *args, drafts=None, **kw):
        return search(c, *args, drafts=list(drafts or []) + registry.drafts(c), **kw)

    t0 = time.perf_counter()
    try:
        r = run_oracle.run_card(card, oracle_args(a, pub.family), out, search_fn)
    except Exception as e:  # noqa: BLE001 (a crash in the sim or the search fails the "runs" filter)
        return {**rec, "runs": False, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc(limit=-4),
                "wall_s": time.perf_counter() - t0}
    # runs: the do-nothing episode finished without a sim or planner error
    return {**rec, "runs": r["zero_score"].get("status") not in (None, "error"), "zero_fails": not bool(r["zero_score"].get("success")),
            "solved": bool(r["best_score"].get("success")), "best_score": r["best_score"],
            "zero_score": r["zero_score"], "best_program": r["best_program"], "n_tried": r["n_tried"],
            "n_success": r["n_success"], "wall_s": r["wall_s"], "sim_s": r["sim_s"], "config": {**r["config"], "max_wall_s": a.max_wall_s}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--types-dir", default=str(registry.TYPES_DIR))
    ap.add_argument("--types", default="", help="comma list (default: every module in --types-dir)")
    ap.add_argument("--robots", default="panda,kart")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--gen", type=int, default=0, help="cards per type on generated robots assigned the type")
    ap.add_argument("--assigned", action="store_true", help="one card per (generated robot, type) pair assigned")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--budget", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-wall-s", type=float, default=3600.0)
    ap.add_argument("--backend", default="cpu", choices=("cpu", "mjx"))
    ap.add_argument("--nthread", type=int, default=0)
    ap.add_argument("--max-cards", type=int, default=0, help="stop after this many new cards (0: all), so a shard "
                                                            "can restart its process between cards")
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    (out / "cards").mkdir(parents=True, exist_ok=True)
    (out / "attempts").mkdir(exist_ok=True)
    names = registry.register_all(Path(a.types_dir), a.types.split(",") if a.types else None)
    if a.gen or a.assigned:
        from spec2mpc.taskgen.robots import register_robots
        register_robots()
    if a.backend == "cpu":
        cpu_eval_plan()
    i, k = map(int, a.shard.split("/"))
    if a.assigned:  # cards built lazily: the pair list is long
        cards = assigned_pairs(names)
        mine = (assigned_card(*p) for p in cards[i::k])
    else:
        cards = [c for nm in names for c in gen_cards_for(nm, a.gen) + cards_for(nm, a.robots.split(",") if a.robots
                                                                                 else [], a.n)]
        mine = cards[i::k]
    print(f"{len(names)} types, {len(cards)} cards, shard {a.shard}: {len(cards[i::k])}", flush=True)
    done = 0
    for card in mine:
        f = out / "cards" / f"{card.public.task_id}.json"
        if f.exists():
            continue
        if a.max_cards and done >= a.max_cards:
            break
        done += 1
        print(time.strftime("%T"), "start", card.public.task_id, flush=True)  # names the card if the process is killed
        rec = run_one(card, a, out)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        tmp.rename(f)
        print(time.strftime("%T"), card.public.task_id, {k_: rec.get(k_) for k_ in ("runs", "zero_fails", "solved")},
              f"{rec.get('wall_s', 0):.0f}s", flush=True)


if __name__ == "__main__":
    main()

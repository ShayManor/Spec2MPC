"""Static checks of a task-type module before any rollout: cards build, the world compiles with the robot, the test
names only scene entities and robot frames, and the type's seed programs pass the program validator.

  python -m spec2mpc.taskgen.check data/taskgen/examples/slalom.py --robots kart,diffdrive
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import numpy as np

from spec2mpc.taskgen import registry

STYLE_CYCLE = ("neutral", "fast", "careful", "gentle", "energy_saving")


def robot(name: str, seed: int):
    from spec2mpc.robots.v2 import list_robots, load_robot
    fam = next(f for f in ("arm", "mobile_manipulator", "mobile_base", "rover2d", "kart", "quadruped", "humanoid",
                           "quadrotor") if name in list_robots(f))
    return load_robot(fam, name, seed)


def make(name: str, rob, seed: int, style: str):
    from spec2mpc.tasks.cards import make_card
    return make_card(name, rob, seed, style, "train", source="taskgen")


def check_card(card) -> list[str]:
    """Error strings for one card (empty: ok)."""
    from spec2mpc.mpc.sampling.env import MjSimEnv, compose
    from spec2mpc.program import validate
    errs = []
    rob = card.public.robot
    xml, scene = MjSimEnv(rob).world_of(card.public)
    compose(xml, rob)  # raises on a bad world
    ok = {e.id for e in scene.entities} | set(rob.frames) | {"robot", "floor", "base"}
    for d in card.test.predicates:
        errs += [f"predicate {d['pred']}: unknown pointer {a}" for a in d["args"] if a not in ok]
    for d in card.test.graded:
        errs += [f"graded {d['term']}: unknown pointer {a}" for a in d["args"] if a not in ok]
    progs = registry.MODULES[card.public.goal].programs(card, scene, rob)
    for k, p in enumerate(progs):
        errs += [f"program {k}: {e}" for e in validate(p, rob, scene)]
    return errs


def check_type(path: Path, robots: list[str], seeds: int = 3) -> dict:
    """{"ok": bool, "errors": [...], "cards": n built} for one module; registers it on success."""
    out = {"type": path.stem, "ok": False, "errors": [], "cards": 0}
    try:
        mod = registry.load_module(path)
        registry.unregister(mod.NAME)
        registry.register(mod)
    except Exception as e:  # noqa: BLE001 (any failure is a rejection with its message)
        out["errors"].append(f"load: {type(e).__name__}: {e}")
        return out
    fams = set(mod.FAMILIES)
    for rn in robots:
        for sd in range(seeds):
            rob = robot(rn, sd)
            if rob.family not in fams:
                break
            try:
                card = make(mod.NAME, rob, 1000 + sd, STYLE_CYCLE[sd % len(STYLE_CYCLE)])
                errs = check_card(card)
            except Exception as e:  # noqa: BLE001
                tb = traceback.format_exc(limit=-3)
                errs = [f"{rn} seed {sd}: {type(e).__name__}: {e}\n{tb}"]
            out["errors"] += [f"{rn} seed {sd}: {e}" if not e.startswith(rn) else e for e in errs]
            out["cards"] += not errs
    out["ok"] = not out["errors"] and out["cards"] > 0
    if not out["ok"]:
        registry.unregister(mod.NAME)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--robots", default="panda,kart")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", action="store_true", help="print one JSON result per path")
    a = ap.parse_args()
    for p in a.paths:
        r = check_type(Path(p), a.robots.split(","), a.seeds)
        if a.json:
            print("RESULT " + json.dumps(r), flush=True)
            continue
        print(r["type"], "OK" if r["ok"] else "FAIL", f"cards={r['cards']}")
        for e in r["errors"][:10]:
            print("  ", e)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()

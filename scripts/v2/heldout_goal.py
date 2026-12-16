"""HELDOUT-GOAL (claim C1): SFT3 (no retraining) on the goal types held out of every SFT train set
(configs/v2/goals.yaml splits.heldout_goals; climb cards are not generated), against baselines whose retrieval
pools hold only training goals. Rule: ~/languagespec-ops/heldout_goal/rule.txt.

  python scripts/v2/heldout_goal.py split     # prompts + eval meta -> data/v2/heldout_goal/ (asserts no goal leak)
  python scripts/v2/heldout_goal.py nn        # nn_retrieval programs
  python scripts/v2/heldout_goal.py compare   # check rows -> data/v2/heldout_goal/results.json + figure

Cards are read with the eval loader (spec2mpc.eval.v2.suite.load_split_cards), public part only, and prompts are
built as eval2.py build (remapped robot, initial scene at seed 0). Nothing from a card is printed. Checks: eval2
release check (cov1/chk) for arm and mobile_manipulator, eval3 (nav/chk) for the others, all on one code snapshot
CODE; mobile_manipulator on the CPU backend (stretch fails MJX put_model).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from heldout_type import nn_programs, read_jsonl, write_jsonl  # noqa: E402

V2 = ROOT / "data" / "v2"
OUT = V2 / "heldout_goal"
FIG = ROOT / "data" / "previews" / "v2_c1"
SPLIT = "heldout_goal"
CODE = "code_hg3"
TRAIN = V2 / "sft3" / "train.jsonl"
ARMLIKE = ("arm", "mobile_manipulator")  # eval2 (manipulation) release check; the rest use eval3


def goal_of(task_id: str) -> str:
    return task_id.split("-", 1)[0]


def cmd_split(a: argparse.Namespace) -> None:
    import yaml
    from eval2 import card_stem
    from sft0 import sha1, stem
    from sft_gate import SKIP_SOURCES, initial_scene, remap_robot, scene_sha

    from spec2mpc.core import to_jsonable
    from spec2mpc.eval.v2.suite import load_split_cards

    held = set(yaml.safe_load((ROOT / "configs/v2/goals.yaml").read_text())["splits"]["heldout_goals"])
    train = read_jsonl(TRAIN)
    assert not held & {t.get("goal") or goal_of(t["task_id"]) for t in train}, "a held-out goal has SFT3 train rows"
    prompts, meta, skipped = [], [], {}
    for c in load_split_cards(SPLIT):
        pub = c.public  # public part only
        if c.source in SKIP_SOURCES:  # no MjSimEnv (as every SFT eval): left out, listed
            skipped[pub.task_id] = f"{c.source} card: no MjSimEnv, as sft_gate.SKIP_SOURCES"
            continue
        pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
        scene = initial_scene(pub, 0)
        prompts.append({"task_id": pub.task_id, "family": pub.family, "source": c.source, "goal": pub.goal,
                        "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene),
                        "seed": 0, "scene_sha": scene_sha(scene)})
        meta.append({"task_id": pub.task_id, "stem": stem(pub.task_id), "card_stem": card_stem(pub.task_id),
                     "family": pub.family, "robot": pub.robot.name, "goal": pub.goal, "split": SPLIT, "code": CODE,
                     "backend": "cpu" if pub.family == "mobile_manipulator" else "",
                     "ev": "eval2" if pub.family in ARMLIKE else "eval3"})
    assert {m["goal"] for m in meta} <= held and not {m["task_id"] for m in meta} & {t["task_id"] for t in train}
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(prompts, OUT / "prompts.jsonl")
    write_jsonl(meta, OUT / "val_meta.jsonl")
    man = {"n": len(meta), "by_goal_family": dict(sorted(Counter(f"{m['goal']}/{m['family']}" for m in meta).items())),
           "by_robot": dict(sorted(Counter(m["robot"] for m in meta).items())),
           "prompts_sha1": sha1(OUT / "prompts.jsonl"), "train_sha1": sha1(TRAIN)}
    man["skipped"] = skipped
    (OUT / "split.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def same_family_nn(train: list[dict], recs: list[dict]) -> list[dict]:
    # base_nn_retrieval.py rule: nearest same-family train command, its program as-is (invalid = fail)
    from omegaconf import OmegaConf

    from spec2mpc.core import from_jsonable
    from spec2mpc.executor.decode import parse_program
    from spec2mpc.program import validate
    from spec2mpc.text.encoder import make_text_encoder

    enc = make_text_encoder(OmegaConf.load(ROOT / "configs/text/default.yaml"))
    et, ev = enc.encode([t["command"] for t in train]), enc.encode([v["command"] for v in recs])  # [Nt, D], [Nv, D]
    sim = ev @ et.T  # [Nv, Nt] cosine
    rows = []
    for i, v in enumerate(recs):
        j = max((k for k, t in enumerate(train) if t["family"] == v["family"]), key=lambda k: float(sim[i, k]))
        p = parse_program(json.dumps(train[j]["program"]))
        errs = ["unparseable"] if p is None else validate(p, from_jsonable(v["robot"]), from_jsonable(v["scene"]))
        rows.append({"task_id": v["task_id"], "family": v["family"], "valid": not errs, "errors": errs,
                     "program": None if errs else p.to_json(), "nn_task_id": train[j]["task_id"],
                     "nn_family": train[j]["family"], "nn_command": train[j]["command"], "command": v["command"],
                     "sim": float(sim[i, j]), "encoder": enc.name})
    return rows


def cmd_nn(a: argparse.Namespace) -> None:
    train, recs = read_jsonl(TRAIN), read_jsonl(OUT / "prompts.jsonl")
    fams = {t["family"] for t in train}
    rows = same_family_nn(train, [r for r in recs if r["family"] in fams])
    rows += nn_programs(train, [r for r in recs if r["family"] not in fams])  # no same-family pool: any family
    order = {r["task_id"]: i for i, r in enumerate(recs)}
    rows.sort(key=lambda r: order[r["task_id"]])
    write_jsonl(rows, OUT / "programs_nn.jsonl")
    print(json.dumps({"n": len(rows), "valid": dict(Counter(f"{r['family']}/{r['valid']}" for r in rows))}))


# label, check kind, color (sft3_compare.py / heldout_type.py colors)
METHODS = [("nn_retrieval", "nn", "#a0aec0"), ("Qwen few-shot", "few_shot", "#4fd1c5"),
           ("gpt-6.1-sol few-shot", "frontier", "#319795"), ("default stack", "default_stack", "#5f370e"),
           ("SFT3", "sft3", "#d53f8c"), ("oracle", "orc", "#38a169")]
# not run on this split, with the reason shown in the table
NOT_RUN = {"default stack": "N/A (no Nav2 or MoveIt goal for stack, close_drawer, dock)"}


def seed_frac(cls: str | None) -> float:
    if cls == "pass":
        return 1.0
    m = re.match(r"rubric_fail (\d+)/(\d+)", cls or "")
    return int(m[1]) / int(m[2]) if m else 0.0


def cmd_compare(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval2_compare import mcnemar, wilson

    meta = {m["task_id"]: m for m in read_jsonl(OUT / "val_meta.jsonl")}
    excl = set(json.loads((OUT / "excluded.json").read_text())) if (OUT / "excluded.json").exists() else set()
    ts_all = [t for t in meta if t not in excl]
    res = {lab: {t: bool(json.loads((OUT / f"check_{k}.json").read_text())[t]["pass"]) for t in ts_all}
           for lab, k, _ in METHODS if lab not in NOT_RUN}  # missing check file or row = fail loudly
    # secondary metric: fraction of a card's N seeds that met the rubric (n_success / N from the check row; no row = 0)
    seeds = {lab: {t: (lambda r: r["n_success"] / r["n_seeds"] if r.get("n_seeds") else 0.0)(
                       json.loads((OUT / f"check_{k}.json").read_text())[t]) for t in ts_all}
             for lab, k, _ in METHODS if lab not in NOT_RUN}
    goals = sorted({meta[t]["goal"] for t in ts_all})
    fams = sorted({meta[t]["family"] for t in ts_all})
    groups = {"all": ts_all, **{g: [t for t in ts_all if meta[t]["goal"] == g] for g in goals},
              **{f"family {f}": [t for t in ts_all if meta[t]["family"] == f] for f in fams}}
    out: dict = {"n": len(ts_all), "excluded": sorted(excl), "code": CODE, "not_run": NOT_RUN, "table": {},
                 "mcnemar": {}, "n_by_goal_family": dict(sorted(Counter(f"{meta[t]['goal']}/{meta[t]['family']}"
                                                                        for t in ts_all).items()))}
    for g, ts in groups.items():
        out["table"][g], out["mcnemar"][g] = {}, {}
        for lab, _, _ in METHODS:
            if lab in NOT_RUN:
                out["table"][g][lab] = NOT_RUN[lab]
                continue
            k = sum(res[lab][t] for t in ts)
            out["table"][g][lab] = {"pass": k, "n": len(ts), "rate": k / len(ts), "ci": wilson(k, len(ts)),
                                    "seed_success": sum(seeds[lab][t] for t in ts) / len(ts)}
            if lab != "SFT3":
                out["mcnemar"][g][f"SFT3_vs_{lab}"] = {**mcnemar([res["SFT3"][t] for t in ts], [res[lab][t] for t in ts]),
                                                       "n": len(ts)}
    # C1 rerun: paired SFT3 margins (bootstrap over cards), the oracle-passing cards only, the oracle on all cards
    import numpy as np

    rng = np.random.default_rng(0)
    out["margins"], out["table_oracle_pass"], out["oracle_all_cards"] = {}, {}, {}
    for g, ts in groups.items():
        idx = rng.integers(0, len(ts), (10000, len(ts)))  # one resample set per group, shared by both margins
        out["margins"][g] = {}
        for lab in ("nn_retrieval", "Qwen few-shot"):
            d = np.array([res["SFT3"][t] - res[lab][t] for t in ts], float)
            out["margins"][g][f"SFT3_minus_{lab}"] = {"diff": float(d.mean()), "n": len(ts),
                                                      "ci": [float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])]}
        op = [t for t in ts if res["oracle"][t]]
        out["table_oracle_pass"][g] = {lab: {"pass": sum(res[lab][t] for t in op), "n": len(op)} for lab in res}
    orc = json.loads((OUT / "check_orc.json").read_text())
    scene = lambda t: tuple(t.split("-")[i] for i in (0, 2, 3, 4))  # goal-style-robot-tag-s<seed> without the style
    for g in ["all", *goals]:
        ts = [t for t in meta if g == "all" or meta[t]["goal"] == g]
        k = sum(bool(orc[t]["pass"]) for t in ts)
        out["oracle_all_cards"][g] = {"cards_pass": k, "cards_n": len(ts), "cards_ci": wilson(k, len(ts)),
                                      "scenes_pass": len({scene(t) for t in ts if orc[t]["pass"]}),
                                      "scenes_n": len({scene(t) for t in ts})}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for g in groups:
        print(g, " ".join(f"{lab} {v['pass']}/{v['n']}" for lab, v in out["table"][g].items() if isinstance(v, dict)))
        print("   ", " ".join(f"{b.split('_vs_')[1]} {m['a_only']}/{m['b_only']} p={m['p']:.3g}"
                              for b, m in out["mcnemar"][g].items()))

    FIG.mkdir(parents=True, exist_ok=True)
    gl = ["all", *goals]
    run = [(lab, col) for lab, _, col in METHODS if lab not in NOT_RUN]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True)
    w = 0.8 / len(run)
    for i, (lab, col) in enumerate(run):
        xs = [gi + (i - (len(run) - 1) / 2) * w for gi in range(len(gl))]
        v = [out["table"][g][lab] for g in gl]
        ys = [x["rate"] for x in v]
        ax.bar(xs, ys, w, color=col, label=lab)
        ax.errorbar(xs, ys, yerr=[[max(0.0, y - x["ci"][0]) for x, y in zip(v, ys)],
                                  [max(0.0, x["ci"][1] - y) for x, y in zip(v, ys)]],
                    fmt="none", ecolor="#2d3748", lw=0.8, capsize=1.5)
        ax2.bar(xs, [x["seed_success"] for x in v], w, color=col)
    for a_, yl in ((ax, "card pass rate"), (ax2, "seeds meeting rubric")):
        a_.axvline(0.5, color="#cbd5e0", lw=0.8)
        a_.set_ylabel(yl)
        a_.set_ylim(0, min(1.0, max(0.1, 1.15 * max(h for c in a_.containers for h in getattr(c, "datavalues", [0])),
                                    *([1.15 * out["table"][g][lab]["ci"][1] for g in gl for lab, _ in run] if a_ is ax else []))))
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
    ax2.set_xticks(range(len(gl)))
    ax2.set_xticklabels([f"{g.replace('_', ' ')}\nn={len(groups[g])}" for g in gl])
    ax.legend(frameon=False, ncol=len(run), loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "heldout_goal.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split").set_defaults(fn=cmd_split)
    sub.add_parser("nn").set_defaults(fn=cmd_nn)
    sub.add_parser("compare").set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

"""C2 (composition): SFT3 on commands that compose two trained styles ("quickly and with care") for trained goals,
robots and families, against the same scenes' single-style cards. Rule: ~/languagespec-ops/c2/rule.txt.

  python scripts/v2/c2.py cards     # scene list + composed and single cards -> data/v2/cards/compose/, data/v2/c2/
  python scripts/v2/c2.py split     # prompts + eval meta -> data/v2/c2/
  python scripts/v2/c2.py nn        # nn_retrieval programs
  python scripts/v2/c2.py compare   # check rows -> data/v2/c2/results.json + data/previews/v2_c2/compose.png

Scenes: (goal, robot draw, scene seed) of generated train/val cards for a trained (family, goal) and robot, with no
card of the scene in SFT3 train and an oracle-passing card of the scene in the SFT3 heldout half. Per scene, three
of the four non-neutral styles (one dropped at random) give three single cards and their three pairs give three
composed cards (goals.style_terms "a+b": every graded term of both parts; part speed bound: the stricter part). Cards come
from the existing generator (tasks.make_card), and nothing from a card's test part is printed.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from heldout_type import read_jsonl, write_jsonl  # noqa: E402

V2 = ROOT / "data" / "v2"
OUT = V2 / "c2"
CARDS = V2 / "cards" / "compose"
FIG = ROOT / "data" / "previews" / "v2_c2"
SPLIT = "compose"
CODE = "code_c2b"
TRAIN = V2 / "sft3" / "train.jsonl"
ARMLIKE = ("arm", "mobile_manipulator")
STYLES4 = ("gentle", "fast", "careful", "energy_saving")  # goals.yaml order; neutral has no phrase to compose
QUOTA = {"arm": 16, "humanoid": 6, "quadruped": 6, "rover2d": 4, "kart": 4, "mobile_base": 4}  # scenes per family
MIN_TRAIN_ROWS = 15  # a (family, goal) is trained when SFT3 train holds at least this many of its generated rows


def scene_key(task_id: str) -> tuple[str, ...]:
    p = task_id.split("-")  # goal-style-robot-tag-s<seed>
    return (p[0], p[2], p[3], p[4])


def generated(task_id: str) -> bool:
    return task_id.count("-") == 4 and "~" not in task_id and "/" not in task_id


def cmd_cards(a: argparse.Namespace) -> None:
    from spec2mpc.core import load_json, save_json, to_jsonable
    from spec2mpc.robots.v2.registry import relative_mjcf_path, resolve_mjcf_path
    from spec2mpc.tasks import make_card
    from spec2mpc.tasks.cards import out_of_view

    train = [t for t in read_jsonl(TRAIN) if generated(t["task_id"])]
    rows = Counter((t["family"], t["task_id"].split("-")[0]) for t in train)
    trained = {k for k, v in rows.items() if v >= MIN_TRAIN_ROWS}
    fam_of = {t["robot"]["name"]: t["family"] for t in train}
    seen = {scene_key(t["task_id"]) for t in train}
    held = set((V2 / "sft3" / "heldout_ids.txt").read_text().split()) - set((V2 / "eval3" / "unrun.txt").read_text().split())
    orc = {d: json.loads((V2 / d / "check_oracle.json").read_text()) for d in ("eval2", "eval3")}  # as sft3_compare.py
    labeled = {scene_key(t) for t in held if generated(t)
               and orc["eval2" if fam_of.get(t.split("-")[2]) == "arm" else "eval3"].get(t, {}).get("pass")}
    pool: dict[tuple, dict] = {}  # scene key -> one stored card file of the scene (file names only)
    for sp in ("train", "val"):
        for f in sorted((V2 / "cards" / sp).glob("*.json")):
            t = f.stem
            if not generated(t) or t.split("-")[1] not in STYLES4 + ("neutral",):
                continue
            k = scene_key(t)
            fam = fam_of.get(k[1])
            if fam in QUOTA and (fam, k[0]) in trained and k not in seen and k in labeled:
                pool.setdefault(k, {"file": f, "family": fam, "split": sp})
    chosen, cards, skipped, same = [], [], [], Counter()
    for fam in QUOTA:
        goals = sorted({k[0] for k, v in pool.items() if v["family"] == fam})
        order = {}
        for g in goals:  # shuffle, then one scene per robot draw first (round robin over robots)
            ks = sorted(k for k, v in pool.items() if v["family"] == fam and k[0] == g)
            random.Random(f"c2-{fam}-{g}").shuffle(ks)
            byrob = defaultdict(list)
            for k in ks:
                byrob[(k[1], k[2])].append(k)
            order[g] = [k for grp in itertools.zip_longest(*byrob.values()) for k in grp if k is not None]
        n, gi = 0, 0
        while n < QUOTA[fam] and any(order.values()):
            g = goals[gi % len(goals)]
            gi += 1
            if not order[g]:
                continue
            k = order[g].pop(0)
            stored = load_json(pool[k]["file"])  # robot draw and scene seed of the scene (public part)
            robot = dataclasses.replace(stored.public.robot, mjcf_path=resolve_mjcf_path(stored.public.robot.mjcf_path))
            drop = random.Random(f"c2-drop-{'-'.join(k)}").choice(STYLES4)
            styles = [s for s in STYLES4 if s != drop]
            names = styles + [f"{x}+{y}" for x, y in itertools.combinations(styles, 2)]
            try:
                cs = [make_card(k[0], robot, stored.public.scene_seed, s, SPLIT) for s in names]
            except (RuntimeError, ValueError) as e:
                skipped.append({"scene": "-".join(k), "reason": type(e).__name__})
                continue
            if any(out_of_view(c) for c in cs) or cs[0].public.task_id.split("-", 2)[2] != "-".join(k[1:]):
                skipped.append({"scene": "-".join(k), "reason": "out_of_view or robot tag mismatch"})
                continue
            for c in cs[:3]:  # regenerated single vs its stored file, when one exists: equal or not (count only)
                for sp in ("train", "val"):
                    f = V2 / "cards" / sp / f"{c.public.task_id}.json"
                    if f.exists():
                        o = load_json(f)
                        same[to_jsonable(dataclasses.replace(o, split=SPLIT))["test"] == to_jsonable(c)["test"]
                             and o.public.command == c.public.command] += 1
            chosen.append({"scene": "-".join(k), "family": fam, "goal": k[0], "robot": k[1], "styles": styles,
                           "singles": [c.public.task_id for c in cs[:3]], "composed": [c.public.task_id for c in cs[3:]]})
            cards += cs
            n += 1
    CARDS.mkdir(parents=True, exist_ok=True)
    assert not list(CARDS.glob("*.json")), "data/v2/cards/compose is not empty"
    for c in cards:  # as tasks.cards.save_cards, for a split outside SPLITS
        rel = dataclasses.replace(c.public.robot, mjcf_path=relative_mjcf_path(c.public.robot.mjcf_path))
        save_json(dataclasses.replace(c, public=dataclasses.replace(c.public, robot=rel)),
                  CARDS / f"{c.public.task_id}.json")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scenes.json").write_text(json.dumps(chosen, indent=1))
    man = {"n_scenes": len(chosen), "n_cards": len(cards), "by_family": dict(Counter(c["family"] for c in chosen)),
           "by_family_goal": dict(Counter(f"{c['family']}/{c['goal']}" for c in chosen)),
           "pairs": dict(Counter(p.split("-")[1] for c in chosen for p in c["composed"])),
           "trained_family_goals": sorted("/".join(x) for x in trained), "skipped": skipped,
           "regenerated_single_vs_stored": {"equal": same[True], "not_equal": same[False]}}
    (OUT / "cards.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def cmd_split(a: argparse.Namespace) -> None:
    from eval2 import card_stem
    from sft0 import sha1, stem
    from sft_gate import initial_scene, remap_robot, scene_sha

    from spec2mpc.core import to_jsonable
    from spec2mpc.eval.v2.suite import load_split_cards

    train_ids = {t["task_id"] for t in read_jsonl(TRAIN)}
    prompts, meta = [], []
    for c in load_split_cards(SPLIT):
        pub = dataclasses.replace(c.public, robot=remap_robot(c.public.robot))  # public part only
        scene = initial_scene(pub, 0)
        prompts.append({"task_id": pub.task_id, "family": pub.family, "source": c.source, "goal": pub.goal,
                        "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene),
                        "seed": 0, "scene_sha": scene_sha(scene)})
        meta.append({"task_id": pub.task_id, "stem": stem(pub.task_id), "card_stem": card_stem(pub.task_id),
                     "family": pub.family, "robot": pub.robot.name, "goal": pub.goal, "split": SPLIT, "code": CODE,
                     "style": pub.task_id.split("-")[1], "scene": "-".join(scene_key(pub.task_id)),
                     "backend": "cpu" if pub.family == "mobile_manipulator" else "",
                     "ev": "eval2" if pub.family in ARMLIKE else "eval3"})
    assert not {m["task_id"] for m in meta} & train_ids
    write_jsonl(prompts, OUT / "prompts.jsonl")
    write_jsonl(meta, OUT / "val_meta.jsonl")
    man = {"n": len(meta), "composed": sum("+" in m["style"] for m in meta),
           "by_family": dict(sorted(Counter(m["family"] for m in meta).items())),
           "prompts_sha1": sha1(OUT / "prompts.jsonl"), "train_sha1": sha1(TRAIN)}
    (OUT / "split.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def cmd_nn(a: argparse.Namespace) -> None:
    from heldout_goal import same_family_nn

    recs = read_jsonl(OUT / "prompts.jsonl")
    rows = same_family_nn(read_jsonl(TRAIN), recs)  # every C2 family has SFT3 train rows
    write_jsonl(rows, OUT / "programs_nn.jsonl")
    print(json.dumps({"n": len(rows), "valid": dict(Counter(f"{r['family']}/{r['valid']}" for r in rows))}))


# label, check kind, color (heldout_goal.py colors)
METHODS = [("nn_retrieval", "nn", "#a0aec0"), ("Qwen few-shot", "few_shot", "#4fd1c5"), ("SFT3", "sft3", "#d53f8c")]
NOT_RUN = {"default stack": "N/A (Nav2 and MoveIt 2 lanes run only in the Scholar container; Scholar is not used)"}
BOOT, RNG = 10000, 0


def cmd_compare(a: argparse.Namespace) -> None:
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval2_compare import mcnemar, wilson

    meta = {m["task_id"]: m for m in read_jsonl(OUT / "val_meta.jsonl")}
    scenes = json.loads((OUT / "scenes.json").read_text())
    chk = {k: json.loads((OUT / f"check_{k}.json").read_text()) for _, k, _ in METHODS}
    P = {lab: {t: bool(chk[k][t]["pass"]) for t in meta} for lab, k, _ in METHODS}  # missing row = fail loudly
    # graded score (secondary): mean over the check's seeds of the rubric score (0 on a failed seed); no row = 0
    S = {lab: {t: float(np.mean([s["score"] if s["success"] else 0.0 for s in chk[k][t]["seeds"]]))
               if chk[k][t].get("seeds") else 0.0 for t in meta} for lab, k, _ in METHODS}
    labs = [lab for lab, _, _ in METHODS]
    fams = list(QUOTA)
    groups = {"all": scenes, **{f: [s for s in scenes if s["family"] == f] for f in fams}}
    rng = np.random.default_rng(RNG)
    out: dict = {"n_scenes": len(scenes), "n_composed": sum(len(s["composed"]) for s in scenes),
                 "n_single": sum(len(s["singles"]) for s in scenes), "code": CODE, "not_run": NOT_RUN,
                 "boot": BOOT, "table": {}, "margin": {}, "mcnemar": {}, "score": {}}
    for g, sc in groups.items():
        comp = [t for s in sc for t in s["composed"]]
        sing = [t for s in sc for t in s["singles"]]
        out["table"][g] = {kind: {lab: {"pass": sum(P[lab][t] for t in ts), "n": len(ts),
                                        "rate": sum(P[lab][t] for t in ts) / len(ts),
                                        "ci": wilson(sum(P[lab][t] for t in ts), len(ts))} for lab in labs}
                           for kind, ts in (("composed", comp), ("single", sing))}
        out["mcnemar"][g] = {kind: {f"SFT3_vs_{lab}": mcnemar([P["SFT3"][t] for t in ts], [P[lab][t] for t in ts])
                                    for lab in labs if lab != "SFT3"} for kind, ts in (("composed", comp), ("single", sing))}
        # per scene: rate over its 3 composed and over its 3 single cards; scenes are the resampling unit
        idx = rng.integers(0, len(sc), (BOOT, len(sc)))
        for name, M in (("pass", P), ("score", S)):
            pc = {lab: np.array([np.mean([M[lab][t] for t in s["composed"]]) for s in sc]) for lab in labs}
            ps = {lab: np.array([np.mean([M[lab][t] for t in s["singles"]]) for s in sc]) for lab in labs}
            res = {}
            for lab in labs:
                if lab == "SFT3":
                    d = pc["SFT3"] - ps["SFT3"]  # SFT3's own composed minus single
                    res["SFT3_composed_minus_single"] = {"est": float(d.mean()), "ci": [float(x) for x in
                                                         np.percentile(d[idx].mean(1), [2.5, 97.5])]}
                    continue
                mc, ms = pc["SFT3"] - pc[lab], ps["SFT3"] - ps[lab]
                dd = mc - ms
                res[lab] = {"margin_composed": float(mc.mean()), "margin_single": float(ms.mean()),
                            "margin_composed_ci": [float(x) for x in np.percentile(mc[idx].mean(1), [2.5, 97.5])],
                            "margin_single_ci": [float(x) for x in np.percentile(ms[idx].mean(1), [2.5, 97.5])],
                            "diff": float(dd.mean()), "diff_ci": [float(x) for x in np.percentile(dd[idx].mean(1),
                                                                                                [2.5, 97.5])]}
            out["margin" if name == "pass" else "score"][g] = res
            if name == "score":
                out["score"][g]["mean"] = {lab: {"composed": float(pc[lab].mean()), "single": float(ps[lab].mean())}
                                           for lab in labs}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for g in groups:
        t = out["table"][g]
        print(g, " | ".join(f"{lab} {t['composed'][lab]['pass']}/{t['composed'][lab]['n']} vs "
                            f"{t['single'][lab]['pass']}/{t['single'][lab]['n']}" for lab in labs))
        print("   ", " ".join(f"{lab}: diff {m['diff']:+.3f} [{m['diff_ci'][0]:+.3f}, {m['diff_ci'][1]:+.3f}]"
                              for lab, m in out["margin"][g].items() if lab in labs))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    w = 0.38
    for i, (lab, _, col) in enumerate(METHODS):
        for j, (kind, alpha) in enumerate((("single", 0.45), ("composed", 1.0))):
            v = out["table"]["all"][kind][lab]
            x = i + (j - 0.5) * w
            ax.bar(x, v["rate"], w, color=col, alpha=alpha)
            ax.errorbar(x, v["rate"], yerr=[[v["rate"] - v["ci"][0]], [v["ci"][1] - v["rate"]]], fmt="none",
                        ecolor="#2d3748", lw=0.8, capsize=2)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([lab for lab, _, _ in METHODS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("pass rate")
    ax.bar(0, 0, color="#718096", alpha=0.45, label="single style")
    ax.bar(0, 0, color="#718096", label="composed")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    base = [lab for lab in labs if lab != "SFT3"]
    for i, lab in enumerate(base):
        m = out["margin"]["all"][lab]
        col = next(c for l_, _, c in METHODS if l_ == lab)
        for j, (key, alpha) in enumerate((("single", 0.45), ("composed", 1.0))):
            y, ci = m[f"margin_{key}"], m[f"margin_{key}_ci"]
            x = i + (j - 0.5) * w
            bx.bar(x, y, w, color=col, alpha=alpha)
            bx.errorbar(x, y, yerr=[[y - ci[0]], [ci[1] - y]], fmt="none", ecolor="#2d3748", lw=0.8, capsize=2)
    bx.axhline(0, color="#a0aec0", lw=0.8)
    bx.set_xticks(range(len(base)))
    bx.set_xticklabels([f"SFT3 - {lab}" for lab in base])
    bx.set_ylabel("pass-rate margin")
    for z in (ax, bx):
        for s in ("top", "right"):
            z.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "compose.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("cards", cmd_cards), ("split", cmd_split), ("nn", cmd_nn), ("compare", cmd_compare)):
        sub.add_parser(name).set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

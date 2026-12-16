"""RL-NEWARM: does a little GRPO on panda train cards (no panda labels exist) make SFT3 work on the panda, and does it
transfer to an unseen arm (ur10e)?

  python scripts/v2/rlnewarm.py build     # prompt sets + check meta -> data/v2/rlnewarm/
  python scripts/v2/rlnewarm.py merge --parts DIR --out P.jsonl   # GB10 gen parts -> one programs file (first row per task)
  python scripts/v2/rlnewarm.py compare   # closed-loop checks -> data/v2/rlnewarm/results.json + figure

Sets: panda_train (RL prompt pool, the reward's cards), panda_val (held-out scenes of the same goals), ur10e
(heldout_robot, the transfer arm), regression (150 arm tasks of the 924-task SFT3 eval, stratified by robot, seed 0).
Checks reuse eval2.py (--tag rlnewarm --chk-src $L/cov1/chk): val_meta.jsonl names each task's code snapshot; the
panda and ur10e sets run on CODE_NEW (code_arm5 plus the pose_to self-offset fix), the regression set on its eval
round's snapshot. Prompts are built from the public card part only (as eval2.py build); heldout_* contents are
read only by the prompt builder and the checks, never printed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

V2 = ROOT / "data" / "v2"
OUT = V2 / "rlnewarm"
FIG = ROOT / "data" / "previews" / "v2_rl"
CODE_NEW = "code_rlna"
N_REG = 150
SETS = ("panda_train", "panda_val", "ur10e", "regression")


def stratified_sample(ids_by_group: dict[str, list[str]], n: int, seed: int = 0) -> list[str]:
    """n ids, each group's share proportional to its size (largest remainders), sampled with one seeded RNG."""
    tot = sum(len(v) for v in ids_by_group.values())
    raw = {g: n * len(v) / tot for g, v in ids_by_group.items()}
    k = {g: int(x) for g, x in raw.items()}
    for g in sorted(raw, key=lambda g: (-(raw[g] - k[g]), g))[: n - sum(k.values())]:
        k[g] += 1
    rng = random.Random(seed)
    return [t for g in sorted(ids_by_group) for t in sorted(rng.sample(sorted(ids_by_group[g]), k[g]))]


def best_oracle_record(stem: str) -> Path | None:
    # newest local oracle round holding a successful record for this card (panda train cards only)
    for d in sorted((V2 / "oracle").glob("r*/"), key=lambda p: p.stat().st_mtime, reverse=True):
        f = d / f"{stem}.json"
        if f.exists() and (json.loads(f.read_text()).get("best_score") or {}).get("success"):
            return f
    return None


def cmd_build(a: argparse.Namespace) -> None:
    from sft0 import CARDS, stem
    from sft_gate import initial_scene, remap_robot, scene_sha

    from spec2mpc.core import from_jsonable, to_jsonable
    from spec2mpc.executor.sft import read_jsonl, write_jsonl

    def prompt(sp: str, f: Path) -> dict:
        d = json.loads(f.read_text())
        pub = from_jsonable(d["public"])  # public part only
        pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
        scene = initial_scene(pub, 0)
        return {"task_id": pub.task_id, "family": pub.family, "source": d["source"], "goal": pub.goal,
                "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene), "seed": 0,
                "scene_sha": scene_sha(scene)}

    sets: dict[str, list[dict]] = {}
    meta: list[dict] = []
    for name, sp, robot in (("panda_train", "train", "panda"), ("panda_val", "val", "panda"),
                            ("ur10e", "heldout_robot", "ur10e")):
        rows = []
        for f in sorted((CARDS / sp).glob(f"*-{robot}-*.json")):
            p = prompt(sp, f)
            assert p["robot"]["name"] == robot, f.name
            rows.append(p)
            rec = best_oracle_record(f.stem) if name == "panda_train" else None
            meta.append({"task_id": p["task_id"], "stem": stem(p["task_id"]), "family": p["family"], "goal": p["goal"],
                         "split": sp, "set": name, "robot": robot, "record": str(rec) if rec else None,
                         "round": rec.parent.name if rec else None, "code": CODE_NEW, "backend": ""})
        sets[name] = rows
        print(name, len(rows), dict(Counter(r["goal"] for r in rows)), flush=True)
    allp = {r["task_id"]: r for r in read_jsonl(V2 / "sfthr" / "all_prompts.jsonl")}  # the 924 SFT3 eval prompts
    e2 = {m["task_id"]: m for m in read_jsonl(V2 / "eval2" / "val_meta.jsonl")}
    by_robot = defaultdict(list)
    for t, r in allp.items():
        if r["family"] == "arm":
            by_robot[r["robot"]["name"]].append(t)
    reg = stratified_sample(by_robot, N_REG, seed=0)
    sets["regression"] = [allp[t] for t in reg]
    for t in reg:
        m = e2[t]
        meta.append({**{k: m[k] for k in ("task_id", "stem", "family", "goal", "split", "record", "round", "code",
                                          "backend")}, "set": "regression", "robot": allp[t]["robot"]["name"]})
    print("regression", len(reg), dict(Counter(allp[t]["robot"]["name"] for t in reg)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        write_jsonl(rows, OUT / f"{name}_prompts.jsonl")
    write_jsonl([r for n in ("panda_train", "panda_val", "ur10e", "regression") for r in sets[n]],
                OUT / "all_prompts.jsonl")
    write_jsonl(meta, OUT / "val_meta.jsonl")  # eval2.py --tag rlnewarm reads this
    assert len({m["task_id"] for m in meta}) == len(meta)


def cmd_merge(a: argparse.Namespace) -> None:
    rows: dict[str, dict] = {}
    for f in sorted(Path(a.parts).glob("part_*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                rows.setdefault(r["task_id"], r)
    want = [json.loads(l)["task_id"] for l in (OUT / "all_prompts.jsonl").read_text().splitlines() if l.strip()]
    missing = [t for t in want if t not in rows]
    Path(a.out).write_text("".join(json.dumps(rows[t]) + "\n" for t in want if t in rows))
    print(f"{len(rows)} rows, valid {sum(r['valid'] for r in rows.values())}, missing {len(missing)}")


def check(kind: str) -> dict:
    return json.loads((OUT / f"check_{kind}.json").read_text())


def cmd_compare(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval2_compare import mcnemar, wilson

    from spec2mpc.executor.sft import read_jsonl

    meta = read_jsonl(OUT / "val_meta.jsonl")
    sets = {s: [m["task_id"] for m in meta if m["set"] == s] for s in SETS}
    methods = [("SFT3", "sft3", "#a0aec0"), ("SFT3 + GRPO", "rl", "#3182ce")]
    oracle = OUT / "check_oracle.json"
    if oracle.exists():
        methods.append(("oracle", "oracle", "#2d3748"))
    res = {lab: check(k) for lab, k, _ in methods}
    out: dict = {"n": {s: len(v) for s, v in sets.items()}, "table": {}, "mcnemar": {}}
    for s, ts in sets.items():
        out["table"][s] = {}
        for lab, _, _ in methods:
            tl = [t for t in ts if t in res[lab]]
            if not tl:
                continue
            k = sum(bool(res[lab][t]["pass"]) for t in tl)
            out["table"][s][lab] = {"pass": k, "n": len(tl), "rate": k / len(tl), "ci": wilson(k, len(tl))}
        out["mcnemar"][s] = mcnemar([bool(res["SFT3 + GRPO"][t]["pass"]) for t in ts],
                                    [bool(res["SFT3"][t]["pass"]) for t in ts])
    goals = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for m in meta:
        if m["set"] in ("panda_val", "ur10e"):
            for lab, _, _ in methods:
                if m["task_id"] in res[lab]:
                    g = goals[f"{m['set']}/{m['goal']}"][lab]
                    g[0] += bool(res[lab][m["task_id"]]["pass"])
                    g[1] += 1
    out["by_goal"] = {g: {lab: v for lab, v in d.items()} for g, d in sorted(goals.items())}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for s in SETS:
        mc = out["mcnemar"][s]
        print(s, " ".join(f"{lab} {v['pass']}/{v['n']}" for lab, v in out["table"][s].items()),
              f"| GRPO-only/SFT3-only {mc['a_only']}/{mc['b_only']} p={mc['p']:.3g}")

    FIG.mkdir(parents=True, exist_ok=True)
    labels = {"panda_train": "panda train\n(RL cards)", "panda_val": "panda val\n(new scenes)",
              "ur10e": "ur10e\n(unseen arm)", "regression": "training arms\n(regression)"}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / len(methods)
    for i, (lab, _, col) in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for gi, s in enumerate(SETS):
            v = out["table"][s].get(lab)
            if v is None:
                continue
            xs.append(gi + (i - (len(methods) - 1) / 2) * w)
            ys.append(v["rate"])
            lo.append(max(0.0, v["rate"] - v["ci"][0]))
            hi.append(max(0.0, v["ci"][1] - v["rate"]))
        ax.bar(xs, ys, w, color=col, label=lab)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#2d3748", lw=0.8, capsize=1.5)
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels([f"{labels[s]}\nn={len(sets[s])}" for s in SETS])
    ax.set_ylabel("pass rate")
    ax.set_ylim(0, 1.05)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "rl_newarm.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    m = sub.add_parser("merge")
    m.add_argument("--parts", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_merge)
    sub.add_parser("compare").set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

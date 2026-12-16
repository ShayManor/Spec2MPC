"""HELDOUT-TYPE: SFT3 (no retraining) on robot families absent from every SFT train set, against baselines whose
retrieval pools hold only training families.

  python scripts/v2/heldout_type.py split     # prompts + eval meta -> data/v2/heldout_type{,_mm}/ (asserts no family leak)
  python scripts/v2/heldout_type.py nn        # nn_retrieval: nearest train command whose program validates on the robot
  python scripts/v2/heldout_type.py oracle --dirs D,...   # oracle records -> programs_oracle.jsonl
  python scripts/v2/heldout_type.py exact     # SFT3 programs identical to a train program (nearest-neighbour copy rate)
  python scripts/v2/heldout_type.py compare   # closed-loop checks -> data/v2/heldout_type/results.json + figure

Families: quadrotor (configs/v2/goals.yaml splits.heldout_type) on skydio_x2 only; crazyflie2's moment actuators are
too weak for the sampling MPC's horizon (stock 1 m go-to fails), so its cards are left out. mobile_manipulator has no
row in any SFT train set (no approved label): its val and heldout_goal cards (stretch) and heldout_robot cards
(tiago). Cards are read with the eval loader (spec2mpc.eval.v2.suite.load_split_cards), public part only, and
prompts are built as eval2.py build (remapped robot, initial scene at seed 0). Nothing from a card is printed.
Checks: eval2.py --tag heldout_type (quadrotor, $L/nav/chk) and --tag heldout_type_mm (mobile_manipulator,
$L/cov1/chk, the manipulation release rule): mobile_manipulator on code snapshot CODE with the CPU backend,
quadrotor on code_hot2 (CODE plus the airspace corridor clearance fix) with MJX.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

V2 = ROOT / "data" / "v2"
OUT = V2 / "heldout_type"
OUT_MM = V2 / "heldout_type_mm"
FIG = ROOT / "data" / "previews" / "v2_heldout_type"
CODE = "code_hot"
FAMILIES = ("quadrotor", "mobile_manipulator")
# (family, split, robot names kept)
SETS = [("quadrotor", "heldout_type", ("skydio_x2",)), ("mobile_manipulator", "val", ("stretch",)),
        ("mobile_manipulator", "heldout_goal", ("stretch",)), ("mobile_manipulator", "heldout_robot", ("tiago",))]
TRAIN_SETS = [V2 / "sft1" / "train.jsonl", V2 / "sft1" / "train_fit.jsonl", V2 / "sft2" / "train.jsonl",
              V2 / "sft2" / "train_fit.jsonl", V2 / "sft3" / "train.jsonl", V2 / "sft3" / "val_sub.jsonl",
              V2 / "sfthr" / "train.jsonl", V2 / "sfthr" / "train_stage1.jsonl"]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def write_jsonl(rows: list[dict], p: Path) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def out_dir(family: str) -> Path:
    return OUT_MM if family == "mobile_manipulator" else OUT


def train_families(paths: list[Path] = TRAIN_SETS) -> Counter:
    # family of every row of every SFT train set that exists
    return Counter(r["family"] for p in paths if p.exists() for r in read_jsonl(p))


def cmd_split(a: argparse.Namespace) -> None:
    from eval2 import card_stem
    from sft0 import sha1, stem
    from sft_gate import initial_scene, remap_robot, scene_sha

    from spec2mpc.core import to_jsonable
    from spec2mpc.eval.v2.suite import load_split_cards

    fams = train_families()
    assert not set(FAMILIES) & set(fams), "a held-out family has SFT train rows"
    prompts, meta = [], []
    for fam, sp, robots in SETS:
        for c in load_split_cards(sp):
            pub = c.public  # public part only
            if pub.family != fam or pub.robot.name not in robots:
                continue
            pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
            scene = initial_scene(pub, 0)
            prompts.append({"task_id": pub.task_id, "family": pub.family, "source": c.source, "goal": pub.goal,
                            "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene),
                            "seed": 0, "scene_sha": scene_sha(scene)})
            meta.append({"task_id": pub.task_id, "stem": stem(pub.task_id), "card_stem": card_stem(pub.task_id),
                         "family": pub.family, "robot": pub.robot.name, "goal": pub.goal, "split": sp, "record": "",
                         # code_hot2: code_hot + the airspace corridor clearance fix
                         "round": "", "code": "code_hot2" if fam == "quadrotor" else CODE,
                         # eval_plan backend: CPU rollouts cannot fly skydio_x2; stretch/tiago fail put_model
                         "backend": "" if fam == "quadrotor" else "cpu"})
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_MM.mkdir(parents=True, exist_ok=True)
    write_jsonl(prompts, OUT / "prompts.jsonl")
    for fam in FAMILIES:
        write_jsonl([m for m in meta if m["family"] == fam], out_dir(fam) / "val_meta.jsonl")
    man = {"n": len(meta), "train_families": dict(sorted(fams.items())),
           "by_robot_split": dict(sorted(Counter(f"{m['robot']}/{m['split']}" for m in meta).items())),
           "by_goal": dict(sorted(Counter(f"{m['robot']}/{m['goal']}" for m in meta).items())),
           "prompts_sha1": sha1(OUT / "prompts.jsonl"),
           "train_sha1": {str(p.relative_to(ROOT)): sha1(p) for p in TRAIN_SETS if p.exists()}}
    (OUT / "split.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("n", "by_robot_split")}, indent=1))


def nn_programs(train: list[dict], recs: list[dict], top: int = 50) -> list[dict]:
    # nearest train command (any family: the eval family has no train rows) among the top `top` whose program parses
    # and validates on this robot and scene, program as-is
    import numpy as np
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
        robot, scene = from_jsonable(v["robot"]), from_jsonable(v["scene"])
        order = [int(j) for j in np.argsort(-sim[i], kind="stable")[:top]]
        pick, errs, p = order[0], ["no valid neighbour"], None
        for j in order:
            q = parse_program(json.dumps(train[j]["program"]))
            e = ["unparseable"] if q is None else validate(q, robot, scene)
            if not e:
                pick, errs, p = j, [], q
                break
        rows.append({"task_id": v["task_id"], "family": v["family"], "valid": not errs, "errors": errs,
                     "program": None if errs else p.to_json(), "nn_task_id": train[pick]["task_id"],
                     "nn_family": train[pick]["family"], "nn_command": train[pick]["command"],
                     "command": v["command"], "sim": float(sim[i, pick]), "rank": order.index(pick),
                     "encoder": enc.name})
    return rows


def cmd_nn(a: argparse.Namespace) -> None:
    train = read_jsonl(V2 / "sft3" / "train.jsonl")
    assert not set(FAMILIES) & {t["family"] for t in train}
    rows = nn_programs(train, read_jsonl(OUT / "prompts.jsonl"))
    write_jsonl(rows, OUT / "programs_nn.jsonl")
    print(json.dumps({"n": len(rows), "valid": dict(Counter(f"{r['family']}/{r['valid']}" for r in rows)),
                      "nn_families": dict(Counter(r["nn_family"] for r in rows if r["valid"]))}))


def oracle_programs(meta: list[dict], dirs: list[Path]) -> list[dict]:
    # one row per eval task: the best program of its oracle record (last dir wins); no record = invalid (a fail)
    recs = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            recs[f.stem] = f
    rows = []
    for m in meta:
        f = recs.get(m["stem"])
        r = json.loads(f.read_text()) if f else {}
        p = r.get("best_program_json")
        rows.append({"task_id": m["task_id"], "family": m["family"], "valid": p is not None, "program": p,
                     "record": str(f) if f else "", "n_success": r.get("n_success")})
    return rows


def cmd_oracle(a: argparse.Namespace) -> None:
    meta = [m for fam in FAMILIES for m in read_jsonl(out_dir(fam) / "val_meta.jsonl")]
    rows = oracle_programs(meta, [Path(d) for d in a.dirs.split(",") if d])
    write_jsonl(rows, OUT / "programs_oracle.jsonl")
    print(json.dumps({"n": len(rows), "with_record": dict(Counter(f"{r['family']}/{r['valid']}" for r in rows))}))


def canon(p: dict | None) -> str | None:
    return None if p is None else json.dumps(p, sort_keys=True)


def exact_rate(rows: list[dict], train: list[dict]) -> dict:
    # share of valid programs identical (canonical JSON) to some train program
    pool = {canon(t["program"]) for t in train}
    v = [r for r in rows if r.get("valid")]
    k = sum(canon(r["program"]) in pool for r in v)
    return {"exact": k, "valid": len(v), "n": len(rows), "rate": k / max(len(v), 1)}


def cmd_exact(a: argparse.Namespace) -> None:
    train = read_jsonl(V2 / "sft3" / "train.jsonl")
    rows = read_jsonl(OUT / "programs_sft3.jsonl")
    out = {f: exact_rate([r for r in rows if r["family"] == f], train) for f in FAMILIES}
    out["all"] = exact_rate(rows, train)
    (OUT / "exact_match.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


# label, check kind, color (sft3_compare.py / sfthr.py colors)
METHODS = [("nn_retrieval", "nn", "#a0aec0"), ("zero_shot", "zero_shot", "#718096"),
           ("Qwen few-shot", "few_shot", "#4fd1c5"), ("gpt-6.1-sol few-shot", "frontier", "#319795"),
           ("default stack", "default_stack", "#5f370e"), ("SFT3", "sft3", "#d53f8c"), ("oracle", "orc", "#38a169")]
# N/A: no Nav2 or MoveIt goal for a quadrotor; no Nav2 base driver or MoveIt config for stretch or tiago
NA = {"default stack": ("quadrotor", "mobile_manipulator")}
NOT_RUN_OK = ("zero_shot",)  # check kinds reported as "not run" when their checks are missing


def compare_groups(meta: dict[str, dict], source: dict[str, str]) -> dict[str, list[str]]:
    # per family, then the sourced quadrotor cards alone (no airspace corridor, so the clearance fix does not reach
    # them), then pooled
    g = {f: [t for t, m in meta.items() if m["family"] == f] for f in FAMILIES}
    g = {"quadrotor": g["quadrotor"],
         "quadrotor sourced": [t for t in g["quadrotor"] if source.get(t, "generated") != "generated"],
         **{f: v for f, v in g.items() if f != "quadrotor"}}
    g["pooled"] = list(meta)
    return g


def cmd_compare(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval2_compare import mcnemar, wilson

    meta = {m["task_id"]: m for fam in FAMILIES for m in read_jsonl(out_dir(fam) / "val_meta.jsonl")}
    res: dict[str, dict[str, bool]] = {}
    not_run = set()
    # oracle search not finished (no record): left out of the oracle row, not scored as fail
    unfinished = {r["task_id"] for r in read_jsonl(OUT / "programs_oracle.jsonl") if not r["record"]}
    for lab, k, _ in METHODS:
        res[lab] = {}
        for fam in FAMILIES:
            if fam in NA.get(lab, ()):
                continue
            p = out_dir(fam) / f"check_{k}.json"
            if k in NOT_RUN_OK and not p.exists():
                not_run.add(lab)
                continue
            c = json.loads(p.read_text())  # missing = fail loudly
            res[lab].update({t: bool(c[t]["pass"]) for t, m in meta.items() if m["family"] == fam
                             and not (k == "orc" and t in unfinished)})
    groups = compare_groups(meta, {r["task_id"]: r["source"] for r in read_jsonl(OUT / "prompts.jsonl")})
    out: dict = {"n": len(meta), "code": CODE, "table": {}, "mcnemar": {},
                 "n_by_robot": dict(Counter(m["robot"] for m in meta.values())),
                 "oracle_not_finished": sorted(unfinished), "not_run": sorted(not_run)}
    for g, ts in groups.items():
        out["table"][g] = {}
        out["mcnemar"][g] = {}
        for lab, _, _ in METHODS:
            tl = [t for t in ts if t in res[lab]]
            if not tl:
                out["table"][g][lab] = "not run" if lab in not_run else "N/A"
                continue
            k = sum(res[lab][t] for t in tl)
            out["table"][g][lab] = {"pass": k, "n": len(tl), "rate": k / len(tl), "ci": wilson(k, len(tl))}
            if lab != "SFT3":
                out["mcnemar"][g][f"SFT3_vs_{lab}"] = {**mcnemar([res["SFT3"][t] for t in tl], [res[lab][t] for t in tl]),
                                                       "n": len(tl)}
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for g in groups:
        print(g, " ".join(f"{lab} {v['pass']}/{v['n']}" if isinstance(v, dict) else f"{lab} {v}"
                          for lab, v in out["table"][g].items()))
        print("   ", " ".join(f"{b.split('_vs_')[1]} {m['a_only']}/{m['b_only']} p={m['p']:.3g}"
                              for b, m in out["mcnemar"][g].items()))

    FIG.mkdir(parents=True, exist_ok=True)
    gl = list(groups)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.8 / len(METHODS)
    for i, (lab, _, col) in enumerate(METHODS):
        xs, ys, lo, hi = [], [], [], []
        for gi, g in enumerate(gl):
            v = out["table"][g][lab]
            x = gi + (i - (len(METHODS) - 1) / 2) * w
            if not isinstance(v, dict):
                ax.text(x, 0.01, v.lower(), rotation=90, ha="center", va="bottom", fontsize=6, color=col)
                continue
            xs.append(x)
            ys.append(v["rate"])
            lo.append(max(0.0, v["rate"] - v["ci"][0]))
            hi.append(max(0.0, v["ci"][1] - v["rate"]))
        ax.bar(xs, ys, w, color=col, label=lab if xs else None)  # no legend entry for a method with no bars
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#2d3748", lw=0.8, capsize=1.5)
    ax.axvline(len(gl) - 1.5, color="#cbd5e0", lw=0.8)
    ax.set_xticks(range(len(gl)))
    ax.set_xticklabels([f"{g}\nn={len(groups[g])}" for g in gl])
    ax.set_ylabel("pass rate")
    ax.set_ylim(0, min(1.05, 1.15 * max(v["ci"][1] for t in out["table"].values() for v in t.values()
                                        if isinstance(v, dict))))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.25), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "heldout_type.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split").set_defaults(fn=cmd_split)
    sub.add_parser("nn").set_defaults(fn=cmd_nn)
    o = sub.add_parser("oracle")
    o.add_argument("--dirs", required=True)
    o.set_defaults(fn=cmd_oracle)
    sub.add_parser("exact").set_defaults(fn=cmd_exact)
    sub.add_parser("compare").set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

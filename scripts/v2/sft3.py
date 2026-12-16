"""SFT3: continue SFT2 on more data, with a large heldout val set for loss tracking and the closed-loop check.

  python scripts/v2/sft3.py split   # EVAL2+EVAL3 cards -> 50/50 heldout / train_add by card stem -> data/v2/sft3/
  python scripts/v2/sft3.py build   # train rows (SFT2 train + train_add + other approved) and heldout val rows

Split: the union of data/v2/eval2 and data/v2/eval3 val cards, grouped by card stem (eval2.card_stem, so seed siblings
stay on one side), stratified by family (arm also by goal). Within a stratum the stems are shuffled (seed 0) and each
goes to the side with fewer cards so far. The 21 EVAL3 cards in eval3/unrun.txt (no closed-loop results for any
method) and their siblings are forced to the heldout side; they count in val loss only.
Rows: built exactly as SFT2 (sft0.py build: public card part, remapped robot, seed-0 scene; oracle_to_sft on the
approved oracle record), kept within 12,288 tokens by fit.py. SFT2 train rows that are no longer approved are dropped.
Only train/val cards are read (public part); heldout_* and test_* are never opened.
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

from eval2 import card_stem  # noqa: E402
from sft0 import CARDS, latest_verdicts, local_record, sha1, stem  # noqa: E402

OUT = ROOT / "data" / "v2" / "sft3"
V2 = ROOT / "data" / "v2"


def eval_meta() -> dict[str, dict]:
    meta = {}
    for d in ("eval2", "eval3"):  # the 41 shared cards: eval3's meta (same record) wins
        for l in (V2 / d / "val_meta.jsonl").read_text().splitlines():
            m = json.loads(l)
            meta[m["task_id"]] = {**m, "eval": d}
    return meta


def stratum(m: dict) -> str:
    return f"arm/{m['goal']}" if m["family"] == "arm" else m["family"]


def cmd_split(a: argparse.Namespace) -> None:
    meta = eval_meta()
    unrun = set((V2 / "eval3" / "unrun.txt").read_text().split())
    forced = {card_stem(t) for t in meta if stem(t) in unrun or t in unrun}
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for t, m in meta.items():
        groups[stratum(m)][card_stem(t)].append(t)
    held, add = [], []
    for s in sorted(groups):
        stems = sorted(groups[s])
        random.Random(f"sft3-{s}").shuffle(stems)
        nh = na = 0
        for cs in sorted(stems, key=lambda c: c not in forced):  # forced stems first, all to heldout
            ids = groups[s][cs]
            if cs in forced or nh <= na:
                held += ids; nh += len(ids)
            else:
                add += ids; na += len(ids)
    assert not ({card_stem(t) for t in held} & {card_stem(t) for t in add})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in (("heldout_ids.txt", held), ("train_add_ids.txt", add)):
        (OUT / name).write_text("".join(t + "\n" for t in sorted(ids)))
    cnt = {n: dict(sorted(Counter(stratum(meta[t]) for t in ids).items())) for n, ids in (("heldout", held), ("train_add", add))}
    man = {"n_union": len(meta), "heldout": len(held), "train_add": len(add), "counts": cnt,
           "unrun_heldout": sorted(t for t in held if stem(t) in unrun or t in unrun),
           "heldout_ids_sha1": sha1(OUT / "heldout_ids.txt"), "train_add_ids_sha1": sha1(OUT / "train_add_ids.txt")}
    (OUT / "split.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "unrun_heldout"}, indent=1), len(man["unrun_heldout"]), "unrun")


def prompt_of(t: str, split: str) -> dict:
    from sft_gate import initial_scene, remap_robot, scene_sha

    from spec2mpc.core import from_jsonable, to_jsonable

    d = json.loads((CARDS / split / f"{stem(t)}.json").read_text())
    pub = from_jsonable(d["public"])  # public part only
    pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
    scene = initial_scene(pub, 0)
    return {"task_id": pub.task_id, "family": pub.family, "source": d["source"], "goal": pub.goal,
            "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene), "seed": 0,
            "scene_sha": scene_sha(scene)}


def row_of(t: str, split: str, rec: Path) -> dict | None:
    from spec2mpc.executor.sft import oracle_to_sft

    p = prompt_of(t, split)
    got = oracle_to_sft(rec.parent, [p])
    return {"task_id": p["task_id"], "family": p["family"], "goal": p["goal"], **got[0]} if len(got) == 1 else None


def cmd_build(a: argparse.Namespace) -> None:
    from spec2mpc.baselines.vla_v2.dataset import approved_ids
    from spec2mpc.executor.sft import read_jsonl, write_jsonl

    meta, ids, lv = eval_meta(), approved_ids(), latest_verdicts()
    held = (OUT / "heldout_ids.txt").read_text().split()
    add = (OUT / "train_add_ids.txt").read_text().split()
    sft2 = read_jsonl(V2 / "sft2" / "train_fit.jsonl")
    tr2 = {r["task_id"] for r in sft2}
    info: dict = {"approved_ids": len(ids), "problems": []}
    keep2 = [r for r in sft2 if r["task_id"] in ids]
    info["sft2_dropped_unapproved"] = sorted(r["task_id"] for r in sft2 if r["task_id"] not in ids)
    rows_add, rows_extra, val = [], [], []
    for t in add:
        r = row_of(t, meta[t]["split"], Path(meta[t]["record"]))
        (rows_add.append(r) if r else info["problems"].append(t))
    for t in held:
        r = row_of(t, meta[t]["split"], Path(meta[t]["record"]))
        (val.append(r) if r else info["problems"].append(t))
    held_stems = {card_stem(t) for t in held}
    info["extra_sibling_of_heldout"] = sorted(t for t in ids - tr2 - set(meta) if card_stem(t) in held_stems)
    for t in sorted(ids - tr2 - set(meta)):
        if card_stem(t) in held_stems:  # keep seed siblings of heldout cards out of training
            continue
        v, _ = lv[t]
        sp = v.get("split")
        if sp not in ("train", "val"):  # never open heldout_* / test_*
            continue
        rec = local_record(v.get("record"))
        if rec is None:
            info["problems"].append(t)
            continue
        r = row_of(t, sp, rec)
        (rows_extra.append(r) if r else info["problems"].append(t))
    write_jsonl(keep2 + rows_add + rows_extra, OUT / "train.jsonl")
    write_jsonl(val, OUT / "val_sft.jsonl")
    fam = lambda rows: dict(sorted(Counter(r["family"] for r in rows).items()))  # noqa: E731
    info.update({"sft2_kept": fam(keep2), "train_add": fam(rows_add), "extra_approved": fam(rows_extra),
                 "train": fam(keep2 + rows_add + rows_extra), "n_train": len(keep2) + len(rows_add) + len(rows_extra),
                 "val": fam(val), "n_val": len(val), "train_sha1": sha1(OUT / "train.jsonl"),
                 "val_sha1": sha1(OUT / "val_sft.jsonl")})
    (OUT / "manifest.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split").set_defaults(fn=cmd_split)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

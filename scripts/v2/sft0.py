"""SFT v0: first supervised executor on the approved labels, and its val eval.

  python scripts/v2/sft0.py manifest   # freeze approved ids, records and hashes -> data/v2/sft0/manifest.json
  python scripts/v2/sft0.py build      # train SFT records + val prompt records from the manifest
  python scripts/v2/sft0.py recs --programs P.jsonl --name NAME   # programs -> pseudo-records for the replay check
  python scripts/v2/sft0.py summary    # replay rows -> data/v2/sft0/eval/summary.json + figure

Labels: the latest verdict per task id (approved_ids order) and the oracle record that verdict names. Approved val
cards with no record (card-only approvals) are left out so oracle and model run on identical cards. Only train/val
cards are read, and only their public part; heldout_* and test_* are never opened.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

OUT = Path(os.environ.get("SFT_OUT", ROOT / "data" / "v2" / "sft0"))  # SFT_OUT: later rounds (sft1)
CARDS = ROOT / "data" / "v2" / "cards"
SCHOLAR_L = "/scratch/scholar/manors/languagespec/"
MIRROR = Path.home() / "languagespec-ops" / "scholar_mirror"
SPLITS = ("train", "val")


def sha1(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def stem(task_id: str) -> str:
    return task_id.replace("/", "__")


def latest_verdicts() -> dict[str, tuple[dict, Path]]:
    # same walk as approved_ids: files in name order, records in file order, the last one wins
    from spec2mpc.baselines.vla_v2.dataset import REVIEWS_DIR

    out = {}
    for p in sorted(Path(REVIEWS_DIR).rglob("*.json*")):
        txt = p.read_text()
        recs = [json.loads(l) for l in txt.splitlines() if l.strip()] if p.suffix == ".jsonl" else json.loads(txt)
        for r in recs if isinstance(recs, list) else [recs]:
            if "task_id" in r:
                out[r["task_id"]] = (r, p)
    return out


def local_record(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists() and path.startswith(SCHOLAR_L):  # T46 mirrored Scholar-only records
        p = MIRROR / path[len(SCHOLAR_L):]
    return p if p.exists() else None


def cmd_manifest(a: argparse.Namespace) -> None:
    from spec2mpc.baselines.vla_v2.dataset import approved_ids
    from spec2mpc.core import Program

    ids = approved_ids() - set(filter(None, os.environ.get("SFT_EXCLUDE", "").split(",")))  # SFT2: flagged approvals
    lv = latest_verdicts()
    rows, skipped = [], []
    for t in sorted(ids):
        v, vf = lv[t]
        sp = v.get("split")
        assert sp in SPLITS, (t, sp)
        card = CARDS / sp / f"{stem(t)}.json"
        rec = local_record(v.get("record"))
        if rec is None:
            skipped.append({"task_id": t, "split": sp, "why": "no record" if not v.get("record") else "record missing"})
            continue
        d = json.loads(rec.read_text())
        assert stem(d["task_id"]) == stem(t), (t, rec)
        prog = Program.from_json(d["best_program_json"])
        rows.append({"task_id": t, "split": sp, "family": json.loads(card.read_text())["public"]["family"],
                     "record": str(rec), "record_sha1": sha1(rec), "verdict_file": str(vf), "verdict_sha1": sha1(vf),
                     "card_sha1": sha1(card),
                     "program_sha1": hashlib.sha1(json.dumps(prog.to_json(), sort_keys=True).encode()).hexdigest()})
    ids_txt = "".join(r["task_id"] + "\n" for r in rows)
    man = {"n": len(rows), "approved_ids": len(ids), "ids_sha1": hashlib.sha1(ids_txt.encode()).hexdigest(),
           "counts": {sp: dict(sorted(Counter(r["family"] for r in rows if r["split"] == sp).items())) for sp in SPLITS},
           "skipped": skipped, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("n", "approved_ids", "ids_sha1", "counts", "skipped")}, indent=1))


def cmd_build(a: argparse.Namespace) -> None:
    from sft_gate import initial_scene, remap_robot, scene_sha

    from spec2mpc.core import from_jsonable, to_jsonable
    from spec2mpc.executor.sft import oracle_to_sft, write_jsonl

    man = json.loads((OUT / "manifest.json").read_text())
    train, val, problems = [], [], []
    for r in man["rows"]:
        d = json.loads((CARDS / r["split"] / f"{stem(r['task_id'])}.json").read_text())
        assert sha1(CARDS / r["split"] / f"{stem(r['task_id'])}.json") == r["card_sha1"], r["task_id"]
        pub = from_jsonable(d["public"])  # public part only
        pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
        scene = initial_scene(pub, 0)
        prompt = {"task_id": pub.task_id, "family": pub.family, "source": d["source"], "goal": pub.goal,
                  "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene), "seed": 0,
                  "scene_sha": scene_sha(scene)}
        if r["split"] == "val":
            val.append(prompt)
            continue
        rec = Path(r["record"])
        assert sha1(rec) == r["record_sha1"], r["task_id"]
        got = oracle_to_sft(rec.parent, [prompt])
        if len(got) != 1 or hashlib.sha1(json.dumps(got[0]["program"], sort_keys=True).encode()).hexdigest() \
                != r["program_sha1"]:
            problems.append(r["task_id"])
            continue
        train.append({"task_id": pub.task_id, "family": pub.family, **got[0]})
        print(r["split"], pub.family, pub.task_id, len(scene.entities), flush=True)
    write_jsonl(train, OUT / "train.jsonl")
    write_jsonl(val, OUT / "val_prompts.jsonl")
    info = {"train": dict(sorted(Counter(t["family"] for t in train).items())),
            "val": dict(sorted(Counter(v["family"] for v in val).items())), "problems": problems,
            "train_sha1": sha1(OUT / "train.jsonl"), "val_prompts_sha1": sha1(OUT / "val_prompts.jsonl")}
    man["build"] = info
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(info, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest").set_defaults(fn=cmd_manifest)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

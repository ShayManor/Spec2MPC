"""Task 38: rescore stored replay traces after a rubric change, without new simulation.

  python scripts/v2/rescore_replays.py --replays LIST --prev-cards DIR --out FILE.jsonl [--write DIR]

--replays: text file, one replay json path per line, as the replay tools write them (<task_id>_s<seed>.json or
<task_id>__s<seed>.json, the trace in the .npz beside it). Each trace is scored with the card in --prev-cards
(the rubric before the change; <prev-cards>/<split>/<task_id>.json) and with the current card
(data/v2/cards/<split>/<task_id>.json). One JSONL row per replay: the stored score, both rescores, and the
fingerprints (spec2mpc.oracle.search.card_fingerprint) of both cards.
--write DIR: also writes each rescored replay as DIR/<task_id>_s<seed>.json (the stored json with the current
card's score, graded, penalties, per_predicate, success, card_sha1 = the current card's fingerprint, and the
previous values under "rescored") plus a copy of the trace .npz, so DIR reads as a replay dir. Stored replays
are never modified.
Contacts come from the npz (contacts_json), else the json ("contacts"), else none (has_contacts false: contact
predicates and penalties then see no contact).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CARDS = ROOT / "data" / "v2" / "cards"
SPLITS = ("train", "val")


def replay_id(path: Path) -> tuple[str, int]:
    # <task_id>_s<seed>.json (oracle replay) or <task_id>__s<seed>.json (legged replay)
    m = re.match(r"(.+)__s(\d+)\.json$", path.name) or re.match(r"(.+)_s(\d+)\.json$", path.name)
    if m is None:
        raise ValueError(f"not a replay json: {path}")
    return m.group(1), int(m.group(2))


def load_trace(npz: Path, meta: dict) -> tuple[dict, bool]:
    z = np.load(npz, allow_pickle=False)
    tr = {k: z[k] for k in z.files if k != "contacts_json"}
    if "contacts_json" in z.files:
        return {**tr, "contacts": json.loads(str(z["contacts_json"]))}, True
    if "contacts" in meta:
        return {**tr, "contacts": meta["contacts"]}, True
    return {**tr, "contacts": [[] for _ in range(len(tr["t_s"]))]}, False


def find_card(root: Path, task_id: str) -> tuple[Path, str]:
    for sp in SPLITS:
        p = root / sp / f"{task_id}.json"
        if p.exists():
            return p, sp
    raise FileNotFoundError(f"{task_id} not in {root}/{{{','.join(SPLITS)}}}")


def _small(s: dict) -> dict:
    return {"success": bool(s["success"]), "score": float(s["score"]), "graded": s["graded"],
            "penalties": s["penalties"], "per_predicate": {k: bool(v) for k, v in s["per_predicate"].items()}}


def rescore(path: Path, prev_cards: Path, cards: Path = CARDS) -> tuple[dict, dict]:
    """-> (row, rescored replay json) for one replay json path."""
    from spec2mpc.core import load_json
    from spec2mpc.oracle.search import card_fingerprint
    from spec2mpc.rubric.v2 import score
    tid, seed = replay_id(path)
    meta = json.loads(path.read_text())
    tr, has_contacts = load_trace(path.with_suffix(".npz"), meta)
    cp, split = find_card(cards, tid)
    new, old = load_json(cp), load_json(find_card(prev_cards, tid)[0])
    so, sn = _small(score(old.test, tr)), _small(score(new.test, tr))
    fo, fn = card_fingerprint(old), card_fingerprint(new)
    row = {"task_id": tid, "seed": seed, "split": split, "family": new.public.family, "path": str(path),
           "card_sha1": meta.get("card_sha1"), "fingerprint_old": fo, "fingerprint_new": fn,
           "stored_success": meta.get("success"), "stored_score": meta.get("score"), "has_contacts": has_contacts,
           "old": so, "new": sn}
    out = {**{k: v for k, v in meta.items() if k != "contacts"}, **sn, "card_sha1": fn,
           "rescored": {"from": str(path), "card_sha1": meta.get("card_sha1"), "fingerprint_old": fo,
                        "stored": {k: meta.get(k) for k in ("success", "score", "graded", "penalties")},
                        "old": so, "has_contacts": has_contacts}}
    if "contacts" in meta:
        out["contacts"] = meta["contacts"]
    return row, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", required=True)
    ap.add_argument("--prev-cards", required=True)
    ap.add_argument("--cards", default=str(CARDS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--write", default=None)
    a = ap.parse_args(argv)
    paths = [Path(p) for p in Path(a.replays).read_text().split()]
    wd = Path(a.write) if a.write else None
    if wd:
        wd.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for p in paths:
            row, rj = rescore(p, Path(a.prev_cards), Path(a.cards))
            fh.write(json.dumps(row) + "\n")
            if wd:
                stem = f"{row['task_id']}_s{row['seed']}"
                shutil.copy2(p.with_suffix(".npz"), wd / f"{stem}.npz")
                (wd / f"{stem}.json").write_text(json.dumps(rj, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

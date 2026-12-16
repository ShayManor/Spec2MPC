"""SFT4: the SFT3 train rows that are still approved, plus the approved panda labels (held-object programs).

  python scripts/v2/sft4.py      # -> data/v2/sft4/train.jsonl, train_add_ids.txt, manifest.json; then fit.py

Panda rows are built as SFT3 rows are (sft3.prompt_of; the program of the record the latest verdict names). Their
release-checked records carry no best_score, so the verdict is the success filter. Guided decoding emits parameters in
vocab order with at most 6 decimals, so each panda program is written that way. Panda cards whose stem is also a panda
val card are kept out of training. Only train cards (public part) are read; heldout_* and test_* are never opened.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from eval2 import card_stem  # noqa: E402
from sft0 import CARDS, latest_verdicts, local_record, sha1, stem  # noqa: E402
from sft3 import V2, prompt_of  # noqa: E402

OUT = Path(os.environ.get("SFT_OUT", V2 / "sft4"))
DECIMALS = 6


def decodable(program: dict) -> dict:
    # the same program with parameters in vocab order and at most DECIMALS decimals
    from spec2mpc.program import UNTIL, VOCAB

    def item(t: dict, table: dict) -> dict:
        order = list(table[t["type"]].params)
        return {**t, "params": {k: round(float(t["params"][k]), DECIMALS)
                                for k in sorted(t["params"], key=order.index)}}

    return {**program, "stages": [{**s, "terms": [item(t, VOCAB) for t in s["terms"]], "until": item(s["until"], UNTIL)}
                                  for s in program["stages"]]}


def main() -> None:
    from spec2mpc.baselines.vla_v2.dataset import approved_ids
    from spec2mpc.executor.sft import oracle_to_sft, read_jsonl, write_jsonl

    ids, lv = {stem(t) for t in approved_ids()}, latest_verdicts()  # reviews spell 17 ids tracks__a__b
    sft3 = read_jsonl(V2 / "sft3" / "train_fit.jsonl")
    keep = [r for r in sft3 if stem(r["task_id"]) in ids]
    val_stems = {card_stem(p.stem) for p in (CARDS / "val").glob("*-panda-*.json")}
    panda = sorted(t for t in ids if "-panda-" in t and lv[t][0].get("split") == "train")
    sibling = [t for t in panda if card_stem(t) in val_stems]
    add, problems = [], []
    for t in (t for t in panda if t not in sibling):
        rec = local_record(lv[t][0].get("record"))
        p = prompt_of(t, "train") if rec else None
        got = oracle_to_sft(rec.parent, [p], require_success=False) if rec else []
        if len(got) != 1:
            problems.append(t)
            continue
        add.append({"task_id": t, "family": p["family"], "goal": p["goal"], **got[0],
                    "program": decodable(got[0]["program"])})
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(keep + add, OUT / "train.jsonl")
    (OUT / "train_add_ids.txt").write_text("".join(r["task_id"] + "\n" for r in add))
    sft3_val = {stem(r["task_id"]) for r in read_jsonl(V2 / "sft3" / "val_sft.jsonl")}
    man = {"approved_ids": len(ids), "sft3_rows": len(sft3),
           "sft3_dropped_unapproved": sorted(r["task_id"] for r in sft3 if stem(r["task_id"]) not in ids),
           "panda_approved_train": len(panda), "panda_sibling_of_val": sibling, "problems": problems,
           "panda_add": dict(sorted(Counter(r["goal"] for r in add).items())), "n_panda_add": len(add),
           "approved_not_used": sorted(ids - {stem(r["task_id"]) for r in keep + add} - sft3_val - set(sibling)),
           "n_train": len(keep) + len(add), "train": dict(sorted(Counter(r["family"] for r in keep + add).items())),
           "train_sha1": sha1(OUT / "train.jsonl")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()

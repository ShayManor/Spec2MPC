"""nn_retrieval baseline on the SFT1 val set: each val card takes the oracle program of the nearest SFT1 train label
(same robot family) by command-text embedding (configs/text/default.yaml encoder, frozen).

No re-binding: the program runs as-is on the val scene (seeds.bind reads the hidden test, so it is not usable here).
Programs that fail validate() on the val robot/scene are written with program None and count as failures.
Output rows follow data/v2/sft1/val_programs.jsonl (task_id, family, valid, errors, program) plus the neighbour.

Usage: PYTHONPATH=. .venv/bin/python scripts/v2/base_nn_retrieval.py [--out data/v2/baselines/val_programs_nn.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from spec2mpc.core import from_jsonable
from spec2mpc.executor.decode import parse_program
from spec2mpc.program import validate
from spec2mpc.text.encoder import make_text_encoder

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data/v2/sft1/train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data/v2/sft1/val_prompts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/v2/baselines/val_programs_nn.jsonl"))
    a = ap.parse_args()
    train = [json.loads(l) for l in open(a.train) if l.strip()]
    val = [json.loads(l) for l in open(a.val) if l.strip()]
    enc = make_text_encoder(OmegaConf.load(ROOT / "configs/text/default.yaml"))
    et, ev = enc.encode([t["command"] for t in train]), enc.encode([v["command"] for v in val])  # [Nt, D], [Nv, D]
    sim = ev @ et.T  # [Nv, Nt] cosine (rows L2-normalized)
    rows = []
    for i, v in enumerate(val):
        same = [j for j, t in enumerate(train) if t["family"] == v["family"]]
        j = max(same, key=lambda k: float(sim[i, k]))
        p = parse_program(json.dumps(train[j]["program"]))
        errs = ["unparseable"] if p is None else validate(p, from_jsonable(v["robot"]), from_jsonable(v["scene"]))
        rows.append({"task_id": v["task_id"], "family": v["family"], "valid": not errs, "errors": errs,
                     "program": None if errs else p.to_json(), "nn_task_id": train[j]["task_id"],
                     "nn_command": train[j]["command"], "command": v["command"], "sim": float(sim[i, j]),
                     "encoder": enc.name})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"n": len(rows), "valid": sum(r["valid"] for r in rows),
                      "invalid_by_family": {f: sum(1 for r in rows if r["family"] == f and not r["valid"])
                                            for f in sorted({r["family"] for r in rows})}}))


if __name__ == "__main__":
    main()

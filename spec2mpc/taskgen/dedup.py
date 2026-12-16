"""Near-duplicate filter for taskgen cards: embed each card's command plus a test signature (sorted predicate names
with the role of each argument) and compare with the existing train cards (data/v2/cards/train only).

  python -m spec2mpc.taskgen.dedup ~/languagespec-ops/taskgen/pilot/cards --out data/taskgen/pilot_dedup.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN = ROOT / "data" / "v2" / "cards" / "train"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path("~/languagespec-ops/taskgen/dedup_train.npz").expanduser()
THRESHOLD = 0.95  # cosine at or above this to the nearest train card: near-duplicate (train calibration on 1,500 cards:
# 98.5% of same-goal nearest neighbours lie at or above it, 97.3% of other-goal nearest neighbours below)


def role(arg: str, frames: set[str]) -> str:
    # a robot frame is "robot"; a scene entity is its kind (the id without its index suffix)
    return "robot" if arg in frames or arg == "robot" else re.sub(r"_\d+$", "", arg)


def signature(card: dict) -> str:
    """Sorted unique `pred(role,...)` terms of the card's test predicates (card: to_jsonable TaskCard)."""
    frames = set(card["public"]["robot"].get("frames", ())) | {"base", "ee"}
    terms = {f"{d['pred']}({','.join(role(a, frames) for a in d['args'])})" for d in card["test"]["predicates"]}
    return " ".join(sorted(terms))


def text(card: dict) -> str:
    return f"{card['public']['command']} | {signature(card)}"


def encode(texts: list[str]) -> np.ndarray:
    # returns [N, 384] float32, L2-normalized
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device="cpu")
    return m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def train_index() -> tuple[list[dict], np.ndarray]:
    files = sorted(TRAIN.glob("*.json"))
    rows = []
    for f in files:
        c = json.loads(f.read_text())
        rows.append({"file": f.name, "goal": c["public"].get("goal"), "text": text(c)})
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        if list(z["files"]) == [r["file"] for r in rows]:
            return rows, z["emb"]
    emb = encode([r["text"] for r in rows])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, files=np.array([r["file"] for r in rows]), emb=emb)
    return rows, emb


def nearest(cards: list[dict]) -> list[dict]:
    """Per card: its embedded text, the nearest train card's text, goal and cosine."""
    rows, emb = train_index()
    q = encode([text(c) for c in cards])
    sim = q @ emb.T  # [n_cards, n_train]
    j = sim.argmax(1)
    return [{"task_id": c["public"]["task_id"], "text": text(c), "nn_text": rows[k]["text"], "nn_goal": rows[k]["goal"],
             "nn_file": rows[k]["file"], "cos": float(sim[i, k]), "dup": bool(sim[i, k] >= THRESHOLD)}
            for i, (c, k) in enumerate(zip(cards, j))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cards_dir", help="taskgen.run output cards/ dir (one JSON per card, key 'card')")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = [json.loads(f.read_text()) for f in sorted(Path(a.cards_dir).expanduser().glob("*.json"))]
    res = nearest([r["card"] for r in recs])
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in res))
    for r in sorted(res, key=lambda r: -r["cos"]):
        print(f"{r['cos']:.3f} {'DUP' if r['dup'] else '   '} {r['task_id']}\n    {r['text']}\n    nn {r['nn_text']}")


if __name__ == "__main__":
    main()

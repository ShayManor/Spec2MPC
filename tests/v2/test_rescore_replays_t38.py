import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts" / "v2"))

from spec2mpc.core import save_json
from spec2mpc.oracle.search import card_fingerprint
from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.tasks import make_card


def test_rescore_replays_t38(tmp_path):
    # Task 38: a stored replay is rescored with the previous and the current card; a rubric change in graded terms
    # only (here accel p95 -> peak, as in Task 35) moves the score and keeps success; --write leaves the stored
    # replay untouched and writes a replay json keyed by the current card's fingerprint
    import rescore_replays as rr
    card = make_card("drive_lap", load_robot("rover2d", list_robots("rover2d")[0], 0), 0, "gentle", "train")
    (acc,) = [d for d in card.test.graded if d["term"] == "accel"]
    new = replace(card, test=replace(card.test, predicates=[], graded=[{**acc, "pct": 100.0}]))
    old = replace(card, test=replace(card.test, predicates=[], graded=[{**acc, "pct": 95.0}]))
    tid = card.test.task_id
    for root, c in (("new", new), ("old", old)):
        (tmp_path / root / "train").mkdir(parents=True)
        save_json(c, tmp_path / root / "train" / f"{tid}.json")
    t = np.arange(0.0, 70.0, 0.02)
    v = 0.4 + np.clip(np.minimum(t - 68.0, 69.8 - t) / 0.4, 0.0, 1.0)  # smooth cruise, 1 s surge at the end
    base = np.zeros((len(t), 7)); base[:, 3] = 1.0  # [T, 7] xyz + upright wxyz
    base[:, 0] = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    rep = tmp_path / "rep"; rep.mkdir()
    np.savez(rep / f"{tid}__s2.npz", **{"t_s": t, "entity_pose/base": base})
    stored = {"success": True, "score": 1.0, "card_sha1": card_fingerprint(old), "contacts": [[] for _ in t]}
    (rep / f"{tid}__s2.json").write_text(json.dumps(stored))
    (tmp_path / "list.txt").write_text(f"{rep / f'{tid}__s2.json'}\n")
    out, wd = tmp_path / "rows.jsonl", tmp_path / "w"
    assert rr.main(["--replays", str(tmp_path / "list.txt"), "--prev-cards", str(tmp_path / "old"),
                    "--cards", str(tmp_path / "new"), "--out", str(out), "--write", str(wd)]) == 0
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert (row["task_id"], row["seed"], row["split"], row["family"]) == (tid, 2, "train", "rover2d")
    assert row["has_contacts"] and row["card_sha1"] == row["fingerprint_old"] == card_fingerprint(old)
    assert row["fingerprint_new"] == card_fingerprint(new) != row["fingerprint_old"]
    assert row["old"]["success"] and row["new"]["success"]
    assert row["old"]["score"] == row["stored_score"] == 1.0 and row["new"]["score"] == 0.0
    w = json.loads((wd / f"{tid}_s2.json").read_text())
    assert w["card_sha1"] == card_fingerprint(new) and w["score"] == 0.0 and w["success"]
    assert w["rescored"]["stored"]["score"] == 1.0 and w["rescored"]["card_sha1"] == card_fingerprint(old)
    assert (wd / f"{tid}_s2.npz").exists() and json.loads((rep / f"{tid}__s2.json").read_text()) == stored

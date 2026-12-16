"""Anchor cleanup post-pass (Task 17) over solved arm/mobile_manipulator oracle records.

Every pose_to anchored on an entity that is not task-relevant (seeds.relevant: test entities, robot frames, support
surfaces) moves onto the nearest relevant static entity, with the offset changed so the world-frame target is
unchanged (off' = off + p_old - p_new). The old and new anchors must both be static over the whole original
episode. The original and the rewritten program are re-run on the record's seed with the oracle's settings
(example_gallery.rerun) and scored by the card's current rubric; a record is kept only if its re-run succeeds.

  python scripts/v2/anchor_cleanup.py --records DIR --out DIR [--shard i/n] [--backend mjx|cpu]

Writes <out>/<stem>.json for each kept record (the oracle record with the program and score replaced, plus a t17
field) and <out>_log/<stem>.json for every processed solved record (outcome: unchanged, kept or dropped, with the
reason). Resumable: records with a log file are skipped. Writes are atomic.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import traceback
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

CARDS = ROOT / "data" / "v2" / "cards"
STATIC_M = 1e-3  # an anchor is static if it moves less than this over the episode, m
STATIC_ROT = 1e-3  # and turns less than this (quaternion distance 1 - |<q0, q>|)


def stem(task_id: str) -> str:
    return task_id.replace("/", "__")


def _atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(".tmp-" + path.name)
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _static(tr: dict, i: str, rot: bool) -> bool:
    k = f"entity_pose/{i}"
    if k not in tr:
        return False
    p = np.asarray(tr[k], np.float64).reshape(-1, 7)
    ok = bool(np.max(np.linalg.norm(p[:, :3] - p[0, :3], axis=1)) < STATIC_M)
    return ok and (not rot or bool(np.max(1.0 - np.abs(p[:, 3:] @ p[0, 3:])) < STATIC_ROT))


def _small(s: dict) -> dict:
    return {k: v for k, v in s.items() if k in ("success", "score", "status", "sim_s", "per_predicate", "error")}


def _disp(test, tr: dict) -> dict:
    # final displacement of each undisturbed (bystander) object from its start, m
    return {a: round(float(np.linalg.norm(np.diff(np.asarray(tr[f"entity_pose/{a}"])[[0, -1], :3], axis=0))), 4)
            for d in test.predicates if d.get("pred") == "undisturbed" for a in d["args"]}


def rewrite(prog, card, scene, tr, visible: set[str]):
    """-> (new program or None, changes [(stage, old, new)], reason). None with reason "" means nothing to rewrite."""
    from spec2mpc.core import Program, Stage, Term
    from spec2mpc.oracle.seeds import relevant
    from spec2mpc.program import validate
    rel = relevant(card, scene)
    ents = {e.id for e in scene.entities} | set(card.public.robot.frames)
    kind = {e.id: e.kind for e in scene.entities}
    bad = [(i, t) for i, st in enumerate(prog.stages) for t in list(st.terms) + [st.until]
           if any(a in ents and a not in rel for a in t.args)]
    if not bad:
        return None, [], ""
    if any(t.type != "pose_to" or t.args[0] not in rel for _, t in bad):
        return None, [], "irrelevant_in_other_term"
    cands = [c for c in sorted(rel & ents) if c in visible and c != "floor"
             and (kind.get(c) in ("fixture", "region") or c in card.public.robot.frames)]
    stages, changes = [], []
    for i, st in enumerate(prog.stages):
        terms = []
        for t in st.terms:
            if t.type == "pose_to" and t.args[1] in ents and t.args[1] not in rel:
                rot = float(t.params.get("w_rot", 0.0)) > 0.0
                old = t.args[1]
                if not _static(tr, old, rot):
                    return None, [], "old_anchor_moves"
                p_old = np.asarray(tr[f"entity_pose/{old}"], np.float64).reshape(-1, 7)[0]
                off = np.array([t.params.get(f"{a}_offset_m", 0.0) for a in "xyz"])
                target = p_old[:3] + off
                ok = [c for c in cands if c != t.args[0] and _static(tr, c, rot)]
                if rot:  # the orientation target must not change either
                    ok = [c for c in ok
                          if 1.0 - abs(np.asarray(tr[f"entity_pose/{c}"])[0, 3:] @ p_old[3:]) < STATIC_ROT]
                best = None
                for c in sorted(ok, key=lambda c: float(np.linalg.norm(
                        np.asarray(tr[f"entity_pose/{c}"])[0, :3] - target))):
                    o2 = target - np.asarray(tr[f"entity_pose/{c}"], np.float64)[0, :3]
                    params = dict(t.params, x_offset_m=float(o2[0]), y_offset_m=float(o2[1]), z_offset_m=float(o2[2]))
                    t2 = Term("pose_to", [t.args[0], c], params)
                    if not validate(Program([Stage([t2], st.until)]), card.public.robot, scene):
                        best = t2
                        break
                if best is None:
                    return None, [], "no_static_relevant_anchor"
                changes.append((i, old, best.args[1]))
                t = best
            terms.append(t)
        stages.append(Stage(terms, st.until))
    new = Program(stages)
    errs = validate(new, card.public.robot, scene)
    return (new, changes, "") if not errs else (None, [], f"invalid:{errs[0]}")


def process(rec: dict, out: Path, log: Path) -> dict:
    from example_gallery import rerun
    from spec2mpc.core import Program, load_json
    from spec2mpc.oracle.batch import Batcher
    from spec2mpc.oracle.search import ground_truth_scene, localize_card, start_scene
    from spec2mpc.rubric.v2 import score
    s = stem(rec["task_id"])
    card = localize_card(load_json(CARDS / rec["split"] / f"{s}.json"))
    pub = card.public_view()
    scene = ground_truth_scene(card)
    cfg = rec["config"]
    visible = {e.id for e in start_scene(pub, int(cfg["seed"]), Batcher(pub.robot)).entities}
    prog = Program.from_json(rec["best_program_json"])
    r0, tr0, _ = rerun(rec, card)
    full0 = score(card.test, tr0)
    und = [k for k in full0["per_predicate"] if k.endswith(":undisturbed")]
    res = {"task_id": rec["task_id"], "goal": rec["goal"], "robot": rec["robot"], "family": rec["family"],
           "split": rec["split"], "orig_rerun": _small({**r0, "per_predicate": full0["per_predicate"]}),
           "orig_bystander_disp_m": _disp(card.test, tr0),
           "orig_fails_undisturbed": bool(und) and not all(full0["per_predicate"][k] for k in und),
           "orig_fails_other": not all(v for k, v in full0["per_predicate"].items() if k not in und)}
    new, changes, reason = rewrite(prog, card, scene, tr0, visible)
    if new is None and not reason:
        res["outcome"] = "unchanged" if full0["success"] else "dropped"
        res["reason"] = "" if full0["success"] else "orig_fails_new_rubric"
        best, bs = prog, res["orig_rerun"]
    elif new is None:
        res["outcome"], res["reason"] = "dropped", reason
        best, bs = None, None
    else:
        r2 = dict(rec, best_program_json=new.to_json())
        r1, tr1, _ = rerun(r2, card)
        full1 = score(card.test, tr1)
        res["changes"] = changes
        res["new_rerun"] = bs = _small({**r1, "per_predicate": full1["per_predicate"]})
        res["new_bystander_disp_m"] = _disp(card.test, tr1)
        res["outcome"] = "kept" if full1["success"] else "dropped"
        res["reason"] = "" if full1["success"] else "rewrite_fails_new_rubric"
        best = new
    if res["outcome"] in ("unchanged", "kept"):
        o = copy.deepcopy(rec)
        o.update(best_program=best.to_text(), best_program_json=best.to_json(), best_score=bs,
                 t17={"outcome": res["outcome"], "changes": changes, "orig_best_score": rec["best_score"],
                      "note": "best_score: re-run on the record's seed scored by the Task 17 rubric (undisturbed); "
                              "zero_score is from the original rubric"})
        _atomic(out / f"{s}.json", o)
    _atomic(log / f"{s}.json", res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--backend", default=None, help="only records searched with this backend (mjx or cpu)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many records per shard (smoke tests)")
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    out = Path(a.out)
    log = out.with_name(out.name + "_log")
    out.mkdir(parents=True, exist_ok=True)
    log.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.records).glob("*.json"))
    todo = []
    for f in files:
        rec = json.loads(f.read_text())
        if rec.get("family") in ("arm", "mobile_manipulator") and rec.get("best_score", {}).get("success") \
                and a.backend in (None, rec["config"]["backend"]):
            todo.append(rec)
    # shard by a hash of the id, so records the oracle adds between shard starts do not shift the split
    todo = [r for r in todo if zlib.crc32(stem(r["task_id"]).encode()) % n == k][:a.limit or None]
    print(f"shard {k}/{n}: {len(todo)} solved records", flush=True)
    for rec in todo:
        s = stem(rec["task_id"])
        if (log / f"{s}.json").exists():
            continue
        try:
            r = process(rec, out, log)
            print(s, r["outcome"], r["reason"], flush=True)
        except Exception:  # one bad record must not stop the shard; it stays without a log and is retried
            traceback.print_exc()
            print(s, "error", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

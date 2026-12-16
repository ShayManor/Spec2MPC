"""C1: the harness release check (scripts/v2/harness/eval{2,3}/check.py) takes at_pose as a target predicate, so the
close_drawer subject (the drawer handle the arm pushes) is no longer a forbidden contact. (a) a fresh debug close_drawer
card solved by the oracle passes the new check; (b) stored in-distribution passes get identical rows from the old and
new check; (c) on every runnable train/val arm and mobile_manipulator card the target changes only to a robot frame."""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "scripts/v2/harness"
OPS = Path(os.environ.get("C1_OPS", Path.home() / "languagespec-ops/heldout_goal2"))
FIX = ROOT / "tests/v2/fixtures/c1_close_drawer"
OLD_MD5 = {"eval2": "c2f1cde3e9cc23def9ece826a98d6ec9", "eval3": "e7159502903c6374def37d9acab59027"}
OLD_LINE = 'TARGET_PREDS = ("in_region", "at", "kept_on", "held", "on", "open_frac")\n'
NEW_LINE = 'TARGET_PREDS = ("in_region", "at", "kept_on", "held", "on", "open_frac", "at_pose")\n'


def old_source(ev: str) -> str:
    # the pre-change check.py: the new file with only the TARGET_PREDS line put back (md5 = the deployed old copy)
    s = (HARNESS / ev / "check.py").read_text()
    assert s.count(NEW_LINE) == 1
    old = s.replace(NEW_LINE, OLD_LINE)
    assert hashlib.md5(old.encode()).hexdigest() == OLD_MD5[ev]
    return old


@pytest.mark.parametrize("ev", ["eval2", "eval3"])
def test_only_the_target_line_changed(ev):
    old_source(ev)


def run_check(src: str, tmp: Path, rep: Path, stems: list[str], fam: str, split: str, seeds: int, root: Path,
              trueclr: Path | None = None) -> list[dict]:
    script = tmp / f"check_{hashlib.md5(src.encode()).hexdigest()[:8]}.py"
    script.write_text(src)
    lst, out = tmp / f"stems_{script.stem}.txt", tmp / f"rows_{script.stem}_{rep.name}.jsonl"
    lst.write_text("\n".join(stems) + "\n")
    cmd = [sys.executable, str(script), "--rep", str(rep), "--stems", str(lst), "--family", fam, "--split", split,
           "--seeds", str(seeds), "--out", str(out)] + (["--trueclr", str(trueclr)] if trueclr else [])
    env = {**os.environ, "SPEC2MPC_ROOT": str(root), "PYTHONPATH": str(ROOT)}
    subprocess.run(cmd, check=True, env=env, cwd=ROOT, capture_output=True)
    return [json.loads(l) for l in out.read_text().splitlines() if l.strip()]


# ------------------------------------------------------------------ (a) debug close_drawer card

def debug_root(tmp: Path) -> tuple[Path, str]:
    from spec2mpc.core import save_json
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.robots.v2.registry import relative_mjcf_path
    from spec2mpc.tasks import make_card

    meta = json.loads((FIX / "meta.json").read_text())
    c = make_card("close_drawer", load_robot("arm", meta["robot"], 0), meta["scene_seed"], "neutral", "debug")
    assert c.public.task_id == meta["task_id"]
    rel = dataclasses.replace(c.public.robot, mjcf_path=relative_mjcf_path(c.public.robot.mjcf_path))
    root = tmp / "root"
    save_json(dataclasses.replace(c, public=dataclasses.replace(c.public, robot=rel)),
              root / "data/v2/cards/debug" / f"{c.public.task_id}.json")
    (root / "configs").symlink_to(ROOT / "configs")
    return root, c.public.task_id


@pytest.mark.skipif(not (FIX / "meta.json").exists(), reason="close_drawer replay fixture missing")
def test_solved_close_drawer_passes_the_new_check(tmp_path):
    root, stem = debug_root(tmp_path)
    new = run_check((HARNESS / "eval2/check.py").read_text(), tmp_path, FIX / "rep", [stem], "arm", "debug", 3, root)
    assert new[0]["pass"], new[0]["cls"]
    assert all(s["success"] for s in new[0]["seeds"])
    old = run_check(old_source("eval2"), tmp_path, FIX / "rep", [stem], "arm", "debug", 3, root)
    assert not old[0]["pass"] and old[0]["cls"].startswith("contact")  # the handle push counted as a bad contact


# ------------------------------------------------------------------ (b) stored passes: identical rows

CTL = OPS / "chk" / "ctl"


@pytest.mark.skipif(not (CTL / "eval2" / "rep").exists(), reason="positive-control replays not on this machine")
def test_stored_passes_get_identical_rows(tmp_path):
    n, fams = 0, set()
    for line in (CTL / "queue.txt").read_text().split("\n"):
        if not line.strip():
            continue
        c, fam, split, seeds, _, _, ev = line.split()
        rep = CTL / ev / "rep" / c
        stems = (CTL / ev / "lists" / f"{c}.txt").read_text().split()
        tc = rep / "trueclr.json" if (rep / "trueclr.json").exists() else None
        old = run_check(old_source(ev), tmp_path, rep, stems, fam, split, int(seeds), ROOT, tc)
        new = run_check((HARNESS / ev / "check.py").read_text(), tmp_path, rep, stems, fam, split, int(seeds), ROOT, tc)
        assert old == new, c
        n, fams = n + len(new), fams | {fam}
    assert n >= 30 and "arm" in fams and len(fams) >= 3


# ------------------------------------------------------------------ (c) targets on train/val cards

def test_target_changes_only_to_robot_frames():
    sys.path.insert(0, str(ROOT / "scripts" / "v2"))
    from run_oracle import SIM_SOURCES

    old_t = tuple(ast.literal_eval(OLD_LINE.split("=", 1)[1]))
    new_t = tuple(ast.literal_eval(NEW_LINE.split("=", 1)[1]))
    changed = {}
    for sp in ("train", "val"):
        for f in sorted((ROOT / "data/v2/cards" / sp).glob("*.json")):
            c = json.loads(f.read_text())
            if c["public"]["family"] not in ("arm", "mobile_manipulator") or c.get("source") in SIM_SOURCES:
                continue
            pr = c["test"]["predicates"]
            o = next((p["args"][0] for p in pr if p["pred"] in old_t), None)
            n = next((p["args"][0] for p in pr if p["pred"] in new_t), None)
            if o != n:
                assert o is None, f.stem
                changed[f.stem] = (n, c["public"]["robot"]["frames"])
    assert changed
    assert {n for n, _ in changed.values()} == {"ee"}
    # a robot frame, never a scene entity id (entities are <kind>_<k>), so no contact is newly exempted
    assert all(n in frames for n, frames in changed.values())

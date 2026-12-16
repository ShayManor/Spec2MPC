"""EVAL2: large fair val set for SFT1 / SFT2 / baselines, and its closed-loop check on the Scholar pool.

  python scripts/v2/eval2.py build     # approved labels in neither SFT1's nor SFT2's train set -> data/v2/eval2/
  python scripts/v2/eval2.py recs  --kind K --programs P.jsonl [--sample I]   # programs -> pseudo-records (local)
  python scripts/v2/eval2.py queue --kind K [--stems FILE]  # push records + one check item per chunk to the pool
  python scripts/v2/eval2.py collect --kind K               # rsync rows back, write data/v2/eval2/check_K.json

Val set: every approved label (current r3 approvals) whose task id is in neither data/v2/sft1/manifest.json nor
data/v2/sft2/manifest.json as a train row and that has an oracle record; prompts are built exactly as sft0.py build
(public card part, remapped robot, initial scene at seed 0). Sibling leakage: a val card whose card stem (task id
without the -sN seed suffix, or without the last path part for barn/locomujoco ids) has a train row in SFT2.
Check: the release check of the card's oracle round (cov1/collect.py: same code snapshot and backend, N/N seeds,
rover2d 6 else 3), item.sh/check.py copied from $L/cov1/chk to $L/eval2/chk_<kind>. Only train/val cards are read
(public part); heldout_* and test_* are never opened.

EVAL3 (NAV): --tag eval3 --families F,... writes to data/v2/eval3 and ~/languagespec-ops/eval3, limits the val set to
those families, and checks with the release check of the NAV rounds ($L/nav/chk, as cards/chk) on code_cards.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from sft0 import CARDS, latest_verdicts, local_record, sha1, stem  # noqa: E402

OUT = ROOT / "data" / "v2" / "eval2"
L = "/scratch/scholar/manors/languagespec"
H = Path.home() / "languagespec-ops" / "eval2"
TAG = "eval2"
CHK_FILES = ("item.sh", "check.py", "ctrep.py", "geomclr_mv.py", "replay_t24.py", "bottleneck_all.txt")
CHK_SRC = f"{L}/cov1/chk"
NSEEDS = {"rover2d": 6}
CHUNK = 6  # stems per pool item (arm ~80 s/stem on a GPU slot)


def card_stem(task_id: str) -> str:
    return task_id.rsplit("/", 1)[0] if "/" in task_id else re.sub(r"-s\d+$", "", task_id)


def code_of(rnd: str) -> str:
    # cov1/collect.py: the snapshot each oracle round was released with; earlier rounds (the 40 SFT val cards) were
    # checked on code_arm2 by SFT1/SFT2/BASE, so they stay there
    return {"r1_arm5": "code_arm5", "r1_arm4": "code_arm4", "r1_arm4b": "code_arm4", "r1_cov1a": "code_arm2",
            "r1_arm2": "code_arm2", "r1_arm3": "code_arm2", "r1_cov1": "code_t54",
            "r1_cards": "code_cards", "r1_nav": "code_cards"}.get(rnd, "code_arm2")


def cmd_build(a: argparse.Namespace) -> None:
    from sft_gate import initial_scene, remap_robot, scene_sha

    from spec2mpc.baselines.vla_v2.dataset import approved_ids
    from spec2mpc.core import from_jsonable, to_jsonable
    from spec2mpc.executor.sft import write_jsonl

    m1, m2 = (json.loads((ROOT / f"data/v2/{k}/manifest.json").read_text()) for k in ("sft1", "sft2"))
    tr1 = {r["task_id"] for r in m1["rows"] if r["split"] == "train"}
    tr2 = {r["task_id"] for r in m2["rows"] if r["split"] == "train"}
    cs1, cs2 = {card_stem(t) for t in tr1}, {card_stem(t) for t in tr2}
    ids, lv = approved_ids(), latest_verdicts()
    prompts, meta, skipped = [], [], []
    fams = set(a.families.split(",")) if a.families else None
    for t in sorted(ids - tr1 - tr2):
        v, _ = lv[t]
        sp = v.get("split")
        if sp not in ("train", "val"):  # never open heldout_* / test_*
            continue
        rec = local_record(v.get("record"))
        if rec is None:
            skipped.append({"task_id": t, "why": "no record" if not v.get("record") else "record missing"})
            continue
        d = json.loads((CARDS / sp / f"{stem(t)}.json").read_text())
        pub = from_jsonable(d["public"])  # public part only
        if fams and pub.family not in fams:
            continue
        pub = dataclasses.replace(pub, robot=remap_robot(pub.robot))
        scene = initial_scene(pub, 0)
        r = json.loads(rec.read_text())
        rnd = rec.parent.name
        cfg = r.get("config") or {}
        bk = "cpu" if "--backend cpu" in json.dumps(r.get("pool_item", "")) or cfg.get("backend") == "cpu" else ""
        prompts.append({"task_id": pub.task_id, "family": pub.family, "source": d["source"], "goal": pub.goal,
                        "command": pub.command, "robot": to_jsonable(pub.robot), "scene": to_jsonable(scene),
                        "seed": 0, "scene_sha": scene_sha(scene)})
        meta.append({"task_id": t, "stem": stem(t), "family": pub.family, "goal": pub.goal, "split": sp,
                     "record": str(rec), "record_sha1": sha1(rec), "round": rnd, "code": code_of(rnd), "backend": bk,
                     "sibling_sft2": card_stem(t) in cs2, "sibling_sft1": card_stem(t) in cs1,
                     "oracle_stages": len(r["best_program_json"]["stages"])})
        print(pub.family, t, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(prompts, OUT / "val_prompts.jsonl")
    write_jsonl(meta, OUT / "val_meta.jsonl")
    ids_txt = "".join(m["task_id"] + "\n" for m in meta)
    fam = Counter(m["family"] for m in meta)
    man = {"n": len(meta), "approved_ids": len(ids), "ids_sha1": __import__("hashlib").sha1(ids_txt.encode()).hexdigest(),
           "excluded_train": {"sft1": len(tr1), "sft2": len(tr2)}, "counts": dict(sorted(fam.items())),
           "goals": dict(sorted(Counter(f"{m['family']}/{m['goal']}" for m in meta).items())),
           "sibling_sft2": dict(sorted(Counter(f"{m['family']}/{m['sibling_sft2']}" for m in meta).items())),
           "rounds": dict(sorted(Counter(f"{m['round']}/{m['code']}/{m['backend'] or 'mjx'}" for m in meta).items())),
           "skipped": skipped, "val_prompts_sha1": sha1(OUT / "val_prompts.jsonl")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "skipped"}, indent=1), len(skipped), "skipped")


def load_meta() -> dict[str, dict]:
    return {m["task_id"]: m for m in map(json.loads, (OUT / "val_meta.jsonl").read_text().splitlines())}


def cmd_recs(a: argparse.Namespace) -> None:
    # model programs -> pseudo-records <stem>.json (sft2 mkrec.py format); invalid outputs get none (counted as fail).
    # --kind oracle copies the oracle records themselves
    meta, d = load_meta(), H / f"chk_{a.kind}" / "rec"
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    if a.kind == "oracle":
        for m in meta.values():
            (d / f"{m['stem']}.json").write_bytes(Path(m["record"]).read_bytes())
            n += 1
    else:
        for l in open(a.programs):
            r = json.loads(l)
            if r.get("sample", 0) != a.sample or r["task_id"] not in meta or not r["valid"]:
                continue
            (d / f"{stem(r['task_id'])}.json").write_text(json.dumps({"task_id": r["task_id"], "family": r["family"],
                "best_program_json": r["program"], "best_score": {"source": a.kind}}))
            n += 1
    print(a.kind, n, "records")


def sh(cmd: str, timeout: int = 900) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "BoilerKey" not in l and not l.startswith("*") and l)


def cmd_queue(a: argparse.Namespace) -> None:
    meta, T = load_meta(), f"{L}/{TAG}/chk_{a.kind}"
    recd = H / f"chk_{a.kind}" / "rec"
    want = set(Path(a.stems).read_text().split()) if a.stems else None
    groups = defaultdict(list)
    for m in meta.values():
        if (want is None or m["stem"] in want) and (recd / f"{m['stem']}.json").exists():  # no record = invalid = fail
            groups[(m["family"], m["split"], m["backend"], m["code"])].append(m["stem"])
    print(sh(f"ssh scholar 'mkdir -p {T}/rec {T}/lists {T}/rows && cd {CHK_SRC} && cp {' '.join(CHK_FILES)} {T}/'"))
    print(sh(f"rsync -a {recd}/ scholar:{T}/rec/"))
    items = H / f"chk_{a.kind}" / "items"
    items.mkdir(parents=True, exist_ok=True)
    lists, n = [], 0
    for (fam, sp, bk, code), stems in sorted(groups.items()):
        cpu = fam in ("humanoid", "quadruped") or bk == "cpu"
        for i in range(0, len(stems), CHUNK):
            c = f"{fam}_{sp}_{bk or 'mjx'}_{code}_{i // CHUNK}"
            (items / f"{c}.txt").write_text("\n".join(stems[i:i + CHUNK]) + "\n")
            item = {"id": f"{TAG}chk_{a.kind}_{c}", "cmd": f"bash {T}/item.sh {c} {fam} {sp} {NSEEDS.get(fam, 3)}",
                    "cwd": f"{L}/{code}",
                    "env": {"PYTHONPATH": f"{L}/{code}", "SPEC2MPC_ROOT": f"{L}/{code}",
                            "LANGUAGESPEC_ASSETS": f"{L}/assets", "T46_DIR": T, "MUJOCO_GL": "egl",
                            "JAX_PLATFORMS": "cpu" if cpu else "cuda,cpu", "T52_BACKEND": "cpu" if cpu else bk},
                    "gpu": not cpu, "max_retries": 4, "priority": "high", "retries": 0, "interrupts": 0,
                    "submitted": time.time(), "history": []}
            (items / f"{c}.json").write_text(json.dumps(item, indent=1))
            lists.append(c)
            n += 1
    print(sh(f"rsync -a {items}/*.txt scholar:{T}/lists/ && ssh scholar 'mkdir -p {L}/pool/incoming_{TAG}' && "
             f"rsync -a {items}/*.json scholar:{L}/pool/incoming_{TAG}/"))
    mv = " && ".join(f"mv {L}/pool/incoming_{TAG}/{c}.json {L}/pool/pending/2-$(date +%Y%m%d%H%M%S)-{TAG}chk_{a.kind}_{c}.json"
                     for c in lists)
    print(sh(f"ssh scholar '{mv} && echo queued {n}'"))


def cmd_collect(a: argparse.Namespace) -> None:
    meta, d = load_meta(), H / f"chk_{a.kind}" / "rows"
    d.mkdir(parents=True, exist_ok=True)
    sh(f"rsync -a scholar:{L}/{TAG}/chk_{a.kind}/rows/ {d}/")
    rows = {}
    for f in sorted(d.glob("*.jsonl"), key=lambda q: q.stat().st_mtime):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                rows[r["stem"]] = r
    out = {m["task_id"]: {"pass": bool(rows.get(m["stem"], {}).get("pass")), "row": m["stem"] in rows,
                          "cls": rows.get(m["stem"], {}).get("cls"),
                          "failed_preds": sorted({p.split(":", 1)[-1] for s in rows.get(m["stem"], {}).get("seeds", [])
                                                  for p in s.get("failed_preds", [])})}
           for m in meta.values()}
    OUT.joinpath(f"check_{a.kind}.json").write_text(json.dumps(out, indent=0))
    fam = defaultdict(lambda: [0, 0, 0])
    for t, o in out.items():
        f = fam[meta[t]["family"]]
        f[0] += o["pass"]; f[1] += 1; f[2] += o["row"]
    print(a.kind, json.dumps({k: {"pass": v[0], "n": v[1], "rows": v[2]} for k, v in sorted(fam.items())}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="eval2")
    ap.add_argument("--chk-src", default="", help="release check dir on Scholar (default: cov1/chk, or nav/chk with --tag)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build"); s.add_argument("--families", default=""); s.set_defaults(fn=cmd_build)
    s = sub.add_parser("recs"); s.add_argument("--kind", required=True); s.add_argument("--programs", default="")
    s.add_argument("--sample", type=int, default=0); s.set_defaults(fn=cmd_recs)
    s = sub.add_parser("queue"); s.add_argument("--kind", required=True); s.add_argument("--stems", default="")
    s.set_defaults(fn=cmd_queue)
    s = sub.add_parser("collect"); s.add_argument("--kind", required=True); s.set_defaults(fn=cmd_collect)
    a = ap.parse_args()
    global OUT, H, TAG, CHK_SRC
    TAG = a.tag
    if TAG != "eval2":
        OUT, H, CHK_SRC = ROOT / "data" / "v2" / TAG, Path.home() / "languagespec-ops" / TAG, f"{L}/nav/chk"
    CHK_SRC = a.chk_src or CHK_SRC
    a.fn(a)


if __name__ == "__main__":
    main()

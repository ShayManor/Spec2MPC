"""Task 8 oracle runner: search programs for a set of cards, one JSON per task plus rollout shards.

  python scripts/v2/run_oracle.py run --round r0 --split train --families arm,mobile_base --shard 0/8 \
      --budget 64 --workers 32
  python scripts/v2/run_oracle.py merge --round r0     # rollouts/*.parquet -> rollouts.parquet
  python scripts/v2/run_oracle.py upload --round r0    # data/v2/oracle/<round> -> HF ShayManor/Spec2MPC v2/oracle/
  python scripts/v2/run_oracle.py figure --rounds r0,r0b   # per-family success -> data/previews/v2_oracle_r0.png
  python scripts/v2/run_oracle.py distinct --round r0  # Task 27: no two styles of one task keep the same program

Outputs under data/v2/oracle/<round>/ (task ids with "/" stored as "__"):
  <task_id>.json        best program, its score, the zero program's score, config, status
  rollouts/<task_id>.parquet   every tried program with its score (written before the task JSON)
  attempts/<task_id>    attempt count; a task that crashed max_attempts times is written with status "failed"
Resumable: tasks with a JSON are skipped. Every file is written to a temp name and renamed, so a killed worker
leaves no partial outputs; a card in progress is redone from scratch on restart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "v2" / "oracle"
CARDS = ROOT / "data" / "v2" / "cards"
SIM_SOURCES = ("robocasa", "metaworld", "robosuite")  # need their own simulator env
NO_UPLOAD_SOURCES = ("locomujoco", "scenarionet")  # non-commercial data: never to the public HF dataset
ROLL_COLS = ("task_id", "round", "i", "program", "success", "score", "status", "sim_s", "wall_s", "family",
             "goal", "split", "seed", "is_best", "error", "per_seed", "style")


def safe(task_id: str) -> str:
    return task_id.replace("/", "__")


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def select_cards(split: str, families: list[str] | None, limit: int | None, shard: tuple[int, int],
                 per_family: int | None, ids: list[str] | None) -> list:
    from spec2mpc.core import load_json
    from spec2mpc.oracle.search import UNSUPPORTED
    cards = [load_json(p) for p in sorted((CARDS / split).glob("*.json"))]
    cards = [c for c in cards if c.source not in SIM_SOURCES and c.public.family not in UNSUPPORTED]
    if families:
        cards = [c for c in cards if c.public.family in families]
    if ids is not None:  # an empty id file selects nothing
        keep = set(ids)
        cards = [c for c in cards if c.public.task_id in keep]
    if per_family:  # stratified: a hash order inside each family, then the first per_family of each
        by: dict[str, list] = {}
        for c in sorted(cards, key=lambda c: hashlib.sha1(c.public.task_id.encode()).hexdigest()):
            by.setdefault(c.public.family, []).append(c)
        cards = sorted((c for v in by.values() for c in v[:per_family]), key=lambda c: c.public.task_id)
    if limit:
        cards = cards[:limit]
    i, n = shard
    # cost-balanced shards: interleave by hash so every shard gets a mix of families
    cards = sorted(cards, key=lambda c: hashlib.sha1(c.public.task_id.encode()).hexdigest())
    return [c for k, c in enumerate(cards) if k % n == i]


def _write_rollouts(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([("task_id", pa.string()), ("round", pa.string()), ("i", pa.int64()),
                        ("program", pa.string()), ("success", pa.bool_()), ("score", pa.float64()),
                        ("status", pa.string()), ("sim_s", pa.float64()), ("wall_s", pa.float64()),
                        ("family", pa.string()), ("goal", pa.string()), ("split", pa.string()),
                        ("seed", pa.int64()), ("is_best", pa.bool_()), ("error", pa.string()),
                        ("per_seed", pa.string()), ("style", pa.float64())])
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(pa.Table.from_pylist([{k: r.get(k) for k in ROLL_COLS} for r in rows], schema=schema), tmp)
    os.replace(tmp, path)


def warm_programs(task_id: str, dirs: list[str]) -> list:
    # Task 19 warm start: earlier oracle programs of this card, then of its modifier siblings (same goal, robot,
    # scene and index; task id <goal>-<style>-<robot>-<scene>-s<k>)
    from spec2mpc.core import Program
    parts = task_id.split("-")
    if len(parts) < 5:
        return []
    goal, rest = parts[0], "-".join(parts[2:])
    out, seen = [], set()
    for d in dirs:
        own = Path(d) / f"{safe(task_id)}.json"
        for f in [own] + sorted(f for f in Path(d).glob(f"{goal}-*-{rest}.json") if f != own):
            try:
                r = json.loads(f.read_text())
                prog = Program.from_json(r["best_program_json"])
            except (OSError, KeyError, ValueError):
                continue
            if prog.to_text() not in seen:
                seen.add(prog.to_text())
                out.append(prog)
    return out


def warm_index_programs(card, index: str, k: int) -> list:
    # Task 47 warm start: successful programs of other cards with the same goal (index: JSONL of task_id, goal,
    # style, robot, approved, preds [[name, args]], program_json; scripts build it from train/val records). Order:
    # same style and robot, same style, same robot, the rest; approved first in each. Entity ids are mapped onto
    # this card by aligning the two cards' predicate args (a sibling's can_0 is this card's mug_0); a program
    # still naming an id this scene lacks fails search._valid and is dropped there
    from spec2mpc.core import Program, Stage, Term
    from spec2mpc.rubric.v2.predicates import normalize
    pub = card.public
    parts = pub.task_id.split("-")
    style = parts[1] if len(parts) >= 5 else None
    mine = [normalize(d)[:2] for d in card.test.predicates]
    rows = []
    for line in Path(index).read_text().splitlines():
        r = json.loads(line)
        if r["goal"] != pub.goal or r["task_id"] == pub.task_id:
            continue
        tier = 2 * (r["style"] != style) + (r["robot"] != pub.robot.name)
        rows.append((tier, not r.get("approved"), hashlib.sha1(r["task_id"].encode()).hexdigest(), r))
    out, seen = [], set()
    for *_, r in sorted(rows, key=lambda x: x[:3]):
        m: dict[str, str] = {}
        for (n0, a0), (n1, a1) in zip(r["preds"], mine):
            if n0 == n1 and len(a0) == len(a1):
                for x, y in zip(a0, a1):
                    m.setdefault(x, y)
        try:
            p = Program.from_json(r["program_json"])
        except (KeyError, ValueError):
            continue
        p = Program([Stage([Term(t.type, [m.get(a, a) for a in t.args], dict(t.params)) for t in st.terms],
                           Term(st.until.type, [m.get(a, a) for a in st.until.args], dict(st.until.params)))
                     for st in p.stages])
        if p.to_text() not in seen:
            seen.add(p.to_text())
            out.append(p)
        if len(out) >= k:
            break
    return out


def run_card(card, args, out: Path, search_fn=None) -> dict:
    from spec2mpc.oracle.search import search
    search_fn = search_fn or search
    pub = card.public
    t0 = time.perf_counter()
    coarse = None if args.plan_coarse < 0 else bool(args.plan_coarse)
    warm = warm_programs(pub.task_id, args.warm) if args.warm else []
    if getattr(args, "warm_index", ""):
        warm += [p for p in warm_index_programs(card, args.warm_index, args.warm_k)
                 if p.to_text() not in {q.to_text() for q in warm}]
    t47 = {k: v for k, v in (("gate_seeds", getattr(args, "gate_seeds", False)),
                             ("shape", getattr(args, "shape", False)),
                             ("xy_std_m", getattr(args, "xy_std_m", 0.0) or None),
                             ("max_wall_s", getattr(args, "max_wall_s", 0.0) or None),
                             ("release_clr_m", getattr(args, "release_clr_m", 0.0) or None)) if v}
    if getattr(args, "search_seed", -1) >= 0:  # Task 52
        t47["search_seed"] = args.search_seed
    if getattr(args, "style_gate", False):  # Task 54
        t47["style_gate"] = True
    if getattr(args, "release_check", False):  # C1
        t47["release_check"] = True
    res = search_fn(card, args.budget, args.seed, args.workers, plan_coarse=coarse, drafts=warm or None,
                    plan_hz=args.plan_hz, plan_dt=args.plan_dt if args.plan_dt != 0 else None, backend=args.backend,
                    nthread=args.nthread or None, stall_s=args.stall_s, stop_score=args.stop_score,
                    max_s=args.max_s or None, n_seeds=args.n_seeds or None, patience=args.patience or None,
                    log=(lambda s: print(time.strftime("%T"), s, flush=True)) if args.verbose else None,
                    cache=str(out / "attempts" / f"{safe(pub.task_id)}.cache.jsonl"), **t47)
    best_text = res.best.to_text()
    rows = []
    for i, (p, s) in enumerate(res.tried):
        rows.append({"task_id": pub.task_id, "round": args.round, "i": i, "program": p.to_text(),
                     "success": bool(s.get("success")), "score": float(s.get("score", 0.0)),
                     "status": s.get("status", ""), "sim_s": float(s.get("sim_s", 0.0)),
                     "wall_s": float(s.get("wall_s", 0.0)), "family": pub.family, "goal": pub.goal or "",
                     "split": card.split, "seed": args.seed, "is_best": p.to_text() == best_text,
                     "error": s.get("error"), "per_seed": json.dumps(s["per_seed"]) if "per_seed" in s else None,
                     "style": s.get("style")})
    (out / "rollouts").mkdir(exist_ok=True)
    _write_rollouts(out / "rollouts" / f"{safe(pub.task_id)}.parquet", rows)
    rec = {"task_id": pub.task_id, "family": pub.family, "goal": pub.goal, "split": card.split,
           "source": card.source, "robot": pub.robot.name, "status": "ok", "best_program": best_text,
           "best_program_json": res.best.to_json(), "best_score": _small(res.best_score),
           "zero_score": _small(res.zero_score or {}), "n_tried": len(res.tried),
           "n_success": sum(bool(s.get("success")) for _, s in res.tried), "n_warm": len(warm),
           "wall_s": time.perf_counter() - t0,
           "sim_s": sum(float(s.get("sim_s", 0.0)) for _, s in res.tried),
           "config": {k: getattr(args, k) for k in ("budget", "workers", "seed", "plan_coarse", "plan_hz", "plan_dt",
                                                   "backend", "nthread", "stall_s", "stop_score", "max_s",
                                                   "n_seeds", "patience")}, **({"t47": t47} if t47 else {}),
           "host": os.uname().nodename, "pool_item": os.environ.get("LS_POOL_ITEM")}
    _atomic(out / f"{safe(pub.task_id)}.json", json.dumps(rec, indent=1))
    return rec


def _small(s: dict) -> dict:
    return {k: v for k, v in s.items() if k in ("success", "score", "status", "sim_s", "wall_s", "per_predicate",
                                                "error", "n_success", "n_seeds", "fallback", "per_seed",
                                                "eval_replay", "search_success", "obstacle_contacts", "style")}


def cmd_run(args, search_fn=None) -> int:
    out = Path(args.out) / args.round
    (out / "attempts").mkdir(parents=True, exist_ok=True)
    fams = args.families.split(",") if args.families else None
    i, n = (int(x) for x in args.shard.split("/"))
    ids = Path(args.ids).read_text().split() if args.ids else None
    cards = select_cards(args.split, fams, args.limit, (i, n), args.per_family, ids)
    if args.sources:
        cards = [c for c in cards if c.source in args.sources.split(",")]
    cur = {"att": None}

    def on_term(*_):  # walltime or pool stop: the interrupted attempt does not count against the task
        a = cur["att"]
        if a is not None and a.exists():
            k = int(a.read_text() or "1")
            _atomic(a, str(max(0, k - 1)))
        os._exit(143)
    signal.signal(signal.SIGTERM, on_term)
    todo = [c for c in cards if not (out / f"{safe(c.public.task_id)}.json").exists()]
    print(f"{time.strftime('%F %T')} oracle {args.round} shard {args.shard}: {len(cards)} cards, {len(todo)} to do",
          flush=True)
    for c in todo:
        tid = safe(c.public.task_id)
        if (out / f"{tid}.json").exists():  # another worker finished it meanwhile
            continue
        att = out / "attempts" / tid
        k = int(att.read_text() or "0") if att.exists() else 0
        if k >= args.max_attempts:
            _atomic(out / f"{tid}.json", json.dumps({"task_id": c.public.task_id, "family": c.public.family,
                                                     "goal": c.public.goal, "split": c.split, "status": "failed",
                                                     "attempts": k}, indent=1))
            continue
        _atomic(att, str(k + 1))
        cur["att"] = att
        try:
            rec = run_card(c, args, out, search_fn)
            print(f"{time.strftime('%F %T')} {c.public.task_id} best success={rec['best_score'].get('success')} "
                  f"score={rec['best_score'].get('score', 0):.3f} zero={rec['zero_score'].get('score', 0):.3f} "
                  f"tried={rec['n_tried']} wall={rec['wall_s']:.0f}s", flush=True)
        except NotImplementedError as e:
            _atomic(out / f"{tid}.json", json.dumps({"task_id": c.public.task_id, "status": "unsupported",
                                                     "reason": str(e)}, indent=1))
        except Exception as e:  # noqa: BLE001 (e.g. missing source assets): this attempt counts, the shard goes on
            print(f"{time.strftime('%F %T')} {c.public.task_id} ERROR {e!r}"[:500], flush=True)
        cur["att"] = None
    return 0


def cmd_merge(args) -> int:
    import pyarrow.parquet as pq
    import pyarrow as pa
    out = Path(args.out) / args.round
    parts = sorted((out / "rollouts").glob("*.parquet"))
    if not parts:
        print("no shards")
        return 1
    t = pa.concat_tables([pq.read_table(p) for p in parts], promote_options="default")  # older shards lack style
    tmp = out / ".rollouts.parquet.tmp"
    pq.write_table(t, tmp)
    os.replace(tmp, out / "rollouts.parquet")
    print(f"merged {len(parts)} shards, {t.num_rows} rows")
    return 0


def cmd_distinct(args) -> int:
    # Task 27: the styles of one generated task (<goal>-<style>-<robot>-<scene>-s<k>) must not share a program.
    # Each style ranks its best program, then its other candidates that succeeded on every seed by style value
    # (rollouts/*.parquet); style.distinct assigns the programs. A style moved to another program keeps the old one
    # under "distinct" (that program has not had the B=1 eval replay); a style left with none gets duplicate_of and
    # is dropped from SFT (executor.sft.oracle_to_sft)
    import pyarrow.parquet as pq
    from spec2mpc.core import Program
    from spec2mpc.oracle import style
    out = Path(args.out) / args.round
    groups: dict[tuple, dict] = {}
    for p in sorted(out.glob("*.json")):
        rec = json.loads(p.read_text())
        parts = rec.get("task_id", "").split("-")
        if rec.get("status") == "ok" and rec.get("family") in style.STYLE_FAMILIES and len(parts) >= 5 \
                and parts[1] in style.STYLES:
            groups.setdefault((parts[0], *parts[2:]), {})[parts[1]] = (p, rec)
    moved = dup = 0
    for recs in groups.values():
        ranked = {}
        for st, (p, rec) in recs.items():
            orig = json.dumps(rec, sort_keys=True)
            rec.pop("duplicate_of", None)  # a re-run starts from the search's own pick
            if "distinct" in rec:
                d = rec.pop("distinct")
                rec["best_program"], rec["best_program_json"], rec["best_score"] = \
                    d["replaced"], d["replaced_json"], d["replaced_score"]
            recs[st] = (p, rec, orig)
            if not rec["best_score"].get("success"):  # a failed style keeps no program and takes none
                ranked[st] = []
                continue
            # the candidates above the kept best failed the B=1 eval replay (search._eval_replay): never a fallback
            bad = {e["program"] for e in rec["best_score"].get("eval_replay", []) if not e["ok"] and "program" in e}
            rows = pq.read_table(out / "rollouts" / f"{p.stem}.parquet").to_pylist()
            ok = sorted((r for r in rows if r["success"] and r.get("style") is not None), key=lambda r: -r["style"])
            ranked[st] = [rec["best_program"]]
            for r in ok:
                if r["program"] not in ranked[st] and r["program"] not in bad:
                    ranked[st].append(r["program"])
            recs[st] += ({r["program"]: r for r in reversed(ok)},)
        pick = style.distinct(ranked)  # a lone style keeps its own pick; restored flags are still written
        for st, prog in pick.items():
            p, rec, orig = recs[st][:3]
            if ranked[st] and prog is None:
                rec["duplicate_of"] = sorted(s for s in pick if s != st and pick[s] == ranked[st][0])[0]
                dup += 1
            elif prog is not None and prog != rec["best_program"]:
                r = recs[st][3][prog]
                rec["distinct"] = {"replaced": rec["best_program"], "replaced_json": rec["best_program_json"],
                                   "replaced_score": rec["best_score"], "eval_replay": False}
                rec["best_program"], rec["best_program_json"] = prog, Program.from_text(prog).to_json()
                # the search's own 3-seed result for this program; it has not had the B=1 eval replay
                ps = json.loads(r["per_seed"]) if r.get("per_seed") else None
                rec["best_score"] = {"success": True, "score": r["score"], "style": r["style"], "per_seed": ps}
                moved += 1
            if json.dumps(rec, sort_keys=True) != orig:
                _atomic(p, json.dumps(rec, indent=1))
    print(f"{len(groups)} tasks, {moved} styles moved to a distinct program, {dup} duplicates excluded")
    return 0


def cmd_upload(args) -> int:
    # the HF dataset is public: tasks from licence-restricted sources (NO_UPLOAD_SOURCES) stay local
    from huggingface_hub import HfApi
    out = Path(args.out) / args.round
    keep = []
    for p in sorted(out.glob("*.json")):
        rec = json.loads(p.read_text())
        if rec.get("source") in NO_UPLOAD_SOURCES or rec.get("task_id", "").split("/", 1)[0] in NO_UPLOAD_SOURCES:
            continue
        keep += [p.name, f"rollouts/{p.stem}.parquet"]
    HfApi().upload_folder(repo_id="ShayManor/Spec2MPC", repo_type="dataset", folder_path=str(out),
                          path_in_repo=f"v2/oracle/{args.round}", allow_patterns=keep,
                          delete_patterns=["*.json", "rollouts/*.parquet"],  # results redone or set aside locally
                          commit_message=f"oracle {args.round}: {len(keep) // 2} tasks")
    print("uploaded", len(keep) // 2, "tasks from", out)
    return 0


def cmd_figure(args) -> int:
    # per-family oracle and zero-program success over the finished tasks of the given rounds
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows: dict = {}
    dirs = [(Path(args.out) / rnd, "") for rnd in args.rounds.split(",")]
    dirs += [(Path(e.split("=", 1)[0]), " " + e.split("=", 1)[1]) for e in args.extra]  # DIR=LABEL, e.g. a before run
    for d, label in dirs:
        for p in sorted(d.glob("*.json")):
            r = json.loads(p.read_text())
            if r.get("status") != "ok":
                continue
            x = rows.setdefault(r["family"] + label, [0, 0, 0])
            x[0] += 1
            x[1] += bool(r["best_score"].get("success"))
            x[2] += bool(r["zero_score"].get("success"))
    fams = sorted(rows)
    fig, ax = plt.subplots(figsize=(1.4 * max(len(fams), 2) + 1.5, 2.8))
    xs = range(len(fams))
    ax.bar([i - 0.2 for i in xs], [rows[f][1] / rows[f][0] for f in fams], 0.4, color="#2a7fb8", label="oracle")
    ax.bar([i + 0.2 for i in xs], [rows[f][2] / rows[f][0] for f in fams], 0.4, color="#bbbbbb", label="zero program")
    names = [f.replace(" ", "\n") + f"\n{rows[f][1]}/{rows[f][0]}" for f in fams]  # label: family, run, n solved
    ax.set_xticks(list(xs), names, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("cards solved", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    Path(args.png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.png, dpi=150)
    print(args.png, rows)
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="op", required=True)
    r = sub.add_parser("run")
    r.add_argument("--round", default="r0")
    r.add_argument("--out", default=str(OUT))
    r.add_argument("--split", default="train")
    r.add_argument("--families", default="")
    r.add_argument("--sources", default="", help="comma list of card sources to keep (default: all runnable)")
    r.add_argument("--ids", default="", help="file of task ids to restrict to")
    r.add_argument("--per-family", type=int, default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--budget", type=int, default=64)
    r.add_argument("--workers", type=int, default=32)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--plan-coarse", type=int, default=-1, help="1/0; -1: the family default (search.PLAN)")
    r.add_argument("--plan-dt", type=float, default=-1.0,
                   help="plan rollout timestep, s; 0: the control period (or plant step); -1: the family default")
    r.add_argument("--backend", choices=("cpu", "mjx"), default="mjx")
    r.add_argument("--nthread", type=int, default=0, help="cpu backend rollout threads (0: all cores)")
    r.add_argument("--plan-hz", type=float, default=50.0, help="planning rate; 0 plans every control step")
    r.add_argument("--stall-s", type=float, default=1.0)
    r.add_argument("--stop-score", type=float, default=None, help="default 0.9 (off for search.EVAL_FAMILIES)")
    r.add_argument("--max-s", type=float, default=0.0, help="cap on each episode's sim time, s (0: the card horizon)")
    r.add_argument("--n-seeds", type=int, default=0, help="evaluation seeds per candidate (0: search.N_SEEDS for "
                                                         "search.EVAL_FAMILIES, else 1)")
    r.add_argument("--patience", type=int, default=0, help="candidates without a gain before stopping (0: workers)")
    r.add_argument("--warm", action="append", default=[], help="oracle record dir to warm-start from (repeatable)")
    r.add_argument("--warm-index", default="", help="Task 47: JSONL of successful programs (warm_index_programs)")
    r.add_argument("--warm-k", type=int, default=6, help="programs taken from --warm-index")
    r.add_argument("--gate-seeds", action="store_true", help="Task 47: other seeds only after the first passes")
    r.add_argument("--shape", action="store_true", help="Task 47: rank failed candidates by shaping.progress")
    r.add_argument("--xy-std-m", type=float, default=0.0, help="Task 47: CEM std of x/y offsets, m (0: default)")
    r.add_argument("--max-wall-s", type=float, default=0.0, help="Task 47: no new candidate after this wall time, s")
    r.add_argument("--release-clr-m", type=float, default=0.0,
                   help="Task 47: an episode succeeds only with 0 contacts and min clearance >= this, m (0: off)")
    r.add_argument("--search-seed", type=int, default=-1,
                   help="Task 52: seed of the candidate stream only (-1: --seed); episodes keep --seed, --seed+1, ...")
    r.add_argument("--release-check", action="store_true",
                   help="C1: a rubric pass counts only if it also passes the release check's arm contact/clearance rule")
    r.add_argument("--style-gate", action="store_true",
                   help="Task 54: a rubric pass that moves against the command's style is unsolved (style.gate)")
    r.add_argument("--max-attempts", type=int, default=3)
    r.add_argument("--verbose", action="store_true")
    for name in ("merge", "upload", "distinct"):
        s = sub.add_parser(name)
        s.add_argument("--round", default="r0")
        s.add_argument("--out", default=str(OUT))
    f = sub.add_parser("figure")
    f.add_argument("--rounds", default="r0,r0b")
    f.add_argument("--out", default=str(OUT))
    f.add_argument("--png", default=str(ROOT / "data" / "previews" / "v2_oracle_r0.png"))
    f.add_argument("--extra", action="append", default=[], help="DIR=LABEL: also plot these records, e.g. a before run")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return {"run": cmd_run, "merge": cmd_merge, "upload": cmd_upload, "figure": cmd_figure,
            "distinct": cmd_distinct}[args.op](args)


if __name__ == "__main__":
    sys.exit(main())

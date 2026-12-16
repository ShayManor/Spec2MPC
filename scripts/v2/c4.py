"""C4: SFT3 pass rate on a fixed subset of the 924 SFT3 heldout tasks vs. test-time budget N (sampled programs per task).

  python scripts/v2/c4.py subset                       # fixed stratified subset -> data/v2/c4/subset*.{json,txt,jsonl}
  (generation: scripts/v2/sft2_gen_modal.py::generate unchanged, greedy and --temperature 0.7 --n-rep 16)
  python scripts/v2/c4.py mk --greedy G.jsonl --samples S.jsonl   # unique programs -> slot workdirs + queue (ideas10)
  python scripts/v2/c4.py selfscore --work DIR         # on ideas10: rubric-free selector features from seed-0 traces
  python scripts/v2/c4.py results                      # outcomes + selection -> data/v2/c4/results.json
  python scripts/v2/c4.py fig                          # data/previews/v2_c4/scaling.png

Rule: ~/languagespec-ops/c4/rule.txt. Outcomes come from the stored SFT3 eval protocol (sft4run/D harness: code
snapshots, chk_eval2 for arm, chk_eval3 for the rest, seeds 0..2, rover2d 0..5). The selectors read only the program
and the seed-0 trace arrays (entity poses, clearance, base height); never a rubric, card test part or check row.
Only train/val cards are touched, by the check harness; heldout_* and test_* are never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "v2" / "c4"
OPS = Path.home() / "languagespec-ops"
META = OPS / "sft4run" / "D" / "meta.jsonl"  # the 924 tasks of the stored SFT3 eval: eval, code, backend, split
ALLOC = {"arm": 60, "humanoid": 30, "quadruped": 20, "rover2d": 15, "kart": 15, "mobile_base": 10}
MIN_GOAL = 3
SZ = {"arm": 6, "humanoid": 1, "quadruped": 2, "kart": 3, "mobile_base": 3, "rover2d": 2}  # stems per check item
NS = (1, 2, 4, 8, 16)
N_SUB, SEED = 200, 0
ARM_LIKE = ("arm", "mobile_manipulator")


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def canon(prog: dict) -> str:
    return json.dumps(prog, sort_keys=True, separators=(",", ":"))


def phash(prog: dict) -> str:
    return hashlib.sha1(canon(prog).encode()).hexdigest()[:12]


def card_stem(t: str) -> str:
    import re
    return t.rsplit("/", 1)[0] if "/" in t else re.sub(r"-s\d+$", "", t)


def stored_outcome() -> dict[str, bool]:
    meta = {m["task_id"]: m for m in jl(META)}
    ck = {e: json.loads((ROOT / f"data/v2/{e}/check_sft3.json").read_text()) for e in ("eval2", "eval3")}
    return {t: bool(ck[m["ev"]][t]["pass"]) for t, m in meta.items()}


# ---------------- subset ----------------

def largest_remainder(n: int, sizes: dict[str, int], floor: int) -> dict[str, int]:
    got = {g: min(s, floor) for g, s in sizes.items()}
    rest, tot = n - sum(got.values()), sum(sizes.values())
    q = {g: rest * s / tot for g, s in sizes.items()}
    for g in sizes:
        got[g] += min(int(q[g]), sizes[g] - got[g])
    for g in sorted(sizes, key=lambda g: (-(q[g] - int(q[g])), g)):
        if sum(got.values()) >= n:
            break
        if got[g] < sizes[g]:
            got[g] += 1
    return got


def cmd_subset(a: argparse.Namespace) -> None:
    meta = jl(META)
    assert len(meta) == 924
    by = defaultdict(lambda: defaultdict(list))
    for m in meta:
        by[m["family"]][m["goal"]].append(m["task_id"])
    ids = []
    for f, n in ALLOC.items():
        sizes = {g: len(v) for g, v in sorted(by[f].items())}
        k = largest_remainder(n, sizes, MIN_GOAL)
        for g, kg in k.items():
            pool = sorted(by[f][g])
            random.Random(f"c4-{f}-{g}").shuffle(pool)
            seen, pick = set(), []
            for t in pool:  # one task per card stem first, siblings only if the stems run out
                if card_stem(t) not in seen and len(pick) < kg:
                    pick.append(t); seen.add(card_stem(t))
            pick += [t for t in pool if t not in pick][:kg - len(pick)]
            ids += sorted(pick)
    st = stored_outcome()
    mm = {m["task_id"]: m for m in meta}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "subset_ids.txt").write_text("".join(t + "\n" for t in ids))
    pr = {r["task_id"]: r for r in jl(ROOT / "data/v2/sft3/heldout_prompts.jsonl")}
    (OUT / "subset_prompts.jsonl").write_text("".join(json.dumps(pr[t]) + "\n" for t in ids))
    fam_all = Counter(m["family"] for m in meta)
    info = {"n": len(ids), "alloc": ALLOC, "min_per_goal": MIN_GOAL,
            "counts": {f: dict(sorted(Counter(mm[t]["goal"] for t in ids if mm[t]["family"] == f).items())) for f in ALLOC},
            "family_weights_924": {f: fam_all[f] / 924 for f in ALLOC},
            "sft3_stored_pass": {f: [sum(st[t] for t in ids if mm[t]["family"] == f), sum(mm[t]["family"] == f for t in ids)]
                                 for f in ALLOC},
            "ids_sha1": hashlib.sha1((OUT / "subset_ids.txt").read_bytes()).hexdigest(),
            "tasks": [{"task_id": t, "family": mm[t]["family"], "goal": mm[t]["goal"], "ev": mm[t]["ev"],
                       "sft3_stored_pass": st[t]} for t in ids]}
    (OUT / "subset.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "tasks"}, indent=1))


# ---------------- slot workdirs for the check harness ----------------

def cmd_mk(a: argparse.Namespace) -> None:
    """Every distinct valid program of a task (greedy and samples) gets a slot u; slot u of every task is one workdir
    W/u<u> in the sft4run/D layout (eval2|eval3/{rec,lists}), so each record keeps the card stem as its name."""
    meta = {m["task_id"]: m for m in jl(META)}
    ids = (OUT / "subset_ids.txt").read_text().split()
    rows = [dict(r, kind="greedy") for r in jl(a.greedy)] + [dict(r, kind="sample") for r in jl(a.samples)]
    work = Path(a.work)
    slots: dict[str, dict[str, int]] = defaultdict(dict)  # task -> hash -> slot
    progs = []
    for r in rows:
        t = r["task_id"]
        if t not in ids:
            continue
        h = phash(r["program"]) if r["valid"] and r["program"] else None
        if h is not None and h not in slots[t]:
            slots[t][h] = len(slots[t])
            m = meta[t]
            d = work / f"u{slots[t][h]}" / m["ev"] / "rec"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{m['stem']}.json").write_text(json.dumps({"task_id": t, "family": m["family"],
                                                             "best_program_json": r["program"], "best_score": 0.0}))
        progs.append({"task_id": t, "kind": r["kind"], "sample": r.get("sample", 0), "valid": h is not None,
                      "hash": h, "slot": slots[t].get(h) if h else None})
    q = []
    for u in range(max(len(v) for v in slots.values())):
        grp = defaultdict(list)
        for t in ids:
            if u < len(slots[t]):
                m = meta[t]
                grp[(m["ev"], m["family"], m["split"], m["backend"] or "gpu", m["code"])].append(m["stem"])
        for (ev, f, sp, be, co), st in sorted(grp.items()):
            (work / f"u{u}" / ev / "lists").mkdir(parents=True, exist_ok=True)
            for i in range(0, len(st), SZ[f]):
                c = f"{f}_{sp}_{be}_{co}_{i // SZ[f]}"
                (work / f"u{u}" / ev / "lists" / f"{c}.txt").write_text("\n".join(st[i:i + SZ[f]]) + "\n")
                q.append((0 if f in ("humanoid", "quadruped") else 1, f"u{u} {c} {f} {sp} {6 if f == 'rover2d' else 3} {co} {be} {ev}"))
    # CPU (legged) and GPU items interleaved so both resources stay busy
    cpu, gpu = [l for k, l in q if k == 0], [l for k, l in q if k == 1]
    (work / "queue_cpu.txt").write_text("".join(l + "\n" for l in cpu))
    (work / "queue_gpu.txt").write_text("".join(l + "\n" for l in gpu))
    (work / "progs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in progs))
    n_u = sum(len(v) for v in slots.values())
    print(json.dumps({"rows": len(progs), "distinct_programs": n_u, "slots": max(len(v) for v in slots.values()),
                      "items_cpu": len(cpu), "items_gpu": len(gpu),
                      "distinct_by_family": dict(Counter(meta[t]["family"] for t, v in slots.items() for _ in v))}))


# ---------------- rubric-free selector features (seed-0 trace) ----------------

def _path_len(pts):
    import numpy as np
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _arc(pts, p):
    # arc length of the nearest polyline point to p (xy) and its distance
    import numpy as np
    seg = np.diff(pts, axis=0); ln = np.linalg.norm(seg, axis=1); s0 = np.r_[0.0, np.cumsum(ln)[:-1]]
    u = np.clip(np.sum((p - pts[:-1]) * seg, axis=1) / np.maximum(ln * ln, 1e-12), 0, 1)
    q = pts[:-1] + u[:, None] * seg
    d = np.linalg.norm(q - p, axis=1); j = int(np.argmin(d))
    return float(s0[j] + u[j] * ln[j]), float(d[j])


def selfscore(prog: dict, z, family: str, scene_points: dict) -> dict:
    """Score in [0, 1] of how well the seed-0 rollout satisfies the program's own terms and UNTIL conditions.
    c_stage: share of stages whose UNTIL fired within the rollout (stage timeline rebuilt from the trace);
    c_pose: mean exp(-err/s) of pose_to targets (offsets included, pose_to(f, f) relative to stage entry) at the end of
    each completed stage, s = 0.02 m for arms, 0.25 m otherwise; c_clear: clearance terms, min clearance in the stage
    over margin_m (clipped to [0, 1]); c_balance: balance terms, base height stays above half its start height.
    score = mean of the components present. No rubric or card field is read."""
    import numpy as np
    t = np.asarray(z["t_s"], float)
    K = len(t)
    P = {k.split("/", 1)[1]: np.asarray(z[k], float)[:, :3] for k in z.files if k.startswith("entity_pose/")}
    mc = np.asarray(z["min_clearance_m"], float) if "min_clearance_m" in z.files else None
    bh = np.asarray(z["robot_base_height"], float) if "robot_base_height" in z.files else None
    s_pose = 0.02 if family in ARM_LIKE else 0.25
    stages = prog["stages"]
    k0, done, cp, cc, cb = 0, 0, [], [], []
    prog_state: dict = {}
    for st in stages:
        u, p = st["until"], st["until"].get("params", {})
        args = u.get("args", [])
        kend = None
        for k in range(k0 + 1, K):
            ty = u["type"]
            if ty == "timeout":
                ok = t[k] - t[k0] >= p.get("t_s", 0.0) - 1e-9
            elif ty == "gripper_closed":
                ok = t[k] - t[k0] >= 0.3
            elif ty in ("dist_below", "at_pose", "contact"):
                if args[0] not in P or args[1] not in P:
                    break
                d = float(np.linalg.norm(P[args[0]][k] - P[args[1]][k]))
                ok = d < {"dist_below": p.get("d", 0.0), "at_pose": p.get("tol_m", 0.02), "contact": 0.05}[ty]
            elif ty == "path_progress":
                pts = scene_points.get(args[1]) if len(args) > 1 else None
                if pts is None or args[0] not in P:
                    break
                key = tuple(args)
                s, dd = _arc(pts, P[args[0]][k][:2])
                if dd <= p.get("tol_m", 1.0):
                    prog_state[key] = max(prog_state.get(key, 0.0), s)
                ok = prog_state.get(key, 0.0) >= p.get("s_frac", 1.0) * _path_len(pts) - 1e-9
            else:
                break
            if ok:
                kend = k
                break
        ke = kend if kend is not None else K - 1
        for term in st["terms"]:
            ty, ta, tp = term["type"], term.get("args", []), term.get("params", {})
            if ty == "clearance" and mc is not None and ke > k0:
                m = float(np.min(mc[k0:ke + 1])); mg = tp.get("margin_m", 0.0)
                cc.append(float(np.clip(m / mg, 0, 1)) if mg > 0 else float(m >= 0))
            elif ty == "balance" and bh is not None and ke > k0:
                cb.append(float(np.min(bh[k0:ke + 1]) >= 0.5 * bh[0]))
            elif ty == "pose_to" and kend is not None and len(ta) == 2 and ta[0] in P and ta[1] in P:
                off = np.array([tp.get("x_offset_m", 0.0), tp.get("y_offset_m", 0.0), tp.get("z_offset_m", 0.0)])
                tgt = (P[ta[1]][k0] if ta[0] == ta[1] else P[ta[1]][kend]) + off
                cp.append(float(np.exp(-np.linalg.norm(P[ta[0]][kend] - tgt) / s_pose)))
        if kend is None:
            break
        done += 1
        k0 = kend
    comp = {"c_stage": done / max(len(stages), 1)}
    for n, v in (("c_pose", cp), ("c_clear", cc), ("c_balance", cb)):
        if v:
            comp[n] = float(np.mean(v))
    return {**comp, "score": float(np.mean(list(comp.values())))}


def cmd_selfscore(a: argparse.Namespace) -> None:
    import numpy as np
    meta = {m["task_id"]: m for m in jl(META)}
    work = Path(a.work)
    pr = {r["task_id"]: r for r in jl(Path(a.prompts))}
    out = []
    for p in jl(work / "progs.jsonl"):
        if p["slot"] is None or any(o["task_id"] == p["task_id"] and o["slot"] == p["slot"] for o in out):
            continue
        m = meta[p["task_id"]]
        u = work / f"u{p['slot']}" / m["ev"]
        npz = next((f for d in sorted((u / "rep").glob("*")) for f in (d / f"{m['stem']}_s0.npz", d / f"{m['stem']}__s0.npz")
                    if f.exists()), None)
        rec = json.loads((u / "rec" / f"{m['stem']}.json").read_text())
        row = {"task_id": p["task_id"], "slot": p["slot"], "hash": p["hash"]}
        if npz is None:
            row.update(score=None, why="no seed-0 trace")
        else:
            try:
                ents = pr[p["task_id"]]["scene"].get("entities", [])
                def arr(v):
                    return np.asarray(v["__ndarray__"], float).reshape(v["shape"]) if isinstance(v, dict) else np.asarray(v, float)
                pts = {e["id"]: arr(e["points"])[:, :2] for e in ents
                       if isinstance(e, dict) and e.get("points") is not None and len(arr(e["points"])) >= 2}
                row.update(selfscore(rec["best_program_json"], np.load(npz, allow_pickle=False), m["family"], pts))
            except Exception as e:  # noqa: BLE001 - a trace the selector cannot read ranks below every scored one
                row.update(score=None, why=f"{type(e).__name__}: {e}")
        out.append(row)
    (work / "selfscore.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(len(out), "scored", sum(r["score"] is not None for r in out))


# ---------------- outcomes, selection, curves ----------------

def load_outcomes(work: Path, rows: str = "rows") -> dict[tuple[str, int], bool | None]:
    meta = {m["task_id"]: m for m in jl(META)}
    by_stem = {(m["stem"], m["ev"]): t for t, m in meta.items()}
    oc = {}
    for f in work.glob(f"u*/eval*/{rows}/*.jsonl"):
        u, ev = int(f.parts[-4][1:]), f.parts[-3]
        for r in jl(f):
            oc[(by_stem[(r["stem"], ev)], u)] = bool(r["pass"])
    return oc


def select(cands: list[dict], how: str, rng=None) -> dict | None:
    """cands: the first N rows of one task (sample order). Rubric-free; invalid programs are never chosen unless all are."""
    val = [c for c in cands if c["valid"]]
    if not val:
        return None
    cnt = Counter(c["hash"] for c in val)
    if how == "majority":
        return max(val, key=lambda c: (cnt[c["hash"]], -c["sample"]))
    if how == "own_terms":
        return max(val, key=lambda c: (c["self"] if c["self"] is not None else -1.0, cnt[c["hash"]], -c["sample"]))
    raise ValueError(how)


def cmd_results(a: argparse.Namespace) -> None:
    import numpy as np
    work = Path(a.work)
    sub = json.loads((OUT / "subset.json").read_text())
    fam = {x["task_id"]: x["family"] for x in sub["tasks"]}
    stored = {x["task_id"]: x["sft3_stored_pass"] for x in sub["tasks"]}
    oc = load_outcomes(work)
    ss = {(r["task_id"], r["slot"]): r.get("score") for r in jl(work / "selfscore.jsonl")}
    progs = jl(work / "progs.jsonl")
    for p in progs:
        p["pass"] = bool(oc.get((p["task_id"], p["slot"]))) if p["valid"] else False
        p["ran"] = (not p["valid"]) or (p["task_id"], p["slot"]) in oc
        p["self"] = ss.get((p["task_id"], p["slot"])) if p["valid"] else None
    ids = [x["task_id"] for x in sub["tasks"]]
    S = {t: sorted([p for p in progs if p["task_id"] == t and p["kind"] == "sample"], key=lambda p: p["sample"]) for t in ids}
    G = {t: next(p for p in progs if p["task_id"] == t and p["kind"] == "greedy") for t in ids}
    missing = sorted({p["task_id"] for p in progs if not p["ran"]})
    rng = np.random.default_rng(SEED)
    nmax = min(len(v) for v in S.values())
    subsets = {N: [np.arange(N)] if N == nmax else [np.sort(rng.choice(nmax, N, replace=False)) for _ in range(N_SUB)]
               for N in NS if N <= nmax}
    per = {}  # task -> curve -> N -> expected pass
    for t in ids:
        s = S[t][:nmax]
        c = {"own_terms": {}, "majority": {}, "oracle_pass_at_N": {}, "mean_single_sample": {}}
        for N, subs in subsets.items():
            v = {k: [] for k in c}
            for ix in subs:
                cand = [s[i] for i in ix]
                for how in ("own_terms", "majority"):
                    ch = select(cand, how)
                    v[how].append(bool(ch and ch["pass"]))
                v["oracle_pass_at_N"].append(any(x["pass"] for x in cand))
                v["mean_single_sample"].append(np.mean([x["pass"] for x in cand]))
            for k in c:
                c[k][N] = float(np.mean(v[k]))
        per[t] = c
    w = sub["family_weights_924"]
    fams = list(ALLOC)

    def agg(vals: dict[str, float]) -> dict:
        byf = {f: float(np.mean([vals[t] for t in ids if fam[t] == f])) for f in fams}
        return {"weighted_924": float(sum(w[f] * byf[f] for f in fams)), "unweighted": float(np.mean([vals[t] for t in ids])),
                "by_family": byf}

    B = 2000
    brng = np.random.default_rng(SEED)
    boot_ix = {f: [brng.choice([t for t in ids if fam[t] == f], sum(fam[t] == f for t in ids)) for _ in range(B)] for f in fams}

    def ci(vals: dict[str, float]) -> list[float]:
        bs = [sum(w[f] * np.mean([vals[t] for t in boot_ix[f][b]]) for f in fams) for b in range(B)]
        return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    curves = {}
    for k in ("own_terms", "majority", "oracle_pass_at_N", "mean_single_sample"):
        curves[k] = {}
        for N in subsets:
            vals = {t: per[t][k][N] for t in ids}
            curves[k][N] = {**agg(vals), "ci95_weighted": ci(vals)}
    gv = {t: float(G[t]["pass"]) for t in ids}
    sv = {t: float(stored[t]) for t in ids}
    agree = sum(G[t]["pass"] == stored[t] for t in ids)
    res = {"n_tasks": len(ids), "n_samples": nmax, "subsets_per_N": N_SUB, "seed": SEED, "missing_outcomes": missing,
           "curves": curves,
           "greedy": {**agg(gv), "ci95_weighted": ci(gv)},
           "sft3_stored_on_subset": {**agg(sv), "ci95_weighted": ci(sv)},
           "greedy_vs_stored": {"outcome_agree": agree, "n": len(ids),
                                "both_pass": sum(G[t]["pass"] and stored[t] for t in ids),
                                "greedy_only": sum(G[t]["pass"] and not stored[t] for t in ids),
                                "stored_only": sum(stored[t] and not G[t]["pass"] for t in ids),
                                "greedy_valid": sum(G[t]["valid"] for t in ids)},
           "samples": {"valid": sum(p["valid"] for t in ids for p in S[t][:nmax]), "n": nmax * len(ids),
                       "distinct_per_task_median": float(np.median([len({p["hash"] for p in S[t][:nmax] if p["valid"]}) for t in ids]))},
           "per_task": {t: {"family": fam[t], "stored": stored[t], "greedy": G[t]["pass"],
                            "sample_pass": [p["pass"] for p in S[t][:nmax]],
                            "sample_self": [p["self"] for p in S[t][:nmax]]} for t in ids}}
    top = max(subsets)
    for k, ref in (("own_terms_minus_greedy", gv), ("own_terms_minus_own_terms_1", {t: per[t]["own_terms"][1] for t in ids})):
        d = {t: per[t]["own_terms"][top] - ref[t] for t in ids}
        res[f"paired_{k}_N{top}"] = {**agg(d), "ci95_weighted": ci(d)}
    oc2 = load_outcomes(work, "rows_2ed7a")  # secondary: label release check, arm only
    arm = [t for t in ids if fam[t] == "arm"]
    if oc2:
        def p2(p):
            return p["valid"] and bool(oc2.get((p["task_id"], p["slot"])))
        res["arm_check_2ed7a"] = {
            "n": len(arm), "covered_programs": sum((p["task_id"], p["slot"]) in oc2 for t in arm for p in [G[t]] + S[t][:nmax] if p["valid"]),
            "greedy": float(np.mean([p2(G[t]) for t in arm])),
            f"own_terms_N{top}": float(np.mean([p2(select(S[t][:nmax], "own_terms") or {"valid": False}) for t in arm])),
            f"oracle_pass_at_N{top}": float(np.mean([any(p2(p) for p in S[t][:nmax]) for t in arm])),
            "agree_with_primary": sum(p2(p) == p["pass"] for t in arm for p in [G[t]] + S[t][:nmax] if (p["task_id"], p["slot"]) in oc2)}
    if a.stored_programs:
        sp = {r["task_id"]: r for r in jl(Path(a.stored_programs))}
        res["greedy_vs_stored"]["program_identical"] = sum(
            G[t]["valid"] and sp[t]["valid"] and G[t]["hash"] == phash(sp[t]["program"]) for t in ids)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("greedy_vs_stored", "samples", "missing_outcomes")}, indent=1))
    for k, v in curves.items():
        print(k, {N: round(x["weighted_924"], 3) for N, x in v.items()})


def cmd_fig(a: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.loads((OUT / "results.json").read_text())
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    sty = {"oracle_pass_at_N": ("#9aa5b1", "--", "any sample passes (uses the check)"),
           "own_terms": ("#1f6feb", "-", "own-terms selector"),
           "majority": ("#e8743b", "-", "majority selector"),
           "mean_single_sample": ("#6b7280", ":", "one random sample")}
    for k, (c, ls, lab) in sty.items():
        Ns = sorted(int(n) for n in r["curves"][k])
        y = [100 * r["curves"][k][str(n) if str(n) in r["curves"][k] else n]["weighted_924"] for n in Ns]
        lo = [100 * r["curves"][k][str(n) if str(n) in r["curves"][k] else n]["ci95_weighted"][0] for n in Ns]
        hi = [100 * r["curves"][k][str(n) if str(n) in r["curves"][k] else n]["ci95_weighted"][1] for n in Ns]
        ax.plot(Ns, y, ls, color=c, marker="o", ms=4, label=lab)
        if k != "mean_single_sample":
            ax.fill_between(Ns, lo, hi, color=c, alpha=0.12, lw=0)
        dy = {"majority": 5, "mean_single_sample": -6}.get(k, 0)  # separate end labels that land on top of each other
        ax.annotate(lab, (Ns[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", color=c, fontsize=8)
    g = 100 * r["greedy"]["weighted_924"]
    ax.plot([1], [g], "D", color="black", ms=5)
    ax.annotate("greedy", (1, g), xytext=(6, -10), textcoords="offset points", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(NS)); ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel("sampled programs per task (N)")
    ax.set_ylabel("tasks passing (%)")
    ax.set_xlim(0.85, 16 * 3.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    p = ROOT / "data/previews/v2_c4/scaling.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200)
    print(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("subset").set_defaults(fn=cmd_subset)
    s = sub.add_parser("mk"); s.add_argument("--greedy", required=True); s.add_argument("--samples", required=True)
    s.add_argument("--work", default=str(OPS / "c4" / "work")); s.set_defaults(fn=cmd_mk)
    s = sub.add_parser("selfscore"); s.add_argument("--work", required=True)
    s.add_argument("--prompts", default=str(OUT / "subset_prompts.jsonl")); s.set_defaults(fn=cmd_selfscore)
    s = sub.add_parser("results"); s.add_argument("--work", default=str(OPS / "c4" / "work"))
    s.add_argument("--stored-programs", default=str(ROOT / "data/v2/sft3/programs_sft3.jsonl")); s.set_defaults(fn=cmd_results)
    sub.add_parser("fig").set_defaults(fn=cmd_fig)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

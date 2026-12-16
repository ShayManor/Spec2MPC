"""True independent N=1,2,4,8,16 PGOV-1 evaluation on C4 (ZERO N=16 leakage, ZERO seed overlap on {s1, s2}).

Uses the fixed spec2mpc.search.pgov (below_nominal_margin, zero-preserving format_pgov_prompt,
word-boundary parse_pgov_choice). Each N in {2, 4, 8, 16} calls GPT-4.1 independently on ONLY
the first N samples (+ greedy in greedy+N mode) with true sample_count out of N.
Evaluates on BOTH:
  - STRICT ZERO-OVERLAP HELD-OUT SEEDS {s1, s2} (dry-run is s0 ONLY)
  - Standard 3-seed {s0, s1, s2}
Also explicitly reports coverage (144/150 tasks with s0.npz vs 6/60 arm tasks missing .npz replays).
"""
import json, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.home() / "Spec2MPC"))
from spec2mpc.search.pgov import PGOV_SYSTEM_PROMPT, format_pgov_prompt, parse_pgov_choice

ROOT = Path.home() / "Spec2MPC"
OPS = Path.home() / "languagespec-ops"
OUT = OPS / "overnight" / "pgov_c4"

meta = {json.loads(l)["task_id"]: json.loads(l) for l in open(OPS / "sft4run/D/meta.jsonl") if l.strip()}
by_stem = {(m["stem"], m["ev"]): t for t, m in meta.items()}
ids = (ROOT / "data/v2/c4/subset_ids.txt").read_text().split()
fam_t = {t: meta[t]["family"] for t in ids}
W924 = {"arm": 582/924, "humanoid": 158/924, "quadruped": 78/924, "rover2d": 59/924, "kart": 32/924, "mobile_base": 15/924}

oc_all, oc_s12 = {}, {}
for f in (OPS / "c4" / "work").glob("u*/eval*/rows/*.jsonl"):
    u, ev = int(f.parts[-4][1:]), f.parts[-3]
    for l in open(f):
        if not l.strip():
            continue
        r = json.loads(l)
        k = (by_stem[(r["stem"], ev)], u)
        oc_all[k] = bool(r["pass"])
        smap = {s["seed"]: bool(s["success"]) for s in r.get("seeds", [])}
        oc_s12[k] = all(smap.get(sd, False) for sd in (1, 2)) if (1 in smap and 2 in smap) else False

progs_raw = [json.loads(l) for l in open(OPS / "c4/work/progs.jsonl") if l.strip()]
G, S = {}, defaultdict(list)
for p in progs_raw:
    if p["kind"] == "greedy":
        G[p["task_id"]] = p
    else:
        S[p["task_id"]].append(p)

summ_by_t = {}
for l in open(OUT / "c4_dryrun_summaries.jsonl"):
    if not l.strip():
        continue
    r = json.loads(l)
    slot_map = {}
    for c in r["candidates"]:
        c2 = dict(c)
        c2.pop("sample_count_of_16", None)
        c2.pop("is_greedy", None)
        if "below_floor" in c2:
            c2["below_nominal_margin"] = c2.pop("below_floor")
        if "min_clearance_m" in c2:
            c2["worst_min_clearance_m"] = c2.pop("min_clearance_m")
        slot_map[c["slot"]] = c2
    summ_by_t[r["task_id"]] = {
        "robot": r["robot"],
        "family": r["family"],
        "command": r["command"],
        "entity_labels": r["entity_labels"],
        "slots": slot_map,
    }


def agg(vals):
    by = defaultdict(list)
    for t, v in vals.items():
        by[fam_t[t]].append(v)
    return float(sum(W924[f] * np.mean(vs) for f, vs in by.items())), {f: round(float(np.mean(vs)), 4) for f, vs in by.items()}


def ci_boot(vals, n_boot=2000):
    rng = np.random.default_rng(0)
    by = defaultdict(list)
    for t, v in vals.items():
        by[fam_t[t]].append(v)
    arrs = {f: np.asarray(vs, float) for f, vs in by.items()}
    draws = np.zeros(n_boot)
    for f, a_f in arrs.items():
        idx = rng.integers(0, len(a_f), size=(n_boot, len(a_f)))
        draws += W924[f] * a_f[idx].mean(axis=1)
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def main():
    from openai import OpenAI
    client = OpenAI()
    cache_p = OUT / "pgov_indep_gpt41_s0.jsonl"
    done = {}
    if cache_p.exists():
        for l in cache_p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[(r["mode"], r["N"], r["task_id"])] = r

    jobs = []
    for N in (2, 4, 8, 16):
        for t in ids:
            key = ("greedy_plus", N, t)
            if key in done:
                continue
            pool = [G[t]] + S[t][:N - 1]
            valid = [c for c in pool if c["valid"] and c["slot"] is not None]
            counts = Counter(c["slot"] for c in valid)
            info = summ_by_t[t]
            uniq_slots = sorted(counts.keys(), key=lambda sl: (-counts[sl], 0 if sl == G[t]["slot"] else 1, sl))
            cands = []
            for sl in uniq_slots:
                if sl in info["slots"]:
                    c = dict(info["slots"][sl])
                    c["slot"] = sl
                    c["sample_count"] = counts[sl]
                    cands.append(c)
            jobs.append((key, t, N, valid, cands, info))

    print(f"Independent C4 PGOV-1: cached={len(done)}, todo={len(jobs)}", flush=True)

    def run_one(job):
        key, t, N, valid, cands, info = job
        default_sl = G[t]["slot"] if (G[t]["valid"] and G[t]["slot"] is not None) else (valid[0]["slot"] if valid else None)
        if len(cands) == 0:
            return {"mode": key[0], "N": N, "task_id": t, "slot": default_sl, "reason": "no_npz_fallback_greedy", "missing_npz": True}
        if len(cands) == 1:
            return {"mode": key[0], "N": N, "task_id": t, "slot": cands[0]["slot"], "reason": "single_unique", "missing_npz": False}
        user_prompt, cid_map = format_pgov_prompt(info["robot"], info["family"], info["command"], info["entity_labels"], cands)
        try:
            resp = client.chat.completions.create(
                model="gpt-4.1",
                temperature=0.0,
                max_tokens=160,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": PGOV_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            txt = resp.choices[0].message.content.strip()
            sl, reason = parse_pgov_choice(txt, cid_map, default_slot=default_sl)
            return {"mode": key[0], "N": N, "task_id": t, "slot": sl, "reason": reason, "missing_npz": False}
        except Exception as e:
            return {"mode": key[0], "N": N, "task_id": t, "slot": default_sl, "reason": f"err:{e}", "missing_npz": False}

    t0 = time.time()
    if jobs:
        with ThreadPoolExecutor(12) as ex:
            for res in ex.map(run_one, jobs):
                done[(res["mode"], res["N"], res["task_id"])] = res
                with cache_p.open("a") as f:
                    f.write(json.dumps(res) + "\n")
    print(f"Finished API calls in {time.time()-t0:.1f}s", flush=True)

    summary = {"missing_npz_tasks": sum(1 for t in ids if done[("greedy_plus", 16, t)].get("missing_npz")), "metrics": {}}
    for mlabel, oc in [("strict_disjoint_s12", oc_s12), ("all_seeds_s012", oc_all)]:
        gv = {t: float(G[t]["valid"] and oc.get((t, G[t]["slot"]), False)) for t in ids}
        gw, gbf = agg(gv)
        print(f"\n=== {mlabel} (Greedy={gw:.4f} ci95={ci_boot(gv)} fam={gbf}) ===", flush=True)
        m_out = {"greedy": {"weighted_924": round(gw, 4), "ci95": ci_boot(gv), "by_family": gbf}, "N": {}}
        m_out["N"]["1"] = {"weighted_924": round(gw, 4), "ci95": ci_boot(gv), "delta_vs_greedy": 0.0, "ci95_delta": [0.0, 0.0], "by_family": gbf}
        for N in (2, 4, 8, 16):
            pv = {t: float(done[("greedy_plus", N, t)]["slot"] is not None and oc.get((t, done[("greedy_plus", N, t)]["slot"]), False)) for t in ids}
            pw, pbf = agg(pv)
            dv = {t: pv[t] - gv[t] for t in ids}
            dw, _ = agg(dv)
            print(f"  N={N:2d}: w={pw:.4f} ci95={ci_boot(pv)} delta={dw:+.4f} ci_delta={ci_boot(dv)} fam={pbf}", flush=True)
            m_out["N"][str(N)] = {"weighted_924": round(pw, 4), "ci95": ci_boot(pv), "delta_vs_greedy": round(dw, 4), "ci95_delta": ci_boot(dv), "by_family": pbf}
        summary["metrics"][mlabel] = m_out
    (OUT / "pgov_indep_c4_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved pgov_indep_c4_summary.json", flush=True)


if __name__ == "__main__":
    main()

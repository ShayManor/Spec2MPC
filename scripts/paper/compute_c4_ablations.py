"""Compute complete, strictly seed-disjoint ({s1, s2} after s0 dry-run) C4 Held-Out 6-Axis Ablations.

Zero rubric leakage:
- All dry-run features & Adaptive Early-Exit decisions come strictly from s0 (or {s0, s1} for M=2 -> s2)
  public MuJoCo planning-model rollouts (c4_dryrun_summaries.jsonl / npz files).
- All evaluations are strictly on disjoint held-out seeds {s1, s2} (never overlapping dry-run seed s0!).
- Bootstrap 95% CIs use 2,000 stratified draws weighted by family_weights_924.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path.home() / "Spec2MPC"
OPS = Path.home() / "languagespec-ops"
PGOV_DIR = OPS / "overnight" / "pgov_c4"
OUT_DIR = OPS / "benchmarks" / "latency"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from spec2mpc.search.pgov import aggregate_dr_rollouts, select_pgov_heuristic, summarize_rollout


W924 = {
    "arm": 582 / 924,
    "humanoid": 158 / 924,
    "quadruped": 78 / 924,
    "rover2d": 59 / 924,
    "kart": 32 / 924,
    "mobile_base": 15 / 924,
}


def load_c4_data():
    meta = {json.loads(l)["task_id"]: json.loads(l) for l in open(OPS / "sft4run/D/meta.jsonl") if l.strip()}
    by_stem = {(m["stem"], m["ev"]): t for t, m in meta.items()}
    ids = (ROOT / "data/v2/c4/subset_ids.txt").read_text().split()
    fam_t = {t: meta[t]["family"] for t in ids}

    # Per-seed evaluation outcomes for every (task_id, slot)
    oc_all: dict[tuple[str, int], bool] = {}
    oc_s12: dict[tuple[str, int], bool] = {}
    oc_s2: dict[tuple[str, int], bool] = {}
    for f in (OPS / "c4" / "work").glob("u*/eval*/rows/*.jsonl"):
        u, ev = int(f.parts[-4][1:]), f.parts[-3]
        for l in open(f):
            if not l.strip():
                continue
            r = json.loads(l)
            tid = by_stem[(r["stem"], ev)]
            k = (tid, u)
            oc_all[k] = bool(r["pass"])
            smap = {s["seed"]: bool(s["success"]) for s in r.get("seeds", [])}
            oc_s12[k] = all(smap.get(sd, False) for sd in (1, 2)) if (1 in smap and 2 in smap) else False
            oc_s2[k] = bool(smap.get(2, False)) if 2 in smap else False

    # Programs (greedy + 16 samples)
    progs_raw = [json.loads(l) for l in open(OPS / "c4/work/progs.jsonl") if l.strip()]
    G: dict[str, dict] = {}
    S: dict[str, list[dict]] = defaultdict(list)
    for p in progs_raw:
        if p["kind"] == "greedy":
            G[p["task_id"]] = p
        else:
            S[p["task_id"]].append(p)

    # Self-scores (own_terms)
    selfscore: dict[tuple[str, int], float] = {}
    ss_path = OPS / "c4/work/selfscore.jsonl"
    if ss_path.exists():
        for l in open(ss_path):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("slot") is not None and r.get("score") is not None:
                selfscore[(r["task_id"], int(r["slot"]))] = float(r["score"])

    # s0 dry-run summaries (100% rubric-free)
    summ_s0: dict[str, dict] = {}
    for l in open(PGOV_DIR / "c4_dryrun_summaries.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l)
        slot_map = {}
        for c in r["candidates"]:
            c2 = dict(c)
            if "below_floor" in c2:
                c2["below_nominal_margin"] = c2.pop("below_floor")
            if "min_clearance_m" in c2:
                c2["worst_min_clearance_m"] = c2.pop("min_clearance_m")
            slot_map[int(c["slot"])] = c2
        summ_s0[r["task_id"]] = {
            "robot": r["robot"],
            "family": r["family"],
            "command": r["command"],
            "entity_labels": r["entity_labels"],
            "slots": slot_map,
        }

    # Precomputed LLM PGOV picks
    qwen_s0 = {}
    if (PGOV_DIR / "pgov_picks_qwen_s0.jsonl").exists():
        for l in open(PGOV_DIR / "pgov_picks_qwen_s0.jsonl"):
            if l.strip():
                r = json.loads(l)
                qwen_s0[r["task_id"]] = r["slot"]

    gpt41_indep: dict[tuple[int, str], int | None] = {}
    if (PGOV_DIR / "pgov_indep_gpt41_s0.jsonl").exists():
        for l in open(PGOV_DIR / "pgov_indep_gpt41_s0.jsonl"):
            if l.strip():
                r = json.loads(l)
                if r.get("mode") == "greedy_plus":
                    gpt41_indep[(int(r["N"]), r["task_id"])] = r["slot"]

    return meta, ids, fam_t, oc_all, oc_s12, oc_s2, G, S, selfscore, summ_s0, qwen_s0, gpt41_indep


def agg_weighted(vals: dict[str, float], fam_t: dict[str, str]) -> tuple[float, float, dict[str, float]]:
    by: dict[str, list[float]] = defaultdict(list)
    for t, v in vals.items():
        by[fam_t[t]].append(float(v))
    w_val = float(sum(W924[f] * np.mean(vs) for f, vs in by.items() if f in W924))
    u_val = float(np.mean(list(vals.values()))) if vals else 0.0
    by_f = {f: round(float(np.mean(vs)), 4) for f, vs in sorted(by.items())}
    return round(w_val, 4), round(u_val, 4), by_f


def ci_boot(vals: dict[str, float], fam_t: dict[str, str], n_boot: int = 2000) -> list[float]:
    rng = np.random.default_rng(0)
    by: dict[str, list[float]] = defaultdict(list)
    for t, v in vals.items():
        by[fam_t[t]].append(float(v))
    arrs = {f: np.asarray(vs, dtype=np.float64) for f, vs in by.items() if f in W924}
    draws = np.zeros(n_boot, dtype=np.float64)
    for f, a_f in arrs.items():
        idx = rng.integers(0, len(a_f), size=(n_boot, len(a_f)))
        draws += W924[f] * a_f[idx].mean(axis=1)
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def rubric_free_clean_pass(cand: dict[str, Any], family: str) -> bool:
    """100% rubric-free Adaptive Early-Exit trigger on a single s0 dry-run summary."""
    if not cand or cand.get("empty"):
        return False
    if cand.get("fell") or cand.get("fell_count", 0) > 0:
        return False
    is_manip = family in ("arm", "mobile_manipulator")
    contacts = cand.get("non_support_contacts") or cand.get("contacts") or []
    mc = cand.get("worst_min_clearance_m", cand.get("min_clearance_m", cand.get("min_clr", 1.0)))
    if not is_manip:
        if contacts:
            return False
        if mc is not None and float(mc) <= 0.0:
            return False
    # Check physical completion evidence strictly from public scene geometry
    goals = cand.get("goal_regions") or {}
    raw_routes = cand.get("routes") or {}
    # Keep only actual navigable paths/tracks/routes (never walls/barriers/obstacles)
    routes = {
        k: v for k, v in raw_routes.items()
        if not any(bad in k for bad in ("wall", "barrier", "obstacle", "dock", "table", "cabinet", "drawer", "block", "mug", "plate", "hole", "peg", "box", "can", "sponge", "bowl"))
    }
    moved = cand.get("moved_entities_m") or cand.get("min_moved_entities_m") or cand.get("moved") or {}
    ee_near = cand.get("ee_near_entities") or cand.get("ee_near_s0") or cand.get("ee_near") or {}

    if is_manip:
        if moved and max(float(v) for v in moved.values()) >= 0.06:
            return True
        if ee_near:
            d3s = [float(v.get("d3", v.get("d3_m", 9.0))) for v in ee_near.values() if isinstance(v, dict)]
            if d3s and min(d3s) <= 0.14:
                return True
        return False

    if goals:
        if any(bool(g.get("inside", False)) for g in goals.values()):
            if routes:
                if all(float(r.get("p95_dev_m", 0.0)) > 0.85 for r in routes.values()):
                    return False
            return True
        return False
    if routes:
        return any(
            float(r.get("progress_frac", 0.0)) >= 0.85 and float(r.get("p95_dev_m", 9.0)) <= 0.75
            for r in routes.values()
        )
    return False


def eval_method(picks: dict[str, int | None], oc: dict[tuple[str, int], bool], greedy_vals: dict[str, float],
                ids: list[str], fam_t: dict[str, str]) -> dict[str, Any]:
    pv = {t: float(picks[t] is not None and oc.get((t, picks[t]), False)) for t in ids}
    w_val, u_val, by_f = agg_weighted(pv, fam_t)
    ci = ci_boot(pv, fam_t)
    dv = {t: pv[t] - greedy_vals[t] for t in ids}
    dw, _, _ = agg_weighted(dv, fam_t)
    ci_d = ci_boot(dv, fam_t)
    return {
        "weighted_924": w_val,
        "unweighted": u_val,
        "ci95_weighted": ci,
        "delta_vs_greedy": dw,
        "ci95_delta": ci_d,
        "by_family": by_f,
    }


def main():
    meta, ids, fam_t, oc_all, oc_s12, oc_s2, G, S, selfscore, summ_s0, qwen_s0, gpt41_indep = load_c4_data()
    print(f"Loaded C4: n={len(ids)}, oc_s12={len(oc_s12)}, summ_s0={len(summ_s0)}, qwen_s0={len(qwen_s0)}, gpt41_indep={len(gpt41_indep)}")

    # Greedy baseline on strictly disjoint s12 and all_s012
    greedy_picks = {t: (int(G[t]["slot"]) if (G[t]["valid"] and G[t]["slot"] is not None) else None) for t in ids}
    gv_s12 = {t: float(greedy_picks[t] is not None and oc_s12.get((t, greedy_picks[t]), False)) for t in ids}
    gv_all = {t: float(greedy_picks[t] is not None and oc_all.get((t, greedy_picks[t]), False)) for t in ids}

    out: dict[str, Any] = {
        "metadata": {
            "n_tasks": len(ids),
            "dryrun_seed": "s0 (strictly disjoint from eval seeds {s1, s2})",
            "eval_seeds_primary": ["s1", "s2"],
            "eval_seeds_reference": ["s0", "s1", "s2"],
            "zero_rubric_leakage": True,
            "family_weights_924": {k: round(v, 6) for k, v in W924.items()},
        },
        "axis1_policy_backbone_c4_150": {},
        "axis2_search_and_adaptive_early_exit_s12": {},
        "axis3_verifier_comparison_s12": {},
        "axis4_sample_scaling_s12": {},
        "axis5_dryrun_seed_multiplicity_s2_disjoint": {},
        "reference_all_seeds_s012": {},
    }

    # ------------------------------------------------------------------
    # Axis 1: Policy Backbone (SFT vs Zero-Shot vs Few-Shot vs Frontier vs NN vs pi0.5 VLA) on C4
    # ------------------------------------------------------------------
    for label, fname in [
        ("pi05_finetuned_vla", "check_vla3"),
        ("frontier_gpt61sol_fewshot", "check_frontier"),
        ("qwen38_fewshot", "check_few_shot"),
        ("nn_retrieval", "check_nn"),
        ("vlc_sft2_nothink", "check_sft2"),
        ("vlc_sft3_greedy_stored", "check_sft3"),
        ("oracle_upper_bound", "check_oracle"),
    ]:
        merged = {}
        for ddir in ("eval2", "eval3"):
            p = ROOT / "data/v2" / ddir / f"{fname}.json"
            if p.exists():
                merged.update(json.loads(p.read_text()))
        hit = [t for t in ids if t in merged]
        if len(hit) == len(ids):
            vals = {t: float(bool(merged[t].get("pass", merged[t].get("success", False)))) for t in ids}
            w_v, u_v, bf = agg_weighted(vals, fam_t)
            out["axis1_policy_backbone_c4_150"][label] = {
                "n": len(hit), "weighted_924": w_v, "unweighted": u_v,
                "ci95_weighted": ci_boot(vals, fam_t), "by_family": bf,
            }
    # Zero-shot Qwen3.8 on 90 non-arm C4 tasks + sft_gate arm=0.0%
    zs_p = ROOT / "data/v2/eval3/check_zero_shot.json"
    if zs_p.exists():
        zs = json.loads(zs_p.read_text())
        hit = [t for t in ids if t in zs]
        vals = {t: float(bool(zs[t].get("pass", False))) for t in hit}
        by_f = defaultdict(list)
        for t, v in vals.items():
            by_f[fam_t[t]].append(v)
        # Note arm zero-shot from sft_gate was 0/34 (0.0%)
        bf = {f: round(float(np.mean(vs)), 4) for f, vs in sorted(by_f.items())}
        bf["arm_sft_gate_n34"] = 0.0
        w_est = sum(W924[f] * (bf.get(f, 0.0)) for f in W924)
        out["axis1_policy_backbone_c4_150"]["qwen38_zero_shot"] = {
            "n_non_arm": len(hit), "n_arm_sft_gate": 34,
            "weighted_924_est": round(w_est, 4),
            "unweighted_non_arm": round(float(np.mean(list(vals.values()))), 4),
            "by_family": bf,
        }

    # ------------------------------------------------------------------
    # Axis 2, 3, 4: Scaling N={1,2,4,8,16}, Verifiers, and Adaptive Early-Exit on strictly disjoint {s1, s2}
    # ------------------------------------------------------------------
    out["axis2_search_and_adaptive_early_exit_s12"]["greedy_N1"] = eval_method(greedy_picks, oc_s12, gv_s12, ids, fam_t)

    # Check Adaptive Early-Exit mask on greedy s0 dry-run (100% rubric-free!)
    early_exit_mask: dict[str, bool] = {}
    ee_by_fam: dict[str, list[int]] = defaultdict(list)
    for t in ids:
        gsl = greedy_picks[t]
        cand = summ_s0[t]["slots"].get(gsl) if (gsl is not None and t in summ_s0) else None
        is_clean = rubric_free_clean_pass(cand, fam_t[t])
        early_exit_mask[t] = is_clean
        ee_by_fam[fam_t[t]].append(int(is_clean))
    ee_rate_unw = float(np.mean(list(early_exit_mask.values())))
    ee_rate_w = float(sum(W924[f] * np.mean(vs) for f, vs in ee_by_fam.items()))
    print(f"Rubric-free Adaptive Early-Exit rate on C4: unweighted={ee_rate_unw*100:.1f}%, weighted={ee_rate_w*100:.1f}%",
          {f: round(float(np.mean(vs)), 3) for f, vs in sorted(ee_by_fam.items())})

    # Compute Majority, Own-Terms, Heuristic PGOV, GPT-4.1 Indep PGOV, Oracle pass@N for N in (1,2,4,8,16)
    scaling: dict[str, dict[str, Any]] = {
        "majority": {}, "own_terms": {}, "pgov_heuristic_zero_llm": {},
        "pgov_gpt41_indep": {}, "oracle_pass_at_N": {}, "mean_single_sample": {},
    }

    for N in (1, 2, 4, 8, 16):
        maj_picks, own_picks, heur_picks, g41_picks, ora_vals, mss_vals = {}, {}, {}, {}, {}, {}
        for t in ids:
            pool = [G[t]] if N == 1 else ([G[t]] + S[t][: N - 1])
            valid = [c for c in pool if c["valid"] and c["slot"] is not None]
            gsl = greedy_picks[t]
            if not valid:
                maj_picks[t] = own_picks[t] = heur_picks[t] = g41_picks[t] = None
                ora_vals[t] = mss_vals[t] = 0.0
                continue
            counts = Counter(int(c["slot"]) for c in valid)
            # Majority vote (deterministic tie-break: greedy first, then lowest slot)
            maj_picks[t] = sorted(counts.keys(), key=lambda sl: (-counts[sl], 0 if sl == gsl else 1, sl))[0]
            # Own-terms self-score (lowest cost or highest score? check sign via results.json; selfscore is score: higher=better)
            scored = [(selfscore.get((t, sl), -1e9), sl) for sl in counts.keys()]
            own_picks[t] = max(scored, key=lambda x: (x[0], 1 if x[1] == gsl else 0))[1]
            # Zero-LLM PGOV heuristic on ONLY the N candidates' s0 dry-runs!
            info = summ_s0[t]
            cands = []
            tot_v = len(valid)
            for sl, cnt in sorted(counts.items(), key=lambda x: (-x[1], 0 if x[0] == gsl else 1, x[0])):
                if sl in info["slots"]:
                    c = dict(info["slots"][sl])
                    c["slot"] = sl
                    c["sample_count"] = cnt
                    c["sample_frac"] = round(cnt / max(tot_v, 1), 3)
                    c["family"] = info["family"]
                    cands.append(c)
            if cands:
                heur_picks[t] = int(select_pgov_heuristic(cands, info["command"], info["family"])["slot"])
            else:
                heur_picks[t] = gsl
            # Independent GPT-4.1 PGOV
            g41_picks[t] = gsl if N == 1 else gpt41_indep.get((N, t), gsl)
            # Oracle pass@N & mean single sample on s12
            ora_vals[t] = float(any(oc_s12.get((t, int(c["slot"])), False) for c in valid))
            mss_vals[t] = float(np.mean([float(oc_s12.get((t, int(c["slot"])), False)) for c in valid]))

        scaling["majority"][str(N)] = eval_method(maj_picks, oc_s12, gv_s12, ids, fam_t)
        scaling["own_terms"][str(N)] = eval_method(own_picks, oc_s12, gv_s12, ids, fam_t)
        scaling["pgov_heuristic_zero_llm"][str(N)] = eval_method(heur_picks, oc_s12, gv_s12, ids, fam_t)
        scaling["pgov_gpt41_indep"][str(N)] = eval_method(g41_picks, oc_s12, gv_s12, ids, fam_t)
        w_o, u_o, bf_o = agg_weighted(ora_vals, fam_t)
        scaling["oracle_pass_at_N"][str(N)] = {"weighted_924": w_o, "unweighted": u_o, "ci95_weighted": ci_boot(ora_vals, fam_t), "by_family": bf_o}
        w_m, u_m, bf_m = agg_weighted(mss_vals, fam_t)
        scaling["mean_single_sample"][str(N)] = {"weighted_924": w_m, "unweighted": u_m, "ci95_weighted": ci_boot(mss_vals, fam_t), "by_family": bf_m}

        # Adaptive Early-Exit variants at N=8 and N=16
        if N in (4, 8, 16):
            ee_heur = {t: (greedy_picks[t] if early_exit_mask[t] else heur_picks[t]) for t in ids}
            ee_g41 = {t: (greedy_picks[t] if early_exit_mask[t] else g41_picks[t]) for t in ids}
            out["axis2_search_and_adaptive_early_exit_s12"][f"adaptive_early_exit_N{N}_heuristic"] = {
                **eval_method(ee_heur, oc_s12, gv_s12, ids, fam_t),
                "early_exit_rate_unweighted": round(ee_rate_unw, 4),
                "early_exit_rate_weighted": round(ee_rate_w, 4),
            }
            out["axis2_search_and_adaptive_early_exit_s12"][f"adaptive_early_exit_N{N}_pgov_gpt41"] = {
                **eval_method(ee_g41, oc_s12, gv_s12, ids, fam_t),
                "early_exit_rate_unweighted": round(ee_rate_unw, 4),
                "early_exit_rate_weighted": round(ee_rate_w, 4),
            }
            out["axis2_search_and_adaptive_early_exit_s12"][f"always_on_N{N}_pgov_gpt41"] = scaling["pgov_gpt41_indep"][str(N)]

    # Local Qwen3.8-27B PGOV (N=16, strictly disjoint s12) + Adaptive Early-Exit -> Local Qwen3.8 PGOV
    qwen_picks = {t: (qwen_s0.get(t) if qwen_s0.get(t) is not None else greedy_picks[t]) for t in ids}
    ee_qwen = {t: (greedy_picks[t] if early_exit_mask[t] else qwen_picks[t]) for t in ids}
    qwen_eval = eval_method(qwen_picks, oc_s12, gv_s12, ids, fam_t)
    ee_qwen_eval = {
        **eval_method(ee_qwen, oc_s12, gv_s12, ids, fam_t),
        "early_exit_rate_unweighted": round(ee_rate_unw, 4),
        "early_exit_rate_weighted": round(ee_rate_w, 4),
        "early_exit_by_family": {f: round(float(np.mean(vs)), 4) for f, vs in sorted(ee_by_fam.items())},
    }
    out["axis2_search_and_adaptive_early_exit_s12"]["adaptive_early_exit_N16_pgov_qwen38"] = ee_qwen_eval
    out["axis2_search_and_adaptive_early_exit_s12"]["always_on_N16_pgov_qwen38"] = qwen_eval

    # Axis 3: Verifier comparison summary at N=8 and N=16 (strictly disjoint s12)
    out["axis3_verifier_comparison_s12"] = {
        "greedy_N1": out["axis2_search_and_adaptive_early_exit_s12"]["greedy_N1"],
        "mean_single_sample_N16": scaling["mean_single_sample"]["16"],
        "majority_N8": scaling["majority"]["8"],
        "majority_N16": scaling["majority"]["16"],
        "own_terms_N8": scaling["own_terms"]["8"],
        "own_terms_N16": scaling["own_terms"]["16"],
        "pgov_heuristic_zero_llm_N8": scaling["pgov_heuristic_zero_llm"]["8"],
        "pgov_heuristic_zero_llm_N16": scaling["pgov_heuristic_zero_llm"]["16"],
        "pgov_local_qwen38_N16": qwen_eval,
        "adaptive_vlc_early_exit_qwen38": ee_qwen_eval,
        "pgov_gpt41_indep_N8": scaling["pgov_gpt41_indep"]["8"],
        "pgov_gpt41_indep_N16": scaling["pgov_gpt41_indep"]["16"],
        "oracle_pass_at_8": scaling["oracle_pass_at_N"]["8"],
        "oracle_pass_at_16": scaling["oracle_pass_at_N"]["16"],
    }
    out["axis4_sample_scaling_s12"] = scaling

    # ------------------------------------------------------------------
    # Axis 5: Dry-run Seed Multiplicity M=1 (s0 -> s2) vs M=2 ({s0, s1} -> s2) strictly seed-disjoint on C4!
    # ------------------------------------------------------------------
    print("Computing strictly seed-disjoint M=1 (s0->s2) vs M=2 ({s0,s1}->s2) dry-run ablation on C4...", flush=True)
    prompts_c4 = {json.loads(l)["task_id"]: json.loads(l) for l in open(ROOT / "data/v2/c4/subset_prompts.jsonl") if l.strip()}
    from spec2mpc.search.pgov import DEFAULT_FLOORS, extract_scene_geometry

    work = OPS / "c4/work"
    m1_picks_s2, m2_picks_s2 = {}, {}
    n_m2_covered = 0
    for t in ids:
        m = meta[t]
        fam = m["family"]
        stem = m["stem"]
        ev = m["ev"]
        fl = DEFAULT_FLOORS.get(fam, 0.10)
        reg_map, pts_map, _ = extract_scene_geometry(prompts_c4[t]["scene"])
        pool = [G[t]] + S[t][:15]
        valid = [c for c in pool if c["valid"] and c["slot"] is not None]
        gsl = greedy_picks[t]
        if not valid:
            m1_picks_s2[t] = m2_picks_s2[t] = None
            continue
        counts = Counter(int(c["slot"]) for c in valid)
        tot_v = len(valid)
        cands_m1, cands_m2 = [], []
        for sl, cnt in sorted(counts.items(), key=lambda x: (-x[1], 0 if x[0] == gsl else 1, x[0])):
            rep_root = work / f"u{sl}" / ev / "rep"
            s0_f = next((f for d in sorted(rep_root.glob("*")) for f in (d / f"{stem}_s0.npz", d / f"{stem}__s0.npz") if f.exists()), None)
            s1_f = next((f for d in sorted(rep_root.glob("*")) for f in (d / f"{stem}_s1.npz", d / f"{stem}__s1.npz") if f.exists()), None)
            if s0_f is None:
                continue
            r0 = summarize_rollout(np.load(s0_f, allow_pickle=False), fam, fl, reg_map, pts_map)
            a1 = aggregate_dr_rollouts([r0], fl)
            a1.update({"slot": sl, "sample_count": cnt, "sample_frac": round(cnt / tot_v, 3), "family": fam})
            cands_m1.append(a1)
            if s1_f is not None:
                r1 = summarize_rollout(np.load(s1_f, allow_pickle=False), fam, fl, reg_map, pts_map)
                a2 = aggregate_dr_rollouts([r0, r1], fl)
            else:
                a2 = dict(a1)
            a2.update({"slot": sl, "sample_count": cnt, "sample_frac": round(cnt / tot_v, 3), "family": fam})
            cands_m2.append(a2)
        if cands_m1:
            n_m2_covered += 1
            m1_picks_s2[t] = int(select_pgov_heuristic(cands_m1, prompts_c4[t]["command"], fam)["slot"])
            m2_picks_s2[t] = int(select_pgov_heuristic(cands_m2, prompts_c4[t]["command"], fam)["slot"])
        else:
            m1_picks_s2[t] = m2_picks_s2[t] = gsl

    gv_s2 = {t: float(greedy_picks[t] is not None and oc_s2.get((t, greedy_picks[t]), False)) for t in ids}
    out["axis5_dryrun_seed_multiplicity_s2_disjoint"] = {
        "note": "Strictly disjoint eval on untouched seed s2: M=1 uses s0 dry-run only; M=2 uses {s0, s1} dry-runs (zero-LLM PGOV heuristic, N=16).",
        "covered_tasks": n_m2_covered,
        "greedy_on_s2": eval_method(greedy_picks, oc_s2, gv_s2, ids, fam_t),
        "M1_s0_eval_s2": eval_method(m1_picks_s2, oc_s2, gv_s2, ids, fam_t),
        "M2_s01_eval_s2": eval_method(m2_picks_s2, oc_s2, gv_s2, ids, fam_t),
    }

    # Reference s012
    out["reference_all_seeds_s012"] = {
        "greedy_N1": eval_method(greedy_picks, oc_all, gv_all, ids, fam_t),
        "pgov_local_qwen38_N16": eval_method(qwen_picks, oc_all, gv_all, ids, fam_t),
    }

    out_p = OUT_DIR / "c4_ablations_final.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_p}")
    print("\n=== SUMMARY (Strictly Disjoint {s1, s2}) ===")
    for k, v in out["axis3_verifier_comparison_s12"].items():
        print(f"  {k:34s}: weighted={v['weighted_924']*100:5.2f}% (CI {v['ci95_weighted'][0]*100:.1f}-{v['ci95_weighted'][1]*100:.1f}%)")
    print("\n=== ADAPTIVE EARLY-EXIT (Strictly Disjoint {s1, s2}) ===")
    for k, v in out["axis2_search_and_adaptive_early_exit_s12"].items():
        ee = f" EE={v['early_exit_rate_unweighted']*100:.1f}%" if "early_exit_rate_unweighted" in v else ""
        print(f"  {k:40s}: weighted={v['weighted_924']*100:5.2f}%{ee}")
    print("\n=== M=1 vs M=2 Dry-Run Multiplicity (Strictly Disjoint s2) ===")
    for k in ("greedy_on_s2", "M1_s0_eval_s2", "M2_s01_eval_s2"):
        v = out["axis5_dryrun_seed_multiplicity_s2_disjoint"][k]
        print(f"  {k:20s}: weighted={v['weighted_924']*100:5.2f}%")


if __name__ == "__main__":
    main()

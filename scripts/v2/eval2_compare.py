"""EVAL2 results: pass rates on the large val set (data/v2/eval2), Wilson 95% CIs, exact McNemar SFT vs nn_retrieval,
sibling-in-train split, pass@8 on the sampled subset, failure classes and program length vs the oracle.

Inputs: data/v2/eval2/{val_meta.jsonl, check_<kind>.json (eval2.py collect), programs_<kind>.jsonl}; sampled kinds
sft1_s0..7 / sft2_s0..7 from programs_<model>_t07.jsonl. Writes data/v2/eval2/results.json and three figures in
data/previews/v2_eval2/. Colors follow scripts/v2/base_val_compare.py.

Usage: python scripts/v2/eval2_compare.py [--tag eval3]
EVAL3 (NAV): --tag eval3 reads data/v2/eval3 and writes data/previews/v2_eval3; non-arm families only, plus the groups
in_eval2 / new_cards (val cards that were or were not in the EVAL2 val set).
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D, FIG = ROOT / "data/v2/eval2", ROOT / "data/previews/v2_eval2"
METHODS = [("nn_retrieval", "nn", "#a0aec0"), ("zero_shot", "zero_shot", "#718096"), ("SFT1 think", "sft1", "#90cdf4"),
           ("SFT1", "sft1nt", "#2b6cb0"), ("SFT2", "sft2", "#805ad5"), ("oracle", "oracle", "#38a169")]
# "SFT1 think": SFT1 decoded with a reasoning phase as in the 40-card eval; "SFT1": no-think, the format it was trained on
FAMS = ["arm", "humanoid", "kart", "quadruped", "rover2d"]
K = 8
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "eval2"
if TAG != "eval2":
    D, FIG = ROOT / f"data/v2/{TAG}", ROOT / f"data/previews/v2_{TAG}"
    FAMS = ["humanoid", "kart", "mobile_base", "quadruped", "rover2d"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    # exact two-sided binomial test on the discordant pairs
    x, y = sum(1 for p, q in zip(a, b) if p and not q), sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return {"a_only": x, "b_only": y, "p": p}


def load(kind: str) -> dict | None:
    f = D / f"check_{kind}.json"
    return json.loads(f.read_text()) if f.exists() else None


def programs(name: str) -> dict:
    f = D / f"programs_{name}.jsonl"
    out = defaultdict(dict)
    if f.exists():
        for l in f.read_text().splitlines():
            r = json.loads(l)
            out[r["task_id"]][r.get("sample", 0)] = r
    return out


def nstages(p: dict | None) -> int | None:
    return None if p is None else len(p["stages"])


def main() -> None:
    meta = {m["task_id"]: m for m in map(json.loads, (D / "val_meta.jsonl").read_text().splitlines())}
    if (D / "unrun.txt").exists():  # valid programs whose check never ran (pool stopped): dropped for every method, paired
        meta = {t: m for t, m in meta.items() if t not in set((D / "unrun.txt").read_text().split())}
    sub = {l.strip() for l in (D / "sub_stems.txt").read_text().splitlines() if l.strip()} if (D / "sub_stems.txt").exists() else {m["stem"] for m in meta.values()}
    res = {lab: load(k) for lab, k, _ in METHODS}
    res = {k: v for k, v in res.items() if v is not None}
    groups = {f: [t for t, m in meta.items() if m["family"] == f] for f in FAMS}
    if TAG == "eval2":
        groups["arm/reach"] = [t for t in groups["arm"] if meta[t]["goal"] == "reach"]
        groups["arm/open_drawer"] = [t for t in groups["arm"] if meta[t]["goal"] == "open_drawer"]
        groups["non-arm"] = [t for t, m in meta.items() if m["family"] != "arm"]
    groups["all"] = list(meta)
    if TAG != "eval2":
        e2 = set((ROOT / "data/v2/eval2/val_ids.txt").read_text().split())
        groups["in_eval2"] = [t for t in meta if t in e2]
        groups["new_cards"] = [t for t in meta if t not in e2]
    groups["sibling_in_train"] = [t for t, m in meta.items() if m["sibling_sft2"]]
    groups["no_sibling"] = [t for t, m in meta.items() if not m["sibling_sft2"]]
    out = {"n": len(meta), "table": {}, "mcnemar": {}}
    for g, ids in groups.items():
        row = {}
        for lab, r in res.items():
            k = sum(r[t]["pass"] for t in ids)
            row[lab] = {"pass": k, "n": len(ids), "rate": k / max(len(ids), 1), "ci": wilson(k, len(ids))}
        out["table"][g] = row
        for s in ("SFT1 think", "SFT1", "SFT2"):
            if s in res and "nn_retrieval" in res:
                out["mcnemar"].setdefault(g, {})[f"{s}_vs_nn"] = mcnemar([res[s][t]["pass"] for t in ids],
                                                                         [res["nn_retrieval"][t]["pass"] for t in ids])
    labs = list(res)
    print(f"{'group':18s}" + "".join(f"{l:>20s}" for l in labs) + "   McNemar SFT1/SFT2 vs nn (only-a/only-b p)")
    for g, row in out["table"].items():
        mc = out["mcnemar"].get(g, {})
        print(f"{g:18s}" + "".join(f"{row[l]['pass']:5d}/{row[l]['n']:<5d}[{row[l]['ci'][0]:.2f},{row[l]['ci'][1]:.2f}]" for l in labs)
              + "   " + "  ".join(f"{k}:{v['a_only']}/{v['b_only']} p={v['p']:.2g}" for k, v in mc.items()))

    # pass@8 on the subset
    samp = {s: [load(f"{s}_s{i}") for i in range(K)] for s in ("sft1nt", "sft1", "sft2")}
    samp = {s: v for s, v in samp.items() if all(x is not None for x in v)}
    out["pass_at_k"] = {}
    sgroups = {f: [t for t in groups[f] if meta[t]["stem"] in sub] for f in FAMS}
    sgroups["all"] = [t for t in meta if meta[t]["stem"] in sub]
    for s, rows in samp.items():
        lab = {"sft1nt": "SFT1", "sft1": "SFT1 think", "sft2": "SFT2"}[s]
        for g, ids in sgroups.items():
            c = [sum(r[t]["pass"] for r in rows) for t in ids]
            pk = {k: sum(1 - (math.comb(K - ci, k) / math.comb(K, k)) for ci in c) / max(len(ids), 1) for k in range(1, K + 1)}
            gp = sum(res[lab][t]["pass"] for t in ids) if lab in res else None
            out["pass_at_k"].setdefault(lab, {})[g] = {"n": len(ids), "greedy": gp, "pass_at_k": pk,
                                                       "any8": sum(x > 0 for x in c), "mean_samples_pass": sum(c) / K,
                                                       "nn": sum(res["nn_retrieval"][t]["pass"] for t in ids)}
            print(f"{lab} {g:10s} n={len(ids):4d} greedy={gp} pass@1(T.7)={pk[1]:.2f} pass@8={pk[8]:.2f} "
                  f"any8={sum(x > 0 for x in c)} nn={out['pass_at_k'][lab][g]['nn']}")

    # failure characterisation on the greedy runs
    out["failures"] = {}
    for lab, k, _ in METHODS:
        if lab not in res:
            continue
        progs = programs(k) if k != "oracle" else {}
        bad = {t for t in meta if k != "oracle" and (not progs.get(t) or not progs[t][0]["valid"])}
        inval = Counter(meta[t]["family"] for t in bad)
        preds, cls = Counter(), Counter()
        for t, r in res[lab].items():
            if r["pass"] or t not in meta:
                continue
            c = r["cls"] or ("invalid_program" if t in bad else "no_row")
            cls[f"{meta[t]['family']}:{c.split()[0]}"] += 1
            for p in r["failed_preds"]:
                preds[f"{meta[t]['family']}:{p}"] += 1
        out["failures"][lab] = {"invalid": dict(inval), "classes": dict(cls.most_common()), "preds": dict(preds.most_common(25))}
        print(lab, "invalid", dict(inval), "classes", dict(cls.most_common(12)))
        print("   preds", dict(preds.most_common(12)))

    # program length vs oracle
    out["length"] = {}
    lens = {}
    for lab, k in (("SFT1 think", "sft1"), ("SFT1", "sft1nt"), ("SFT2", "sft2"), ("nn_retrieval", "nn")):
        pr = programs(k)
        pts = [(meta[t]["oracle_stages"], nstages(pr[t][0]["program"]), meta[t]["family"], res.get(lab, {}).get(t, {}).get("pass"))
               for t in meta if t in pr and pr[t][0]["valid"]]
        lens[lab] = pts
        by = defaultdict(list)
        for o, g, f, _ in pts:
            by[f].append((o, g))
        out["length"][lab] = {f: {"oracle_mean": sum(o for o, _ in v) / len(v), "gen_mean": sum(g for _, g in v) / len(v),
                                  "frac_shorter": sum(g < o for o, g in v) / len(v), "n": len(v)} for f, v in by.items()}
        print(lab, "stages", {f: (round(x["oracle_mean"], 1), round(x["gen_mean"], 1), round(x["frac_shorter"], 2))
                              for f, x in out["length"][lab].items()})
    # arm field-level agreement with the oracle program (first stage): target, z offset, timeout, clearance term
    out["arm_fields"] = {}
    orac = {t: json.loads(Path(m["record"]).read_text())["best_program_json"] for t, m in meta.items() if m["family"] == "arm"}

    def fields(p: dict) -> dict:
        st = p["stages"][0]
        pt = next((x for x in st["terms"] if x["type"] == "pose_to"), None)
        return {"target": pt["args"][1] if pt else None, "z": round(pt["params"].get("z_offset_m", 0), 3) if pt else None,
                "t_s": st["until"]["params"].get("t_s"), "clear": any(x["type"] == "clearance" for x in st["terms"]),
                "n_terms": len(st["terms"]), "n_stages": len(p["stages"])}

    for lab, k in (("nn_retrieval", "nn"), ("zero_shot", "zero_shot"), ("SFT1 think", "sft1"), ("SFT1", "sft1nt"), ("SFT2", "sft2")):
        pr = programs(k)
        for goal in ("reach", "open_drawer"):
            ids = [t for t in orac if meta[t]["goal"] == goal and pr.get(t) and pr[t][0]["valid"] and lab in res]
            if not ids:
                continue
            agg = defaultdict(lambda: [0, 0])  # field match -> [n, pass]
            for t in ids:
                f, o = fields(pr[t][0]["program"]), fields(orac[t])
                ok = res[lab][t]["pass"]
                for key in ("target", "z", "t_s", "clear", "n_terms", "n_stages"):
                    m = f[key] == o[key]
                    agg[f"{key}={'match' if m else 'diff'}"][0] += 1
                    agg[f"{key}={'match' if m else 'diff'}"][1] += ok
                allm = all(f[x] == o[x] for x in ("target", "z", "t_s", "clear"))
                agg["all4=" + ("match" if allm else "diff")][0] += 1
                agg["all4=" + ("match" if allm else "diff")][1] += ok
            out["arm_fields"][f"{lab}/{goal}"] = {kk: {"n": v[0], "pass": v[1]} for kk, v in sorted(agg.items())}
            print(f"{lab}/{goal} n={len(ids)} " + " ".join(f"{kk}:{v[0]}({v[1]}p)" for kk, v in sorted(agg.items())))
    (D / "results.json").write_text(json.dumps(out, indent=1))
    FIG.mkdir(parents=True, exist_ok=True)

    # fig 1: pass rate by family + all, CI bars on every bar
    gl = FAMS + (["non-arm", "all"] if TAG == "eval2" else ["all"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ms = [m for m in METHODS if m[0] in res]  # no empty slot for a method that was not run
    w = 0.8 / len(ms)
    for i, (lab, _, col) in enumerate(ms):
        xs = [g + (i - (len(ms) - 1) / 2) * w for g in range(len(gl))]
        ys = [out["table"][g][lab]["rate"] for g in gl]
        lo = [y - out["table"][g][lab]["ci"][0] for g, y in zip(gl, ys)]
        hi = [out["table"][g][lab]["ci"][1] - y for g, y in zip(gl, ys)]
        ax.bar(xs, ys, w, color=col, label=lab)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#2d3748", lw=0.8, capsize=1.5)
    ax.set_xticks(range(len(gl)))
    ax.set_xticklabels([f"{g}\nn={len(groups[g])}" for g in gl])
    ax.set_ylabel("val pass rate")
    ax.set_ylim(0, 1.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=len(res), loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "val_compare.png", dpi=150)
    plt.close(fig)

    # fig 2: greedy vs pass@8 per family on the subset
    if samp:
        fig, ax = plt.subplots(figsize=(9, 3.4))
        gl2 = FAMS + ["all"]
        cols = {"SFT1 think": "#90cdf4", "SFT1": "#2b6cb0", "SFT2": "#805ad5"}
        nm = len(out["pass_at_k"])
        bw = 0.8 / nm
        for i, lab in enumerate(out["pass_at_k"]):
            for j, g in enumerate(gl2):
                d = out["pass_at_k"][lab][g]
                x = j + (i - (nm - 1) / 2) * bw
                ax.bar(x, d["pass_at_k"][K], bw * 0.95, color=cols[lab], alpha=0.35, label=f"{lab} pass@8" if j == 0 else None)
                ax.bar(x, d["greedy"] / d["n"], bw * 0.95, color=cols[lab], label=f"{lab} greedy" if j == 0 else None)
        for j, g in enumerate(gl2):
            d = next(iter(out["pass_at_k"].values()))[g]
            ax.hlines(d["nn"] / d["n"], j - 0.42, j + 0.42, color="#4a5568", lw=1.6, label="nn_retrieval" if j == 0 else None)
        ax.set_xticks(range(len(gl2)))
        ax.set_xticklabels([f"{g}\nn={next(iter(out['pass_at_k'].values()))[g]['n']}" for g in gl2])
        ax.set_ylabel("pass rate (subset)")
        ax.set_ylim(0, 1.05)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "pass_at_k.png", dpi=150)
        plt.close(fig)

    # fig 3: generated vs oracle stage count
    fcol = {"arm": "#dd6b20", "humanoid": "#3182ce", "kart": "#d53f8c", "quadruped": "#38a169", "rover2d": "#805ad5",
            "mobile_base": "#d69e2e"}
    pl = [l for l in ("SFT1 think", "SFT1", "SFT2", "nn_retrieval") if lens.get(l)]
    fig, axs = plt.subplots(1, len(pl), figsize=(3.3 * len(pl), 3.3), sharex=True, sharey=True)
    axs = [axs] if len(pl) == 1 else axs
    mx = max(max(o, g) for l in pl for o, g, _, _ in lens[l]) + 1
    for ax, l in zip(axs, pl):
        cnt = Counter((o, g, f, bool(p)) for o, g, f, p in lens[l])
        for (o, g, f, p), c in cnt.items():
            ax.scatter(o, g, s=12 + 6 * math.sqrt(c), color=fcol[f], alpha=0.75 if p else 0.3,
                       edgecolors="k" if p else "none", linewidths=0.5)
        ax.plot([0, mx], [0, mx], color="#a0aec0", lw=0.8)
        ax.set_title(l, fontsize=9)
        ax.set_xlabel("oracle stages")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("generated stages")
    for f, c in fcol.items():
        axs[-1].scatter([], [], color=c, label=f, s=20)
    axs[-1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "length_gap.png", dpi=150)
    plt.close(fig)
    print(FIG)


if __name__ == "__main__":
    main()

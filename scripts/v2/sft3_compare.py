"""SFT3 closed-loop results on the heldout half (data/v2/sft3/heldout_ids.txt): pass rates with Wilson 95% CIs and
exact McNemar SFT3 vs SFT2 and SFT3 vs nn per family, arm, non-arm and all; figure data/previews/v2_sft3/val_compare.png
(same style and colors as eval2_compare.py).

Checks: arm cards from data/v2/eval2/check_<kind>.json, non-arm from data/v2/eval3/check_<kind>.json (the 41 cards in
both: eval3). The 21 cards in eval3/unrun.txt have no check for any method and are left out (paired).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v2"))
from eval2_compare import mcnemar, wilson  # noqa: E402

V2, OUT, FIG = ROOT / "data/v2", ROOT / "data/v2/sft3", ROOT / "data/previews/v2_sft3"
METHODS = [("nn_retrieval", "nn", "#a0aec0"), ("zero_shot", "zero_shot", "#718096"),
           ("few_shot", "few_shot", "#4fd1c5"), ("gpt-6.1-sol few-shot", "frontier", "#319795"), ("SFT1", "sft1nt", "#2b6cb0"),
           ("SFT2", "sft2", "#805ad5"), ("SFT3", "sft3", "#d53f8c"), ("pi0.5 fine-tuned", "vla3", "#dd6b20"),
           ("pi0.5 zero-shot", "vla3_base", "#f6ad55"), ("nav_stack", "nav_stack", "#975a16"),
           ("default stack", "default_stack", "#5f370e"),
           ("default stack (full speed)", "default_stack_fast", "#c05621"), ("oracle", "oracle", "#38a169")]
SUBSET = {"pi0.5 zero-shot"}  # run on a stratified per-family subset: rates and McNemar over the tasks it has
NA = {"nav_stack"}  # no check for arm tasks (no Nav2 goal): arm is N/A, the rest over the tasks it has
STACK = {"default_stack": {"eval2": "moveit", "eval3": "nav_stack"},  # MoveIt 2 for arm, Nav2 for the rest
         "default_stack_fast": {"eval2": "moveit_fast", "eval3": "nav_stack"}}  # MoveIt 2 at scaling 1.0
FAMS = ["arm", "humanoid", "kart", "mobile_base", "quadruped", "rover2d"]


def main() -> None:
    held = (OUT / "heldout_ids.txt").read_text().split()
    unrun = set((V2 / "eval3" / "unrun.txt").read_text().split())
    meta = {}
    for d in ("eval2", "eval3"):
        for l in (V2 / d / "val_meta.jsonl").read_text().splitlines():
            m = json.loads(l)
            meta[m["task_id"]] = {**m, "eval": d}
    ids = [t for t in held if t not in unrun and meta[t]["stem"] not in unrun]
    src = {t: "eval2" if meta[t]["family"] == "arm" else "eval3" for t in ids}
    res = {}
    for lab, k, _ in METHODS:
        c = {d: json.loads((V2 / d / f"check_{STACK.get(k, {}).get(d, k)}.json").read_text()) for d in ("eval2", "eval3")
             if (V2 / d / f"check_{STACK.get(k, {}).get(d, k)}.json").exists()}
        res[lab] = {t: bool(c[src[t]][t]["pass"]) for t in ids  # KeyError = a method missing a check: fail loudly
                    if lab not in SUBSET | NA or t in c.get(src[t], {})}
    groups = {f: [t for t in ids if meta[t]["family"] == f] for f in FAMS}
    groups["non-arm"] = [t for t in ids if meta[t]["family"] != "arm"]
    groups["all"] = ids
    out = {"n": len(ids), "n_heldout": len(held), "dropped_unrun": len(held) - len(ids), "table": {}, "mcnemar": {}}
    for g, ts in groups.items():
        out["table"][g] = {}
        for lab, _, _ in METHODS:
            tl = [t for t in ts if t in res[lab]]
            k = sum(res[lab][t] for t in tl)
            out["table"][g][lab] = {"pass": k, "n": len(tl), "rate": k / max(len(tl), 1), "ci": wilson(k, len(tl))}
        out["mcnemar"][g] = {f"SFT3_vs_{b}": mcnemar([res["SFT3"][t] for t in ts], [res[b][t] for t in ts])
                             for b in ("SFT2", "nn_retrieval")}
        for a in ("pi0.5 fine-tuned", "pi0.5 zero-shot", "nav_stack", "default stack", "default stack (full speed)"):
            tl = [t for t in ts if t in res[a]]
            out["mcnemar"][g].update({f"{a}_vs_{b}": mcnemar([res[a][t] for t in tl], [res[b][t] for t in tl])
                                      for b in ("SFT3", "nn_retrieval")})
        out["mcnemar"][g].update({f"few_shot_vs_{b}": mcnemar([res["few_shot"][t] for t in ts], [res[b][t] for t in ts])
                                  for b in ("SFT3", "nn_retrieval", "zero_shot")})
        out["mcnemar"][g].update({f"frontier_vs_{b}": mcnemar([res["gpt-6.1-sol few-shot"][t] for t in ts], [res[b][t] for t in ts])
                                  for b in ("SFT3", "few_shot")})
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
    for g in groups:
        row = " ".join(f"{lab} {out['table'][g][lab]['pass']}/{out['table'][g][lab]['n']}" for lab, _, _ in METHODS)
        mc = out["mcnemar"][g]
        print(f"{g:12s} {row} | vs SFT2 {mc['SFT3_vs_SFT2']['a_only']}/{mc['SFT3_vs_SFT2']['b_only']} "
              f"p={mc['SFT3_vs_SFT2']['p']:.3g} | vs nn {mc['SFT3_vs_nn_retrieval']['a_only']}/"
              f"{mc['SFT3_vs_nn_retrieval']['b_only']} p={mc['SFT3_vs_nn_retrieval']['p']:.3g}")

    FIG.mkdir(parents=True, exist_ok=True)
    gl = FAMS + ["non-arm", "all"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / len(METHODS)
    for i, (lab, _, col) in enumerate(METHODS):
        xs = [g + (i - (len(METHODS) - 1) / 2) * w for g in range(len(gl))]
        ys = [out["table"][g][lab]["rate"] for g in gl]
        lo = [max(0.0, y - out["table"][g][lab]["ci"][0]) for g, y in zip(gl, ys)]
        hi = [max(0.0, out["table"][g][lab]["ci"][1] - y) for g, y in zip(gl, ys)]
        ok = [out["table"][g][lab]["n"] > 0 and not (lab in NA and g == "all") for g in gl]  # N/A groups: no bar, no error bar
        ys = [y if o else 0.0 for y, o in zip(ys, ok)]
        ax.bar(xs, ys, w, color=col, label=lab + (" (subset)" if lab in SUBSET else ""))
        ax.errorbar([x for x, o in zip(xs, ok) if o], [y for y, o in zip(ys, ok) if o],
                    yerr=[[v for v, o in zip(lo, ok) if o], [v for v, o in zip(hi, ok) if o]], fmt="none",
                    ecolor="#2d3748", lw=0.8, capsize=1.5)
        for x, o in zip(xs, ok):
            if not o:
                ax.text(x, 0.01, "n/a", rotation=90, ha="center", va="bottom", fontsize=6, color=col)
    ax.set_xticks(range(len(gl)))
    ax.set_xticklabels([f"{g}\nn={len(groups[g])}" for g in gl])
    ax.set_ylabel("heldout pass rate")
    ax.set_ylim(0, 1.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=(len(METHODS) + 1) // 2, loc="upper center", bbox_to_anchor=(0.5, 1.25), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "val_compare.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

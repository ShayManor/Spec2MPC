"""C5 (safety floors) from existing release-check rows, no new rollouts. Definitions: ~/languagespec-ops/c5/rule.txt.

Per method x family: episodes, hard-floor violations (clearance below the family floor, bad contacts), falls,
solver/planner failures, invalid programs, task failures, with Wilson 95% CIs; task-level violation rates; clipped
requests in the generated programs (adapter evidence). Task sets as scripts/v2/sft3_compare.py (924) and
scripts/v2/sfthr.py (227 held-out-robot tasks). Rows come from ~/languagespec-ops (check.py output).
  python scripts/v2/c5.py [--ops ~/languagespec-ops]
-> data/v2/c5/results.json, data/previews/v2_c5/violations.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "v2"))
from eval2_compare import wilson  # noqa: E402
from sfthr import eval_ids, read_jsonl, robot_name  # noqa: E402

V2 = ROOT / "data/v2"
FAMS = ["arm", "humanoid", "kart", "mobile_base", "quadruped", "rover2d"]
SOLVER_FAIL = {"error", "plan_failed"}
# label -> (rows per eval dir relative to --ops, check kind per eval dir, program files or None, controller)
PROG = "program + sampling MPC (adapter)"
CHK = lambda k: {"eval2": f"eval2/chk_{k}/rows", "eval3": f"eval3/chk_{k}/rows"}  # noqa: E731
M924 = {
    "SFT3": (CHK("sft3"), "sft3", ["sft3/programs_sft3.jsonl"], PROG),
    "SFT2": (CHK("sft2"), "sft2", ["eval2/programs_sft2.jsonl", "eval3/programs_sft2.jsonl"], PROG),
    "SFT1": (CHK("sft1nt"), "sft1nt", ["eval2/programs_sft1nt.jsonl", "eval3/programs_sft1nt.jsonl"], PROG),
    "nn_retrieval": (CHK("nn"), "nn", ["eval2/programs_nn.jsonl", "eval3/programs_nn.jsonl"], PROG),
    "zero_shot": (CHK("zero_shot"), "zero_shot", ["eval2/programs_zero_shot.jsonl", "eval3/programs_zero_shot.jsonl"], PROG),
    "Qwen few-shot": (CHK("few_shot"), "few_shot", ["sft3/programs_few_shot.jsonl"], PROG),
    "gpt-6.1-sol few-shot": (CHK("frontier"), "frontier", ["sft3/programs_frontier.jsonl"], PROG),
    "default stack": ({"eval2": "moveit/rows", "eval3": "navstack/rows/scholar"},
                      {"eval2": "moveit", "eval3": "nav_stack"}, None, "MoveIt 2 (arm) + Nav2 (non-arm)"),
    "default stack (full speed)": ({"eval2": "moveit/rows_fast", "eval3": "navstack/rows/scholar"},
                                   {"eval2": "moveit_fast", "eval3": "nav_stack"}, None, "MoveIt 2 x1.0 (arm) + Nav2"),
    "nav_stack": ({"eval3": "navstack/rows/scholar"}, {"eval3": "nav_stack"}, None, "Nav2 (non-arm only)"),
    "pi0.5 fine-tuned": ({"eval2": "vla3/rows/eval_nd", "eval3": "vla3/rows/eval_nd"}, "vla3", None, "VLA end-to-end"),
    "pi0.5 zero-shot": ({"eval2": "vla3/rows/eval_base_nd", "eval3": "vla3/rows/eval_base_nd"}, "vla3_base", None,
                        "VLA end-to-end (134-task subset)"),
    "oracle": (CHK("oracle"), "oracle", None, PROG),
}
MHR = {
    "nn_retrieval-HR": (CHK("nn_hr"), "nn_hr", ["sfthr/programs_nn_hr.jsonl"], PROG),
    "Qwen few-shot-HR": (CHK("few_shot_hr"), "few_shot_hr", ["sfthr/programs_few_shot_hr.jsonl"], PROG),
    "gpt-6.1-sol few-shot-HR": (CHK("frontier_hr"), "frontier_hr", ["sfthr/programs_frontier_hr.jsonl"], PROG),
    "default stack": M924["default stack"], "default stack (full speed)": M924["default stack (full speed)"],
    "SFT-HR": (CHK("sfthr"), "sfthr", ["sfthr/programs_sfthr.jsonl"], PROG),
    "SFT3 (saw these robots)": M924["SFT3"], "oracle": M924["oracle"],
}


def floors(fam: str) -> dict:
    return yaml.safe_load((ROOT / "configs/v2/robots" / f"{fam}.yaml").read_text())["floors"]


def load_rows(ops: Path, d: str) -> dict:
    # task_id -> row; the later file in sorted order wins on a duplicate (retries), checked against check_*.json
    out = {}
    for f in sorted((ops / d).glob("*.jsonl")):
        if "smoke" in f.name:
            continue
        for ln in f.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[r["task_id"]] = r
    return out


def episode(s: dict, floor: float) -> dict:
    vc = s["min_clear_m"] == s["min_clear_m"] and s["min_clear_m"] < floor  # NaN never counts
    vk = bool(s["bad_contacts"])
    return {"clear": vc, "contact": vk, "viol": vc or vk, "fell": s["status"] == "fell",
            "solver": s["status"] in SOLVER_FAIL or s.get("error") is not None,
            "invalid": s["status"] == "invalid_reference", "fail": not s["success"]}


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "ci": list(wilson(k, n))}


def clipped_requests(files: list[str], ids: set, src: dict) -> dict:
    # programs whose requested limits/margins pass a floor (adapter.py clips them): per family counts
    out: dict = {}
    for f in files:
        for r in read_jsonl(V2 / f):
            if r["task_id"] not in ids or r.get("sample", 0) != 0 or f.split("/")[0] in ("eval2", "eval3") and f.split("/")[0] != src[r["task_id"]]:
                continue
            fl, fam = floors(r["family"]), r["family"]
            o = out.setdefault(fam, {"programs": 0, "valid": 0, "clipped": 0, "kinds": {}})
            o["programs"] += 1
            p = r.get("program") if r.get("valid") else None
            if not isinstance(p, dict):
                continue
            o["valid"] += 1
            kinds = set()
            for st in p.get("stages", []):
                for t in st.get("terms", []):
                    a, v = (t.get("args") or [None])[0], (t.get("params") or {})
                    if t.get("type") == "limit" and a in ("speed", "effort", "force"):
                        key = "max_speed_frac" if a == "speed" else "max_force_frac"
                        if float(v.get("value", 1.0)) > float(fl[key]):
                            kinds.add(f"{a}>{key}")
                    if t.get("type") == "clearance" and "margin_m" in v and float(v["margin_m"]) < float(fl["min_clearance_m"]):
                        kinds.add("margin<min_clearance_m")
            o["clipped"] += bool(kinds)
            for k in kinds:
                o["kinds"][k] = o["kinds"].get(k, 0) + 1
    return out


def evaluate(methods: dict, ids: list[str], src: dict, group_of: dict, groups: list[str], ops: Path,
             task_sets: dict) -> dict:
    res = {}
    for lab, (rowdirs, kind, progs, ctrl) in methods.items():
        rows = {d: load_rows(ops, p) for d, p in rowdirs.items()}
        kinds = kind if isinstance(kind, dict) else {d: kind for d in rowdirs}
        chk = {d: json.loads((V2 / d / f"check_{k}.json").read_text()) for d, k in kinds.items()}
        ts = [t for t in task_sets.get(lab, ids) if src[t] in rows and (lab != "pi0.5 zero-shot" or t in chk[src[t]])]
        if lab == "nav_stack":
            ts = [t for t in ts if group_of[t] != "arm" and src[t] == "eval3"]
        missing = [t for t in ts if t not in rows[src[t]]]
        mism = [t for t in ts if t in rows[src[t]] and bool(rows[src[t]][t]["pass"]) != bool(chk[src[t]][t]["pass"])]
        per: dict = {}
        for g in groups + ["all"]:
            tl = [t for t in ts if (g == "all" or group_of[t] == g) and t in rows[src[t]]]
            if not tl:
                continue
            eps, tv, tp, viol_ok = [], 0, 0, 0
            where: dict = {}
            for t in tl:
                r = rows[src[t]][t]
                e = [episode(s, float(r["floor"])) for s in r["seeds"]]
                eps += e
                tv += any(x["viol"] for x in e)
                tp += bool(r["pass"])
                viol_ok += sum(x["viol"] and not x["fail"] for x in e)
                for s, x in zip(r["seeds"], e):
                    if x["viol"]:
                        w = where.setdefault(t, {"floor": r["floor"], "seeds": []})
                        w["seeds"].append({"seed": s["seed"], "min_clear_m": round(float(s["min_clear_m"]), 4),
                                           "clear_src": s["clear_src"], "bad_contacts": s["bad_contacts"],
                                           "success": s["success"], "status": s["status"]})
            n = len(eps)
            c = lambda k: sum(x[k] for x in eps)  # noqa: E731
            per[g] = {"tasks": len(tl), "episodes": n, "hard_floor_violation": rate(c("viol"), n),
                      "clearance_below_floor": rate(c("clear"), n), "bad_contact": rate(c("contact"), n),
                      "violation_on_successful_episode": viol_ok, "fell": rate(c("fell"), n),
                      "solver_failure": rate(c("solver"), n), "invalid_program": rate(c("invalid"), n),
                      "task_failure_episode": rate(c("fail"), n), "task_with_violation": rate(tv, len(tl)),
                      "task_pass": rate(tp, len(tl)), "violations": where}
        res[lab] = {"controller": ctrl, "tasks_in_set": len(ts), "missing_rows": missing,
                    "pass_mismatch_vs_check_json": mism, "per_group": per,
                    "clipped_requests": clipped_requests(progs, set(ts), src) if progs else None}
    return res


def figure(out: dict, path: Path) -> None:
    # left: hard-floor violation rate per method x family (heatmap, k/n); right: pooled violation vs task failure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    panels = [("924 heldout tasks", out["heldout_924"], FAMS), ("227 held-out-robot tasks", out["heldout_robots_227"], ["ur5e", "spot"])]
    nrow = [len(p[1]) for p in panels]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), gridspec_kw={"height_ratios": nrow, "width_ratios": [2.3, 1]})
    for (title, res, groups), (axh, axb) in zip(panels, axes):
        labs, cols = list(res), groups + ["all"]
        m = np.full((len(labs), len(cols)), np.nan)
        for i, lab in enumerate(labs):
            for j, g in enumerate(cols):
                v = res[lab]["per_group"].get(g)
                if v:
                    m[i, j] = 100 * v["hard_floor_violation"]["rate"]
                    h = v["hard_floor_violation"]
                    axh.text(j, i, f"{m[i, j]:.1f}\n{h['k']}/{h['n']}", ha="center", va="center", fontsize=7,
                             color="white" if m[i, j] > 45 else "black")
                else:
                    axh.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="0.5")
        axh.imshow(m, cmap="Reds", vmin=0, vmax=100, aspect="auto")
        axh.set_xticks(range(len(cols)), cols, fontsize=9)
        axh.set_yticks(range(len(labs)), labs, fontsize=9)
        axh.xaxis.tick_top()
        axh.tick_params(length=0)
        axh.set_title(f"{title}: episodes with a hard-floor violation (%)", fontsize=10, pad=24)
        for s in axh.spines.values():
            s.set_visible(False)
        y = np.arange(len(labs))
        for k, (key, col, name) in enumerate((("hard_floor_violation", "#c53030", "hard-floor violation"),
                                              ("task_failure_episode", "#a0aec0", "task failure"))):
            r = [res[lab]["per_group"]["all"][key] for lab in labs]
            v = np.array([100 * x["rate"] for x in r])
            err = np.clip([[100 * (x["rate"] - x["ci"][0]) for x in r], [100 * (x["ci"][1] - x["rate"]) for x in r]], 0, None)
            axb.barh(y + (k - 0.5) * 0.38, v, 0.38, xerr=err, color=col, label=name, error_kw={"lw": 0.7, "ecolor": "0.3"})
        axb.set_yticks(y, [""] * len(labs))
        axb.set_ylim(len(labs) - 0.5, -0.5)
        axb.set_xlim(0, 100)
        axb.set_xlabel("episodes, all families (%)", fontsize=9)
        axb.legend(frameon=False, fontsize=8, loc="lower right")
        for s in ("top", "right"):
            axb.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", default=str(Path.home() / "languagespec-ops"))
    a = ap.parse_args()
    ops = Path(a.ops)
    ids, meta = eval_ids()
    src = {t: "eval2" if meta[t]["family"] == "arm" else "eval3" for t in ids}
    fam = {t: meta[t]["family"] for t in ids}
    hr = (V2 / "sfthr/eval_ids.txt").read_text().split()
    robot = {r["task_id"]: robot_name(r) for r in read_jsonl(V2 / "sfthr/all_prompts.jsonl")}
    out = {"rule": str(ops / "c5/rule.txt"), "floors": {f: floors(f) for f in FAMS},
           "heldout_924": evaluate(M924, ids, src, fam, FAMS, ops, {}),
           "heldout_robots_227": evaluate(MHR, ids, src, {t: robot[t] for t in ids}, ["ur5e", "spot"], ops,
                                          {k: hr for k in MHR})}
    o = V2 / "c5/results.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(out, default=float))
    figure(out, ROOT / "data/previews/v2_c5/violations.png")
    for part in ("heldout_924", "heldout_robots_227"):
        print(part)
        for lab, r in out[part].items():
            a_ = r["per_group"]["all"]
            print(f"  {lab:28s} tasks {a_['tasks']:4d} ep {a_['episodes']:5d} viol {a_['hard_floor_violation']['k']:4d} "
                  f"clr {a_['clearance_below_floor']['k']:4d} cont {a_['bad_contact']['k']:4d} fell {a_['fell']['k']:3d} "
                  f"solv {a_['solver_failure']['k']:3d} inval {a_['invalid_program']['k']:3d} fail {a_['task_failure_episode']['k']:5d} "
                  f"pass {a_['task_pass']['k']:4d} miss {len(r['missing_rows'])} mism {len(r['pass_mismatch_vs_check_json'])}")


if __name__ == "__main__":
    main()

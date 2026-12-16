"""T46 release check over current-code replays (replay_t24.py <stem>_s<k> or ctrep.py <stem>__s<k>).
  python check.py --rep DIR --stems FILE --family FAM --split SPLIT --seeds N --out ROWS.jsonl [--trueclr J.json]
                  [--bn BOTTLENECK_TXT]
Release rule (coordinator, T19/T20/T24/T41/T43): N/N seeds succeed AND per-seed min clearance >= family floor AND
no robot contact with a non-target obstacle. Clearance: arm/mm the T19 geom metric (clearance_m/<entity> minus the
card's subjects, release_check.py); rover2d the geomclr_mv.py true clearance when given, else the logged geom
metric; other families the logged min_clearance_m. Contacts: arm/mm robot contact events with any object but the
target (its attached children and parent bodies), table_0 and floor (release_check.py); other families obstacle_contact_steps
(spec2mpc.oracle.search, floor/world/payload_0 excluded). One JSONL row per card, with a failure class."""
import argparse, collections, json, os
from pathlib import Path
import numpy as np
from spec2mpc.core import load_json
from spec2mpc.oracle.search import NOT_OBSTACLES, ground_truth_scene, localize_card
from spec2mpc.rubric.v2.graded import clearance_subjects
try:  # T53: skip the card's subjects, destinations and supports, as the contact rule does
    from spec2mpc.rubric.v2.graded import release_clearance_exempt
except ImportError:  # older code snapshots
    def release_clearance_exempt(preds):
        from spec2mpc.rubric.v2.predicates import normalize
        dest = {x[1] for n, x, _ in map(normalize, preds) if n in ("on", "set_down", "inside", "in_region", "tipped") and len(x) > 1}
        return clearance_subjects(preds) | dest | {"table_0", "counter_0", "floor", "world"}

ROOT = Path(os.environ.get("SPEC2MPC_ROOT", "."))
TARGET_PREDS = ("in_region", "at", "kept_on", "held", "on", "open_frac", "at_pose")
ARM_SUPPORTS = ("table_0", "floor")
ap = argparse.ArgumentParser()
ap.add_argument("--rep", required=True); ap.add_argument("--stems", required=True); ap.add_argument("--family", required=True)
ap.add_argument("--split", required=True); ap.add_argument("--seeds", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--trueclr", default=""); ap.add_argument("--bn", default="")
a = ap.parse_args()
R = Path(a.rep)
import yaml
FLOOR = float(yaml.safe_load((ROOT / "configs/v2/robots" / f"{a.family}.yaml").read_text())["floors"]["min_clearance_m"])
tc = {}
if a.trueclr and Path(a.trueclr).exists():
    for r in json.loads(Path(a.trueclr).read_text()):
        tc[(r["task_id"], r["seed"])] = r
bn = {}
if a.bn and Path(a.bn).exists():
    bn = {f"world_{w}": float(v) for w, v in (ln.split() for ln in Path(a.bn).read_text().splitlines() if ln.strip())}


def files(st, s):
    for j in (R / f"{st}_s{s}.json", R / f"{st}__s{s}.json"):
        if j.exists():
            return j, j.with_suffix(".npz")
    return None, None


rows = []
for st in Path(a.stems).read_text().split():
    card = localize_card(load_json(ROOT / "data/v2/cards" / a.split / f"{st}.json"))
    arm = a.family in ("arm", "mobile_manipulator")
    target = next((p["args"][0] for p in card.test.predicates if p["pred"] in TARGET_PREDS), None) if arm else None
    gt = ground_truth_scene(card)
    targets = gt.attached(target) if target else set()
    par = {e.id: e.parent for e in gt.entities}
    while target and par.get(target):  # and the target's own body chain (a handle's drawer: pushing it shut is no obstacle hit)
        target = par[target]; targets.add(target)
    subj = release_clearance_exempt(card.test.predicates)
    seeds, missing = [], []
    for s in range(a.seeds):
        jp, zp = files(st, s)
        if jp is None or not zp.exists():
            missing.append(s); continue
        j = json.loads(jp.read_text()); z = np.load(zp, allow_pickle=True)  # our own replay output, not untrusted
        cont = j["contacts"] if "contacts" in j else json.loads(str(z["contacts_json"])) if "contacts_json" in z.files else []
        if arm:
            # every subject and what it starts on may be touched (spec2mpc.oracle.search.release_targets)
            subjs = {p["args"][0] for p in card.test.predicates if p["pred"] in TARGET_PREDS and p["args"]}
            targets_s = set(targets).union(*(gt.attached(x) for x in subjs))
            for c in (cont[0] if cont is not None and len(cont) else []):
                for x, y in ((c[0], c[1]), (c[1], c[0])):
                    if x.split(":")[0] in subjs and not y.startswith("robot"):
                        targets_s.add(y.split(":")[0])
            per = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("clearance_m/") and k.split("/", 1)[1] not in subj | targets_s}
            if per:
                e = min(per, key=lambda k: float(np.min(per[k]))); mc, ce = float(np.min(per[e])), e
            elif any(k.startswith("clearance_m/") for k in z.files):  # every logged entity exempt (arm_release)
                mc, ce = float("inf"), "all_exempt"
            else:
                mc, ce = float(np.min(z["min_clearance_m"])), "min_clearance_m"
            ev, prev = collections.Counter(), set()
            for stp in cont:
                cur = {o for c in stp for r_, o in ((c[0], c[1]), (c[1], c[0]))
                       if r_.startswith("robot") and not o.startswith("robot") and o not in targets_s}
                for o in cur - prev:
                    ev[o] += 1
                prev = cur
            bad = {o: n for o, n in ev.items() if o not in ARM_SUPPORTS}
        else:
            t = tc.get((st, s))
            mc = float(t["true_min_clear_m"]) if t else float(np.min(z["min_clearance_m"])) if "min_clearance_m" in z.files else float(j.get("min_clearance_m", np.nan))
            ce = "true" if t else "logged"
            ev = collections.Counter()
            for stp in cont:
                for c in stp:
                    x, y = c[0], c[1]
                    if ("robot:" in x) != ("robot:" in y) and x not in NOT_OBSTACLES and y not in NOT_OBSTACLES:
                        ev[y if "robot:" in x else x] += 1
            bad = dict(ev)
            if not cont and j.get("obstacle_contacts"):  # ctrep.py rows log only the count
                bad = {"obstacle": int(j["obstacle_contacts"])}
        failed = sorted(k for k, v in (j.get("per_predicate") or {}).items() if not v)
        seeds.append({"seed": s, "success": bool(j["success"]), "score": float(j["score"]), "status": j.get("status"),
                      "error": j.get("error"), "min_clear_m": mc, "clear_src": ce, "bad_contacts": bad,
                      "failed_preds": failed, "sim_s": j.get("sim_s")})
    ok = not missing and all(x["success"] and x["min_clear_m"] >= FLOOR and not x["bad_contacts"] for x in seeds)
    cls = "pass"
    if missing:
        cls = "replay_missing"
    elif not ok:
        if any(x["error"] or x["status"] == "error" for x in seeds):
            cls = "replay_error"
        elif not all(x["success"] for x in seeds):
            fp = collections.Counter(p.split(":", 1)[1] for x in seeds if not x["success"] for p in x["failed_preds"])
            n = sum(x["success"] for x in seeds)
            cls = f"rubric_fail {n}/{a.seeds} " + ",".join(p for p, _ in fp.most_common(3)) if fp else f"rubric_fail {n}/{a.seeds} score_only"
            if any(x["status"] == "fell" for x in seeds):
                cls += " fell"
        elif any(x["bad_contacts"] for x in seeds):
            cls = "contact " + ",".join(sorted({o for x in seeds for o in x["bad_contacts"]}))
        else:
            cls = f"below_floor {min(x['min_clear_m'] for x in seeds):.3f}<{FLOOR}"
        w = st.split("__")[1] if st.startswith("barn__") else None
        if w in bn and bn[w] < 0.40:
            cls = f"infeasible_geom bottleneck {bn[w]:.3f} ({cls})"
    rows.append({"stem": st, "task_id": card.public.task_id, "family": a.family, "split": a.split, "floor": FLOOR,
                 "n_seeds": a.seeds, "n_success": sum(x["success"] for x in seeds), "pass": ok, "cls": cls, "seeds": seeds})
    print(st, cls, [(x["success"], round(x["score"], 3), round(x["min_clear_m"], 3)) for x in seeds], flush=True)
with open(a.out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, default=float) + "\n")

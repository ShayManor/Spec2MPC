import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/depot/labi/data/manors_vlc_v6/eval/spot_arm_demo")
sys.path.insert(0, "/depot/labi/data/manors_vlc_v6/eval/spot_hierfix_v2/code_head_spotfix_v2")
sys.path.insert(0, "/depot/labi/data/manors_vlc_v6/eval/unified_verifier")

from pgov import is_confident_pass, rank_unified_outcome, select_pgov_heuristic
from spec2mpc.core import Program, from_jsonable
from spot_arm_controller import SpotArmLabController

DEMO_DIR = Path("/depot/labi/data/manors_vlc_v6/eval/spot_arm_demo")


def eval_one(item):
    cand, cmd, scene = item
    ctrl = SpotArmLabController()
    prog = Program.from_json(cand["program"])
    res = ctrl.run_program(prog, command=cmd, scene=scene)
    out = dict(res["pgov_outcome"])
    out["slot"] = cand["cid"]
    out["sample_count"] = cand["sample_count"]
    out["sample_frac"] = round(cand["sample_count"] / 9.0, 4)
    out["is_greedy"] = cand["is_greedy"]
    return cand["cid"], res, out


def main():
    t0 = time.time()
    data = json.loads((DEMO_DIR / "vlc_candidates.json").read_text())
    cmd = data["command"]
    scene = from_jsonable(data["scene"])
    cands = data["unique_candidates"]

    with ProcessPoolExecutor(max_workers=min(len(cands), 7)) as ex:
        results = list(ex.map(eval_one, [(c, cmd, scene) for c in cands]))

    outcomes = []
    full_map = {}
    for cid, res, out in results:
        full_map[cid] = res
        outcomes.append(out)
        ok_pgov = is_confident_pass(out, cmd, family="mobile_manipulator")
        rk = rank_unified_outcome(out, cmd, family="mobile_manipulator")
        print(
            f"[{cid}] count={out['sample_count']} greedy={out['is_greedy']} "
            f"fell={res['fell']} cols={res['n_obstacle_collisions']} min_clr={res['min_clearance_m']:.3f} "
            f"lift={res['cup_lift_off_table_a_m']:.3f} carry={res['cup_carry_dist_m']:.3f} "
            f"tray_dxy={res['cup_to_tray_dxy_m']:.3f} cup_z={res['cup_end_xyz'][2]:.3f} "
            f"tilt={res['cup_tilt_deg']:.1f} on_tray={res['cup_on_tray']} "
            f"pgov_pass={ok_pgov} rank={tuple(round(x, 3) if isinstance(x, float) else x for x in rk)}",
            flush=True,
        )

    best_out = max(outcomes, key=lambda o: rank_unified_outcome(o, cmd, family="mobile_manipulator"))
    heur_out = select_pgov_heuristic(outcomes, cmd, family="mobile_manipulator")
    win_cid = best_out["slot"]
    win_cand = next(c for c in cands if c["cid"] == win_cid)
    win_res = full_map[win_cid]
    print(f"\nPGOV Winner: {win_cid} (heuristic={heur_out['slot']}) in {time.time()-t0:.1f}s", flush=True)

    prog_out = {
        "command": cmd,
        "selected_candidate_id": win_cid,
        "heuristic_candidate_id": heur_out["slot"],
        "selection_method": "pgov.rank_unified_outcome",
        "model": data["model"],
        "adapter": data["adapter"],
        "sample_count": win_cand["sample_count"],
        "total_samples": data["n_total"],
        "program": win_cand["program"],
        "program_text": win_cand["program_text"],
        "physics_metrics": win_res,
        "all_candidates_summary": [
            {
                "cid": cid,
                "sample_count": out["sample_count"],
                "is_greedy": out["is_greedy"],
                "fell": res["fell"],
                "n_obstacle_collisions": res["n_obstacle_collisions"],
                "min_clearance_m": res["min_clearance_m"],
                "cup_lift_off_table_a_m": res["cup_lift_off_table_a_m"],
                "cup_carry_dist_m": res["cup_carry_dist_m"],
                "cup_to_tray_dxy_m": res["cup_to_tray_dxy_m"],
                "cup_on_tray": res["cup_on_tray"],
                "pgov_confident_pass": is_confident_pass(out, cmd, family="mobile_manipulator"),
                "pgov_rank": list(rank_unified_outcome(out, cmd, family="mobile_manipulator")),
            }
            for cid, res, out in results
        ],
    }
    (DEMO_DIR / "spot_arm_vlc_program.json").write_text(json.dumps(prog_out, indent=2))
    print("Saved spot_arm_vlc_program.json", flush=True)


if __name__ == "__main__":
    main()

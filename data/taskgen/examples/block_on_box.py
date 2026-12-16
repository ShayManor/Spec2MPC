"""Put a small block on top of the larger box. Source: GenSim place-block-on-box style tasks."""
from spec2mpc.taskgen.api import *

NAME = "block_on_box"
FAMILIES = ("arm",)
SCENE = "tabletop"  # existing scene kind: table with two blocks, mug, peg, box, plate, hole block, two zones
OVERHEAD_S = 4.0
HORIZON_S = 25.0
TEMPLATES = ("put the {obj} on top of the {target}", "set the {obj} on the {target}")


def build(s, r, robot):
    blk = ["block_0", "block_1"][int(r.integers(2))]
    preds = [P("on", blk, "box_0", tol_m=0.015), P("set_down", blk, "box_0", max_drop_m=0.03, max_impact_mps=0.77)]
    return Built(preds, blk, manip_dist(s, blk, "box_0"), {"obj": label(s, blk), "target": label(s, "box_0")},
                 others(s, {blk, "box_0"}), blk)


def programs(card, s, robot):
    # the oracle's generic seeds already chain grasp + carry for an "on" goal; add a slower, higher carry
    blk = next(d["args"][0] for d in card.test.predicates if d["pred"] == "on")
    gz = GRASP_Z.get(robot.name, 0.05) + max(ext(s, blk)[2] - 0.035, 0.0)
    g = Goal(blk, "box_0", np.array([0.0, 0.0, ext(s, "box_0")[2] + ext(s, blk)[2] + 0.005]), "place")
    return [Program(grasp_stages(blk, s, gz, lift=0.2, slow_k=1.5) + carry_stages(g, s, gz, ext(s, blk)[2], True))]

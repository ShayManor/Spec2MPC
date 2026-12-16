"""Sort two colored blocks onto matching colored coaster pads."""
from spec2mpc.taskgen.api import *

NAME = "two_block_color_sort"
FAMILIES = ("arm",)
NEEDS_GRIPPER = True
SCENE = "new"
OVERHEAD_S = 6.0
HORIZON_S = 40.0
TEMPLATES = (
    "sort the {obj} onto the {target} and the {obj2} onto the {target2}",
    "place each block on its matching coaster: {obj} on the {target} and {obj2} on the {target2}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    px = min(tx + 0.06, 0.76 * reach)
    sx = max(0.33, px - 0.13)
    c0, c1 = b.color(), b.color()
    ys = (-0.105, 0.105)
    for k, (c, y) in enumerate(zip((c0, c1), ys)):
        b.fixture(
            f"pad_{k}", f"{c} coaster",
            (px + float(r.uniform(-0.01, 0.01)), y + float(r.uniform(-0.01, 0.01)), tz + 0.005),
            (0.055, 0.055, 0.005), rgba=(*COLORS[c], 1.0),
        )
    # Place matching-color blocks on swapped sides so sorting requires crossing or clear transfer.
    b.obj("block", 0, (sx + float(r.uniform(-0.01, 0.01)), ys[1] + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0, color=c0)
    b.obj("block", 1, (sx + float(r.uniform(-0.01, 0.01)), ys[0] + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0, color=c1)


def build(s, r, robot):
    order = [0, 1]
    if int(r.integers(2)):
        order.reverse()
    preds = []
    for k in order:
        blk, pad = f"block_{k}", f"pad_{k}"
        preds.extend([
            P("on", blk, pad, tol_m=0.02),
            P("set_down", blk, pad, max_drop_m=0.03, max_impact_mps=0.77),
            P("upright", blk, tol_rad=0.2),
        ])
    d = sum(manip_dist(s, f"block_{k}", f"pad_{k}") for k in order)
    return Built(
        preds, f"block_{order[0]}", d,
        {"obj": label(s, f"block_{order[0]}"), "target": label(s, f"pad_{order[0]}"),
         "obj2": label(s, f"block_{order[1]}"), "target2": label(s, f"pad_{order[1]}")},
        [], f"block_{order[0]}",
    )


def programs(card, s, robot):
    pairs = [(d["args"][0], d["args"][1]) for d in card.test.predicates if d["pred"] == "on"]
    out = []
    for rev, lift, slow, w_rot in ((False, 0.16, 1.0, 100.0), (True, 0.18, 1.15, 12.0), (False, 0.20, 1.3, 12.0)):
        seq = list(reversed(pairs)) if rev else list(pairs)
        stages = []
        for blk, pad in seq:
            gz = GRASP_Z.get(robot.name, 0.0) + max(ext(s, blk)[2] - 0.035, 0.0)
            g = Goal(blk, pad, np.array([0.0, 0.0, ext(s, pad)[2] + ext(s, blk)[2] + 0.005]), "place")
            stages += grasp_stages(blk, s, gz, lift=lift, slow_k=slow) + carry_stages(g, s, gz, ext(s, blk)[2], True)
        if w_rot < 50.0:
            stages = [st([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                          if t.type == "relative_pose" else t for t in s_.terms], s_.until) for s_ in stages]
        out.append(Program(stages))
    return out

"""Arrange movable blocks around a protected central block."""
from spec2mpc.taskgen.api import *

NAME = "surround_protected_block"
FAMILIES = ("arm",)
SCENE = "new"
OVERHEAD_S = 12.0
HORIZON_S = 75.0
TEMPLATES = (
    "place each of the {objects} on the spot of its own color around the {target} without moving it",
    "surround the {target} by putting each of the {objects} on its matching colored spot, leaving it in place",
)


def scene(b, robot):
    tx, top, half = table(b, robot)
    r = b.rng
    # block_k goes to spot_(2, 1, 0)[k]; each spot shares its block's color so the command states the mapping
    colors = ("green", "yellow", "purple")
    center = np.array([tx - 0.05, 0.0])
    center += r.uniform(-0.008, 0.008, 2)
    b.obj("block", 3, center, top, color="red")

    # A sparse surrounding pattern leaves room for a top-down grasp at every spot.
    rotation = float(r.uniform(-0.12, 0.12))
    for k in range(3):
        angle = rotation + k * 2.0 * np.pi / 3.0
        xy = center + 0.14 * np.array([np.cos(angle), np.sin(angle)])
        c = colors[(2, 1, 0)[k]]
        b.region(f"spot_{k}", f"{c} spot", (*xy, top + 0.002),
                 (0.045, 0.045, 0.002), ground=True, flat=True,
                 rgba=(*COLORS[c], 0.45))

    # Sources are separated from the central block and from every destination.
    starts = ((tx - 0.19, -0.28), (tx - 0.19, 0.28), (tx + 0.08, 0.28))
    for k, xy in enumerate(starts):
        jitter = r.uniform(-0.008, 0.008, 2)
        b.obj("block", k, np.asarray(xy) + jitter, top,
              yaw=float(r.uniform(-0.15, 0.15)), color=colors[k])


def build(s, r, robot):
    preds = []
    for k in range(3):
        preds.extend([
            P("in_region", f"block_{k}", f"spot_{(2, 1, 0)[k]}", rest=True),
            P("on", f"block_{k}", "table_0", tol_m=0.015),
        ])
    preds.append(P("undisturbed", "block_3", tol_m=0.012))
    distance = sum(manip_dist(s, f"block_{k}", f"spot_{(2, 1, 0)[k]}")
                   for k in range(3))
    return Built(preds, "ee", distance,
                 {"objects": "green, yellow and purple blocks", "target": label(s, "block_3")},
                 ["block_3"])


def programs(card, s, robot):
    assignments = []
    for pred in card.test.predicates:
        if pred["pred"] == "in_region":
            assignments.append(tuple(pred["args"][:2]))

    out = []
    variants = (
        ((0, 1, 2), 0.17, 1.0),
        ((2, 1, 0), 0.20, 1.2),
        ((1, 0, 2), 0.23, 1.4),
    )
    for order, lift, slow in variants:
        stages = []
        for index in order:
            obj, target = assignments[index]
            h = float(ext(s, obj)[2])
            gz = GRASP_Z.get(robot.name, 0.05) + max(h - 0.035, 0.0)
            # Goal offsets are relative to the marker's centre, not its top.
            dz = float(pos(s, "table_0")[2] + ext(s, "table_0")[2]
                       + h + 0.003 - pos(s, target)[2])
            goal = Goal(obj, target, np.array([0.0, 0.0, dz]), "place")
            stages += grasp_stages(obj, s, gz, lift=lift, slow_k=slow)
            stages += carry_stages(goal, s, gz, h, True)
        out.append(Program(stages))
    return out

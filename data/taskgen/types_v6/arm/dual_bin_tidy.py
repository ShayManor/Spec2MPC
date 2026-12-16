"""Tidy two distinct objects into separate walled tabletop bins."""
from spec2mpc.taskgen.api import *

NAME = "dual_bin_tidy"
FAMILIES = ("arm",)
NEEDS_GRIPPER = True
SCENE = "new"
OVERHEAD_S = 6.0
HORIZON_S = 40.0
TEMPLATES = (
    "put the {obj} inside the {bin1} and the {obj2} inside the {bin2}",
    "tidy the table by placing the {obj} in the {bin1} and the {obj2} in the {bin2}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    bx_bin = min(tx + 0.07, 0.75 * reach)
    sx = max(0.32, bx_bin - 0.145)
    hw, wall_t, wall_h = 0.078, 0.01, 0.018
    for k, sy in enumerate((-0.105, 0.105)):
        c = b.color()
        cx, cy = bx_bin + float(r.uniform(-0.008, 0.008)), sy + float(r.uniform(-0.008, 0.008))
        rgba = (*COLORS[c], 1.0)
        walls = [
            b.geom(f"bin_{k}_g0", "box", (wall_t / 2, hw + wall_t, wall_h), (hw + wall_t / 2, 0.0, 0.0), rgba),
            b.geom(f"bin_{k}_g1", "box", (wall_t / 2, hw + wall_t, wall_h), (-(hw + wall_t / 2), 0.0, 0.0), rgba),
            b.geom(f"bin_{k}_g2", "box", (hw, wall_t / 2, wall_h), (0.0, hw + wall_t / 2, 0.0), rgba),
            b.geom(f"bin_{k}_g3", "box", (hw, wall_t / 2, wall_h), (0.0, -(hw + wall_t / 2), 0.0), rgba),
        ]
        b.xml.append(b.body(f"bin_{k}", (cx, cy, tz + wall_h), walls))
        b.ent(f"bin_{k}", f"{c} bin", "fixture", (cx, cy, tz + wall_h), IDENT, (hw, hw, wall_h))

    b.obj("block", 0, (sx + float(r.uniform(-0.01, 0.01)), 0.095 + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0)
    b.obj("box", 0, (sx + float(r.uniform(-0.01, 0.01)), -0.095 + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0)


def build(s, r, robot):
    assignments = [("block_0", "bin_0"), ("box_0", "bin_1")]
    if int(r.integers(2)):
        assignments = [("block_0", "bin_1"), ("box_0", "bin_0")]
    preds = []
    for obj, bn in assignments:
        preds.extend([
            P("inside", obj, bn, tol_m=0.005),
            P("upright", obj, tol_rad=0.25),
        ])
    d = sum(manip_dist(s, o, bn) for o, bn in assignments)
    return Built(
        preds, assignments[0][0], d,
        {"obj": label(s, assignments[0][0]), "bin1": label(s, assignments[0][1]),
         "obj2": label(s, assignments[1][0]), "bin2": label(s, assignments[1][1])},
        [], assignments[0][0],
    )


def programs(card, s, robot):
    pairs = [(d["args"][0], d["args"][1]) for d in card.test.predicates if d["pred"] == "inside"]
    out = []
    for rev, lift, slow, w_rot in ((False, 0.16, 1.0, 100.0), (True, 0.19, 1.2, 12.0), (False, 0.21, 1.35, 12.0)):
        seq = list(reversed(pairs)) if rev else list(pairs)
        stages = []
        for obj, bn in seq:
            ohz = float(ext(s, obj)[2])
            bhz = float(ext(s, bn)[2])
            gz = GRASP_Z.get(robot.name, 0.0) + max(ohz - 0.035, 0.0)
            g = Goal(obj, bn, np.array([0.0, 0.0, ohz - bhz + 0.006]), "place")
            stages += grasp_stages(obj, s, gz, lift=lift, slow_k=slow) + carry_stages(g, s, gz, ohz, True)
        if w_rot < 50.0:
            stages = [st([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                          if t.type == "relative_pose" else t for t in s_.terms], s_.until) for s_ in stages]
        out.append(Program(stages))
    return out

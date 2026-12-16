"""Assemble a toy vehicle from a box body and three loose blocks."""
from spec2mpc.taskgen.api import *

NAME = "assemble_block_vehicle"
FAMILIES = ("arm",)
SCENE = "new"
OVERHEAD_S = 12.0
HORIZON_S = 70.0
TEMPLATES = (
    "build a toy car using the {body} as the body, the {roof} as its roof, the {left} as its left wheel and the {right} as its right wheel",
    "make a block vehicle with the {roof} centered on the {body} and the {left} and {right} beside the body as its left and right wheels"
)


def scene(b, robot):
    tx, top, half = table(b, robot)
    r = b.rng
    # The construction site is centrally located and all source pieces are
    # separated enough for independent overhead grasps.
    bx = tx + float(r.uniform(-0.01, 0.015))
    b.obj("box", 0, (bx, 0.0), top, yaw=0.0)
    for k, y in enumerate((-0.24, 0.0, 0.24)):
        p = (tx - 0.15 + float(r.uniform(-0.008, 0.008)),
             y + float(r.uniform(-0.008, 0.008)))
        b.obj("block", k, p, top, yaw=0.0)


def build(s, r, robot):
    pieces = ["block_0", "block_1", "block_2"]
    order = r.permutation(3)
    roof, left, right = [pieces[int(i)] for i in order]
    body = "box_0"
    bp = pos(s, body)
    be = ext(s, body)
    top = pos(s, "table_0")[2] + ext(s, "table_0")[2]
    re = ext(s, roof)
    roof_pose = np.array([bp[0], bp[1], bp[2] + be[2] + re[2]])
    preds = [
        P("undisturbed", body, tol_m=0.02),
        P("on", roof, body, tol_m=0.015),
        P("at_pose", roof, pose=roof_pose.tolist(), tol_m=0.025),
        P("upright", roof, tol_rad=0.25)
    ]
    distance = manip_dist(s, roof, body)
    for obj, side in ((left, 1.0), (right, -1.0)):
        oe = ext(s, obj)
        target = np.array([bp[0], bp[1] + side * (be[1] + oe[1] + 0.018), top + oe[2]])
        preds.extend([
            P("at_pose", obj, pose=target.tolist(), tol_m=0.022),
            P("on", obj, "table_0", tol_m=0.012),
            P("upright", obj, tol_rad=0.25)
        ])
        distance += float(np.linalg.norm(pos(s, obj) - target)) + 0.18
    return Built(preds, roof, distance,
                 {"body": label(s, body), "roof": label(s, roof),
                  "left": label(s, left), "right": label(s, right)},
                 [], roof)


def programs(card, s, robot):
    predicates = card.test.predicates
    roof = next(p["args"][0] for p in predicates
                if p["pred"] == "on" and p["args"][1] == "box_0")
    targets = {p["args"][0]: np.asarray(p["pose"], dtype=float)
               for p in predicates if p["pred"] == "at_pose"}
    wheels = [obj for obj in targets if obj != roof]
    variants = [([roof] + wheels, 1.0, 0.16),
                (wheels + [roof], 1.25, 0.20),
                ([roof] + list(reversed(wheels)), 1.45, 0.23)]
    out = []
    for order, slow, lift in variants:
        stages = []
        for obj in order:
            gz = GRASP_Z.get(robot.name, 0.05) + max(ext(s, obj)[2] - 0.035, 0.0)
            support = "box_0" if obj == roof else "table_0"
            offset = targets[obj] - pos(s, support)
            offset[2] += 0.004
            goal = Goal(obj, support, offset, "place")
            stages += grasp_stages(obj, s, gz, lift=lift, slow_k=slow)
            stages += carry_stages(goal, s, gz, ext(s, obj)[2], True)
        out.append(Program(stages))
    return out

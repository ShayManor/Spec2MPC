"""Sweep two blocks across the table into a target collection zone."""
from spec2mpc.taskgen.api import *

NAME = "sweep_blocks_to_zone"
FAMILIES = ("arm",)
NEEDS_GRIPPER = False
SCENE = "new"
OVERHEAD_S = 6.0
HORIZON_S = 40.0
TEMPLATES = (
    "sweep the {obj} and the {obj2} across the table into the {target}",
    "push both the {obj} and the {obj2} into the {target} without lifting them",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    zc = b.color()
    gx = min(tx + 0.08, 0.76 * reach)
    gy = float(r.uniform(-0.02, 0.02))
    b.region(
        "zone_0", f"{zc} zone",
        (gx, gy, tz + 0.04), (0.075, 0.11, 0.04),
        ground=True, rgba=(*COLORS[zc], 0.35), flat=True,
    )
    sx = max(0.32, gx - 0.155)
    for k, sy in enumerate((-0.06, 0.06)):
        px = sx + float(r.uniform(-0.012, 0.012))
        py = gy + sy + float(r.uniform(-0.01, 0.01))
        b.obj("block", k, (px, py), tz, yaw=float(r.uniform(-0.1, 0.1)))


def build(s, r, robot):
    order = ["block_0", "block_1"]
    if int(r.integers(2)):
        order.reverse()
    preds = []
    for obj in order:
        preds.extend([
            P("in_region", obj, "zone_0", rest=True),
            P("kept_on", obj, "table_0", tol_m=0.02),
        ])
    d = sum(manip_dist(s, obj, "zone_0") for obj in order)
    return Built(
        preds, order[0], d,
        {"obj": label(s, order[0]), "obj2": label(s, order[1]), "target": label(s, "zone_0")},
        [], order[0],
    )


def programs(card, s, robot):
    has_grip = any(w in a.lower() for a in robot.actuators for w in ("grip", "finger", "hand", "actuator8"))
    grip = [T("gripper", "close")] if has_grip else []
    gz = GRASP_Z.get(robot.name, 0.0)
    tp = pos(s, "table_0")
    zp = pos(s, "zone_0")
    lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=25.0)
    objs = ["block_0", "block_1"]
    out = []
    for rev, spd in ((False, 0.24), (True, 0.18)):
        seq = list(reversed(objs)) if rev else list(objs)
        stages = []
        for obj in seq:
            op = pos(s, obj)
            oe = ext(s, obj)
            # Push straight along +x at the block's own lane so narrow tool tips stay centered on the face.
            lane_y = float(np.clip(op[1], zp[1] - 0.075, zp[1] + 0.075))
            back_x = float(oe[0]) + 0.038
            z_rel = gz - 0.005
            z_push = float(op[2] - tp[2] + z_rel)
            p_end = np.array([zp[0] - 0.01, lane_y]) - tp[:2]
            stages += [
                st(grip + [T("pose_to", "ee", obj, x_offset_m=-back_x, z_offset_m=z_rel + 0.12), lv], timeout(2.0)),
                st(grip + [T("pose_to", "ee", obj, x_offset_m=-back_x, z_offset_m=z_rel), T("limit", "speed", value=spd), lv], timeout(1.8)),
                st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p_end[0]), y_offset_m=float(p_end[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv], timeout(3.8)),
                st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p_end[0]), y_offset_m=float(p_end[1]), z_offset_m=z_push + 0.12), lv], timeout(1.2)),
            ]
        out.append(Program(stages))
    return out

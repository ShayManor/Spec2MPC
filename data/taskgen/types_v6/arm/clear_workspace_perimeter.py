"""Push two objects out of a marked central workspace to the outer table perimeter."""
from spec2mpc.taskgen.api import *

NAME = "clear_workspace_perimeter"
FAMILIES = ("arm",)
NEEDS_GRIPPER = False
SCENE = "new"
OVERHEAD_S = 6.0
HORIZON_S = 40.0
TEMPLATES = (
    "push the {obj} and the {obj2} out of the {workspace} onto the outer table",
    "clear the central {workspace} by sliding the {obj} and the {obj2} out to the sides",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    cx = min(tx - 0.02, 0.72 * reach)
    cy = float(r.uniform(-0.015, 0.015))
    hw = 0.082
    b.region(
        "work_0", "work zone",
        (cx, cy, tz + 0.002), (hw, hw, 0.002),
        ground=True, rgba=(0.9, 0.65, 0.2, 0.45), flat=True,
    )
    b.obj("block", 0, (cx + float(r.uniform(-0.012, 0.012)), cy - 0.052), tz, yaw=0.0)
    b.obj("box", 0, (cx + float(r.uniform(-0.012, 0.012)), cy + 0.052), tz, yaw=0.0)

    left, right = tx - 0.28, tx + 0.28
    low, high = -0.42, 0.42
    notch_x = cx - hw - 0.008
    bottom, top = cy - hw - 0.008, cy + hw + 0.008
    pts = np.array([
        [left, low, tz], [right, low, tz],
        [right, bottom, tz], [notch_x, bottom, tz],
        [notch_x, top, tz], [right, top, tz],
        [right, high, tz], [left, high, tz],
    ])
    b.ent("perimeter_0", "outer table", "region", (tx, 0.0, tz), points=pts)


def build(s, r, robot):
    order = ["block_0", "box_0"]
    if int(r.integers(2)):
        order.reverse()
    preds = []
    for obj in order:
        preds.extend([
            P("in_region", obj, "perimeter_0", rest=True),
            P("kept_on", obj, "table_0", tol_m=0.02),
        ])
    d = sum(manip_dist(s, obj, "table_0") for obj in order)
    return Built(
        preds, order[0], d,
        {"obj": label(s, order[0]), "obj2": label(s, order[1]), "workspace": label(s, "work_0")},
        [], order[0],
    )


def programs(card, s, robot):
    has_grip = any(w in a.lower() for a in robot.actuators for w in ("grip", "finger", "hand", "actuator8"))
    grip = [T("gripper", "close")] if has_grip else []
    gz = GRASP_Z.get(robot.name, 0.0)
    tp = pos(s, "table_0")
    wp = pos(s, "work_0")
    lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=25.0)
    objs = ["block_0", "box_0"]
    out = []
    for rev, spd, push_d in ((False, 0.24, 0.145), (True, 0.18, 0.155)):
        seq = list(reversed(objs)) if rev else list(objs)
        stages = []
        for obj in seq:
            op = pos(s, obj)
            oe = ext(s, obj)
            sgn = -1.0 if op[1] < wp[1] else 1.0
            back = float(oe[1]) + 0.032
            z_rel = gz - 0.4 * float(oe[2]) + 0.004
            z_push = float(op[2] - tp[2] + z_rel)
            p_end = np.array([op[0], wp[1] + sgn * push_d]) - tp[:2]
            stages += [
                st(grip + [T("pose_to", "ee", obj, y_offset_m=-sgn * back, z_offset_m=z_rel + 0.12), lv], timeout(2.0)),
                st(grip + [T("pose_to", "ee", obj, y_offset_m=-sgn * back, z_offset_m=z_rel), T("limit", "speed", value=spd), lv], timeout(1.8)),
                st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p_end[0]), y_offset_m=float(p_end[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv], timeout(3.0)),
                st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p_end[0]), y_offset_m=float(p_end[1]), z_offset_m=z_push + 0.12), lv], timeout(1.2)),
            ]
        out.append(Program(stages))
    return out

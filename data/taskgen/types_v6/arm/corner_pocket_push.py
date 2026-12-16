"""Push a block into a corner pocket framed by orthogonal bumper rails."""
from spec2mpc.taskgen.api import *

NAME = "corner_pocket_push"
FAMILIES = ("arm",)
NEEDS_GRIPPER = False
SCENE = "new"
OVERHEAD_S = 4.0
HORIZON_S = 35.0
TEMPLATES = (
    "push the {obj} into the corner {target} without hitting the {rails}",
    "slide the {obj} smoothly into the {target} tucked against the {rails}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    side = -1.0 if int(r.integers(2)) == 0 else 1.0
    zx = min(tx + 0.06, 0.76 * reach)
    zy = side * float(r.uniform(0.08, 0.105))
    zc = b.color()
    b.region(
        "zone_0", f"{zc} pocket",
        (zx, zy, tz + 0.04), (0.07, 0.07, 0.04),
        ground=True, rgba=(*COLORS[zc], 0.35), flat=True,
    )
    wall_t = 0.015
    wall_h = 0.020
    px = zx + 0.085 + wall_t
    py = zy + side * (0.085 + wall_t)
    g0 = b.geom("pocket_0_g0", "box", (wall_t, 0.095, wall_h), (0.0, -side * 0.08, 0.0), (0.35, 0.38, 0.45, 1.0))
    g1 = b.geom("pocket_0_g1", "box", (0.095, wall_t, wall_h), (-0.08, 0.0, 0.0), (0.35, 0.38, 0.45, 1.0))
    b.xml.append(b.body("pocket_0", (px, py, tz + wall_h), [g0, g1]))
    b.ent("pocket_0", "bumper rails", "fixture", (px, py, tz + wall_h), IDENT, (0.095, 0.095, wall_h))

    bx = max(0.33, zx - 0.12)
    by = zy - side * float(r.uniform(0.09, 0.11))
    b.obj("block", 0, (bx, by), tz, yaw=0.0)


def build(s, r, robot):
    preds = [
        P("in_region", "block_0", "zone_0", rest=True),
        P("on", "block_0", "table_0", tol_m=0.015),
        P("upright", "block_0", tol_rad=0.25),
        P("no_contact", "robot", "pocket_0"),
    ]
    return Built(
        preds, "block_0", manip_dist(s, "block_0", "zone_0"),
        {"obj": label(s, "block_0"), "target": label(s, "zone_0"), "rails": label(s, "pocket_0")},
        ["pocket_0"], "block_0",
    )


def programs(card, s, robot):
    has_grip = any(w in a.lower() for a in robot.actuators for w in ("grip", "finger", "hand", "actuator8"))
    grip = [T("gripper", "close")] if has_grip else []
    gz = GRASP_Z.get(robot.name, 0.0)
    bp = pos(s, "block_0")
    be = ext(s, "block_0")
    zp = pos(s, "zone_0")
    tp = pos(s, "table_0")
    z_rel = gz - 0.007
    z_push = float(bp[2] - tp[2] + z_rel)
    lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=25.0)
    clr = T("clearance", "robot", "pocket_0", margin_m=0.022)
    sgn_y = 1.0 if zp[1] >= bp[1] else -1.0
    back_y = float(be[1]) + 0.036
    back_x = float(be[0]) + 0.036

    out = []
    for spd in (0.24, 0.17):
        ee_y = zp[1] - sgn_y * (float(be[1]) + 0.015)
        ee_x = zp[0] - (float(be[0]) + 0.022)
        p1 = np.array([bp[0], ee_y]) - tp[:2]
        p2 = np.array([ee_x, zp[1]]) - tp[:2]
        out.append(Program([
            st(grip + [T("pose_to", "ee", "block_0", y_offset_m=-sgn_y * back_y, z_offset_m=z_rel + 0.12), lv, clr], timeout(2.0)),
            st(grip + [T("pose_to", "ee", "block_0", y_offset_m=-sgn_y * back_y, z_offset_m=z_rel), T("limit", "speed", value=spd), lv, clr], timeout(1.8)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p1[0]), y_offset_m=float(p1[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv, clr], timeout(3.0)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p1[0]), y_offset_m=float(p1[1]), z_offset_m=z_push + 0.12), lv, clr], timeout(1.2)),
            st(grip + [T("pose_to", "ee", "block_0", x_offset_m=-back_x, z_offset_m=z_rel + 0.12), lv, clr], timeout(1.5)),
            st(grip + [T("pose_to", "ee", "block_0", x_offset_m=-back_x, z_offset_m=z_rel), T("limit", "speed", value=spd), lv, clr], timeout(1.8)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p2[0]), y_offset_m=float(p2[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv, clr], timeout(3.5)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p2[0]), y_offset_m=float(p2[1]), z_offset_m=z_push + 0.12), lv, clr], timeout(1.2)),
        ]))
    return out

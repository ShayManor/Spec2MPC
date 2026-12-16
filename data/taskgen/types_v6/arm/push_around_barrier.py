"""Push a block laterally around a central barrier wall into a target zone."""
from spec2mpc.taskgen.api import *

NAME = "push_around_barrier"
FAMILIES = ("arm",)
NEEDS_GRIPPER = False
SCENE = "new"
OVERHEAD_S = 5.0
HORIZON_S = 40.0
TEMPLATES = (
    "push the {obj} around the {barrier} and into the {target} without hitting the {barrier}",
    "guide the {obj} past the {barrier} into the {target}, keeping clear of the {barrier}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    side = -1.0 if int(r.integers(2)) == 0 else 1.0
    cx = min(tx - 0.01, 0.72 * reach)
    bx = cx + float(r.uniform(-0.01, 0.01))
    by = side * 0.015 + float(r.uniform(-0.008, 0.008))
    b.fixture(
        "barrier_0", "barrier",
        (bx, by, tz + 0.03), (0.016, 0.055, 0.03),
        rgba=(0.55, 0.35, 0.25, 1.0),
    )
    start_x = max(0.32, bx - 0.085)
    b.obj("block", 0, (start_x, by), tz, yaw=0.0)
    zc = b.color()
    goal_x = min(bx + 0.085, 0.78 * reach)
    b.region(
        "zone_0", f"{zc} zone",
        (goal_x, by, tz + 0.04), (0.07, 0.07, 0.04),
        ground=True, rgba=(*COLORS[zc], 0.35), flat=True,
    )


def build(s, r, robot):
    preds = [
        P("in_region", "block_0", "zone_0", rest=True),
        P("kept_on", "block_0", "table_0", tol_m=0.02),
        P("no_contact", "robot", "barrier_0"),
        P("no_contact", "block_0", "barrier_0"),
    ]
    d = manip_dist(s, "block_0", "zone_0") + 0.25
    return Built(
        preds, "block_0", d,
        {"obj": label(s, "block_0"), "barrier": label(s, "barrier_0"), "target": label(s, "zone_0")},
        ["barrier_0"], "block_0",
    )


def programs(card, s, robot):
    has_grip = any(w in a.lower() for a in robot.actuators for w in ("grip", "finger", "hand", "actuator8"))
    grip = [T("gripper", "close")] if has_grip else []
    gz = GRASP_Z.get(robot.name, 0.0)
    bp = pos(s, "block_0")
    be = ext(s, "block_0")
    bar_p = pos(s, "barrier_0")
    bar_e = ext(s, "barrier_0")
    zp = pos(s, "zone_0")
    tp = pos(s, "table_0")
    detour_dir = -1.0 if bar_p[1] >= 0.0 else 1.0
    ee_detour_y = float(bar_p[1] + detour_dir * (bar_e[1] + float(be[1]) + 0.055))
    blk_detour_y = ee_detour_y + detour_dir * (float(be[1]) + 0.015)
    z_rel = gz - 0.002
    z_push = float(bp[2] - tp[2] + z_rel)
    lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=25.0)
    clr = T("clearance", "robot", "barrier_0", margin_m=0.025)

    out = []
    for spd, dt_push in ((0.25, 3.0), (0.18, 3.8)):
        back_y = float(be[1]) + 0.038
        back_x = float(be[0]) + 0.038
        p1 = np.array([bp[0], ee_detour_y]) - tp[:2]
        p3 = np.array([zp[0] - 0.01, blk_detour_y]) - tp[:2]
        p5 = np.array([zp[0], zp[1] - detour_dir * 0.015]) - tp[:2]
        stages = [
            st(grip + [T("pose_to", "ee", "block_0", y_offset_m=-detour_dir * back_y, z_offset_m=z_rel + 0.12), lv, clr], timeout(2.0)),
            st(grip + [T("pose_to", "ee", "block_0", y_offset_m=-detour_dir * back_y, z_offset_m=z_rel), T("limit", "speed", value=spd), lv, clr], timeout(1.8)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p1[0]), y_offset_m=float(p1[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv, clr], timeout(dt_push)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p1[0]), y_offset_m=float(p1[1]), z_offset_m=z_push + 0.12), lv, clr], timeout(1.2)),
            st(grip + [T("pose_to", "ee", "block_0", x_offset_m=-back_x, z_offset_m=z_rel + 0.12), lv, clr], timeout(1.5)),
            st(grip + [T("pose_to", "ee", "block_0", x_offset_m=-back_x, z_offset_m=z_rel), T("limit", "speed", value=spd), lv, clr], timeout(1.8)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p3[0]), y_offset_m=float(p3[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv, clr], timeout(dt_push)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p3[0]), y_offset_m=float(p3[1]), z_offset_m=z_push + 0.12), lv, clr], timeout(1.2)),
            st(grip + [T("pose_to", "ee", "block_0", y_offset_m=detour_dir * back_y, z_offset_m=z_rel + 0.12), lv, clr], timeout(1.5)),
            st(grip + [T("pose_to", "ee", "block_0", y_offset_m=detour_dir * back_y, z_offset_m=z_rel), T("limit", "speed", value=spd), lv, clr], timeout(1.8)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p5[0]), y_offset_m=float(p5[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv, clr], timeout(dt_push)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p5[0]), y_offset_m=float(p5[1]), z_offset_m=z_push + 0.12), lv, clr], timeout(1.2)),
        ]
        out.append(Program(stages))
    return out

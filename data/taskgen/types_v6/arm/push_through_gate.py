"""Push a block cleanly through a narrow gate between two bumper pillars into a goal zone."""
from spec2mpc.taskgen.api import *

NAME = "push_through_gate"
FAMILIES = ("arm",)
NEEDS_GRIPPER = False
SCENE = "new"
OVERHEAD_S = 4.0
HORIZON_S = 30.0
TEMPLATES = (
    "push the {obj} straight through the {gate} into the {target} without touching either post",
    "guide the {obj} between the posts of the {gate} into the {target}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    gy = float(r.uniform(-0.035, 0.035))
    gx = min(tx, 0.72 * reach)
    gap_half = 0.085
    post_r = 0.018
    post_h = 0.04
    # Two separate post fixtures so clearance terms see the open gap between them.
    b.fixture("gate_0", "gate post", (gx, gy - (gap_half + post_r), tz + post_h), (post_r, post_r, post_h), rgba=(0.4, 0.42, 0.48, 1.0))
    b.fixture("gate_1", "gate post", (gx, gy + (gap_half + post_r), tz + post_h), (post_r, post_r, post_h), rgba=(0.4, 0.42, 0.48, 1.0))

    bx = max(0.32, gx - 0.095)
    by = gy + float(r.uniform(-0.008, 0.008))
    b.obj("block", 0, (bx, by), tz, yaw=0.0)
    zc = b.color()
    zx = min(gx + 0.085, 0.78 * reach)
    b.region(
        "zone_0", f"{zc} zone",
        (zx, gy, tz + 0.04), (0.075, 0.08, 0.04),
        ground=True, rgba=(*COLORS[zc], 0.35), flat=True,
    )


def build(s, r, robot):
    preds = [
        P("in_region", "block_0", "zone_0", rest=True),
        P("kept_on", "block_0", "table_0", tol_m=0.02),
        P("no_contact", "robot", "gate_0"),
        P("no_contact", "robot", "gate_1"),
        P("no_contact", "block_0", "gate_0"),
        P("no_contact", "block_0", "gate_1"),
    ]
    return Built(
        preds, "block_0", manip_dist(s, "block_0", "zone_0"),
        {"obj": label(s, "block_0"), "gate": "gate", "target": label(s, "zone_0")},
        ["gate_0", "gate_1"], "block_0",
    )


def programs(card, s, robot):
    has_grip = any(w in a.lower() for a in robot.actuators for w in ("grip", "finger", "hand", "actuator8"))
    grip = [T("gripper", "close")] if has_grip else []
    gz = GRASP_Z.get(robot.name, 0.0)
    bp = pos(s, "block_0")
    be = ext(s, "block_0")
    zp = pos(s, "zone_0")
    tp = pos(s, "table_0")
    d = zp[:2] - bp[:2]
    u = d / max(float(np.linalg.norm(d)), 1e-6)
    back = float(be[0]) + 0.036
    z_rel = gz - 0.005
    z_push = float(bp[2] - tp[2] + z_rel)
    clr = [T("clearance", "robot", "gate_0", margin_m=0.02), T("clearance", "robot", "gate_1", margin_m=0.02)]

    out = []
    for spd, push_over, w_rot in ((0.28, 0.015, 25.0), (0.22, 0.025, 12.0), (0.35, 0.020, 10.0)):
        lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=w_rot)
        p_end = zp[:2] + push_over * u - tp[:2]
        out.append(Program([
            st(grip + [T("pose_to", "ee", "block_0", x_offset_m=float(-back * u[0]), y_offset_m=float(-back * u[1]), z_offset_m=z_rel + 0.09), lv] + clr, timeout(2.2)),
            st(grip + [T("pose_to", "ee", "block_0", x_offset_m=float(-back * u[0]), y_offset_m=float(-back * u[1]), z_offset_m=z_rel), lv] + clr, timeout(2.5)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p_end[0]), y_offset_m=float(p_end[1]), z_offset_m=z_push), T("limit", "speed", value=spd), lv] + clr, timeout(5.5)),
            st(grip + [T("pose_to", "ee", "table_0", x_offset_m=float(p_end[0]), y_offset_m=float(p_end[1]), z_offset_m=z_push + 0.12), lv] + clr, timeout(1.5)),
        ]))
    return out

"""Walk across an open field to a goal bay and align to face a landmark beacon."""
from spec2mpc.taskgen.api import *

NAME = "open_field_heading"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 45.0
TEMPLATES = (
    "walk to the {target} and turn to face the {landmark}",
    "go over to the {target} and align yourself toward the {landmark}",
    "head to the {target} and stop facing the {landmark}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    dist = float(r.uniform(2.5, 4.2))
    ang = float(r.uniform(-0.75, 0.75))
    gx, gy = dist * math.cos(ang), dist * math.sin(ang)
    turn = float(r.choice([-1.0, 1.0])) * float(r.uniform(0.42, 0.8))
    target_yaw = ang + turn
    pad_half = max(1.6 * hl, 0.56)
    b.region(
        "goal_0", "target bay",
        (gx, gy, goal_z(robot)),
        (pad_half, pad_half, 1.0),
        yaw=target_yaw,
        rgba=(0.2, 0.78, 0.35, 0.3),
    )
    bx = gx + 2.6 * math.cos(target_yaw)
    by = gy + 2.6 * math.sin(target_yaw)
    c = b.color()
    b.fixture(
        "beacon_0", f"{c} beacon",
        (bx, by, 0.55),
        (0.14, 0.14, 0.55),
        quat=quat_yaw(target_yaw),
        rgba=(*COLORS[c], 1.0),
    )


def build(s, r, robot):
    z = goal_z(robot)
    preds = [
        P("in_region", "base", "goal_0"),
        P("at_pose", "base", pose=yaw_pose(s, "goal_0", z), tol_m=0.6, tol_rad=0.45),
        P("no_contact", "robot", "beacon_0"),
    ]
    dist_m = xy_dist(s, "goal_0") + 0.8
    return Built(
        preds, "base", dist_m,
        {"target": label(s, "goal_0"), "landmark": label(s, "beacon_0")},
        ["beacon_0"],
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    clr = T("clearance", "robot", "scene", margin_m=margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    if robot.family == "humanoid":
        out = []
        for spd, w_rot_hold in ((0.45, 7.0), (0.43, 8.0), (0.46, 6.0)):
            lim = T("limit", "speed", value=min(spd, max_f))
            s1 = st(
                [T("pose_to", "base", "goal_0", w_pos=2.2), clr, lim] + base_terms,
                T("dist_below", "base", "goal_0", d=0.65),
            )
            s2 = st(
                [T("pose_to", "base", "goal_0", w_pos=1.8, w_rot=w_rot_hold), clr, lim] + base_terms,
                T("dist_below", "base", "goal_0", d=0.28),
            )
            s3 = st(
                [T("pose_to", "base", "goal_0", w_pos=2.2, w_rot=w_rot_hold), clr] + base_terms,
                timeout(5.0),
            )
            out.append(Program([s1, s2, s3]))
        return out
    out = []
    for w_rot_app, spd in ((12.0, 0.5), (18.0, 0.4), (8.0, 0.6)):
        lim = T("limit", "speed", value=min(spd, max_f))
        approach = st(
            [T("pose_to", "base", "goal_0", w_pos=1.5, w_rot=w_rot_app), clr, lim] + base_terms,
            T("dist_below", "base", "goal_0", d=0.25),
        )
        hold = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0, w_rot=12.0), clr] + base_terms,
            timeout(4.5),
        )
        out.append(Program([approach, hold]))
    return out

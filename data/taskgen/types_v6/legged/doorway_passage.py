"""Walk through a doorway gap in a partition wall to reach a goal on the other side."""
from spec2mpc.taskgen.api import *

NAME = "doorway_passage"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "walk through the {doorway} and stop at the {target}",
    "pass through the {doorway} without bumping the wall and head to the {target}",
    "go into the next room through the {doorway} and wait at the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    wx = float(r.uniform(2.1, 2.9))
    side = float(r.choice([-1.0, 1.0]))
    door_y = side * float(r.uniform(0.5, 0.9))
    door_half_w = float(r.uniform(1.05, 1.25))
    y_outer = 4.8
    y_lo_end = door_y - door_half_w
    y_hi_start = door_y + door_half_w
    b.fixture(
        "wall_right_0", "right wall",
        (wx, 0.5 * (-y_outer + y_lo_end), 0.55),
        (0.5 * WALL_THICK_M, 0.5 * (y_lo_end + y_outer), 0.55),
        rgba=(0.5, 0.5, 0.55, 1.0),
    )
    b.fixture(
        "wall_left_0", "left wall",
        (wx, 0.5 * (y_hi_start + y_outer), 0.55),
        (0.5 * WALL_THICK_M, 0.5 * (y_outer - y_hi_start), 0.55),
        rgba=(0.5, 0.5, 0.55, 1.0),
    )
    b.region(
        "threshold_0", "doorway",
        (wx + 0.35, door_y, goal_z(robot)),
        (0.5, 0.5, 1.0),
        rgba=(0.9, 0.78, 0.2, 0.3),
    )
    gx = wx + float(r.uniform(2.0, 2.7))
    gy = door_y - side * float(r.uniform(1.5, 2.2))
    g_half = max(1.5 * hl, 0.48)
    b.region(
        "goal_0", "goal bay",
        (gx, gy, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    tp = pos(s, "threshold_0")[:2].tolist()
    gp = pos(s, "goal_0")[:2].tolist()
    preds = [
        P("route_progress", "base", "threshold_0", path=[tp, gp], tol_m=0.7),
        P("in_region", "base", "goal_0"),
        P("no_contact", "robot", "wall_right_0"),
        P("no_contact", "robot", "wall_left_0"),
    ]
    dist_m = xy_dist(s, "threshold_0") + xy_dist(s, "threshold_0", "goal_0")
    return Built(
        preds, "base", dist_m,
        {"doorway": label(s, "threshold_0"), "target": label(s, "goal_0")},
        ["wall_right_0", "wall_left_0"],
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    out = []
    for m_scale, spd in ((1.0, 0.55), (0.8, 0.5), (1.1, 0.65)):
        clr = T("clearance", "robot", "scene", margin_m=m_scale * margin)
        lim = T("limit", "speed", value=min(spd, float(robot.floors.get("max_speed_frac", 0.7))))
        s0 = st(
            [T("pose_to", "base", "threshold_0", x_offset_m=-1.1, w_pos=2.0), clr, lim] + base_terms,
            timeout(5.5),
        )
        s1 = st(
            [T("pose_to", "base", "threshold_0", w_pos=2.0), clr, lim] + base_terms,
            T("dist_below", "base", "threshold_0", d=0.25),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr, lim] + base_terms,
            T("dist_below", "base", "goal_0", d=0.24),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr] + base_terms,
            timeout(4.5),
        )
        out.append(Program([s0, s1, s2, s3]))
    return out

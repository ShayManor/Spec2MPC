"""Visit an intermediate checkpoint pad before walking to a final goal bay."""
from spec2mpc.taskgen.api import *

NAME = "beacon_two_step"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "pass through the {checkpoint}, then walk to the {target}",
    "visit the {checkpoint} first before heading to the {target}",
    "go via the {checkpoint} on your way to the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    x1 = float(r.uniform(1.8, 2.7))
    y1 = side * float(r.uniform(0.9, 1.5))
    x2 = x1 + float(r.uniform(1.7, 2.5))
    y2 = -side * float(r.uniform(0.6, 1.3))
    c_half = max(1.4 * hl, 0.45)
    g_half = max(1.5 * hl, 0.48)
    c_wp = b.color()
    c_gl = b.color()
    b.region(
        "checkpoint_0", f"{c_wp} checkpoint",
        (x1, y1, goal_z(robot)),
        (c_half, c_half, 1.0),
        rgba=(*COLORS[c_wp], 0.35),
    )
    b.region(
        "goal_0", f"{c_gl} pad",
        (x2, y2, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(*COLORS[c_gl], 0.35),
    )


def build(s, r, robot):
    wp = pos(s, "checkpoint_0")[:2].tolist()
    gp = pos(s, "goal_0")[:2].tolist()
    tol = max(1.7 * layout(robot, "half_len_m"), 0.6)
    preds = [
        P("route_progress", "base", "checkpoint_0", path=[wp, gp], tol_m=tol),
        P("in_region", "base", "goal_0"),
    ]
    dist_m = xy_dist(s, "checkpoint_0") + xy_dist(s, "checkpoint_0", "goal_0")
    return Built(
        preds, "base", dist_m,
        {"checkpoint": label(s, "checkpoint_0"), "target": label(s, "goal_0")},
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    out = []
    for spd in (0.65, 0.5, 0.8):
        lim = [T("limit", "speed", value=min(spd, float(robot.floors.get("max_speed_frac", 0.7))))]
        s1 = st(
            [T("pose_to", "base", "checkpoint_0", w_pos=2.0)] + lim + base_terms,
            T("dist_below", "base", "checkpoint_0", d=0.32),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0)] + lim + base_terms,
            T("dist_below", "base", "goal_0", d=0.28),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0)] + base_terms,
            timeout(4.0),
        )
        out.append(Program([s1, s2, s3]))
    return out

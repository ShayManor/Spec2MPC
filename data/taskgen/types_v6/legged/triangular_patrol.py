"""Patrol two forward posts in sequence and finish at a return bay."""
from spec2mpc.taskgen.api import *

NAME = "triangular_patrol"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 4.0
HORIZON_S = 55.0
TEMPLATES = (
    "patrol past the {first_post} and then the {second_post}, finishing at the {return_bay}",
    "visit the {first_post}, continue to the {second_post}, and end at the {return_bay}",
    "walk a loop through the {first_post} and {second_post} before stopping at the {return_bay}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    x1 = float(r.uniform(1.8, 2.5))
    y1 = side * float(r.uniform(1.0, 1.45))
    x2 = float(r.uniform(2.0, 2.7))
    y2 = -side * float(r.uniform(1.0, 1.45))
    xf = float(r.uniform(0.9, 1.35))
    half = max(1.4 * hl, 0.45)
    c1, c2, c3 = b.color(), b.color(), b.color()
    b.region("post_0", f"{c1} post", (x1, y1, goal_z(robot)), (half, half, 1.0), rgba=(*COLORS[c1], 0.35))
    b.region("post_1", f"{c2} post", (x2, y2, goal_z(robot)), (half, half, 1.0), rgba=(*COLORS[c2], 0.35))
    b.region("return_0", f"{c3} return bay", (xf, 0.0, goal_z(robot)), (half, half, 1.0), rgba=(*COLORS[c3], 0.35))


def build(s, r, robot):
    pts = [pos(s, "post_0")[:2].tolist(), pos(s, "post_1")[:2].tolist(), pos(s, "return_0")[:2].tolist()]
    tol = max(1.8 * layout(robot, "half_len_m"), 0.65)
    preds = [
        P("route_progress", "base", "post_0", path=pts, tol_m=tol),
        P("in_region", "base", "return_0"),
    ]
    dist_m = xy_dist(s, "post_0") + xy_dist(s, "post_0", "post_1") + xy_dist(s, "post_1", "return_0")
    return Built(
        preds, "base", dist_m,
        {"first_post": label(s, "post_0"), "second_post": label(s, "post_1"), "return_bay": label(s, "return_0")},
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    out = []
    for spd in (0.65, 0.5, 0.8):
        lim = [T("limit", "speed", value=min(spd, max_f))]
        s1 = st([T("pose_to", "base", "post_0", w_pos=2.0)] + lim + base_terms,
                T("dist_below", "base", "post_0", d=0.35))
        s2 = st([T("pose_to", "base", "post_1", w_pos=2.0)] + lim + base_terms,
                T("dist_below", "base", "post_1", d=0.35))
        s3 = st([T("pose_to", "base", "return_0", w_pos=2.0)] + lim + base_terms,
                T("dist_below", "base", "return_0", d=0.28))
        s4 = st([T("pose_to", "base", "return_0", w_pos=2.0)] + base_terms, timeout(4.0))
        out.append(Program([s1, s2, s3, s4]))
    return out

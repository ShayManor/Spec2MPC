"""Walk steadily and slowly across a caution mat to a destination pad without rushing or tilting."""
from spec2mpc.taskgen.api import *

NAME = "cautious_fragile_zone"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "cross the {mat} slowly and steadily to reach the {target}",
    "walk carefully across the {mat} to the {target} without rushing",
    "move smoothly over the {mat} and stop gently at the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    mx = float(r.uniform(1.6, 2.2))
    my = side * float(r.uniform(0.3, 0.8))
    gx = mx + float(r.uniform(1.5, 2.2))
    gy = my + float(r.uniform(-0.5, 0.5))
    b.region(
        "caution_0", "caution mat",
        (mx, my, goal_z(robot)),
        (max(1.6 * hl, 0.55), max(1.6 * hl, 0.55), 1.0),
        rgba=(0.95, 0.75, 0.15, 0.35),
    )
    b.region(
        "goal_0", "safe pad",
        (gx, gy, goal_z(robot)),
        (max(1.5 * hl, 0.48), max(1.5 * hl, 0.48), 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    mp = pos(s, "caution_0")[:2].tolist()
    gp = pos(s, "goal_0")[:2].tolist()
    max_mps = 0.72 if robot.family == "quadruped" else 0.62
    preds = [
        P("route_progress", "base", "caution_0", path=[mp, gp], tol_m=0.65),
        P("in_region", "base", "goal_0"),
        P("speed_below", "base", max_mps=max_mps, window_s=0.6),
        P("kept_upright", "base", tol_rad=0.35),
    ]
    dist_m = xy_dist(s, "caution_0") + xy_dist(s, "caution_0", "goal_0")
    graded = [G("jerk", "base", good=5.0, bad=40.0)]
    return Built(
        preds, "base", dist_m,
        {"mat": label(s, "caution_0"), "target": label(s, "goal_0")},
        graded=graded,
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    out = []
    for spd in (0.35, 0.30, 0.40):
        lim = T("limit", "speed", value=min(spd, max_f))
        sm = T("smooth", w=1.0)
        s1 = st(
            [T("pose_to", "base", "caution_0", w_pos=2.0), lim, sm] + base_terms,
            T("dist_below", "base", "caution_0", d=0.35),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), lim, sm] + base_terms,
            T("dist_below", "base", "goal_0", d=0.28),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), lim, sm] + base_terms,
            timeout(4.0),
        )
        out.append(Program([s1, s2, s3]))
    return out

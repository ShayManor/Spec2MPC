"""Walk briskly to a braking zone, then decelerate smoothly onto a tight target pad."""
from spec2mpc.taskgen.api import *

NAME = "sprint_and_brake"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 2.0
HORIZON_S = 45.0
TEMPLATES = (
    "move briskly to the {brake_zone}, then slow down and stop squarely on the {target}",
    "hurry up to the {brake_zone}, then ease onto the {target} and come to a full stop",
    "head quickly toward the {brake_zone} before braking smoothly into the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    ang = float(r.uniform(-0.45, 0.45))
    d1 = float(r.uniform(2.0, 2.9))
    d2 = d1 + float(r.uniform(1.4, 2.0))
    bx, by = d1 * math.cos(ang), d1 * math.sin(ang)
    gx, gy = d2 * math.cos(ang), d2 * math.sin(ang)
    b.region(
        "brake_0", "braking zone",
        (bx, by, goal_z(robot)),
        (max(1.5 * hl, 0.5), max(1.5 * hl, 0.5), 1.0),
        yaw=ang,
        rgba=(0.25, 0.55, 0.95, 0.3),
    )
    b.region(
        "goal_0", "target pad",
        (gx, gy, goal_z(robot)),
        (max(1.25 * hl, 0.42), max(1.25 * hl, 0.42), 1.0),
        yaw=ang,
        rgba=(0.2, 0.85, 0.35, 0.35),
    )


def build(s, r, robot):
    bp = pos(s, "brake_0")[:2].tolist()
    gp = pos(s, "goal_0")[:2].tolist()
    preds = [
        P("route_progress", "base", "brake_0", path=[bp, gp], tol_m=0.65),
        P("in_region", "base", "goal_0"),
        P("stopped", "base", max_mps=0.10, window_s=0.8),
    ]
    dist_m = xy_dist(s, "goal_0")
    return Built(
        preds, "base", dist_m,
        {"brake_zone": label(s, "brake_0"), "target": label(s, "goal_0")},
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    out = []
    for slow_spd in (0.35, 0.28, 0.45):
        s1 = st(
            [T("pose_to", "base", "brake_0", w_pos=2.0), T("limit", "speed", value=max_f)] + base_terms,
            T("dist_below", "base", "brake_0", d=0.4),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), T("limit", "speed", value=min(slow_spd, max_f)),
             T("smooth", w=0.8)] + base_terms,
            T("dist_below", "base", "goal_0", d=0.25),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), T("smooth", w=1.0)] + base_terms,
            timeout(4.5),
        )
        out.append(Program([s1, s2, s3]))
    return out

"""Move to a safety zone placed behind the robot while staying clear of a hazard column ahead."""
from spec2mpc.taskgen.api import *

NAME = "rear_goal_turn"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 4.0
HORIZON_S = 50.0
TEMPLATES = (
    "back away from the {hazard} and go to the {target} behind you",
    "head to the {target} at your back without touching the {hazard} in front",
    "move to the {target} behind your starting position and keep clear of the {hazard}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    hx = float(r.uniform(1.2, 1.8))
    hy = float(r.uniform(-0.35, 0.35))
    c = b.color()
    b.fixture(
        "hazard_0", f"{c} hazard pylon",
        (hx, hy, 0.45),
        (0.18, 0.18, 0.45),
        rgba=(*COLORS[c], 1.0),
    )
    gx = -float(r.uniform(2.0, 3.0))
    gy = float(r.choice([-1.0, 1.0])) * float(r.uniform(0.5, 1.2))
    g_half = max(1.5 * hl, 0.5)
    b.region(
        "goal_0", "rear safety zone",
        (gx, gy, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    preds = [
        P("in_region", "base", "goal_0"),
        P("no_contact", "robot", "hazard_0"),
    ]
    dist_m = xy_dist(s, "goal_0") + 1.0
    return Built(
        preds, "base", dist_m,
        {"hazard": label(s, "hazard_0"), "target": label(s, "goal_0")},
        ["hazard_0"],
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    clr = T("clearance", "robot", "scene", margin_m=margin)
    out = []
    for spd in (0.6, 0.45, 0.75):
        lim = T("limit", "speed", value=min(spd, float(robot.floors.get("max_speed_frac", 0.7))))
        s1 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr, lim] + base_terms,
            T("dist_below", "base", "goal_0", d=0.35),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr] + base_terms,
            timeout(4.0),
        )
        out.append(Program([s1, s2]))
    return out

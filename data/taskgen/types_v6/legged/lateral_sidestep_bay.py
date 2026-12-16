"""Shift to a laterally offset parking bay while preserving the initial forward heading."""
from spec2mpc.taskgen.api import *

NAME = "lateral_sidestep_bay"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "shift over into the {bay} and keep facing forward toward the {marker}",
    "move sideways into the {bay} so you end up aligned with the {marker}",
    "step across to the {bay} and stop facing the {marker}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    bx = float(r.uniform(1.6, 2.2))
    by = side * float(r.uniform(1.0, 1.5))
    b_half = max(1.5 * hl, 0.48)
    b.region(
        "bay_0", "side bay",
        (bx, by, goal_z(robot)),
        (b_half, b_half, 1.0),
        yaw=0.0,
        rgba=(0.2, 0.72, 0.88, 0.35),
    )
    c = b.color()
    b.fixture(
        "marker_0", f"{c} guide post",
        (bx + 2.55, by, 0.45),
        (0.12, 0.12, 0.45),
        rgba=(*COLORS[c], 1.0),
    )


def build(s, r, robot):
    z = goal_z(robot)
    preds = [
        P("in_region", "base", "bay_0"),
        P("at_pose", "base", pose=yaw_pose(s, "bay_0", z), tol_m=0.6, tol_rad=0.45),
        P("no_contact", "robot", "marker_0"),
    ]
    dist_m = xy_dist(s, "bay_0") + 0.5
    return Built(
        preds, "base", dist_m,
        {"bay": label(s, "bay_0"), "marker": label(s, "marker_0")},
        ["marker_0"],
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    clr = T("clearance", "robot", "scene", margin_m=margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    out = []
    if robot.family == "humanoid":
        for w_rot1, w_rot2, spd in ((5.0, 9.0, 0.42), (4.5, 9.5, 0.40), (5.5, 8.5, 0.43)):
            lim = T("limit", "speed", value=min(spd, max_f))
            s1 = st(
                [T("pose_to", "base", "bay_0", w_pos=1.8, w_rot=w_rot1), clr, lim] + base_terms,
                T("dist_below", "base", "bay_0", d=0.45),
            )
            s2 = st(
                [T("pose_to", "base", "bay_0", w_pos=2.0, w_rot=w_rot2), clr, lim] + base_terms,
                timeout(6.0),
            )
            out.append(Program([s1, s2]))
        return out
    for w_rot, pre_x in ((4.0, 0.0), (14.0, -0.5), (18.0, -0.6)):
        stages = []
        if pre_x != 0.0:
            stages.append(st(
                [T("pose_to", "base", "bay_0", x_offset_m=pre_x, w_pos=2.0, w_rot=w_rot), clr] + base_terms,
                timeout(6.0),
            ))
        stages.append(st(
            [T("pose_to", "base", "bay_0", w_pos=1.5, w_rot=w_rot), clr] + base_terms,
            T("dist_below", "base", "bay_0", d=0.25),
        ))
        stages.append(st(
            [T("pose_to", "base", "bay_0", w_pos=2.0, w_rot=12.0), clr] + base_terms,
            timeout(4.5),
        ))
        out.append(Program(stages))
    return out

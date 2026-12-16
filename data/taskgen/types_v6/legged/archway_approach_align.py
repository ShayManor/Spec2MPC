"""Walk between two arch pillars and dock aligned on a pad beyond the archway."""
from spec2mpc.taskgen.api import *

NAME = "archway_approach_align"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "walk through the {arch} between the pillars and park aligned on the {pad}",
    "pass cleanly through the {arch} and stop centered on the {pad}",
    "thread between the pillars of the {arch} and settle facing forward on the {pad}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    ax = float(r.uniform(2.0, 2.8))
    ay = float(r.uniform(-0.7, 0.7))
    arch_yaw = float(r.uniform(-0.35, 0.35))
    gap_half = float(r.uniform(0.75, 0.95))
    perp = np.array([-math.sin(arch_yaw), math.cos(arch_yaw)])
    fwd = np.array([math.cos(arch_yaw), math.sin(arch_yaw)])
    c_p = b.color()
    for k, sgn in enumerate((-1.0, 1.0)):
        px, py = ax + sgn * gap_half * perp[0], ay + sgn * gap_half * perp[1]
        b.fixture(
            f"pillar_{k}", f"{c_p} pillar",
            (px, py, 0.55),
            (0.16, 0.16, 0.55),
            quat=quat_yaw(arch_yaw),
            rgba=(*COLORS[c_p], 1.0),
        )
    b.region(
        "arch_0", "archway",
        (ax, ay, goal_z(robot)),
        (0.42, 0.42, 1.0),
        yaw=arch_yaw,
        rgba=(0.95, 0.6, 0.15, 0.25),
    )
    dx = ax + 1.85 * fwd[0]
    dy = ay + 1.85 * fwd[1]
    pad_half = max(1.5 * hl, 0.48)
    b.region(
        "pad_0", "docking pad",
        (dx, dy, goal_z(robot)),
        (pad_half, pad_half, 1.0),
        yaw=arch_yaw,
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    z = goal_z(robot)
    ap = pos(s, "arch_0")[:2].tolist()
    pp = pos(s, "pad_0")[:2].tolist()
    preds = [
        P("route_progress", "base", "arch_0", path=[ap, pp], tol_m=0.65),
        P("in_region", "base", "pad_0"),
        P("at_pose", "base", pose=yaw_pose(s, "pad_0", z), tol_m=0.55, tol_rad=0.50),
        P("no_contact", "robot", "pillar_0"),
        P("no_contact", "robot", "pillar_1"),
    ]
    dist_m = xy_dist(s, "arch_0") + xy_dist(s, "arch_0", "pad_0")
    return Built(
        preds, "base", dist_m,
        {"arch": label(s, "arch_0"), "pad": label(s, "pad_0")},
        ["pillar_0", "pillar_1"],
    )


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    is_hum = robot.family == "humanoid"
    out = []
    if is_hum:
        cfgs = ((1.4, 0.42, 6.0, 12.0), (1.6, 0.40, 5.0, 14.0), (1.3, 0.44, 7.0, 10.0))
    else:
        cfgs = ((1.1, 0.50, 12.0, 16.0), (1.5, 0.40, 12.0, 16.0), (1.0, 0.60, 12.0, 16.0))
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    for m_scale, spd, wr1, wr2 in cfgs:
        clr = T("clearance", "robot", "scene", margin_m=m_scale * margin)
        lim = T("limit", "speed", value=min(spd, max_f))
        s1 = st(
            [T("pose_to", "base", "arch_0", w_pos=1.8, w_rot=wr1), clr, lim] + base_terms,
            T("dist_below", "base", "arch_0", d=0.35),
        )
        s2 = st(
            [T("pose_to", "base", "pad_0", w_pos=1.8, w_rot=wr1), clr, lim] + base_terms,
            T("dist_below", "base", "pad_0", d=0.38 if is_hum else 0.25),
        )
        s3 = st(
            [T("pose_to", "base", "pad_0", w_pos=1.6 if is_hum else 1.5, w_rot=wr2), clr, lim] + base_terms,
            timeout(5.0 if is_hum else 4.5),
        )
        out.append(Program([s1, s2, s3]))
    return out

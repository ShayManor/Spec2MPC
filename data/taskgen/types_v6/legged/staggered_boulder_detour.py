"""Detour smoothly around staggered wide barriers blocking the direct line to the goal."""
from spec2mpc.taskgen.api import *

NAME = "staggered_boulder_detour"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 55.0
TEMPLATES = (
    "swing around both staggered barriers to reach the {target}",
    "detour past the wide blocks without touching them and stop at the {target}",
    "navigate around the staggered obstacles to finish at the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    x1 = float(r.uniform(2.0, 2.5))
    x2 = x1 + float(r.uniform(3.0, 3.5))
    c1, c2 = b.color(), b.color()
    b.fixture(
        "barrier_0", f"{c1} barrier",
        (x1, side * 0.25, 0.45),
        (0.25, 0.85, 0.45),
        rgba=(*COLORS[c1], 1.0),
    )
    b.fixture(
        "barrier_1", f"{c2} barrier",
        (x2, -side * 0.25, 0.45),
        (0.25, 0.85, 0.45),
        rgba=(*COLORS[c2], 1.0),
    )
    lat = float(r.uniform(1.30, 1.48))
    gx = x2 + float(r.uniform(1.8, 2.3))
    pts = np.array([
        [0.0, 0.0],
        [x1 - 0.7, -side * lat],
        [x1 + 0.5, -side * lat],
        [0.5 * (x1 + x2), 0.0],
        [x2 - 0.5, side * lat],
        [x2 + 0.6, side * lat],
        [gx, 0.0],
    ])
    b.path("route_0", "detour path", resample(pts, 0.3, closed=False))
    g_half = max(1.6 * hl, 0.56)
    b.region(
        "goal_0", "goal bay",
        (gx, 0.0, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    route = s.get("route_0").points[:, :2]
    b0 = route[int(np.argmin(np.abs(route[:, 0] - pos(s, "barrier_0")[0])))][:2]
    b1 = route[int(np.argmin(np.abs(route[:, 0] - pos(s, "barrier_1")[0])))][:2]
    tol = max(2.2 * layout(robot, "half_len_m"), 0.8)
    preds = [
        P("route_progress", "base", "route_0", path=np.round(np.array([b0, b1]), 3).tolist(), tol_m=tol),
        P("in_region", "base", "goal_0"),
        P("no_contact", "robot", "barrier_0"),
        P("no_contact", "robot", "barrier_1"),
    ]
    dist_m = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    return Built(preds, "base", dist_m, {"target": label(s, "goal_0")}, ["barrier_0", "barrier_1"])


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    c_mult = 1.4 if robot.family == "humanoid" else 1.0
    clr = T("clearance", "robot", "scene", margin_m=c_mult * margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    cfgs = (
        ((0.36, 0.42, 4.0), (0.34, 0.40, 5.5), (0.38, 0.44, 3.0))
        if robot.family == "humanoid"
        else ((0.45, 0.52, 2.5), (0.52, 0.60, 4.0), (0.38, 0.45, 6.0))
    )
    out = []
    for v_frac, spd, wc in cfgs:
        lim = T("limit", "speed", value=min(spd, max_f))
        sm = T("smooth", w=0.8 if robot.family == "humanoid" else 0.6)
        s1 = st(
            [T("follow_path", "base", "route_0", w_progress=4.0, w_contour=wc, v_ref_frac=v_frac), clr, lim, sm]
            + base_terms,
            T("path_progress", "base", "route_0", s_frac=0.92, tol_m=0.75),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr, lim, sm] + base_terms,
            T("dist_below", "base", "goal_0", d=0.2),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr, T("smooth", w=1.0)]
            + base_terms,
            timeout(5.5),
        )
        out.append(Program([s1, s2, s3]))
    return out

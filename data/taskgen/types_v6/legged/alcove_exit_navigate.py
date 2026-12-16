"""Exit a three-sided alcove through its side opening and navigate around the outside to a goal."""
from spec2mpc.taskgen.api import *

NAME = "alcove_exit_navigate"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 55.0
TEMPLATES = (
    "exit the enclosed alcove through its open side and walk around to the {target}",
    "leave the three-sided bay, go around the wall, and stop at the {target}",
    "escape the alcove without hitting the walls and reach the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    wx_front = float(r.uniform(1.45, 1.75))
    wx_back = -float(r.uniform(1.45, 1.75))
    wy_closed = side * float(r.uniform(1.25, 1.50))
    wy_open = -side * float(r.uniform(1.25, 1.50))
    poly = np.array([
        [wx_back, wy_open],
        [wx_back, wy_closed],
        [wx_front, wy_closed],
        [wx_front, wy_open],
    ])
    b.walls("alcove_walls", "alcove walls", [poly], height=0.9, thick=WALL_THICK_M)

    out_y = wy_open - side * float(r.uniform(1.55, 1.85))
    gx = wx_front + float(r.uniform(1.4, 2.0))
    gy = side * float(r.uniform(0.0, 0.7))
    pts = np.array([
        [0.0, 0.0],
        [0.0, out_y],
        [wx_front + 0.85, out_y],
        [gx, out_y],
        [gx, gy],
    ])
    b.path("route_0", "alcove escape route", resample(pts, 0.3, closed=False))
    g_half = max(1.6 * hl, 0.56)
    b.region(
        "goal_0", "outside bay",
        (gx, gy, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    route = s.get("route_0").points[:, :2]
    exit_pt = route[len(route) // 3].tolist()
    corner_pt = route[(2 * len(route)) // 3].tolist()
    tol = max(2.2 * layout(robot, "half_len_m"), 0.8)
    preds = [
        P("route_progress", "base", "route_0", path=[exit_pt, corner_pt], tol_m=tol),
        P("in_region", "base", "goal_0"),
        P("no_contact", "robot", "alcove_walls"),
    ]
    dist_m = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    return Built(preds, "base", dist_m, {"target": label(s, "goal_0")}, ["alcove_walls"])


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    is_hum = robot.family == "humanoid"
    clr = T("clearance", "robot", "scene", margin_m=(2.0 if is_hum else 1.2) * margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    lim = T("limit", "speed", value=min(0.43 if is_hum else 0.60, max_f))
    cfgs = ((0.36, 6.0), (0.38, 5.0), (0.34, 7.0)) if is_hum else ((0.45, 10.0), (0.35, 10.0), (0.60, 10.0))
    out = []
    for v_frac, wc in cfgs:
        s1 = st(
            [T("follow_path", "base", "route_0", w_progress=4.0, w_contour=wc, v_ref_frac=v_frac), clr, lim]
            + base_terms,
            T("path_progress", "base", "route_0", s_frac=0.92, tol_m=0.65),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.2), clr, lim] + base_terms,
            T("dist_below", "base", "goal_0", d=0.25),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.2), clr] + base_terms,
            timeout(5.0),
        )
        out.append(Program([s1, s2, s3]))
    return out

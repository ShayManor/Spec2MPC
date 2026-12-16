"""Weave left and right around a line of pillars to a finish bay."""
from spec2mpc.taskgen.api import *

NAME = "pillar_slalom_legged"
FAMILIES = ("quadruped",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "weave around the pillars and stop in the {target}",
    "slalom left and right past each pillar to reach the {target}",
    "zig-zag through the row of pillars without touching them and finish at the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    n = 2
    gap = float(r.uniform(3.0, 3.5))
    lat = float(r.uniform(1.05, 1.25))
    side = float(r.choice([-1.0, 1.0]))
    x0 = float(r.uniform(1.8, 2.3))
    c_p = b.color()
    for k in range(n):
        b.fixture(
            f"pillar_{k}", f"{c_p} pillar",
            (x0 + k * gap, 0.0, 0.55),
            (0.16, 0.16, 0.55),
            rgba=(*COLORS[c_p], 1.0),
        )
    pts = [np.zeros(2)]
    for k in range(n):
        px = x0 + k * gap
        py = side * ((-1.0) ** k) * lat
        pts.append(np.array([px - 0.5, py]))
        pts.append(np.array([px + 0.5, py]))
    xf = x0 + (n - 1) * gap + 1.8
    pts.append(np.array([xf, 0.0]))
    b.path("route_0", "slalom route", resample(np.array(pts), 0.3, closed=False))
    g_half = max(1.6 * hl, 0.52)
    b.region(
        "finish_0", "finish bay",
        (xf + 0.5, 0.0, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    pillars = ids(s, "pillar_")
    route = s.get("route_0").points[:, :2]
    weave = [route[int(np.argmin(np.abs(route[:, 0] - pos(s, p)[0])))][:2] for p in pillars]
    tol = max(2.2 * layout(robot, "half_len_m"), 0.8)
    preds = [
        P("route_progress", "base", "route_0", path=np.round(np.array(weave), 3).tolist(), tol_m=tol),
        P("in_region", "base", "finish_0"),
    ] + [P("no_contact", "robot", p) for p in pillars]
    dist_m = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1))) + 0.5
    return Built(preds, "base", dist_m, {"target": label(s, "finish_0")}, pillars)


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    clr = T("clearance", "robot", "scene", margin_m=margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    out = []
    for v_frac, spd, wc in ((0.32, 0.42, 6.5), (0.30, 0.38, 8.0)):
        lim = T("limit", "speed", value=min(spd, max_f))
        sm = T("smooth", w=0.6)
        s1 = st(
            [T("follow_path", "base", "route_0", w_progress=4.0, w_contour=wc, v_ref_frac=v_frac), clr, lim, sm]
            + base_terms,
            T("path_progress", "base", "route_0", s_frac=0.96, tol_m=0.75),
        )
        s2 = st(
            [T("pose_to", "base", "finish_0", w_pos=2.0), clr, lim, sm] + base_terms,
            T("dist_below", "base", "finish_0", d=0.2),
        )
        s3 = st(
            [T("pose_to", "base", "finish_0", w_pos=2.0), clr, T("smooth", w=1.0)]
            + base_terms,
            timeout(6.5),
        )
        out.append(Program([s1, s2, s3]))
    return out

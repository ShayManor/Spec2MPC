"""Traverse an L-shaped walled hallway around a corner to a finish bay."""
from spec2mpc.taskgen.api import *

NAME = "corridor_l_turn"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 55.0
TEMPLATES = (
    "walk down the hallway, turn the corner, and stop in the {target}",
    "follow the L-shaped corridor around the bend to the {target}",
    "stay inside the corridor walls around the turn and finish at the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    w = float(r.uniform(2.6, 3.0))
    hw = 0.5 * w
    side = float(r.choice([-1.0, 1.0]))
    l1 = float(r.uniform(2.6, 3.3))
    l2 = float(r.uniform(2.6, 3.3))
    bend = side * float(r.uniform(0.85, 1.15))
    back = -1.2
    dir2 = np.array([math.cos(bend), math.sin(bend)])
    perp2 = np.array([-math.sin(bend), math.cos(bend)])
    p_turn = np.array([l1, 0.0])
    p_end = p_turn + l2 * dir2
    # Miter corner vertices for the inner and outer walls
    bis = np.array([0.0, side]) + (side * perp2)
    bis_n = bis / max(float(np.linalg.norm(bis)), 1e-6)
    miter = hw / max(float(np.dot(bis_n, np.array([0.0, side]))), 0.35)
    c_in = p_turn + miter * bis_n
    c_out = p_turn - miter * bis_n
    outer = np.array([[back, -side * hw], c_out.tolist(), (p_end - side * hw * perp2).tolist()])
    inner = np.array([[back, side * hw], c_in.tolist(), (p_end + side * hw * perp2).tolist()])
    b.walls("hall_walls", "hallway walls", [np.vstack([outer[::-1], inner])], height=0.9, thick=WALL_THICK_M)

    pts = np.vstack([
        np.array([[0.0, 0.0], [l1 * 0.6, 0.0], p_turn.tolist()]),
        np.array([(p_turn + 0.4 * l2 * dir2).tolist(), p_end.tolist()]),
    ])
    b.path("route_0", "hallway centerline", resample(pts, 0.3, closed=False))
    g_half = max(1.5 * hl, 0.48)
    b.region(
        "finish_0", "corridor end bay",
        (float(p_end[0]), float(p_end[1]), goal_z(robot)),
        (g_half, g_half, 1.0),
        yaw=bend,
        rgba=(0.2, 0.8, 0.35, 0.35),
    )


def build(s, r, robot):
    route = s.get("route_0").points[:, :2]
    mid = route[len(route) // 2].tolist()
    end = route[-1].tolist()
    tol = max(2.2 * layout(robot, "half_len_m"), 0.75)
    preds = [
        P("route_progress", "base", "route_0", path=[mid, end], tol_m=tol),
        P("in_region", "base", "finish_0"),
        P("no_contact", "robot", "hall_walls"),
    ]
    dist_m = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    return Built(preds, "base", dist_m, {"target": label(s, "finish_0")}, ["hall_walls"])


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    clr = T("clearance", "robot", "scene", margin_m=1.4 * margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    out = []
    for v_frac, spd, wc in ((0.32, 0.42, 6.0), (0.30, 0.40, 5.0)):
        lim = T("limit", "speed", value=min(spd, max_f))
        sm = T("smooth", w=0.6)
        s1 = st(
            [T("follow_path", "base", "route_0", w_progress=4.0, w_contour=wc, v_ref_frac=v_frac), clr, lim, sm]
            + base_terms,
            T("path_progress", "base", "route_0", s_frac=0.95, tol_m=0.65),
        )
        s2 = st(
            [T("pose_to", "base", "finish_0", w_pos=2.0), clr, lim, sm] + base_terms,
            T("dist_below", "base", "finish_0", d=0.22),
        )
        s3 = st(
            [T("pose_to", "base", "finish_0", w_pos=2.0), clr, T("smooth", w=1.0)]
            + base_terms,
            timeout(6.5),
        )
        out.append(Program([s1, s2, s3]))
    return out

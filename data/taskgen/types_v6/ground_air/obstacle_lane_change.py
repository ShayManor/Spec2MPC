"""Change lanes around a closed construction zone into the adjacent lane and stay there to the finish."""
from spec2mpc.taskgen.api import *

NAME = "obstacle_lane_change"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "change lanes around the {barrier} and stop in the {target}",
    "move out of the blocked lane past the {barrier}, then stay in the adjacent lane to the {target}",
    "avoid the lane closure at the {barrier} and pull to a stop in the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    lane_sep = float(r.uniform(3.6, 4.4)) * hl
    road_len = 34.0 * hl
    # Road pavement spans both lanes with generous margins
    y_min = min(-2.1 * hl, side * lane_sep - 2.1 * hl)
    y_max = max(2.1 * hl, side * lane_sep + 2.1 * hl)
    y_mid = 0.5 * (y_min + y_max)
    y_half = 0.5 * (y_max - y_min)
    b.region("road_0", "two-lane roadway", (0.5 * road_len - 1.5 * hl, y_mid, 0.01),
             (0.5 * road_len + 3.5 * hl, y_half, 0.01), rgba=(0.25, 0.27, 0.3, 0.45), flat=True)
    # Outer roadway curb walls (one polyline per walls() body so wall_boxes never joins opposite curbs)
    x0, x1 = -3.0 * hl, road_len + 2.0 * hl
    b.walls("curb_left", "left road curb", [np.array([[x0, y_max], [x1, y_max]])],
            height=max(0.18, 0.35 * hl), thick=0.12 * hl)
    b.walls("curb_right", "right road curb", [np.array([[x0, y_min], [x1, y_min]])],
            height=max(0.18, 0.35 * hl), thick=0.12 * hl)

    # Lane closure in starting lane (y = 0)
    bx = float(r.uniform(15.0, 17.0)) * hl
    b.fixture("barrier_0", "lane barrier", (bx, 0.0, 0.35 * hl),
              (1.6 * hl, 0.85 * hl, 0.35 * hl), rgba=(0.95, 0.45, 0.1, 1.0))
    b.fixture("cone_0", "warning cone", (bx - 2.8 * hl, 0.0, 0.2), (0.14, 0.14, 0.2), rgba=(1.0, 0.45, 0.0, 1.0))
    b.fixture("cone_1", "warning cone", (bx + 2.8 * hl, 0.0, 0.2), (0.14, 0.14, 0.2), rgba=(1.0, 0.45, 0.0, 1.0))

    # Smooth lane-change trajectory into the adjacent lane, remaining there to the finish
    xs = np.linspace(0.0, road_len, 101)
    u = np.clip((xs - 4.0 * hl) / (10.0 * hl), 0.0, 1.0)
    ys = side * lane_sep * 0.5 * (1.0 - np.cos(math.pi * u))
    b.path("lane_route", "lane-change route", np.c_[xs, ys])

    b.region("finish_0", "adjacent lane finish", (road_len - 1.5 * hl, side * lane_sep, goal_z(robot)),
             (max(1.8 * hl, 0.6), max(1.4 * hl, 0.45), 1.0), rgba=(0.2, 0.85, 0.35, 0.4), flat=True)


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    route = s.get("lane_route").points[:, :2]
    checks = route[[45, 75, len(route) - 1]]
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    obs = ["curb_left", "curb_right", "barrier_0", "cone_0", "cone_1"]
    preds = [
        P("route_progress", "base", "lane_route", path=np.round(checks, 3).tolist(), tol_m=max(1.4 * hl, 0.55)),
        P("on_road", "base", "road_0"),
        P("in_region", "base", "finish_0"),
        P("stopped", "base", max_mps=0.15, window_s=0.6),
    ] + [P("no_contact", "robot", o) for o in obs]
    return Built(preds, "base", dist,
                 {"barrier": label(s, "barrier_0"), "target": label(s, "finish_0")}, obs)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    kart = robot.family == "kart"
    out = []
    for v in (0.30, 0.45, 0.58):
        stages = [
            st([T("follow_path", "base", "lane_route", w_progress=1.0, w_contour=15.0, w_lag=2.0, v_ref_frac=v),
                T("clearance", "robot", "scene", margin_m=max(0.2, 0.35 * hl), w=3.5),
                T("smooth", w=0.4)],
               T("path_progress", "base", "lane_route", s_frac=0.96, tol_m=max(0.6, hl))),
            st([T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=2.5),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.15 if kart else 0.35),
                T("smooth", w=1.0)],
               timeout(5.0 if kart else 4.0)),
        ]
        if kart:
            stages.append(st([T("pose_to", "base", "finish_0", w_pos=6.0, w_rot=2.0),
                              T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, wz_radps=0.0, w=10.0)],
                             timeout(2.0)))
        out.append(Program(stages))
    return out

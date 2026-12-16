from spec2mpc.taskgen.api import *

NAME = "highway_offramp"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 55.0
TEMPLATES = (
    "leave the highway using the {exit} and stop in the {target}",
    "take the {exit}, then pull to a stop in the {target}",
)


def scene(b, robot):
    r = b.rng
    h = max(layout(robot, "half_len_m"), 0.3)
    stretch = float(r.uniform(0.95, 1.12))
    side = float(r.choice([-1.0, 1.0]))
    w = 2.3 * h
    end = 38.0 * h * stretch
    xs = np.linspace(0.0, end, 153)
    u = np.clip((xs / (h * stretch) - 5.0) / 23.0, 0.0, 1.0)
    # A shallow, smooth exit remains feasible for a car-like robot.
    ys = -11.0 * h * (3.0 * u ** 2 - 2.0 * u ** 3)
    upper = ys + w
    j = int(np.flatnonzero(upper < -w)[0])
    a = float((-w - upper[j - 1]) / (upper[j] - upper[j - 1]))
    cross = float(xs[j - 1] + a * (xs[j] - xs[j - 1]))
    # Outline of the union of the straight highway and the diverging ramp.
    # Its inward notch is the gore: cutting across it leaves the road.
    outline = [[-5.0 * h, w], [end, w], [end, -w], [cross, -w]]
    outline += [[float(x), float(y)] for x, y in zip(xs[j:], upper[j:])]
    outline += [[float(x), float(y - w)] for x, y in zip(xs[::-1], ys[::-1])]
    outline += [[-5.0 * h, -w]]
    poly = np.asarray(outline, dtype=float)
    poly[:, 1] *= side
    b.ent("highway_0", "highway and exit pavement", "region", (0, 0, 0),
          points=np.c_[poly, np.zeros(len(poly))])
    closed = np.vstack([poly, poly[0]])
    b.walls("curb_0", "road edges and exit divider", [closed],
            height=max(0.16, 0.35 * h), thick=0.10 * h)
    finish_x = 34.0 * h * stretch
    route_x = np.linspace(0.0, finish_x, 100)
    route_u = np.clip((route_x / (h * stretch) - 5.0) / 23.0, 0.0, 1.0)
    route_y = side * (-11.0 * h * (3.0 * route_u ** 2 - 2.0 * route_u ** 3))
    exit_label = "right-hand exit" if side > 0 else "left-hand exit"
    b.path("exit_route", exit_label, np.c_[route_x, route_y])
    b.region("exit_stop", "exit stopping area",
             (finish_x, -side * 11.0 * h, goal_z(robot)),
             (1.8 * h, 1.5 * h, 1.0),
             rgba=(0.2, 0.75, 0.9, 0.35))
    # A visual destination on the through road makes the fork legible.
    b.region("through_0", "continuing highway",
             (34.0 * h * stretch, 0.0, goal_z(robot)),
             (2.0 * h, 1.6 * h, 1.0),
             rgba=(0.8, 0.8, 0.8, 0.2))


def build(s, r, robot):
    route = s.get("exit_route").points[:, :2]
    poly = s.get("highway_0").points[:, :2]
    h = max(layout(robot, "half_len_m"), 0.3)
    checkpoints = route[[55, 80, 99]]
    preds = [
        P("route_progress", "base", "exit_route",
          path=checkpoints.tolist(), tol_m=1.6 * h),
        P("on_road", "base", "highway_0", poly=poly.tolist()),
        P("no_contact", "robot", "curb_0"),
        P("in_region", "base", "exit_stop"),
        P("stopped", "base", max_mps=0.10, window_s=0.8),
    ]
    distance = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
    return Built(preds, "base", distance,
                 {"exit": label(s, "exit_route"), "target": label(s, "exit_stop")},
                 ["curb_0"])


def programs(card, s, robot):
    h = max(layout(robot, "half_len_m"), 0.3)
    out = []
    for speed in (0.30, 0.45, 0.60):
        out.append(Program([
            st([
                T("follow_path", "base", "exit_route", w_progress=1.0,
                  w_contour=14.0, w_lag=2.0, v_ref_frac=speed),
                T("clearance", "robot", "scene", margin_m=0.25 * h, w=3.0),
                T("smooth", w=0.5),
            ], T("path_progress", "base", "exit_route", s_frac=0.97, tol_m=h)),
            st([
                T("pose_to", "base", "exit_stop", w_pos=8.0, w_rot=2.0),
                T("limit", "speed", value=0.25),
                T("smooth", w=1.0),
            ], timeout(5.0)),
            st([
                T("pose_to", "base", "exit_stop", w_pos=5.0, w_rot=1.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0,
                  wz_radps=0.0, w=10.0),
                T("limit", "speed", value=0.05),
            ], timeout(2.0)),
        ]))
    return out

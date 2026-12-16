from spec2mpc.taskgen.api import *

NAME = "overtake_and_merge"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 60.0
TEMPLATES = (
    "pass the {vehicle} on its left, then merge back into the {target} and stop",
    "use the opposite lane to overtake the {vehicle}, then return to the {target} and stop",
)


def scene(b, robot):
    r = b.rng
    h = layout(robot, "half_len_m")
    # The starting lane is centered at y=0; the passing lane is to its left.
    lane_sep = float(r.uniform(3.8, 4.2)) * h
    car_x = float(r.uniform(17.0, 18.0)) * h
    b.region("road_0", "two-way road", (18.0*h, lane_sep/2, 0.012),
             (22.0*h, lane_sep/2 + 2.0*h, 0.01),
             rgba=(0.25, 0.27, 0.30, 0.45), flat=True)
    b.fixture("vehicle_0", "stalled vehicle", (car_x, 0.0, 0.65*h),
              (2.0*h, 0.85*h, 0.65*h),
              rgba=(*COLORS[b.color()], 1.0))

    # Broad, smooth lane changes are feasible for a car-like kart as well as
    # differential-drive robots. The entire start neighborhood is unobstructed.
    x = np.linspace(0.0, 36.0*h, 121)
    y = np.zeros_like(x)
    for k, xx in enumerate(x/h):
        if 4.0 < xx < 13.0:
            y[k] = lane_sep * 0.5 * (1.0 - math.cos(math.pi*(xx-4.0)/9.0))
        elif 13.0 <= xx <= 22.0:
            y[k] = lane_sep
        elif 22.0 < xx < 31.0:
            y[k] = lane_sep * 0.5 * (1.0 + math.cos(math.pi*(xx-22.0)/9.0))
    b.path("passing_route_0", "overtaking route", np.c_[x, y])
    b.path("passing_checks_0", "passing checkpoints",
           np.array([[14.0*h, lane_sep], [21.0*h, lane_sep], [32.0*h, 0.0]]))
    b.region("finish_0", "original lane ahead of the vehicle",
             (36.0*h, 0.0, goal_z(robot)),
             (1.7*h, 1.1*h, 1.0), rgba=(0.2, 0.8, 0.35, 0.35))


def build(s, r, robot):
    h = layout(robot, "half_len_m")
    route = s.get("passing_route_0").points[:, :2]
    checks = s.get("passing_checks_0").points[:, :2]
    preds = [
        P("route_progress", "base", "passing_checks_0",
          path=checks.tolist(), tol_m=1.0*h),
        P("on_road", "base", "road_0"),
        P("no_contact", "robot", "vehicle_0"),
        P("in_region", "base", "finish_0"),
        P("stopped", "base", window_s=0.7, max_mps=0.12),
    ]
    distance = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    return Built(preds, "base", distance,
                 {"vehicle": label(s, "vehicle_0"), "target": label(s, "finish_0")},
                 ["vehicle_0"])


def programs(card, s, robot):
    h = layout(robot, "half_len_m")
    out = []
    for speed in (0.3, 0.45, 0.6):
        out.append(Program([
            st([
                T("follow_path", "base", "passing_route_0",
                  w_progress=1.0, w_contour=15.0, w_lag=2.0,
                  v_ref_frac=speed),
                T("clearance", "robot", "scene", margin_m=0.35*h, w=4.0),
                T("smooth", w=0.4),
            ], T("path_progress", "base", "passing_route_0",
                 s_frac=0.97, tol_m=1.0*h)),
            st([
                T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=2.0),
                T("limit", "speed", value=max(0.2, 0.7*h)),
                T("smooth", w=0.5),
            ], timeout(7.0)),
            st([
                T("pose_to", "base", "finish_0", w_pos=5.0, w_rot=2.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0,
                  wz_radps=0.0, w=10.0),
            ], timeout(1.5)),
        ]))
    return out

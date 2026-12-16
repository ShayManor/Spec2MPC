"""Reverse direction around a static median and stop in the opposing lane."""
from spec2mpc.taskgen.api import *

NAME = "median_uturn"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 65.0
TEMPLATES = (
    "make a U-turn around the end of the median and stop in the {target}",
    "turn around the median into the opposite lane and stop in the {target}",
)


def scene(b, robot):
    hl = layout(robot, "half_len_m")
    radius = float(b.rng.uniform(7.0, 9.0)) * hl
    approach = float(b.rng.uniform(10.0, 14.0)) * hl
    # The median extends behind the start; its forward end is the turn centre.
    # The generous turning radius accommodates car-like steering.
    rear = -6.0 * hl
    b.fixture("median_0", "central median",
              ((rear + approach) / 2.0, radius, 0.3 * hl),
              ((approach - rear) / 2.0, 0.7 * hl, 0.3 * hl),
              rgba=(0.65, 0.65, 0.62, 1.0))

    incoming = np.c_[np.linspace(0.0, approach, 12), np.zeros(12)]
    theta = np.linspace(-math.pi / 2.0, math.pi / 2.0, 41)
    turn = np.c_[approach + radius * np.cos(theta),
                 radius + radius * np.sin(theta)]
    outgoing = np.c_[np.linspace(approach, 0.0, 12),
                     np.full(12, 2.0 * radius)]
    route = np.concatenate([incoming, turn[1:], outgoing[1:]], axis=0)
    b.path("uturn_route_0", "route around the median",
           resample(route, max(hl, 0.15), closed=False))
    b.region("finish_0", "opposite-lane stopping bay",
             (0.0, 2.0 * radius, goal_z(robot)),
             (2.0 * hl, 1.5 * hl, 1.0), yaw=math.pi,
             rgba=(0.2, 0.7, 0.95, 0.3))


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    route = s.get("uturn_route_0").points[:, :2]
    distance = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    predicates = [
        P("route_progress", "base", "uturn_route_0",
          path=route.tolist(), tol_m=1.8 * hl),
        P("on_route", "base", "uturn_route_0",
          path=route.tolist(), tol_m=2.8 * hl),
        P("no_contact", "robot", "median_0"),
        P("in_region", "base", "finish_0"),
        P("at_pose", "base",
          pose=yaw_pose(s, "finish_0", layout(robot, "base_height_m")),
          tol_m=1.5 * hl, tol_rad=0.22),
        P("stopped", "base", max_mps=0.08, window_s=0.7),
    ]
    return Built(predicates, "base", distance,
                 {"target": label(s, "finish_0")}, ["median_0"])


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    result = []
    for speed in (0.3, 0.45, 0.6):
        result.append(Program([
            st([
                T("follow_path", "base", "uturn_route_0",
                  w_progress=1.0, w_contour=14.0, w_lag=2.0,
                  v_ref_frac=speed),
                T("clearance", "robot", "median_0",
                  margin_m=0.5 * hl, w=8.0),
                T("smooth", w=0.4),
            ], T("path_progress", "base", "uturn_route_0",
                 s_frac=0.99, tol_m=hl)),
            st([
                T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=5.0),
                T("limit", "speed", value=max(0.15, 0.6 * hl)),
                T("smooth", w=1.0),
            ], timeout(5.0)),
            st([
                T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=5.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0,
                  wz_radps=0.0, w=12.0),
            ], timeout(2.0)),
        ]))
    return result

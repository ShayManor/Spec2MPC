"""Escape a blind alley before approaching a nearby destination outside it."""
from spec2mpc.taskgen.api import *

NAME = "blind_alley_escape"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 5.0
HORIZON_S = 85.0
TEMPLATES = (
    "get out of the dead-end alley and stop in the {target}",
    "leave the blind alley and pull into the {target} outside",
    "escape the dead end, then stop in the {target}",
)


def scene(b, robot):
    r = b.rng
    h = layout(robot, "half_len_m") * float(r.uniform(1.0, 1.12))
    side = float(r.choice([-1.0, 1.0]))
    mouth = -4.0 * h
    end = 5.0 * h
    width = 2.0 * h
    height = max(0.35, 0.8 * h)
    # The robot starts at the origin facing the closed end. The apron
    # behind the mouth is deliberately empty and large enough to maneuver.
    lines = [
        np.array([[mouth, -width], [end, -width]]),
        np.array([[mouth, width], [end, width]]),
        np.array([[end, -width], [end, width]]),
    ]
    b.walls("alley_walls", "dead-end alley walls", lines,
            height=height, thick=max(0.04, 0.12 * h))

    z = goal_z(robot)
    b.region("retreat_0", "open apron", (-14.0 * h, 0.0, z),
             (0.7 * h, 0.7 * h, 1.0),
             rgba=(0.3, 0.6, 0.9, 0.15))

    # A forward S bend begins after the straight retreat. Its generous
    # curvature lets a car-like robot change sides without turning in place.
    u = np.linspace(0.0, 1.0, 49)
    x = -14.0 * h + 14.0 * h * u
    y = side * 8.0 * h * (u - np.sin(2.0 * np.pi * u) / (2.0 * np.pi))
    pts = np.c_[x, y]
    pts = np.vstack([pts, [3.0 * h, side * 8.0 * h],
                     [6.0 * h, side * 8.0 * h]])
    b.path("departure_0", "route around the alley wall", pts)
    b.region("finish_0", "outside arrival bay",
             (6.0 * h, side * 8.0 * h, z),
             (max(1.8 * h, 0.5), max(1.4 * h, 0.4), 1.0),
             rgba=(0.2, 0.8, 0.35, 0.35))


def build(s, r, robot):
    route = s.get("departure_0").points[:, :2]
    # Ordered checkpoints distinguish leaving through the mouth from
    # reaching the nearby bay by trying to cross an alley wall.
    checks = route[[0, 16, 32, 48, len(route) - 1]]
    h = abs(float(pos(s, "retreat_0")[0])) / 14.0
    preds = [
        P("route_progress", "base", "departure_0",
          path=np.round(checks, 4).tolist(), tol_m=1.3 * h),
        P("in_region", "base", "finish_0"),
        P("stopped", "base", max_mps=0.12, window_s=0.7),
        P("at_pose", "base", pose=yaw_pose(s, "finish_0", goal_z(robot)),
          tol_m=max(1.6 * h, 0.45), tol_rad=0.25),
        P("no_contact", "robot", "alley_walls"),
    ]
    distance = float(np.linalg.norm(pos(s, "retreat_0")[:2]))
    distance += float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    return Built(preds, "base", distance,
                 {"target": label(s, "finish_0")}, ["alley_walls"])


def programs(card, s, robot):
    h = abs(float(pos(s, "retreat_0")[0])) / 14.0
    out = []
    for speed, retreat_time in ((0.3, 32.0), (0.45, 27.0), (0.6, 23.0)):
        # Keeping the initial yaw while targeting a point directly behind
        # gives the nonholonomic controller a straight reversing seed.
        retreat = st([
            T("pose_to", "base", "retreat_0", w_pos=8.0, w_rot=6.0),
            T("clearance", "robot", "scene", margin_m=0.15 * h, w=3.0),
            T("smooth", w=0.6),
        ], timeout(retreat_time))
        depart = st([
            T("follow_path", "base", "departure_0", w_progress=1.0,
              w_contour=12.0, w_lag=2.0, v_ref_frac=speed),
            T("clearance", "robot", "scene", margin_m=0.15 * h, w=3.0),
            T("smooth", w=0.4),
        ], T("path_progress", "base", "departure_0", s_frac=0.98,
             tol_m=max(0.5, h)))
        finish = st([
            T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=4.0),
            T("limit", "speed", value=0.35),
            T("smooth", w=1.0),
        ], timeout(7.0))
        hold = st([
            T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=4.0),
            T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0,
              wz_radps=0.0, w=5.0),
        ], timeout(2.0))
        out.append(Program([retreat, depart, finish, hold]))
    return out

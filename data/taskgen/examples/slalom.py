"""Weave left and right through a line of cones to a finish box. Source: OMNI-EPIC go_forward / cone courses."""
from spec2mpc.taskgen.api import *

NAME = "slalom"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"  # this module builds its own scene in scene(); else the name of an existing scene kind
OVERHEAD_S = 2.0
HORIZON_S = 40.0
TEMPLATES = ("weave through the cones to the {target}", "slalom between the cones and stop in the {target}",
             "zig-zag around each cone, then pull into the {target}")


def scene(b, robot):
    # robot at the origin heading +x; cones on the x axis, spacing and weave width scaled by the robot's half length
    r = b.rng
    hl = layout(robot, "half_len_m")
    n = int(r.integers(3, 6))
    gap = max(10.0 * hl, 2.5) * float(r.uniform(0.9, 1.2))
    lat = max(3.0 * hl, 0.8)
    x0 = gap
    for k in range(n):
        b.fixture(f"cone_{k}", "traffic cone", (x0 + k * gap, 0.0, 0.2), (0.12, 0.12, 0.2), rgba=(1.0, 0.45, 0.0, 1))
    # the planner's reference route: alternate sides of each cone, first side random
    side = float(r.choice([-1.0, 1.0]))
    pts = [np.zeros(2)] + [np.array([x0 + k * gap, side * (-1) ** k * lat]) for k in range(n)]
    xf = x0 + n * gap + gap / 2
    pts.append(np.array([xf, 0.0]))
    b.path("route_0", "slalom route", resample(np.array(pts), max(hl, 0.25), closed=False))
    b.region("finish_0", "finish box", (xf + 1.5 * hl + 0.5, 0.0, goal_z(robot)), (max(2 * hl, 0.6), lat, 1.0))


def build(s, r, robot):
    cones = ids(s, "cone_")
    route = s.get("route_0").points
    # the weave points (one beside each cone) must be passed in order; one route point per cone
    weave = [route[int(np.argmin(np.abs(route[:, 0] - pos(s, c)[0])))][:2] for c in cones]
    tol = max(1.5 * layout(robot, "half_len_m"), 0.5)
    preds = [P("route_progress", "base", "route_0", path=np.round(np.array(weave), 3).tolist(), tol_m=tol),
             P("in_region", "base", "finish_0")] + [P("no_contact", "robot", c) for c in cones]
    dist = float(np.sum(np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)))
    return Built(preds, "base", dist, {"target": label(s, "finish_0")}, cones)


def programs(card, s, robot):
    # follow the route at three speeds, then stop in the finish box
    fin = T("pose_to", "base", "finish_0")
    out = []
    for v in (0.3, 0.5, 0.7):
        out.append(Program([st([T("follow_path", "base", "route_0", w_progress=1.0, w_contour=10.0, v_ref_frac=v),
                                T("clearance", "robot", "scene", margin_m=0.1)],
                               T("path_progress", "base", "route_0", s_frac=0.95, tol_m=2.0)),
                            st([fin, T("limit", "speed", value=0.2)], timeout(6.0))]))
    return out

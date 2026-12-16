"""Weave in 3D between tall vertical pillars at flight altitude and hover in the finish zone."""
from spec2mpc.taskgen.api import *

NAME = "aerial_pillar_slalom"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "slalom around the tall pillars in flight and stop in the {target}",
    "weave between the vertical pillars at altitude, then hold at the {target}",
    "zig-zag around each pillar without touching any and settle in the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    n = int(r.integers(3, 5))
    gap = max(2.8, 7.5 * hl) * float(r.uniform(0.95, 1.15))
    lat = max(1.35, 3.2 * hl)
    alt = float(r.uniform(1.3, 1.9))
    pr = max(0.18, 0.45 * hl)
    ph = 3.6
    side = float(r.choice([-1.0, 1.0]))
    pts = [np.array([0.0, 0.0, 0.7])]
    for k in range(n):
        px = 2.4 + k * gap
        b.fixture(f"pillar_{k}", f"tall pillar {k + 1}", (px, 0.0, 0.5 * ph),
                  (pr, pr, 0.5 * ph), rgba=(0.65, 0.3, 0.25, 1.0))
        wy = side * ((-1.0) ** k) * lat
        wz = float(np.clip(alt + r.uniform(-0.25, 0.25), 1.0, 2.5))
        b.region(f"wp_{k}", f"slalom waypoint {k + 1}", (px, wy, wz),
                 (0.4, 0.4, 0.4), ground=False, rgba=(0.2, 0.75, 0.95, 0.25))
        pts.append(np.array([px, wy, wz]))
    fx = 2.4 + (n - 1) * gap + 0.9 * gap
    b.region("finish_0", "finish hover zone", (fx, 0.0, alt),
             (max(0.55, 1.6 * hl), max(0.55, 1.6 * hl), 0.55),
             ground=False, rgba=(0.2, 0.85, 0.35, 0.35))
    pts.append(np.array([fx, 0.0, alt]))
    # Smooth 3D polyline through the weave waypoints
    dense = []
    for a, c in zip(pts[:-1], pts[1:]):
        for u in np.linspace(0.0, 1.0, 9, endpoint=False):
            dense.append((1.0 - u) * a + u * c)
    dense.append(pts[-1])
    b.path("slalom_route", "3D pillar slalom route", np.array(dense))


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    pillars = ids(s, "pillar_")
    wps = sorted(ids(s, "wp_"), key=lambda x: int(x.split("_")[1]))
    checks = [pos(s, w)[:2].tolist() for w in wps] + [pos(s, "finish_0")[:2].tolist()]
    route = s.get("slalom_route").points
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    preds = [
        P("route_progress", "base", "slalom_route", path=np.round(checks, 3).tolist(), tol_m=max(0.85, 2.0 * hl)),
        P("in_region", "base", "finish_0"),
        P("upright", "base", tol_rad=0.2),
        P("stopped", "base", max_mps=0.2, window_s=0.5),
    ] + [P("no_contact", "robot", p) for p in pillars]
    return Built(preds, "base", dist, {"target": label(s, "finish_0")}, pillars)


def programs(card, s, robot):
    wps = sorted(ids(s, "wp_"), key=lambda x: int(x.split("_")[1]))
    out = []
    for v in (0.35, 0.45):
        out.append(Program([
            st([T("follow_path", "base", "slalom_route", w_progress=5.0, w_contour=6.0, w_lag=4.0, v_ref_frac=0.35),
                T("clearance", "robot", "scene", margin_m=0.5, w=3.0),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "finish_0", d=0.8)),
            st([T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.45, w=2.0),
                T("limit", "speed", value=0.25),
                T("limit", "accel", value=0.25),
                T("limit", "tilt", value=0.3),
                T("smooth", w=5.0)],
               T("dist_below", "base", "finish_0", d=0.35)),
            st([T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=3.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=5.0),
                T("limit", "speed", value=0.15),
                T("limit", "accel", value=0.25),
                T("limit", "tilt", value=0.3),
                T("smooth", w=5.0)],
               timeout(3.0)),
        ]))
    # Waypoint-chaining pose_to seed
    stages = [
        st([T("pose_to", "base", w, w_pos=10.0, w_rot=2.0),
            T("clearance", "robot", "scene", margin_m=0.5, w=3.0),
            T("limit", "speed", value=0.35),
            T("limit", "accel", value=0.3),
            T("limit", "tilt", value=0.35),
            T("smooth", w=5.0)],
           T("dist_below", "base", w, d=0.45))
        for w in wps
    ]
    stages.append(st([
        T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=2.0),
        T("clearance", "robot", "scene", margin_m=0.45, w=2.0),
        T("limit", "speed", value=0.32),
        T("limit", "accel", value=0.3),
        T("limit", "tilt", value=0.35),
        T("smooth", w=5.0),
    ], T("dist_below", "base", "finish_0", d=0.35)))
    stages.append(st([
        T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=3.0),
        T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=5.0),
        T("limit", "speed", value=0.15),
        T("limit", "accel", value=0.25),
        T("limit", "tilt", value=0.3),
        T("smooth", w=5.0),
    ], timeout(3.0)))
    out.append(Program(stages))
    return out

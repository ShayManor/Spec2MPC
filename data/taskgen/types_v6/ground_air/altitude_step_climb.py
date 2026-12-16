"""Climb a sequence of ascending 3D altitude checkpoints over hurdles to a high hover zone."""
from spec2mpc.taskgen.api import *

NAME = "altitude_step_climb"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "climb in altitude steps over the hurdles and hover at the {target}",
    "ascend through each stepped altitude zone to reach and hold the {target}",
    "clear the low walls by climbing step by step to the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    dx = max(2.2, 5.5 * hl)
    z0 = float(r.uniform(0.9, 1.2))
    dz = float(r.uniform(0.7, 0.95))
    y_lat = float(r.uniform(-0.8, 0.8))
    pts = [np.array([0.0, 0.0, 0.4])]
    # Two ascending intermediate step regions, each guarded below by a hurdle wall
    for k in range(2):
        hx = 1.4 + k * dx
        hy = y_lat * (0.5 * (k + 1))
        hh = z0 + k * dz - 0.35
        if hh > 0.2:
            b.fixture(f"hurdle_{k}", f"hurdle wall {k + 1}", (hx, hy, 0.5 * hh),
                      (0.12, 1.8, 0.5 * hh), rgba=(0.75, 0.35, 0.2, 1.0))
        wx = hx + 0.5 * dx
        wz = z0 + (k + 1) * dz
        b.region(f"step_{k}", f"altitude step {k + 1}", (wx, hy, wz),
                 (0.45, 0.45, 0.4), ground=False, rgba=(0.2, 0.65, 0.95, 0.3))
        pts.append(np.array([wx, hy, wz]))
    tx = 1.4 + 2.0 * dx + 0.6
    tz = z0 + 2.5 * dz
    b.region("top_0", "high hover zone", (tx, y_lat, tz),
             (max(0.7, 1.8 * hl), max(0.7, 1.8 * hl), 0.6),
             ground=False, rgba=(0.2, 0.85, 0.35, 0.35))
    pts.append(np.array([tx, y_lat, tz]))
    b.path("climb_route", "ascending climb path", np.array(pts))


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    hurdles = ids(s, "hurdle_")
    steps = [pos(s, "step_0")[:2].tolist(), pos(s, "step_1")[:2].tolist(), pos(s, "top_0")[:2].tolist()]
    route = s.get("climb_route").points
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    preds = [
        P("route_progress", "base", "climb_route", path=np.round(steps, 3).tolist(), tol_m=max(0.75, 1.6 * hl)),
        P("in_region", "base", "top_0"),
        P("upright", "base", tol_rad=0.2),
        P("stopped", "base", max_mps=0.2, window_s=0.5),
    ] + [P("no_contact", "robot", h) for h in hurdles]
    return Built(preds, "base", dist, {"target": label(s, "top_0")}, hurdles)


def programs(card, s, robot):
    out = []
    for v in (0.35, 0.42):
        out.append(Program([
            st([T("pose_to", "base", "step_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "step_0", d=0.4)),
            st([T("pose_to", "base", "step_1", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "step_1", d=0.4)),
            st([T("pose_to", "base", "top_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "top_0", d=0.35)),
            st([T("pose_to", "base", "top_0", w_pos=10.0, w_rot=5.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=12.0),
                T("limit", "speed", value=0.12),
                T("limit", "accel", value=0.2),
                T("limit", "tilt", value=0.2),
                T("smooth", w=12.0)],
               timeout(4.5)),
        ]))
    out.append(Program([
        st([T("follow_path", "base", "climb_route", w_progress=5.0, w_contour=12.0, w_lag=5.0, v_ref_frac=0.35),
            T("clearance", "robot", "scene", margin_m=0.3),
            T("limit", "speed", value=0.4),
            T("limit", "accel", value=0.3),
            T("limit", "tilt", value=0.35),
            T("smooth", w=5.0)],
           T("dist_below", "base", "top_0", d=0.7)),
        st([T("pose_to", "base", "top_0", w_pos=10.0, w_rot=2.0),
            T("limit", "speed", value=0.25),
            T("limit", "accel", value=0.25),
            T("limit", "tilt", value=0.3),
            T("smooth", w=5.0)],
           T("dist_below", "base", "top_0", d=0.35)),
        st([T("pose_to", "base", "top_0", w_pos=10.0, w_rot=5.0),
            T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=12.0),
            T("limit", "speed", value=0.12),
            T("limit", "accel", value=0.2),
            T("limit", "tilt", value=0.2),
            T("smooth", w=12.0)],
           timeout(4.5)),
    ]))
    return out

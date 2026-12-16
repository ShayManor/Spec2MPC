"""Fly through elevated open-air 3D portal gates in order and hover at the finish zone."""
from spec2mpc.taskgen.api import *

NAME = "aerial_gate_pass"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "fly through the aerial gates in order and hold at the {target}",
    "pass cleanly through each elevated gate, then stop at the {target}",
    "thread the sequence of elevated gates without touching them and settle in the {target}",
)


def _gate_wall(b, gid, label_s, center, inner_half, wing=1.4):
    # Separate fixture beams around the square opening (inner_half) so clearance() sees the open portal.
    cx, cy, cz = center
    g = inner_half
    thick = 0.08
    z_top = cz + g + wing
    beams = [
        ("l", "left post", (0.0, -(g + 0.5 * wing), 0.5 * z_top - cz), (thick, 0.5 * wing, 0.5 * z_top)),
        ("r", "right post", (0.0, g + 0.5 * wing, 0.5 * z_top - cz), (thick, 0.5 * wing, 0.5 * z_top)),
        ("b", "bottom sill", (0.0, 0.0, 0.5 * (cz - g) - cz), (thick, g, 0.5 * (cz - g))),
        ("t", "top header", (0.0, 0.0, g + 0.5 * wing), (thick, g, 0.5 * wing)),
    ]
    for tag, part, (dx, dy, dz), sz in beams:
        if min(sz) > 0.02:
            b.fixture(f"{gid}_{tag}", f"{label_s} {part}", (cx + dx, cy + dy, cz + dz), sz,
                      rgba=(*COLORS["orange"], 1.0))


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    g = max(layout(robot, "gate_half_m"), 2.2 * hl + 0.75)
    n_gates = int(r.integers(2, 4))
    dx = max(3.2, 8.0 * hl)
    # Keep first gate well inside narrowest fov_rad (1.5 rad -> +-0.75 rad) from origin.
    y_max = min(1.4, 0.35 * dx)
    pts = [np.array([0.0, 0.0, 0.8])]
    y_cur = 0.0
    for k in range(n_gates):
        gx = 2.6 + k * dx
        y_cur = float(np.clip(y_cur + r.uniform(-y_max, y_max), -1.6, 1.6))
        if k == 0:
            y_cur = float(np.clip(y_cur, -0.7, 0.7))
        gz = float(r.uniform(g + 0.45, g + 1.5))
        _gate_wall(b, f"gate_{k}", f"aerial gate {k + 1}", (gx, y_cur, gz), g)
        b.region(f"wp_{k}", f"gate {k + 1} center", (gx, y_cur, gz), (0.35, 0.35, 0.35),
                 ground=False, rgba=(0.2, 0.8, 0.9, 0.25))
        pts.append(np.array([gx, y_cur, gz]))
    fx = 2.6 + n_gates * dx + 0.4
    fz = float(pts[-1][2])
    b.region("finish_0", "finish hover zone", (fx, y_cur, fz),
             (max(0.55, 1.6 * hl), max(0.55, 1.6 * hl), 0.55),
             ground=False, rgba=(0.2, 0.85, 0.35, 0.35))
    pts.append(np.array([fx, y_cur, fz]))
    b.path("flight_route", "3D gate course route", np.array(pts))


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    gates = ids(s, "gate_")
    wps = ids(s, "wp_")
    checks = [pos(s, w)[:2].tolist() for w in wps] + [pos(s, "finish_0")[:2].tolist()]
    route = s.get("flight_route").points
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    tol = max(0.7, 1.6 * hl)
    preds = [
        P("route_progress", "base", "flight_route", path=np.round(checks, 3).tolist(), tol_m=tol),
        P("on_route", "base", "flight_route", path=np.round(route[:, :2], 3).tolist(), tol_m=1.8),
        P("in_region", "base", "finish_0"),
        P("upright", "base", tol_rad=0.2),
        P("stopped", "base", max_mps=0.2, window_s=0.5),
    ] + [P("no_contact", "robot", g) for g in gates]
    return Built(preds, "base", dist, {"target": label(s, "finish_0")}, gates)


def programs(card, s, robot):
    wps = sorted(ids(s, "wp_"), key=lambda x: int(x.split("_")[1]))
    out = []
    # Waypoint-chaining pose_to seeds with tilt/accel limits and velocity-damped hover finish
    for v in (0.35, 0.45):
        stages = [
            st([T("pose_to", "base", w, w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.45, w=2.0),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", w, d=0.45))
            for w in wps
        ]
        stages.append(st([
            T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=2.0),
            T("clearance", "robot", "scene", margin_m=0.45, w=2.0),
            T("limit", "speed", value=v),
            T("limit", "accel", value=0.3),
            T("limit", "tilt", value=0.35),
            T("smooth", w=5.0),
        ], T("dist_below", "base", "finish_0", d=0.35)))
        stages.append(st([
            T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=5.0),
            T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=12.0),
            T("limit", "speed", value=0.12),
            T("limit", "accel", value=0.2),
            T("limit", "tilt", value=0.2),
            T("smooth", w=12.0),
        ], timeout(4.0)))
        out.append(Program(stages))
    # 3D follow_path seed
    out.append(Program([
        st([T("follow_path", "base", "flight_route", w_progress=5.0, w_contour=12.0, w_lag=5.0, v_ref_frac=0.35),
            T("clearance", "robot", "scene", margin_m=0.45, w=2.0),
            T("limit", "speed", value=0.4),
            T("limit", "accel", value=0.3),
            T("limit", "tilt", value=0.35),
            T("smooth", w=5.0)],
           T("dist_below", "base", "finish_0", d=0.8)),
        st([T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=2.0),
            T("limit", "speed", value=0.25),
            T("limit", "accel", value=0.25),
            T("limit", "tilt", value=0.3),
            T("smooth", w=5.0)],
           T("dist_below", "base", "finish_0", d=0.35)),
        st([T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=5.0),
            T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=12.0),
            T("limit", "speed", value=0.12),
            T("limit", "accel", value=0.2),
            T("limit", "tilt", value=0.2),
            T("smooth", w=12.0)],
           timeout(4.0)),
    ]))
    return out

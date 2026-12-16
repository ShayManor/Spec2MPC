"""Fly low underneath an overhead bridge beam, then climb over a ground fence to the finish."""
from spec2mpc.taskgen.api import *

NAME = "under_over_arch_flight"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "fly under the overhead {arch}, then climb over the {fence} and stop at the {target}",
    "duck beneath the {arch} and rise over the {fence} to reach the {target}",
    "pass underneath the {arch}, clear the top of the {fence}, and hover in the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    ax = float(r.uniform(2.5, 3.2))
    ay = float(r.uniform(-0.5, 0.5))
    # Overhead bridge beam spanning y = [-2.2, 2.2] with clear space underneath
    z_under_clear = max(1.65, 2.4 * hl + 1.15)
    beam_h = 0.5
    b.fixture("arch_0", "overhead bridge", (ax, ay, z_under_clear + beam_h),
              (0.18, 2.2, beam_h), rgba=(0.5, 0.5, 0.65, 1.0))
    z_low = 0.55 * z_under_clear
    b.region("under_0", "under-bridge checkpoint", (ax, ay, z_low),
             (0.4, 0.45, 0.35), ground=False, rgba=(0.2, 0.75, 0.95, 0.25))

    # Ground fence ahead of the arch
    fx = ax + max(3.2, 7.0 * hl)
    fy = ay + float(r.uniform(-0.5, 0.5))
    fence_top = float(r.uniform(1.1, 1.45))
    b.fixture("fence_0", "ground fence", (fx, fy, 0.5 * fence_top),
              (0.15, 2.2, 0.5 * fence_top), rgba=(0.75, 0.4, 0.2, 1.0))
    z_high = fence_top + max(0.75, 1.5 * hl + 0.45)
    b.region("over_0", "over-fence checkpoint", (fx, fy, z_high),
             (0.45, 0.45, 0.35), ground=False, rgba=(0.2, 0.75, 0.95, 0.25))

    ex = fx + max(2.4, 5.0 * hl)
    b.region("finish_0", "finish hover zone", (ex, fy, z_high - 0.15),
             (max(0.55, 1.5 * hl), max(0.55, 1.5 * hl), 0.5),
             ground=False, rgba=(0.2, 0.85, 0.35, 0.35))

    pts = np.array([
        [0.0, 0.0, z_low],
        [ax - 0.8, ay, z_low],
        [ax, ay, z_low],
        [ax + 0.8, ay, z_low],
        [0.5 * (ax + fx), 0.5 * (ay + fy), 0.5 * (z_low + z_high)],
        [fx, fy, z_high],
        [ex, fy, z_high - 0.15],
    ])
    b.path("course_route", "under-and-over flight path", pts)


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    checks = [pos(s, "under_0")[:2].tolist(), pos(s, "over_0")[:2].tolist(), pos(s, "finish_0")[:2].tolist()]
    route = s.get("course_route").points
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    preds = [
        P("route_progress", "base", "course_route", path=np.round(checks, 3).tolist(), tol_m=max(0.75, 1.5 * hl)),
        P("on_route", "base", "course_route", path=np.round(route[:, :2], 3).tolist(), tol_m=1.6),
        P("in_region", "base", "finish_0"),
        P("upright", "base", tol_rad=0.2),
        P("stopped", "base", max_mps=0.2, window_s=0.5),
        P("no_contact", "robot", "arch_0"),
        P("no_contact", "robot", "fence_0"),
    ]
    return Built(preds, "base", dist,
                 {"arch": label(s, "arch_0"), "fence": label(s, "fence_0"), "target": label(s, "finish_0")},
                 ["arch_0", "fence_0"])


def programs(card, s, robot):
    out = []
    for v in (0.30, 0.42):
        out.append(Program([
            st([T("pose_to", "base", "under_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "under_0", d=0.4)),
            st([T("pose_to", "base", "over_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "over_0", d=0.45)),
            st([T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "finish_0", d=0.35)),
            st([T("pose_to", "base", "finish_0", w_pos=10.0, w_rot=5.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=12.0),
                T("limit", "speed", value=0.12),
                T("limit", "accel", value=0.2),
                T("limit", "tilt", value=0.2),
                T("smooth", w=12.0)],
               timeout(4.5)),
        ]))
    out.append(Program([
        st([T("follow_path", "base", "course_route", w_progress=5.0, w_contour=12.0, w_lag=5.0, v_ref_frac=0.35),
            T("clearance", "robot", "scene", margin_m=0.3),
            T("limit", "speed", value=0.4),
            T("limit", "accel", value=0.3),
            T("limit", "tilt", value=0.35),
            T("smooth", w=5.0)],
           T("dist_below", "base", "finish_0", d=0.7)),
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
           timeout(4.5)),
    ]))
    return out

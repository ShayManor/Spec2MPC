"""Sprint through a walled S-bend chicane with staggered barrier curbs and stop in the finish box."""
from spec2mpc.taskgen.api import *

NAME = "chicane_sprint"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 2.0
HORIZON_S = 50.0
TEMPLATES = (
    "drive through the S-bend chicane past the barriers and stop in the {target}",
    "sprint cleanly through the chicane without hitting the walls or curbs, then halt in the {target}",
    "thread the chicane corridor and come to a stop inside the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    lat = side * float(r.uniform(3.4, 4.2)) * hl
    half_w = max(2.4 * hl, 1.1)
    x_end = 30.0 * hl

    # Smooth centerline: straight entry, S-bend chicane, straight exit
    xs = np.linspace(-2.0 * hl, x_end, 97)
    u = np.clip((xs - 6.0 * hl) / (16.0 * hl), 0.0, 1.0)
    ys = lat * 0.5 * (1.0 - np.cos(math.pi * u))
    line = resample(np.c_[xs, ys], max(0.5 * hl, 0.25), closed=False)
    b.path("chicane_route", "chicane centerline", line[line[:, 0] >= -1e-6])

    # Outer chicane walls built by offsetting the centerline
    seg = np.diff(line, axis=0)
    tang = np.vstack([seg, seg[-1:]])
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    left_w = line + half_w * nrm
    right_w = line - half_w * nrm
    b.walls("chicane_wall_left", "left chicane wall", [left_w],
            height=max(0.25, 0.5 * hl), thick=max(0.08, 0.14 * hl))
    b.walls("chicane_wall_right", "right chicane wall", [right_w],
            height=max(0.25, 0.5 * hl), thick=max(0.08, 0.14 * hl))

    # Staggered inner apex curbs on the inside of each chicane turn
    b.fixture("apex_0", "first chicane curb", (9.5 * hl, lat * 0.15 + side * (half_w - 0.35 * hl), 0.15),
              (1.1 * hl, 0.3 * hl, 0.15), rgba=(0.95, 0.45, 0.1, 1.0))
    b.fixture("apex_1", "second chicane curb", (18.5 * hl, lat * 0.85 - side * (half_w - 0.35 * hl), 0.15),
              (1.1 * hl, 0.3 * hl, 0.15), rgba=(0.95, 0.45, 0.1, 1.0))

    b.region("finish_0", "finish box", (x_end - 1.5 * hl, lat, goal_z(robot)),
             (max(1.8 * hl, 0.6), max(1.5 * hl, 0.5), 1.0),
             rgba=(0.2, 0.85, 0.35, 0.4), flat=True)


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    route = s.get("chicane_route").points[:, :2]
    checks = route[[int(0.35 * len(route)), int(0.65 * len(route)), len(route) - 1]]
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    obs = ["chicane_wall_left", "chicane_wall_right", "apex_0", "apex_1"]
    preds = [
        P("route_progress", "base", "chicane_route", path=np.round(checks, 3).tolist(), tol_m=max(1.5 * hl, 0.6)),
        P("on_route", "base", "chicane_route", path=np.round(route, 3).tolist(), tol_m=max(2.3 * hl, 1.0)),
        P("in_region", "base", "finish_0"),
        P("stopped", "base", max_mps=0.15, window_s=0.6),
    ] + [P("no_contact", "robot", o) for o in obs]
    return Built(preds, "base", dist, {"target": label(s, "finish_0")}, obs)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    kart = robot.family == "kart"
    out = []
    for v in (0.28, 0.42, 0.55):
        stages = [
            st([T("follow_path", "base", "chicane_route", w_progress=1.0, w_contour=14.0, w_lag=2.0, v_ref_frac=v),
                T("clearance", "robot", "scene", margin_m=max(0.2, 0.35 * hl), w=3.0),
                T("smooth", w=0.4)],
               T("path_progress", "base", "chicane_route", s_frac=0.96, tol_m=max(0.6, hl))),
            st([T("pose_to", "base", "finish_0", w_pos=8.0, w_rot=3.0),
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

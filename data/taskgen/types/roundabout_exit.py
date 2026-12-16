from spec2mpc.taskgen.api import *

NAME = "roundabout_exit"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 85.0
TEMPLATES = (
    "go counterclockwise around the roundabout and stop in the {target}",
    "take the {target} by circulating counterclockwise around the traffic island, then stop",
)


def scene(b, robot):
    r = b.rng
    h = layout(robot, "half_len_m")
    radius = float(r.uniform(8.0, 9.0)) * h
    approach = 6.0 * h
    center = np.array([approach, radius])
    exit_len = 7.0 * h

    # The island is a closed, immovable polygon; the surrounding roadway
    # has ample turning radius even for the car-like kart.
    a = np.linspace(0.0, 2.0 * math.pi, 41)
    island = center + (radius - 2.6 * h) * np.c_[np.cos(a), np.sin(a)]
    b.walls("island_0", "central traffic island", [island],
            height=max(0.25, 0.6 * h), thick=0.3 * h,
            rgba=(0.35, 0.55, 0.3, 1.0))

    # Noncolliding patches make the circular roadway visible.
    for k in range(64):
        th = 2.0 * math.pi * k / 64
        p = center + radius * np.array([math.cos(th), math.sin(th)])
        b.region(f"road_patch_{k}", "roundabout pavement",
                 (*p, 0.008), (radius * math.pi / 64 * 1.08, 2.3 * h, 0.008),
                 yaw=th + math.pi / 2, ground=False, flat=True,
                 rgba=(0.3, 0.32, 0.34, 1.0))
    b.region("entry_road", "entry pavement", (approach / 2, 0.0, 0.008),
             (approach / 2 + h, 2.3 * h, 0.008), ground=False, flat=True,
             rgba=(0.3, 0.32, 0.34, 1.0))

    entry = np.c_[np.linspace(0.0, approach, 9), np.zeros(9)]
    for k, end_angle in enumerate((0.0, math.pi / 2, math.pi)):
        angles = np.linspace(-math.pi / 2, end_angle,
                             int(24 * (end_angle + math.pi / 2)) + 1)
        arc = center + radius * np.c_[np.cos(angles), np.sin(angles)]
        tangent = np.array([-math.sin(end_angle), math.cos(end_angle)])
        exit_start = arc[-1]
        end = exit_start + exit_len * tangent
        departure = exit_start + np.linspace(0.0, exit_len, 13)[:, None] * tangent
        route = np.vstack([entry, arc[1:], departure[1:]])
        b.path(f"route_{k}", "counterclockwise exit route", route)
        yaw = end_angle + math.pi / 2
        mid = (exit_start + end) / 2
        b.region(f"exit_road_{k}", "exit pavement", (*mid, 0.008),
                 (exit_len / 2 + h, 2.3 * h, 0.008), yaw=yaw,
                 ground=False, flat=True, rgba=(0.3, 0.32, 0.34, 1.0))
        c = b.color()
        b.region(f"exit_{k}", f"{c} exit", (*end, goal_z(robot)),
                 (1.8 * h, 1.7 * h, 1.0), yaw=yaw,
                 rgba=(*COLORS[c], 0.65), flat=True)


def build(s, r, robot):
    k = int(r.integers(3))
    target = f"exit_{k}"
    route_id = f"route_{k}"
    route = s.get(route_id).points[:, :2]
    h = layout(robot, "half_len_m")
    distance = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
    preds = [
        P("route_progress", "base", route_id,
          path=np.round(route, 5).tolist(), tol_m=1.3 * h),
        P("on_route", "base", route_id,
          path=np.round(route, 5).tolist(), tol_m=2.1 * h),
        P("in_region", "base", target),
        P("at_pose", "base", pose=yaw_pose(s, target, layout(robot, "base_height_m")),
          tol_m=1.6 * h, tol_rad=0.3),
        P("stopped", "base", window_s=0.7, max_mps=0.08),
        P("no_contact", "robot", "island_0"),
    ]
    return Built(preds, "base", distance, {"target": label(s, target)}, ["island_0"])


def programs(card, s, robot):
    target = next(p["args"][1] for p in card.test.predicates
                  if p["pred"] == "in_region")
    route_id = "route_" + target.split("_")[-1]
    h = layout(robot, "half_len_m")
    out = []
    for speed in (0.3, 0.45, 0.6):
        out.append(Program([
            st([
                T("follow_path", "base", route_id,
                  w_progress=1.0, w_contour=18.0, w_lag=2.0,
                  v_ref_frac=speed),
                T("clearance", "robot", "scene", margin_m=0.5 * h, w=3.0),
                T("smooth", w=0.5),
            ], T("path_progress", "base", route_id, s_frac=0.99, tol_m=h)),
            st([
                T("pose_to", "base", target, w_pos=8.0, w_rot=3.0),
                T("limit", "speed", value=max(0.15, 0.6 * h)),
                T("smooth", w=1.0),
            ], timeout(7.0)),
            st([
                T("pose_to", "base", target, w_pos=3.0, w_rot=2.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0,
                  wz_radps=0.0, w=12.0),
            ], timeout(2.0)),
        ]))
    return out

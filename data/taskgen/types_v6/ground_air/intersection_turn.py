"""Approach a T-intersection and make a commanded left or right turn into the cross street."""
from spec2mpc.taskgen.api import *

NAME = "intersection_turn"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 55.0
TEMPLATES = (
    "make a {turn_dir} turn at the intersection and stop in the {target}",
    "turn {turn_dir} onto the cross street and pull to a stop inside the {target}",
    "enter the T-junction, turn {turn_dir}, and halt in the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    rad = float(r.uniform(6.0, 7.2)) * hl
    approach = float(r.uniform(5.0, 6.5)) * hl
    half_w = max(2.5 * hl, 1.15)
    cx = approach + rad
    cross_end = rad + 6.5 * hl

    # T-junction outer curb walls (one polyline per walls() body)
    b.walls("curb_left", "left intersection curb",
            [np.array([[-3.0 * hl, half_w], [cx - half_w, half_w], [cx - half_w, cross_end + 2.0 * hl]])],
            height=max(0.2, 0.45 * hl), thick=max(0.1, 0.14 * hl))
    b.walls("curb_right", "right intersection curb",
            [np.array([[-3.0 * hl, -half_w], [cx - half_w, -half_w], [cx - half_w, -cross_end - 2.0 * hl]])],
            height=max(0.2, 0.45 * hl), thick=max(0.1, 0.14 * hl))
    b.walls("curb_far", "far intersection curb",
            [np.array([[cx + half_w, -cross_end - 2.0 * hl], [cx + half_w, cross_end + 2.0 * hl]])],
            height=max(0.2, 0.45 * hl), thick=max(0.1, 0.14 * hl))

    # Left (+y) and right (-y) smooth turning routes
    entry = np.c_[np.linspace(0.0, approach, 12), np.zeros(12)]
    for name_dir, sgn in (("left", 1.0), ("right", -1.0)):
        ang = np.linspace(-sgn * math.pi / 2.0, 0.0, 25)
        arc = np.c_[approach + rad * np.cos(ang) * 0.0 + rad * np.sin(abs(ang)),
                    sgn * rad * (1.0 - np.cos(abs(ang)))]
        # Exact circular arc tangent to +x at (approach, 0) turning to (approach + rad, sgn * rad)
        th = np.linspace(0.0, math.pi / 2.0, 25)
        arc = np.c_[approach + rad * np.sin(th), sgn * rad * (1.0 - np.cos(th))]
        depart = np.c_[np.full(12, cx), np.linspace(sgn * rad, sgn * cross_end, 12)]
        route = np.vstack([entry, arc[1:], depart[1:]])
        b.path(f"{name_dir}_route", f"{name_dir} turn route", resample(route, max(0.5 * hl, 0.25), closed=False))
        b.region(f"{name_dir}_bay", f"{name_dir}-street arrival bay",
                 (cx, sgn * (cross_end - 1.5 * hl), goal_z(robot)),
                 (max(1.5 * hl, 0.5), max(1.8 * hl, 0.6), 1.0),
                 yaw=sgn * math.pi / 2.0, rgba=(0.2, 0.8, 0.4, 0.35), flat=True)


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    turn_dir = "left" if int(r.integers(2)) == 0 else "right"
    route_id = f"{turn_dir}_route"
    bay_id = f"{turn_dir}_bay"
    route = s.get(route_id).points[:, :2]
    checks = route[[int(0.45 * len(route)), int(0.75 * len(route)), len(route) - 1]]
    dist = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    obs = ["curb_left", "curb_right", "curb_far"]
    preds = [
        P("route_progress", "base", route_id, path=np.round(checks, 3).tolist(), tol_m=max(1.5 * hl, 0.6)),
        P("on_route", "base", route_id, path=np.round(route, 3).tolist(), tol_m=max(2.4 * hl, 1.0)),
        P("in_region", "base", bay_id),
        P("at_pose", "base", pose=yaw_pose(s, bay_id, layout(robot, "base_height_m")),
          tol_m=max(1.6 * hl, 0.55), tol_rad=0.35),
        P("stopped", "base", max_mps=0.15, window_s=0.6),
    ] + [P("no_contact", "robot", o) for o in obs]
    return Built(preds, "base", dist, {"turn_dir": turn_dir, "target": label(s, bay_id)}, obs)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    kart = robot.family == "kart"
    bay_id = next(p["args"][1] for p in card.test.predicates if p["pred"] == "in_region")
    route_id = bay_id.replace("_bay", "_route")
    out = []
    for v in (0.28, 0.42, 0.55):
        stages = [
            st([T("follow_path", "base", route_id, w_progress=1.0, w_contour=15.0, w_lag=2.0, v_ref_frac=v),
                T("clearance", "robot", "scene", margin_m=max(0.2, 0.35 * hl), w=3.5),
                T("smooth", w=0.4)],
               T("path_progress", "base", route_id, s_frac=0.96, tol_m=max(0.6, hl))),
            st([T("pose_to", "base", bay_id, w_pos=8.0, w_rot=4.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.15 if kart else 0.35),
                T("smooth", w=1.0)],
               timeout(5.0 if kart else 4.0)),
        ]
        if kart:
            stages.append(st([T("pose_to", "base", bay_id, w_pos=6.0, w_rot=3.0),
                              T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, wz_radps=0.0, w=10.0)],
                             timeout(2.0)))
        out.append(Program(stages))
    return out

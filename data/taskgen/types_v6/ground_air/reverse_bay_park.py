"""Pull past a perpendicular parking stall and reverse cleanly into the bay facing outward."""
from spec2mpc.taskgen.api import *

NAME = "reverse_bay_park"
FAMILIES = ("mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 45.0
TEMPLATES = (
    "pull up beside the {target}, align outward, and back into the {target}",
    "reverse cleanly into the perpendicular {target} between the barriers",
    "back into the {target} so you end facing out into the lane",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    sc = max(hl / 0.3, 1.0)
    side = float(r.choice([-1.0, 1.0]))
    bx = float(r.uniform(2.8, 4.0)) * sc
    bay_hw = max(1.8 * hl + 0.45, 1.0)
    bay_hl = max(1.6 * hl + 0.4, 0.9)
    lane_offset = max(2.2 * hl + 0.85, 1.55)
    bay_cy = side * (lane_offset + bay_hl)
    # Outward yaw points from bay back into the main lane (-side * y)
    bay_yaw = -side * math.pi / 2.0

    # Three walls forming the perpendicular bay pocket (left, right, back)
    wt = 0.15
    b.fixture("bay_left", "left bay barrier", (bx - bay_hw - wt, bay_cy, 0.25),
              (wt, bay_hl + wt, 0.25), rgba=(0.7, 0.35, 0.2, 1.0))
    b.fixture("bay_right", "right bay barrier", (bx + bay_hw + wt, bay_cy, 0.25),
              (wt, bay_hl + wt, 0.25), rgba=(0.7, 0.35, 0.2, 1.0))
    b.fixture("bay_back", "rear bay bumper", (bx, bay_cy + side * (bay_hl + wt), 0.25),
              (bay_hw + 2.0 * wt, wt, 0.25), rgba=(0.55, 0.3, 0.2, 1.0))

    # Staging region in the lane directly in front of the bay, oriented outward
    b.region("staging_0", "bay staging zone", (bx, 0.0, goal_z(robot)),
             (0.5 * sc, 0.5 * sc, 1.0), yaw=bay_yaw, rgba=(0.2, 0.65, 0.9, 0.2), flat=True)
    b.region("bay_0", "loading bay", (bx, bay_cy, goal_z(robot)),
             (max(0.45, 1.3 * hl), max(0.45, 1.3 * hl), 1.0), yaw=bay_yaw,
             rgba=(0.9, 0.85, 0.2, 0.4), flat=True)


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    walls = ["bay_left", "bay_right", "bay_back"]
    z = layout(robot, "base_height_m")
    p_st = pos(s, "staging_0")[:2]
    p_bay = pos(s, "bay_0")[:2]
    dist = float(np.linalg.norm(p_st) + np.linalg.norm(p_bay - p_st))
    preds = [
        P("in_region", "base", "bay_0"),
        P("at_pose", "base", pose=yaw_pose(s, "bay_0", z), tol_m=max(0.55, 1.45 * hl), tol_rad=0.28),
        P("stopped", "base", max_mps=0.1, window_s=0.5),
    ] + [P("no_contact", "robot", w) for w in walls]
    return Built(preds, "base", dist, {"target": label(s, "bay_0")}, walls)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    out = []
    for v in (0.40, 0.55):
        out.append(Program([
            # Drive to staging zone in front of the bay
            st([T("pose_to", "base", "staging_0", w_pos=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=v),
                T("smooth", w=0.5)],
               T("dist_below", "base", "staging_0", d=max(0.35, hl))),
            # Turn in place to face outward away from the bay
            st([T("pose_to", "base", "staging_0", w_pos=4.0, w_rot=8.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.35),
                T("smooth", w=0.5)],
               T("at_pose", "base", "staging_0", tol_m=0.45, tol_rad=0.25)),
            # Back straight into the bay holding the outward heading
            st([T("pose_to", "base", "bay_0", w_pos=5.0, w_rot=8.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.35),
                T("smooth", w=0.6)],
               T("dist_below", "base", "bay_0", d=0.28)),
            st([T("pose_to", "base", "bay_0", w_pos=5.0, w_rot=8.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.2)],
               timeout(2.5)),
        ]))
    return out

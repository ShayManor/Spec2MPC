"""Navigate down a warehouse corridor and turn into a branch aisle to dock at a charging bay using pure pose_to."""
from spec2mpc.taskgen.api import *

NAME = "warehouse_aisle_dock"
FAMILIES = ("mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 2.0
HORIZON_S = 45.0
TEMPLATES = (
    "drive down the warehouse corridor, turn into the side aisle, and dock at the {target}",
    "navigate between the storage racks and park aligned at the {target}",
    "follow the warehouse aisles to the {target} and come to a stop facing it",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    aisle_w = max(2.2 * hl + 0.55, 1.15)  # half-width of aisle; full width >= 2.3 m
    turn_x = float(r.uniform(3.2, 4.8)) * max(hl / 0.3, 1.0)
    bay_len = float(r.uniform(2.6, 3.8)) * max(hl / 0.3, 1.0)
    rack_h = 0.8

    # Main corridor back/opposite-side rack wall
    b.fixture("rack_0", "storage rack", (0.5 * (turn_x + aisle_w) - 0.5, -side * (aisle_w + 0.35), rack_h / 2),
              (0.5 * (turn_x + aisle_w) + 0.5, 0.35, rack_h / 2), rgba=(0.45, 0.4, 0.35, 1.0))
    # Near corner rack before the branch aisle
    near_len = max(0.5 * (turn_x - aisle_w - 0.6), 0.6)
    near_cx = 0.6 + near_len
    if turn_x - aisle_w > 1.2:
        b.fixture("rack_1", "near storage rack", (near_cx, side * (aisle_w + 0.35), rack_h / 2),
                  (near_len, 0.35, rack_h / 2), rgba=(0.5, 0.42, 0.35, 1.0))
    # End wall blocking the main corridor beyond the turn
    b.fixture("rack_2", "aisle end rack", (turn_x + aisle_w + 0.35, 0.0, rack_h / 2),
              (0.35, aisle_w + 0.7, rack_h / 2), rgba=(0.45, 0.4, 0.35, 1.0))
    # Branch aisle side walls flanking the docking bay
    side_len = max(0.5 * (bay_len - 0.2), 0.7)
    side_cy = side * (aisle_w + side_len)
    b.fixture("rack_3", "branch inner rack", (turn_x - aisle_w - 0.35, side_cy, rack_h / 2),
              (0.35, side_len, rack_h / 2), rgba=(0.5, 0.42, 0.35, 1.0))
    b.fixture("rack_4", "branch outer rack", (turn_x + aisle_w + 0.35, side_cy, rack_h / 2),
              (0.35, side_len, rack_h / 2), rgba=(0.5, 0.42, 0.35, 1.0))

    # Charging dock against the far end of the branch aisle, facing the aisle
    dock_y = side * (aisle_w + bay_len + 0.25)
    dock_yaw = side * math.pi / 2.0
    b.fixture("dock_0", "charging dock", (turn_x, dock_y, 0.25), (0.35, 0.12, 0.25),
              quat_yaw(dock_yaw), rgba=(0.2, 0.25, 0.35, 1.0))
    slot_y = dock_y - side * (0.12 + hl + 0.55)
    b.region("junction_0", "aisle junction", (turn_x, 0.0, goal_z(robot)),
             (0.5 * aisle_w, 0.5 * aisle_w, 1.0), yaw=dock_yaw, rgba=(0.2, 0.65, 0.9, 0.2), flat=True)
    b.region("dock_0_slot", "charging bay", (turn_x, slot_y, goal_z(robot)),
             (max(0.45, 1.3 * hl), max(0.45, 1.3 * hl), 1.0), yaw=dock_yaw,
             rgba=(0.9, 0.85, 0.2, 0.4), flat=True)


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    racks = ids(s, "rack_") + ["dock_0"]
    z = layout(robot, "base_height_m")
    j_xy = pos(s, "junction_0")[:2]
    d_xy = pos(s, "dock_0_slot")[:2]
    dist = float(np.linalg.norm(j_xy) + np.linalg.norm(d_xy - j_xy))
    preds = [
        P("route_progress", "base", "dock_0_slot", path=[j_xy.tolist(), d_xy.tolist()],
          tol_m=max(0.75, 2.0 * hl)),
        P("in_region", "base", "dock_0_slot"),
        P("at_pose", "base", pose=yaw_pose(s, "dock_0_slot", z), tol_m=max(0.55, 1.5 * hl), tol_rad=0.3),
        P("stopped", "base", max_mps=0.1, window_s=0.5),
    ] + [P("no_contact", "robot", rk) for rk in racks]
    return Built(preds, "base", dist, {"target": label(s, "dock_0")}, racks)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    d_jun = max(0.45, 1.2 * hl)
    out = []
    for v in (0.45, 0.65):
        out.append(Program([
            st([T("pose_to", "base", "junction_0", w_pos=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=v),
                T("smooth", w=0.5)],
               T("dist_below", "base", "junction_0", d=d_jun)),
            st([T("pose_to", "base", "dock_0_slot", w_pos=4.0, w_rot=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=min(v, 0.5)),
                T("smooth", w=0.5)],
               T("dist_below", "base", "dock_0_slot", d=0.3)),
            st([T("pose_to", "base", "dock_0_slot", w_pos=5.0, w_rot=5.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.25)],
               timeout(2.5)),
        ]))
    return out

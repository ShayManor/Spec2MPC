"""Take a valid shortcut through a cluttered room between obstacles to reach the goal using pure pose_to."""
from spec2mpc.taskgen.api import *

NAME = "cluttered_room_shortcut"
FAMILIES = ("mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 2.0
HORIZON_S = 40.0
TEMPLATES = (
    "cut through the cluttered room using the open gap to reach the {target}",
    "take the shortcut between the room obstacles and stop in the {target}",
    "weave cleanly past the scattered crates to the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    sc = max(hl / 0.3, 1.0)
    # Place a staggered obstacle wall across mid-room with a clear shortcut gap
    gx = float(r.uniform(2.6, 3.6)) * sc
    gap_y = float(r.uniform(-1.5, 1.5)) * sc
    gap_half = max(1.9 * hl + 0.5, 1.05)
    b.region("shortcut_0", "room shortcut gap", (gx, gap_y, goal_z(robot)),
             (0.45 * sc, 0.45 * sc, 1.0), rgba=(0.2, 0.75, 0.9, 0.25), flat=True)
    # Two barrier blocks flanking the shortcut gap
    b.fixture("crate_0", "left crate stack", (gx, gap_y + gap_half + 0.55 * sc, 0.35),
              (0.35 * sc, 0.55 * sc, 0.35), rgba=(0.65, 0.4, 0.25, 1.0))
    b.fixture("crate_1", "right crate stack", (gx, gap_y - gap_half - 0.55 * sc, 0.35),
              (0.35 * sc, 0.55 * sc, 0.35), rgba=(0.65, 0.4, 0.25, 1.0))

    goal_x = float(r.uniform(5.6, 7.2)) * sc
    goal_y = float(np.clip(gap_y + r.uniform(-1.2, 1.2) * sc, -2.5 * sc, 2.5 * sc))
    b.region("goal_0", "destination zone", (goal_x, goal_y, goal_z(robot)),
             (max(0.5, 1.5 * hl), max(0.5, 1.5 * hl), 1.0),
             rgba=(0.2, 0.85, 0.35, 0.35), flat=True)

    # Extra clutter crates kept clear of origin, shortcut leg, and goal
    avoid_pts = [np.zeros(2), np.array([gx, gap_y]), np.array([goal_x, goal_y])]
    cands = scatter(r, 4, np.array([1.2 * sc, -3.0 * sc]), np.array([6.5 * sc, 3.0 * sc]),
                    1.0 * sc, avoid=[(p, 1.2 * sc) for p in avoid_pts])
    k = 2
    for p in cands:
        # Keep straight lines (0->shortcut) and (shortcut->goal) clear by at least gap_half
        clear = True
        for a, c in ((avoid_pts[0], avoid_pts[1]), (avoid_pts[1], avoid_pts[2])):
            ab = c - a
            u = float(np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0))
            if float(np.linalg.norm(p - (a + u * ab))) < gap_half:
                clear = False
                break
        if clear:
            sz = float(r.uniform(0.22, 0.38)) * sc
            b.fixture(f"crate_{k}", "room crate", (*p, 0.3), (sz, sz, 0.3),
                      quat_yaw(float(r.uniform(0, math.pi))), rgba=(0.6, 0.35, 0.2, 1.0))
            k += 1


def build(s, r, robot):
    crates = ids(s, "crate_")
    p_sc = pos(s, "shortcut_0")[:2]
    p_g = pos(s, "goal_0")[:2]
    dist = float(np.linalg.norm(p_sc) + np.linalg.norm(p_g - p_sc))
    preds = [
        P("in_region", "base", "goal_0"),
        P("stopped", "base", max_mps=0.1, window_s=0.5),
    ] + [P("no_contact", "robot", c) for c in crates]
    return Built(preds, "base", dist, {"target": label(s, "goal_0")}, crates)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    d_mid = max(0.45, 1.2 * hl)
    out = []
    for v in (0.45, 0.65):
        out.append(Program([
            st([T("pose_to", "base", "shortcut_0", w_pos=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=v),
                T("smooth", w=0.5)],
               T("dist_below", "base", "shortcut_0", d=d_mid)),
            st([T("pose_to", "base", "goal_0", w_pos=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=v),
                T("smooth", w=0.5)],
               T("dist_below", "base", "goal_0", d=0.3)),
            st([T("pose_to", "base", "goal_0", w_pos=4.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.25)],
               timeout(2.0)),
        ]))
    return out

"""Two-stop courier delivery: visit the pickup station first, then deliver and stop at the dropoff bay."""
from spec2mpc.taskgen.api import *

NAME = "two_stop_courier"
FAMILIES = ("mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "stop by the {pickup} first, then drive over to the {dropoff} and halt",
    "visit the {pickup} before heading to the {dropoff} to finish",
    "make a two-stop run: check in at the {pickup}, then deliver to the {dropoff}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    sc = max(hl / 0.3, 1.0)
    side = float(r.choice([-1.0, 1.0]))
    px = float(r.uniform(2.5, 3.8)) * sc
    py = side * float(r.uniform(1.0, 2.2)) * sc
    dx = float(r.uniform(4.8, 6.5)) * sc
    dy = -side * float(r.uniform(1.0, 2.2)) * sc
    box_h = max(0.5, 1.5 * hl)

    b.region("pickup_0", "pickup station", (px, py, goal_z(robot)),
             (box_h, box_h, 1.0), rgba=(0.2, 0.65, 0.95, 0.4), flat=True)
    b.region("dropoff_0", "dropoff bay", (dx, dy, goal_z(robot)),
             (box_h, box_h, 1.0), rgba=(0.2, 0.85, 0.35, 0.4), flat=True)
    # Visual kiosk blocks beside each station, outside the approach path
    b.fixture("kiosk_0", "pickup kiosk", (px, py + side * (box_h + 0.45), 0.35),
              (0.25, 0.2, 0.35), rgba=(0.2, 0.45, 0.8, 1.0))
    b.fixture("kiosk_1", "dropoff kiosk", (dx, dy - side * (box_h + 0.45), 0.35),
              (0.25, 0.2, 0.35), rgba=(0.2, 0.65, 0.3, 1.0))

    # Central divider pillar between start/stations, clear of both legs
    avoid_r = max(1.8 * hl + 0.65, 1.2)
    cands = scatter(r, 3, np.array([1.5 * sc, -2.5 * sc]), np.array([5.8 * sc, 2.5 * sc]),
                    1.2 * sc, avoid=[(np.zeros(2), 1.3 * sc), (np.array([px, py]), avoid_r),
                                     (np.array([dx, dy]), avoid_r)])
    k = 0
    pts = [(np.zeros(2), np.array([px, py])), (np.array([px, py]), np.array([dx, dy]))]
    for p in cands:
        if all(float(np.linalg.norm(p - (a + float(np.clip(((p - a) @ (c - a)) / max(float((c - a) @ (c - a)), 1e-9),
                                                          0.0, 1.0)) * (c - a)))) >= avoid_r for a, c in pts):
            b.fixture(f"pillar_{k}", "floor pillar", (*p, 0.4), (0.25 * sc, 0.25 * sc, 0.4),
                      rgba=(0.65, 0.35, 0.25, 1.0))
            k += 1


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    obs = ids(s, "pillar_") + ids(s, "kiosk_")
    p1 = pos(s, "pickup_0")[:2]
    p2 = pos(s, "dropoff_0")[:2]
    dist = float(np.linalg.norm(p1) + np.linalg.norm(p2 - p1))
    preds = [
        P("route_progress", "base", "dropoff_0", path=[p1.tolist(), p2.tolist()],
          tol_m=max(0.65, 1.6 * hl)),
        P("in_region", "base", "dropoff_0"),
        P("stopped", "base", max_mps=0.1, window_s=0.5),
    ] + [P("no_contact", "robot", o) for o in obs]
    return Built(preds, "base", dist,
                 {"pickup": label(s, "pickup_0"), "dropoff": label(s, "dropoff_0")}, obs)


def programs(card, s, robot):
    hl = layout(robot, "half_len_m")
    d_stop1 = max(0.35, 1.1 * hl)
    out = []
    for v in (0.45, 0.65):
        out.append(Program([
            st([T("pose_to", "base", "pickup_0", w_pos=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=v),
                T("smooth", w=0.5)],
               T("dist_below", "base", "pickup_0", d=d_stop1)),
            st([T("pose_to", "base", "dropoff_0", w_pos=3.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=v),
                T("smooth", w=0.5)],
               T("dist_below", "base", "dropoff_0", d=0.3)),
            st([T("pose_to", "base", "dropoff_0", w_pos=4.0),
                T("clearance", "robot", "scene", margin_m=0.2),
                T("limit", "speed", value=0.25)],
               timeout(2.0)),
        ]))
    return out

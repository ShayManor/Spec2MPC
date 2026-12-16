"""Visit three aerial survey checkpoints in order without a predefined flight path and hold at the last."""
from spec2mpc.taskgen.api import *

NAME = "aerial_survey_waypoints"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 45.0
TEMPLATES = (
    "fly an aerial survey over the {s1}, then the {s2}, and finish hovering at the {target}",
    "visit the {s1} and {s2} waypoints in sequence before stopping at the {target}",
    "inspect the {s1}, move on to the {s2}, and hold steady at the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    # Three elevated survey stations arranged in a forward zig-zag, each within short sensor range of the last.
    coords = [
        (float(r.uniform(2.2, 3.0)), side * float(r.uniform(0.5, 1.2)), float(r.uniform(1.3, 2.0))),
        (float(r.uniform(4.4, 5.4)), -side * float(r.uniform(0.8, 1.6)), float(r.uniform(1.6, 2.4))),
        (float(r.uniform(6.6, 7.8)), side * float(r.uniform(0.4, 1.1)), float(r.uniform(1.4, 2.2))),
    ]
    names = ["first survey point", "second survey point", "final survey point"]
    for k, ((wx, wy, wz), lbl) in enumerate(zip(coords, names)):
        # Ground marker below the aerial waypoint so the survey target is visually grounded
        b.fixture(f"marker_{k}", f"ground marker {k + 1}", (wx, wy, 0.08), (0.2, 0.2, 0.08),
                  rgba=(*COLORS[b.color()], 1.0))
        half = (max(0.5, 1.4 * hl), max(0.5, 1.4 * hl), 0.45)
        b.region(f"wp_{k}", lbl, (wx, wy, wz), half, ground=False, rgba=(0.2, 0.75, 0.95, 0.35))
    # Two tall obstacles placed clear of the straight legs between waypoints
    pts = [np.zeros(3)] + [np.array(c) for c in coords]
    avoid = [(np.zeros(2), 1.3)] + [(np.array(c[:2]), 1.3) for c in coords]
    obs_xy = scatter(r, 2, np.array([1.5, -2.5]), np.array([7.0, 2.5]), 1.4, avoid=avoid)
    k = 0
    for p in obs_xy:
        # Ensure obstacle is clear of all straight legs between consecutive waypoints
        clear_legs = True
        for a, c in zip(pts[:-1], pts[1:]):
            ab = c[:2] - a[:2]
            u = float(np.clip(((p - a[:2]) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0))
            if float(np.linalg.norm(p - (a[:2] + u * ab))) < 1.15:
                clear_legs = False
                break
        if clear_legs:
            b.fixture(f"tree_{k}", f"tall obstacle {k + 1}", (*p, 1.5), (0.22, 0.22, 1.5),
                      rgba=(0.25, 0.5, 0.25, 1.0))
            k += 1


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    trees = ids(s, "tree_")
    wps = [pos(s, f"wp_{k}") for k in range(3)]
    checks = [p[:2].tolist() for p in wps]
    pts = [np.zeros(3)] + wps
    dist = float(sum(np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])))
    preds = [
        P("route_progress", "base", "wp_2", path=np.round(checks, 3).tolist(), tol_m=max(0.7, 1.5 * hl)),
        P("in_region", "base", "wp_2"),
        P("upright", "base", tol_rad=0.2),
        P("stopped", "base", max_mps=0.2, window_s=0.5),
    ] + [P("no_contact", "robot", t) for t in trees]
    return Built(preds, "base", dist,
                 {"s1": label(s, "wp_0"), "s2": label(s, "wp_1"), "target": label(s, "wp_2")},
                 trees)


def programs(card, s, robot):
    out = []
    for v in (0.30, 0.42, 0.55):
        out.append(Program([
            st([T("pose_to", "base", "wp_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "wp_0", d=0.4)),
            st([T("pose_to", "base", "wp_1", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "wp_1", d=0.4)),
            st([T("pose_to", "base", "wp_2", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "wp_2", d=0.35)),
            st([T("pose_to", "base", "wp_2", w_pos=10.0, w_rot=3.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=5.0),
                T("limit", "speed", value=0.2),
                T("limit", "accel", value=0.25),
                T("limit", "tilt", value=0.3),
                T("smooth", w=5.0)],
               timeout(3.0)),
        ]))
    return out

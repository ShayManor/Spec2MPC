"""Carry a payload box on the quadruped's back along a gentle obstacle detour to a delivery bay."""
from spec2mpc.taskgen.api import *

NAME = "payload_slalom_delivery"
FAMILIES = ("quadruped",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 50.0
TEMPLATES = (
    "carry the {obj} smoothly around the crates to the {target} without dropping it",
    "deliver the {obj} on your back past the obstacles to the {target}",
    "transport the {obj} carefully along the clear bend to the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    side = float(r.choice([-1.0, 1.0]))
    x1 = float(r.uniform(1.8, 2.4))
    x2 = x1 + float(r.uniform(1.8, 2.4))
    c1, c2 = b.color(), b.color()
    b.fixture(
        "crate_0", f"{c1} crate",
        (x1, side * 0.25, 0.3),
        (0.24, 0.35, 0.3),
        rgba=(*COLORS[c1], 1.0),
    )
    b.fixture(
        "crate_1", f"{c2} crate",
        (x2, -side * 0.25, 0.3),
        (0.24, 0.35, 0.3),
        rgba=(*COLORS[c2], 1.0),
    )
    lat = float(r.uniform(1.0, 1.3))
    gx = x2 + float(r.uniform(1.5, 2.1))
    pts = np.array([
        [0.0, 0.0],
        [x1, -side * lat],
        [x2, side * lat],
        [gx, 0.0],
    ])
    b.path("route_0", "delivery route", resample(pts, 0.3, closed=False))
    g_half = max(1.6 * hl, 0.52)
    b.region(
        "goal_0", "delivery bay",
        (gx, 0.0, goal_z(robot)),
        (g_half, g_half, 1.0),
        rgba=(0.2, 0.8, 0.35, 0.35),
    )
    pz = float(layout(robot, "base_height_m") + 0.12)
    b.xml.append(
        b.body(
            "payload_0",
            (0.0, 0.0, pz),
            [b.geom("payload_0_g0", "box", (0.08, 0.06, 0.04), rgba=(0.95, 0.65, 0.1, 1.0), mass=0.4)],
            free=True,
        )
    )
    b.ent("payload_0", "payload box", "object", (0.0, 0.0, pz), IDENT, (0.08, 0.06, 0.04))


def build(s, r, robot):
    crates = ids(s, "crate_")
    route = s.get("route_0").points[:, :2]
    preds = [
        P("in_region", "base", "goal_0"),
        P("in_region", "payload_0", "goal_0"),
        P("no_contact", "payload_0", "floor"),
    ] + [P("no_contact", "robot", c) for c in crates]
    dist_m = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    return Built(
        preds, "payload_0", dist_m,
        {"obj": label(s, "payload_0"), "target": label(s, "goal_0")},
        crates,
    )


def programs(card, s, robot):
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    max_f = float(robot.floors.get("max_speed_frac", 0.8))
    base_terms = [T("balance"), Term("gait", ["trot"], {})]
    clr = T("clearance", "robot", "scene", margin_m=margin)
    out = []
    for spd, v_frac in ((0.4, 0.4), (0.32, 0.32), (0.5, 0.5)):
        lim = T("limit", "speed", value=min(spd, max_f))
        sm = T("smooth", w=1.0)
        s1 = st(
            [T("follow_path", "base", "route_0", w_progress=4.0, w_contour=10.0, v_ref_frac=v_frac), clr, lim, sm]
            + base_terms,
            T("path_progress", "base", "route_0", s_frac=0.92, tol_m=0.65),
        )
        s2 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr, lim, sm] + base_terms,
            T("dist_below", "base", "goal_0", d=0.3),
        )
        s3 = st(
            [T("pose_to", "base", "goal_0", w_pos=2.0), clr, sm] + base_terms,
            timeout(4.0),
        )
        out.append(Program([s1, s2, s3]))
    return out

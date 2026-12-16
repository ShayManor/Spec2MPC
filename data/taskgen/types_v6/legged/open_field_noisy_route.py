"""Walk directly across an open field to a goal region while ignoring a misleading curved detour route."""
from spec2mpc.taskgen.api import *

NAME = "open_field_noisy_route"
FAMILIES = ("quadruped", "humanoid")
SCENE = "new"
ALLOW_DECOY_ROUTE = True
OVERHEAD_S = 2.0
HORIZON_S = 28.0
TEMPLATES = (
    "walk to the {target} and stop there",
    "go directly across the open floor to the {target}",
    "head straight toward the {target} and come to rest",
    "move cleanly to the {target} and hold position",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    dist = float(r.uniform(2.5, 3.8))
    ang = float(r.uniform(-math.pi, math.pi))
    gx, gy = dist * math.cos(ang), dist * math.sin(ang)
    pad_half = max(1.4 * hl, 0.45)
    b.region(
        "goal",
        "goal",
        (gx, gy, goal_z(robot)),
        (pad_half, pad_half, 1.0),
        yaw=ang,
        rgba=(0.2, 0.82, 0.35, 0.32),
    )

    # Misleading wide curved detour path ("route") in obstacle-free space:
    # starts behind/sideways near origin, bows 2.4-3.4 m off the straight line, and ends off-goal
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    side = float(r.choice([-1.0, 1.0]))
    bow = side * float(r.uniform(2.4, 3.4))
    back_off = float(r.uniform(0.35, 0.85))
    end_off = side * float(r.uniform(0.85, 1.35))
    ctrl = np.array([
        [0.0, 0.0],
        [-back_off * ux + 0.55 * bow * nx, -back_off * uy + 0.55 * bow * ny],
        [0.45 * dist * ux + bow * nx, 0.45 * dist * uy + bow * ny],
        [dist * ux + 0.75 * bow * nx, dist * uy + 0.75 * bow * ny],
        [gx + end_off * nx - 0.5 * ux, gy + end_off * ny - 0.5 * uy],
    ])
    t_s = np.linspace(0.0, 1.0, 28)
    # Smooth quadratic/polyline interpolation followed by uniform resampling
    n_c = len(ctrl) - 1
    pts = []
    for t in t_s:
        u = t * n_c
        i0 = min(int(u), n_c - 1)
        f = u - i0
        pts.append((1.0 - f) * ctrl[i0] + f * ctrl[i0 + 1])
    b.path("route", "route", resample(np.asarray(pts, float), 0.25, closed=False))


def build(s, r, robot):
    dist_m = xy_dist(s, "goal")
    v_eff = 0.40 if robot.family == "quadruped" else 0.32
    t_lim = round(max(12.0, dist_m / v_eff + 7.5), 1)
    preds = [
        P("in_region", "base", "goal"),
        P("stopped", "base", max_mps=0.15, window_s=0.6),
        P("time_below", t_s=t_lim),
    ]
    return Built(preds, "base", dist_m, {"target": label(s, "goal")})


def programs(card, s, robot):
    gait_name = "trot" if robot.family == "quadruped" else "walk"
    margin = float(robot.floors.get("min_clearance_m", 0.1))
    base_terms = [T("balance"), Term("gait", [gait_name], {})]
    clr = T("clearance", "robot", "scene", margin_m=margin)
    max_f = float(robot.floors.get("max_speed_frac", 0.7))
    spds = (0.55, 0.48, 0.60) if robot.family == "quadruped" else (0.45, 0.38, 0.50)
    out = []
    for spd in spds:
        lim = T("limit", "speed", value=min(spd, max_f))
        s1 = st(
            [T("pose_to", "base", "goal", w_pos=2.0), clr, lim] + base_terms,
            T("dist_below", "base", "goal", d=0.25),
        )
        s2 = st(
            [T("pose_to", "base", "goal", w_pos=2.0), clr] + base_terms,
            timeout(4.0),
        )
        out.append(Program([s1, s2]))
    return out

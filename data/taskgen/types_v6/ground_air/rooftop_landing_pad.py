"""Fly above an elevated building and land gently upright on its rooftop landing pad."""
from spec2mpc.taskgen.api import *

NAME = "rooftop_landing_pad"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 40.0
TEMPLATES = (
    "fly over the building and land upright on the {target}",
    "climb above the structure and touch down steadily on the {target}",
    "reach the rooftop and settle to a stop on the {target}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    bx = float(r.uniform(3.0, 4.4))
    by = float(r.uniform(-1.0, 1.0))
    bh = float(r.uniform(1.2, 2.0))
    bw = max(0.85, 2.4 * hl)
    b.fixture("building_0", "building", (bx, by, 0.5 * bh), (bw, bw, 0.5 * bh),
              rgba=(0.45, 0.48, 0.52, 1.0))
    # Low ground obstacle between start and building
    cx = float(r.uniform(1.3, 1.9))
    cy = float(r.uniform(-0.5, 0.5))
    b.fixture("crate_0", "ground crate", (cx, cy, 0.25), (0.25, 0.35, 0.25),
              rgba=(0.7, 0.45, 0.25, 1.0))
    # Airspace approach point directly above the rooftop pad so the drone clears the roof edge
    b.region("approach_0", "rooftop approach point", (bx, by, bh + 0.9),
             (0.4, 0.4, 0.35), ground=False, rgba=(0.2, 0.7, 0.95, 0.25))
    # Pad volume spans from rooftop surface to +0.45 m above it
    pad_w = max(0.55, 1.5 * hl)
    b.region("pad_0", "rooftop landing pad", (bx, by, bh + 0.22),
             (pad_w, pad_w, 0.24), ground=False, rgba=(0.95, 0.8, 0.15, 0.55))


def build(s, r, robot):
    p_pad = pos(s, "pad_0")
    dist = float(np.linalg.norm(pos(s, "approach_0"))) + 0.7
    preds = [
        P("in_region", "base", "pad_0"),
        P("upright", "base", tol_rad=0.2),
        P("stopped", "base", max_mps=0.2, window_s=0.5),
        P("no_contact", "robot", "crate_0"),
    ]
    return Built(preds, "base", dist, {"target": label(s, "pad_0")}, ["crate_0"])


def programs(card, s, robot):
    out = []
    for v_cruise, v_land in ((0.35, 0.18), (0.50, 0.22), (0.28, 0.15)):
        out.append(Program([
            st([T("pose_to", "base", "approach_0", w_pos=10.0, w_rot=2.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v_cruise),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("dist_below", "base", "approach_0", d=0.4)),
            st([T("pose_to", "base", "pad_0", w_pos=10.0, w_rot=3.0),
                T("limit", "speed", value=v_land),
                T("limit", "accel", value=0.25),
                T("limit", "tilt", value=0.3),
                T("smooth", w=5.0)],
               T("dist_below", "base", "pad_0", d=0.25)),
            st([T("pose_to", "base", "pad_0", w_pos=10.0, w_rot=5.0, z_offset_m=-0.06),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=12.0),
                T("limit", "speed", value=0.10),
                T("limit", "accel", value=0.2),
                T("limit", "tilt", value=0.2),
                T("smooth", w=12.0)],
               timeout(4.0)),
        ]))
    return out

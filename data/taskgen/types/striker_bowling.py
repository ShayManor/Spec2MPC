"""Topple a can using a loose box as a striker, without touching the can."""
from spec2mpc.taskgen.api import *

NAME = "striker_bowling"
FAMILIES = ("kart", "mobile_base", "rover2d")
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 45.0
TEMPLATES = (
    "use the {striker} to knock over the {pin} without touching the {pin} yourself",
    "bowl over the {pin} with the {striker}, keeping the robot clear of the {pin}",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    # Both objects are ordinary free objects. Ground-robot object sizing is
    # supplied by b.obj; read the resulting extents rather than assuming the
    # tabletop versions of these objects have the same dimensions.
    sx = max(4.0 * hl, 1.6)
    striker = b.obj("box", 0, (sx, 0.0), 0.0, yaw=0.0)
    bx = float(b.ents[-1].extent[0])
    gap = max(3.0 * hl, 1.0) * float(r.uniform(0.9, 1.1))
    px = sx + 2.0 * bx + gap
    pin = b.obj("can", 0, (px, 0.0), 0.0, yaw=0.0)
    pe = np.asarray(b.ents[-1].extent, float)

    # This visual patch anchors the tipping event to the bowling area.
    reach = max(4.0 * float(pe[2]), 2.0 * hl, 0.7)
    b.region("pin_area", "bowling area", (px, 0.0, 0.01),
             (reach, reach, 0.01), flat=True,
             rgba=(0.9, 0.75, 0.2, 0.25))

    # Continue pushing just beyond first impact. The loose box remains between
    # the robot and the can throughout the intended maneuver.
    overtravel = max(1.8 * float(pe[2]), 0.12)
    end_x = px - float(pe[0]) - 2.0 * bx - hl + overtravel
    b.region("aim_0", "striker approach", (sx - bx - hl - 0.15, 0.0, goal_z(robot)),
             (max(hl, 0.2), max(hl, 0.2), 0.5),
             rgba=(0.2, 0.6, 0.9, 0.0))
    b.region("finish_0", "bowling stopping point", (end_x, 0.0, goal_z(robot)),
             (max(hl, 0.2), max(hl, 0.2), 0.5),
             rgba=(0.2, 0.6, 0.9, 0.0))
    b.path("strike_route", "bowling approach", np.array([[0.0, 0.0], [end_x, 0.0]]))


def build(s, r, robot):
    hl = layout(robot, "half_len_m")
    reach = max(4.0 * float(ext(s, "can_0")[2]), 2.0 * hl, 0.7)
    predicates = [
        P("tipped", "can_0", "pin_area", min_tilt_rad=1.05, tol_m=reach),
        P("no_contact", "robot", "can_0"),
        P("stopped", "base", max_mps=0.12, window_s=0.6),
    ]
    return Built(predicates, "base", float(pos(s, "finish_0")[0]),
                 {"striker": label(s, "box_0"), "pin": label(s, "can_0")},
                 ["can_0"], "box_0")


def programs(card, s, robot):
    out = []
    hl = layout(robot, "half_len_m")
    for speed in (0.22, 0.38, 0.55):
        out.append(Program([
            st([T("follow_path", "base", "strike_route",
                  w_progress=1.0, w_contour=20.0, w_lag=1.0,
                  v_ref_frac=speed),
                T("smooth", w=0.25)],
               T("path_progress", "base", "strike_route", s_frac=0.99,
                 tol_m=max(0.12, 0.2 * hl))),
            st([T("pose_to", "base", "finish_0", w_pos=12.0, w_rot=2.0),
                T("limit", "speed", value=0.15),
                T("smooth", w=1.0)], timeout(3.0)),
            st([T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0,
                  wz_radps=0.0, w=12.0)], timeout(1.5)),
        ]))
    return out

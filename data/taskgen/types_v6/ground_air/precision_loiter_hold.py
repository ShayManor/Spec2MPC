"""Fly to a tight aerial loiter point between flanking poles and hold a sustained upright hover."""
from spec2mpc.taskgen.api import *

NAME = "precision_loiter_hold"
FAMILIES = ("quadrotor",)
SCENE = "new"
OVERHEAD_S = 3.0
HORIZON_S = 30.0
TEMPLATES = (
    "fly to the {target} between the poles and hold a steady hover",
    "move carefully to the {target} and loiter there upright without drifting",
    "hover steadily inside the {target} while keeping clear of the poles",
)


def scene(b, robot):
    r = b.rng
    hl = layout(robot, "half_len_m")
    lx = float(r.uniform(2.0, 3.4))
    ly = float(r.uniform(-0.7, 0.7))
    lz = float(r.uniform(1.3, 2.2))
    box_h = max(0.35, 1.1 * hl)
    b.region("loiter_0", "loiter marker", (lx, ly, lz), (box_h, box_h, 0.3),
             ground=False, rgba=(0.2, 0.85, 0.45, 0.4))
    # Flanking poles spaced well beyond min_clearance_m (0.3) + robot radius
    lat = max(1.3, 2.2 * hl + 0.75)
    for k, sgn in enumerate((-1.0, 1.0)):
        b.fixture(f"pole_{k}", f"flanking pole {k + 1}", (lx, ly + sgn * lat, 1.6),
                  (0.12, 0.12, 1.6), rgba=(0.8, 0.35, 0.2, 1.0))


def build(s, r, robot):
    p = pos(s, "loiter_0")
    dist = float(np.linalg.norm(p))
    poles = ids(s, "pole_")
    preds = [
        P("in_region", "base", "loiter_0"),
        P("at_pose", "base", pose=yaw_pose(s, "loiter_0", float(p[2])), tol_m=0.45, tol_rad=0.35),
        P("upright", "base", tol_rad=0.15),
        P("stopped", "base", max_mps=0.18, hold_s=3.5),
    ] + [P("no_contact", "robot", pl) for pl in poles]
    return Built(preds, "base", dist, {"target": label(s, "loiter_0")}, poles)


def programs(card, s, robot):
    out = []
    for v_go, v_hold in ((0.30, 0.15), (0.45, 0.15), (0.25, 0.12)):
        out.append(Program([
            st([T("pose_to", "base", "loiter_0", w_pos=10.0, w_rot=3.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v_go),
                T("limit", "accel", value=0.3),
                T("limit", "tilt", value=0.35),
                T("smooth", w=5.0)],
               T("at_pose", "base", "loiter_0", tol_m=0.25, tol_rad=0.25)),
            st([T("pose_to", "base", "loiter_0", w_pos=12.0, w_rot=5.0),
                T("velocity_to", "base", vx_mps=0.0, vy_mps=0.0, vz_mps=0.0, wz_radps=0.0, w=5.0),
                T("clearance", "robot", "scene", margin_m=0.3),
                T("limit", "speed", value=v_hold),
                T("limit", "accel", value=0.25),
                T("limit", "tilt", value=0.3),
                T("smooth", w=5.0)],
               timeout(5.0)),
        ]))
    return out

"""Hold a grasped sponge stationary beneath a fixed faucet.

Soaking is represented by a stationary suspended hold in the stream zone;
no fluid simulation or articulated faucet is required.
"""
from spec2mpc.taskgen.api import *

NAME = "soak_sponge_under_faucet"
FAMILIES = ("arm",)
SCENE = "new"
OVERHEAD_S = 7.0
HORIZON_S = 30.0
TEMPLATES = (
    "soak the {obj} by holding it still under the {target}",
    "hold the {obj} steady beneath the {target} to soak it",
)


def scene(b, robot):
    tx, top, half = table(b, robot)
    r = b.rng
    sx = tx - 0.12 + float(r.uniform(-0.025, 0.025))
    sy = -0.18 + float(r.uniform(-0.025, 0.025))
    b.obj("sponge", 0, (sx, sy), top, yaw=0.0)

    # A fixed upright and overhead spout leave the stream accessible from
    # above and from the front. Both geometries belong to the faucet entity.
    fx = tx - 0.045 + float(r.uniform(-0.015, 0.015))
    fy = 0.17 + float(r.uniform(-0.02, 0.02))
    rear_x = fx + 0.15
    spout = b.geom("faucet_0_g1", "box", (0.085, 0.018, 0.018),
                   pos=(-0.075, 0.0, 0.16), rgba=(0.65, 0.68, 0.72, 1.0))
    b.fixture("faucet_0", "faucet", (rear_x, fy, top + 0.18),
              (0.018, 0.025, 0.18), rgba=(0.65, 0.68, 0.72, 1.0),
              extra=[spout])
    # The translucent site indicates the usable stream volume, not a support.
    b.region("stream_0", "water stream", (fx, fy, top + 0.16),
             (0.06, 0.06, 0.055), ground=False,
             rgba=(0.3, 0.65, 1.0, 0.22))


def build(s, r, robot):
    obj = "sponge_0"
    preds = [
        P("held", obj),
        P("in_region", obj, "stream_0", rest=False),
        P("stopped", obj, hold_s=2.5, max_mps=0.012),
        P("no_contact", "robot", "faucet_0"),
        P("no_contact", obj, "faucet_0"),
    ]
    return Built(preds, obj, manip_dist(s, obj, "stream_0"),
                 {"obj": label(s, obj), "target": label(s, "faucet_0")},
                 ["faucet_0"], obj)


def programs(card, s, robot):
    obj = "sponge_0"
    gz = GRASP_Z.get(robot.name, 0.05) + max(ext(s, obj)[2] - 0.035, 0.0)
    out = []
    for lift, slow in ((0.16, 1.0), (0.20, 1.35), (0.18, 1.65)):
        stages = grasp_stages(obj, s, gz, lift=lift, slow_k=slow)
        # Keep the gripper closed: this is an elevated hold, not a release.
        target = T("pose_to", "ee", "stream_0", z_offset_m=gz,
                   w_pos=12.0, w_rot=2.0)
        stages += [
            st([target, T("gripper", "hold"),
                T("limit", "speed", value=0.18), T("smooth", w=1.0)],
               timeout(5.0 * slow)),
            st([target, T("gripper", "hold"),
                T("limit", "speed", value=0.035), T("smooth", w=2.0)],
               timeout(4.0)),
        ]
        out.append(Program(stages))
    return out

from spec2mpc.taskgen.api import *

NAME = "turn_in_place_on_table"
FAMILIES = ("arm",)
SCENE = "new"
OVERHEAD_S = 5.0
HORIZON_S = 30.0
TEMPLATES = (
    "turn the {obj} to align with the {target} without lifting it off the table",
    "rotate the {obj} in place to match the {target}, keeping it on the table",
)


def scene(b, robot):
    tx, tz, half = table(b, robot)
    r = b.rng
    x = tx - 0.09 + float(r.uniform(-0.025, 0.025))
    y = float(r.uniform(-0.12, 0.12))
    initial = float(r.uniform(-0.25, 0.25))
    turn = float(r.choice([-1.0, 1.0])) * float(r.uniform(0.65, 0.95))
    final = initial + turn
    obj = b.obj("block", 0, (x, y), tz, yaw=initial)
    hz = float(OBJECTS["block"][1][2])
    # A long, narrow visual stripe communicates the requested final yaw.
    b.region("alignment_0", "direction stripe", (x, y, tz + 0.001),
             (0.095, 0.006, 0.001), yaw=final,
             rgba=(0.95, 0.8, 0.15, 0.8))
    # This invisible footprint additionally checks that the block is put down.
    b.region("rest_0", "original footprint", (x, y, tz + 0.07),
             (0.085, 0.085, 0.07), ground=True,
             rgba=(0.0, 0.0, 0.0, 0.0))
    b.ent("desired_0", "aligned block pose", "region",
          (x, y, tz + hz), quat_yaw(final))
    gz = GRASP_Z.get(robot.name, 0.05) + max(hz - 0.035, 0.0)
    # Wrist references turn the hand from its grasp orientation (its reset pose, which grasp_stages keeps) about
    # the vertical axis by the requested fraction of the turn: Rz(a) * q_hand.
    w0, x0, y0, z0 = (float(v) for v in ee_home(robot)[3:])
    for k, fraction in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
        c, sn = float(np.cos(fraction * turn / 2)), float(np.sin(fraction * turn / 2))
        q = (c * w0 - sn * z0, c * x0 - sn * y0, c * y0 + sn * x0, c * z0 + sn * w0)
        b.ent("wrist_%d" % k, "rotation reference", "region",
              (x, y, tz + hz + gz), q)


def build(s, r, robot):
    target = np.r_[pos(s, "desired_0"), s.get("desired_0").pose[3:]].tolist()
    preds = [
        P("at_pose", "block_0", pose=target, tol_m=0.025, tol_rad=0.13),
        P("kept_on", "block_0", "table_0", tol_m=0.015),
        P("in_region", "block_0", "rest_0", rest=True),
        P("on", "block_0", "table_0", tol_m=0.012),
        P("upright", "block_0", tol_rad=0.15),
        P("stopped", "block_0", max_mps=0.025, window_s=0.5),
    ]
    return Built(preds, "block_0", 0.15,
                 {"obj": label(s, "block_0"), "target": label(s, "alignment_0")},
                 [], "block_0")


def programs(card, s, robot):
    hz = float(ext(s, "block_0")[2])
    gz = GRASP_Z.get(robot.name, 0.05) + max(hz - 0.035, 0.0)
    out = []
    for slow, duration, force in ((1.0, 0.8, 12.0),
                                   (1.4, 1.2, 18.0),
                                   (1.8, 1.6, 24.0)):
        stages = grasp_stages("block_0", s, gz, lift=0.0, slow_k=slow)
        for k in (1, 2, 3, 4):
            stages.append(st([
                T("pose_to", "ee", "wrist_%d" % k, w_pos=20.0, w_rot=8.0),
                T("gripper", "hold", force_N=force),
                T("smooth", w=1.0),
                T("limit", "speed", value=0.12),
            ], timeout(duration)))
        stages.append(st([
            T("pose_to", "ee", "wrist_4", w_pos=20.0, w_rot=8.0),
            T("gripper", "open"),
        ], timeout(0.8)))
        stages.append(st([
            T("pose_to", "ee", "wrist_4", z_offset_m=0.12,
              w_pos=10.0, w_rot=4.0),
            T("gripper", "open"),
            T("smooth", w=1.0),
        ], timeout(2.0)))
        out.append(Program(stages))
    return out

"""Span two separate supports with a rigid bridge piece."""
from spec2mpc.taskgen.api import *

NAME = "bridge_supports"
FAMILIES = ("arm",)
SCENE = "new"
OVERHEAD_S = 5.0
HORIZON_S = 30.0
TEMPLATES = (
    "bridge the gap between the supports with the {obj}",
    "lay the {obj} across both supports so it spans the gap",
    "rest the {obj} across the gap with an end on each support",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    r = b.rng
    half = np.asarray(OBJECTS["box"][1], dtype=float)
    long_axis = int(np.argmax(half[:2]))
    length = float(half[long_axis])
    width = float(half[1 - long_axis])
    theta = float(r.uniform(-0.18, 0.18))
    yaw = theta if long_axis == 0 else theta - math.pi / 2
    cx = tx - 0.09 + float(r.uniform(-0.015, 0.015))
    cy = 0.17 + float(r.uniform(-0.015, 0.015))
    direction = np.array([math.cos(theta), math.sin(theta)])
    support_h = 0.035
    for k, sign in enumerate((-1.0, 1.0)):
        xy = np.array([cx, cy]) + sign * 0.72 * length * direction
        b.fixture(
            f"pier_{k}",
            "left support" if k == 0 else "right support",
            (float(xy[0]), float(xy[1]), tz + support_h),
            (0.22 * length, width + 0.018, support_h),
            quat=quat_yaw(theta),
            rgba=(0.45, 0.48, 0.55, 1.0),
        )
    b.obj("box", 0, (cx, -0.19 + float(r.uniform(-0.02, 0.02))), tz, yaw=yaw)
    # This invisible reference specifies the bridge's centre and orientation;
    # actual support is checked separately against both physical piers.
    b.region(
        "bridge_goal", "gap between the supports",
        (cx, cy, tz + 2 * support_h + float(half[2])),
        tuple(half + np.array([0.018, 0.018, 0.018])),
        yaw=yaw, ground=False, rgba=(0.2, 0.8, 0.3, 0.0),
    )


def build(s, r, robot):
    target_pose = np.asarray(s.get("bridge_goal").pose, dtype=float).tolist()
    preds = [
        P("at_pose", "box_0", pose=target_pose, tol_m=0.014, tol_rad=0.20),
        P("in_region", "box_0", "bridge_goal", rest=True),
        P("upright", "box_0", tol_rad=0.16),
        P("set_down", "box_0", "pier_0", max_drop_m=0.025, max_impact_mps=0.65),
        P("set_down", "box_0", "pier_1", max_drop_m=0.025, max_impact_mps=0.65),
    ]
    return Built(
        preds, "box_0", manip_dist(s, "box_0", "bridge_goal"),
        {"obj": label(s, "box_0")}, [], "box_0",
    )


def programs(card, s, robot):
    obj = "box_0"
    hz = float(ext(s, obj)[2])
    gz = GRASP_Z.get(robot.name, 0.05) + max(hz - 0.035, 0.0)
    goal = Goal(obj, "bridge_goal", np.zeros(3), "place")
    out = []
    for lift, slow in ((0.16, 1.0), (0.21, 1.4), (0.25, 1.8)):
        stages = grasp_stages(obj, s, gz, lift=lift, slow_k=slow)
        stages += carry_stages(goal, s, gz, hz, True)
        stages += [st([T("gripper", "open"), T("smooth", w=1.0)], timeout(1.0))]
        out.append(Program(stages))
    return out

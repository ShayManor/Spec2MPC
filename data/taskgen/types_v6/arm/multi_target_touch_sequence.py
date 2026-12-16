"""Touch a sequence of colored target pads in order while avoiding a divider bar."""
from spec2mpc.taskgen.api import *

NAME = "multi_target_touch_sequence"
FAMILIES = ("arm",)
NEEDS_GRIPPER = False
SCENE = "new"
OVERHEAD_S = 4.0
HORIZON_S = 25.0
TEMPLATES = (
    "move the tool to touch the {first}, then the {second}, and stop on the {third} without hitting the {barrier}",
    "visit the {first}, the {second}, and finally rest on the {third}, keeping clear of the {barrier}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    cx = min(tx, 0.74 * reach)
    x0 = max(0.33, cx - 0.06)
    x1 = min(cx + 0.06, 0.78 * reach)
    pts_xy = [
        (x0, -0.10 + float(r.uniform(-0.015, 0.015))),
        (x1, 0.0 + float(r.uniform(-0.015, 0.015))),
        (x0, 0.10 + float(r.uniform(-0.015, 0.015))),
    ]
    for k, xy in enumerate(pts_xy):
        c = b.color()
        b.fixture(f"pad_{k}", f"{c} pad", (*xy, tz + 0.005), (0.04, 0.04, 0.005), rgba=(*COLORS[c], 1.0))
    # Low divider bar between pad_0 and pad_2 so the robot traces around/over via pad_1.
    b.fixture(
        "barrier_0", "divider bar",
        (x0, 0.0, tz + 0.03), (0.04, 0.015, 0.03),
        rgba=(0.45, 0.45, 0.5, 1.0),
    )


def build(s, r, robot):
    order = ["pad_0", "pad_1", "pad_2"]
    if int(r.integers(2)):
        order.reverse()
    pts = np.array([pos(s, k)[:2] for k in order], dtype=float)
    end_p = pos(s, order[-1]) + np.array([0.0, 0.0, float(ext(s, order[-1])[2]) + 0.025])
    preds = [
        P("route_progress", "ee", order[-1], path=np.round(pts, 3).tolist(), tol_m=0.045),
        P("at_pose", "ee", pose=[float(v) for v in end_p], tol_m=0.035),
        P("no_contact", "robot", "barrier_0"),
    ]
    d = sum(float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(2)) + float(np.linalg.norm(pts[0]))
    return Built(
        preds, "ee", d,
        {"first": label(s, order[0]), "second": label(s, order[1]), "third": label(s, order[2]),
         "barrier": label(s, "barrier_0")},
        ["barrier_0"], None,
    )


def programs(card, s, robot):
    rp = next(d for d in card.test.predicates if d["pred"] == "route_progress")
    pts = np.asarray(rp["path"], dtype=float)
    # Recover pad ids nearest to each path point in order.
    pads = [min(("pad_0", "pad_1", "pad_2"), key=lambda pid: float(np.linalg.norm(pos(s, pid)[:2] - p))) for p in pts]
    has_grip = any(w in a.lower() for a in robot.actuators for w in ("grip", "finger", "hand", "actuator8"))
    grip = [T("gripper", "close")] if has_grip else []
    clr = T("clearance", "robot", "barrier_0", margin_m=0.025)
    lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=20.0)
    out = []
    for spd in (0.35, 0.25):
        stages = []
        for idx, pid in enumerate(pads):
            dz = float(ext(s, pid)[2]) + 0.025
            stages.append(st(grip + [T("pose_to", "ee", pid, z_offset_m=dz + 0.08), T("limit", "speed", value=spd), lv, clr], timeout(1.8)))
            stages.append(st(grip + [T("pose_to", "ee", pid, z_offset_m=dz), T("limit", "speed", value=spd), lv, clr], timeout(2.0 if idx < 2 else 3.0)))
            if idx < 2:
                stages.append(st(grip + [T("pose_to", "ee", pid, z_offset_m=dz + 0.08), lv, clr], timeout(1.2)))
        out.append(Program(stages))
    return out

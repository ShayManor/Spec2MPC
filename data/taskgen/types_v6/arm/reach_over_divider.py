"""Lift a block over a central divider wall and place it on a plate on the far side."""
from spec2mpc.taskgen.api import *

NAME = "reach_over_divider"
FAMILIES = ("arm",)
NEEDS_GRIPPER = True
SCENE = "new"
OVERHEAD_S = 5.0
HORIZON_S = 30.0
TEMPLATES = (
    "lift the {obj} over the {barrier} and place it on the {target} without touching the {barrier}",
    "carry the {obj} across the {barrier} and set it on the {target}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    cx = min(tx, 0.74 * reach)
    wall_h = 0.042
    b.fixture(
        "divider_0", "divider wall",
        (cx, 0.0, tz + wall_h), (0.12, 0.012, wall_h),
        rgba=(0.55, 0.35, 0.3, 1.0),
    )
    side = -1.0 if int(r.integers(2)) == 0 else 1.0
    ox = cx + float(r.uniform(-0.025, 0.025))
    px = cx + float(r.uniform(-0.025, 0.025))
    b.obj("block", 0, (ox, side * 0.105), tz, yaw=0.0)
    b.fixture("plate_0", "plate", (px, -side * 0.105, tz + 0.005), (0.055, 0.055, 0.005), rgba=(0.95, 0.95, 0.9, 1.0))


def build(s, r, robot):
    preds = [
        P("on", "block_0", "plate_0", tol_m=0.02),
        P("set_down", "block_0", "plate_0", max_drop_m=0.03, max_impact_mps=0.77),
        P("no_contact", "robot", "divider_0"),
        P("no_contact", "block_0", "divider_0"),
    ]
    return Built(
        preds, "block_0", manip_dist(s, "block_0", "plate_0") + 0.25,
        {"obj": label(s, "block_0"), "barrier": label(s, "divider_0"), "target": label(s, "plate_0")},
        ["divider_0"], "block_0",
    )


def programs(card, s, robot):
    obj = "block_0"
    hz = float(ext(s, obj)[2])
    gz = GRASP_Z.get(robot.name, 0.0) + max(hz - 0.035, 0.0)
    div_top = float(pos(s, "divider_0")[2] + ext(s, "divider_0")[2])
    obj_z = float(pos(s, obj)[2])
    plate_z = float(pos(s, "plate_0")[2])
    # Clear divider top with generous margin for held block + hand.
    high_z = max(div_top + 0.11, obj_z + 0.18)
    tgt_dz = float(ext(s, "plate_0")[2] + hz + 0.005)
    clr = T("clearance", "robot", "divider_0", margin_m=0.025)
    slow = T("limit", "speed", value=0.22)

    out = []
    for slow_k, w_rot in ((1.1, 12.0), (1.35, 100.0)):
        lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=w_rot)
        stages = grasp_stages(obj, s, gz, lift=max(0.18, high_z - obj_z), slow_k=slow_k)
        stages += [
            st([T("gripper", "close"), T("pose_to", "ee", "plate_0", z_offset_m=high_z - plate_z + gz), slow, lv, clr], timeout(3.0)),
            st([T("gripper", "close"), T("pose_to", "ee", "plate_0", z_offset_m=tgt_dz + gz), T("limit", "speed", value=0.15), lv, clr], timeout(2.5)),
            st([T("gripper", "open"), T("pose_to", "ee", "plate_0", z_offset_m=tgt_dz + gz), lv, clr], timeout(0.8)),
            st([T("gripper", "open"), T("pose_to", "ee", "plate_0", z_offset_m=tgt_dz + gz + 0.14), slow, lv, clr], timeout(1.5)),
        ]
        if w_rot < 50.0:
            stages = [st([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                          if t.type == "relative_pose" else t for t in s_.terms], s_.until) for s_ in stages]
        out.append(Program([st(list(s_.terms) + ([clr] if clr not in s_.terms else []), s_.until) for s_ in stages]))
    return out

"""Place a block on a coaster positioned behind a tall obstacle pillar."""
from spec2mpc.taskgen.api import *

NAME = "place_behind_obstacle"
FAMILIES = ("arm",)
NEEDS_GRIPPER = True
SCENE = "new"
OVERHEAD_S = 5.0
HORIZON_S = 35.0
TEMPLATES = (
    "put the {obj} onto the {target} behind the {obstacle} without hitting the {obstacle}",
    "place the {obj} on the {target} on the far side of the {obstacle}, avoiding the {obstacle}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    cy = float(r.uniform(-0.02, 0.02))
    coaster_x = min(tx + 0.08, 0.76 * reach)
    pillar_x = max(0.35, coaster_x - 0.115)
    b.fixture(
        "pillar_0", "pillar",
        (pillar_x, cy, tz + 0.065), (0.026, 0.026, 0.065),
        rgba=(0.45, 0.45, 0.52, 1.0),
    )
    b.fixture(
        "coaster_0", "coaster",
        (coaster_x, cy, tz + 0.005), (0.055, 0.055, 0.005),
        rgba=(0.92, 0.88, 0.80, 1.0),
    )
    side = -1.0 if int(r.integers(2)) == 0 else 1.0
    bx = max(0.32, pillar_x - 0.02 + float(r.uniform(-0.015, 0.015)))
    b.obj("block", 0, (bx, cy + side * 0.12), tz, yaw=0.0)


def build(s, r, robot):
    preds = [
        P("on", "block_0", "coaster_0", tol_m=0.02),
        P("set_down", "block_0", "coaster_0", max_drop_m=0.03, max_impact_mps=0.77),
        P("no_contact", "robot", "pillar_0"),
        P("no_contact", "block_0", "pillar_0"),
    ]
    return Built(
        preds, "block_0", manip_dist(s, "block_0", "coaster_0") + 0.2,
        {"obj": label(s, "block_0"), "target": label(s, "coaster_0"), "obstacle": label(s, "pillar_0")},
        ["pillar_0"], "block_0",
    )


def programs(card, s, robot):
    obj = "block_0"
    hz = float(ext(s, obj)[2])
    gz = GRASP_Z.get(robot.name, 0.0) + max(hz - 0.035, 0.0)
    bp = pos(s, obj)
    pp = pos(s, "pillar_0")
    cp = pos(s, "coaster_0")
    side = 1.0 if bp[1] >= pp[1] else -1.0
    tgt_dz = float(ext(s, "coaster_0")[2] + hz + 0.004)
    # Swing well above pillar top (tz + 0.13) and outside its lateral footprint even for negative GRASP_Z.
    pillar_top = float(pp[2] + ext(s, "pillar_0")[2])
    safe_z = max(tgt_dz + 0.19, pillar_top - float(cp[2]) + 0.085) + gz
    clr = T("clearance", "robot", "pillar_0", margin_m=0.032)
    out = []
    for slow_k, w_rot in ((1.0, 10.0), (1.2, 15.0), (1.35, 100.0)):
        lv = T("relative_pose", "ee", "base", w_pos=0.0, w_rot=w_rot)
        slow = T("limit", "speed", value=0.25)
        stages = grasp_stages(obj, s, gz, lift=0.19, slow_k=slow_k)
        stages += [
            st([T("gripper", "close"), T("pose_to", "ee", "coaster_0", x_offset_m=0.0, y_offset_m=side * 0.145, z_offset_m=safe_z), slow, lv, clr], timeout(2.5)),
            st([T("gripper", "close"), T("pose_to", "ee", "coaster_0", z_offset_m=safe_z), slow, lv, clr], timeout(2.0)),
            st([T("gripper", "close"), T("pose_to", "ee", "coaster_0", z_offset_m=tgt_dz + gz + 0.045), slow, lv, clr], timeout(2.2)),
            st([T("gripper", "close"), T("pose_to", "ee", "coaster_0", z_offset_m=tgt_dz + gz), T("limit", "speed", value=0.18), lv, clr], timeout(2.2)),
            st([T("gripper", "open"), T("pose_to", "ee", "coaster_0", z_offset_m=tgt_dz + gz), lv, clr], timeout(0.8)),
            st([T("gripper", "open"), T("pose_to", "ee", "coaster_0", z_offset_m=tgt_dz + gz + 0.16), slow, lv, clr], timeout(1.5)),
        ]
        if w_rot < 50.0:
            stages = [st([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                          if t.type == "relative_pose" else t for t in s_.terms], s_.until) for s_ in stages]
        out.append(Program([st(list(s_.terms) + ([clr] if clr not in s_.terms else []), s_.until) for s_ in stages]))
    return out

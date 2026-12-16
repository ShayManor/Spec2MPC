"""Place a block on a low riser and a mug upright on a taller stepped riser."""
from spec2mpc.taskgen.api import *

NAME = "riser_step_place"
FAMILIES = ("arm",)
NEEDS_GRIPPER = True
SCENE = "new"
OVERHEAD_S = 6.0
HORIZON_S = 40.0
TEMPLATES = (
    "place the {obj} on the {low} and set the {obj2} upright on the {high}",
    "put the {obj} onto the {low} and lift the {obj2} onto the {high}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    rx = min(tx + 0.05, 0.75 * reach)
    sx = max(0.33, rx - 0.13)
    c0, c1 = b.color(), b.color()
    b.fixture("riser_0", f"{c0} low riser", (rx, -0.105, tz + 0.022), (0.055, 0.055, 0.022), rgba=(*COLORS[c0], 1.0))
    b.fixture("riser_1", f"{c1} tall riser", (rx, 0.105, tz + 0.045), (0.055, 0.055, 0.045), rgba=(*COLORS[c1], 1.0))
    b.obj("block", 0, (sx + float(r.uniform(-0.01, 0.01)), -0.105 + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0)
    b.obj("mug", 0, (sx + float(r.uniform(-0.01, 0.01)), 0.105 + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0)


def build(s, r, robot):
    preds = [
        P("on", "block_0", "riser_0", tol_m=0.02),
        P("set_down", "block_0", "riser_0", max_drop_m=0.03, max_impact_mps=0.77),
        P("on", "mug_0", "riser_1", tol_m=0.02),
        P("upright", "mug_0", tol_rad=0.18),
        P("set_down", "mug_0", "riser_1", max_drop_m=0.03, max_impact_mps=0.77),
    ]
    d = manip_dist(s, "block_0", "riser_0") + manip_dist(s, "mug_0", "riser_1")
    return Built(
        preds, "mug_0", d,
        {"obj": label(s, "block_0"), "low": label(s, "riser_0"),
         "obj2": label(s, "mug_0"), "high": label(s, "riser_1")},
        [], "mug_0",
    )


def programs(card, s, robot):
    pairs = [("block_0", "riser_0"), ("mug_0", "riser_1")]
    out = []
    for rev, lift, slow, w_rot in ((False, 0.18, 1.0, 100.0), (True, 0.21, 1.2, 12.0), (False, 0.23, 1.35, 12.0)):
        seq = list(reversed(pairs)) if rev else list(pairs)
        stages = []
        for obj, rsr in seq:
            ohz = float(ext(s, obj)[2])
            rhz = float(ext(s, rsr)[2])
            gz = GRASP_Z.get(robot.name, 0.0) + max(ohz - 0.035, 0.0)
            g = Goal(obj, rsr, np.array([0.0, 0.0, rhz + ohz + 0.005]), "place")
            stages += grasp_stages(obj, s, gz, lift=lift, slow_k=slow) + carry_stages(g, s, gz, ohz, True)
        if w_rot < 50.0:
            stages = [st([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                          if t.type == "relative_pose" else t for t in s_.terms], s_.until) for s_ in stages]
        out.append(Program(stages))
    return out

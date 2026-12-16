"""Stack two blocks sequentially on a flat tabletop pallet."""
from spec2mpc.taskgen.api import *

NAME = "pallet_block_tower"
FAMILIES = ("arm",)
NEEDS_GRIPPER = True
SCENE = "new"
OVERHEAD_S = 6.0
HORIZON_S = 40.0
TEMPLATES = (
    "build a tower on the {pallet} by putting the {bottom} down first and the {top} on top of it",
    "place the {bottom} onto the {pallet} and stack the {top} on the {bottom}",
)


def scene(b, robot):
    tx, tz, _ = table(b, robot)
    reach = layout(robot, "reach_m")
    r = b.rng
    px = min(tx + 0.05, 0.75 * reach)
    py = float(r.uniform(-0.02, 0.02))
    b.fixture("pallet_0", "pallet", (px, py, tz + 0.006), (0.06, 0.06, 0.006), rgba=(0.68, 0.50, 0.30, 1.0))
    sx = max(0.33, px - 0.13)
    b.obj("block", 0, (sx + float(r.uniform(-0.01, 0.01)), -0.105 + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0)
    b.obj("block", 1, (sx + float(r.uniform(-0.01, 0.01)), 0.105 + float(r.uniform(-0.01, 0.01))), tz, yaw=0.0)


def build(s, r, robot):
    bot, top = ("block_0", "block_1") if int(r.integers(2)) == 0 else ("block_1", "block_0")
    preds = [
        P("on", bot, "pallet_0", tol_m=0.02),
        P("set_down", bot, "pallet_0", max_drop_m=0.03, max_impact_mps=0.77),
        P("upright", bot, tol_rad=0.2),
        P("on", top, bot, tol_m=0.015),
        P("set_down", top, bot, max_drop_m=0.03, max_impact_mps=0.77),
        P("upright", top, tol_rad=0.2),
    ]
    d = manip_dist(s, bot, "pallet_0") + manip_dist(s, top, "pallet_0")
    return Built(
        preds, top, d,
        {"pallet": label(s, "pallet_0"), "bottom": label(s, bot), "top": label(s, top)},
        [], top,
    )


def programs(card, s, robot):
    bot = next(d["args"][0] for d in card.test.predicates if d["pred"] == "on" and d["args"][1] == "pallet_0")
    top = next(d["args"][0] for d in card.test.predicates if d["pred"] == "on" and d["args"][1] == bot)
    pal_hz = float(ext(s, "pallet_0")[2])
    bot_hz = float(ext(s, bot)[2])
    top_hz = float(ext(s, top)[2])
    out = []
    for lift, slow, w_rot in ((0.16, 1.0, 100.0), (0.20, 1.2, 12.0), (0.22, 1.35, 12.0)):
        gz_b = GRASP_Z.get(robot.name, 0.0) + max(bot_hz - 0.035, 0.0)
        gz_t = GRASP_Z.get(robot.name, 0.0) + max(top_hz - 0.035, 0.0)
        g_bot = Goal(bot, "pallet_0", np.array([0.0, 0.0, pal_hz + bot_hz + 0.005]), "place")
        g_top = Goal(top, "pallet_0", np.array([0.0, 0.0, pal_hz + 2.0 * bot_hz + top_hz + 0.006]), "place")
        stages = (
            grasp_stages(bot, s, gz_b, lift=lift, slow_k=slow)
            + carry_stages(g_bot, s, gz_b, bot_hz, True)
            + grasp_stages(top, s, gz_t, lift=lift + 0.04, slow_k=slow)
            + carry_stages(g_top, s, gz_t, top_hz, True)
        )
        if w_rot < 50.0:
            stages = [st([Term(t.type, t.args, {**t.params, "w_rot": min(t.params["w_rot"], w_rot)})
                          if t.type == "relative_pose" else t for t in s_.terms], s_.until) for s_ in stages]
        out.append(Program(stages))
    return out

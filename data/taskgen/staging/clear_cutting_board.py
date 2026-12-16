"""Clear a cutting board by returning both blocks to the surrounding table."""
from spec2mpc.taskgen.api import *

NAME = "clear_cutting_board"
FAMILIES = ("arm",)
SCENE = "new"
OVERHEAD_S = 8.0
HORIZON_S = 45.0
TEMPLATES = (
    "clear the {target} by moving the {obj} and the {obj2} onto the surrounding table",
    "take the {obj} and the {obj2} off the {target} and set them on the table",
)


def scene(b, robot):
    tx, tz, half = table(b, robot)
    r = b.rng
    cy = float(r.uniform(-0.025, 0.025))
    # The board reaches the far edge of the table. Its complement is therefore
    # a simple concave polygon, with no polygon holes or disjunctions needed.
    b.fixture("board_0", "cutting board", (tx + 0.16, cy, tz + 0.015),
              (0.14, 0.14, 0.015), rgba=(0.72, 0.53, 0.30, 1.0))
    for k, side in enumerate((-1.0, 1.0)):
        b.obj("block", k,
              (tx + 0.13 + float(r.uniform(-0.008, 0.008)), cy + side * 0.065),
              tz + 0.03, yaw=float(r.uniform(-0.2, 0.2)))

    # An invisible evaluation region covers the surrounding tabletop, with a
    # notch excluding the board and a small buffer around its exposed edges.
    left, right = tx - 0.27, tx + 0.27
    low, high = -0.41, 0.41
    notch_x = tx
    bottom, top = cy - 0.16, cy + 0.16
    pts = np.array([
        [left, low, tz], [right, low, tz],
        [right, bottom, tz], [notch_x, bottom, tz],
        [notch_x, top, tz], [right, top, tz],
        [right, high, tz], [left, high, tz],
    ])
    b.ent("clear_space_0", "surrounding tabletop", "region",
          (tx, 0.0, tz), points=pts)


def build(s, r, robot):
    order = ["block_0", "block_1"]
    if int(r.integers(2)):
        order.reverse()
    preds = []
    for obj in order:
        preds.extend([
            P("in_region", obj, "clear_space_0", rest=True),
            P("on", obj, "table_0", tol_m=0.008),
        ])
    # Both objects begin on the raised board, outside the permitted region.
    distance = sum(manip_dist(s, obj, "table_0") for obj in order)
    return Built(preds, order[0], distance,
                 {"obj": label(s, order[0]), "obj2": label(s, order[1]),
                  "target": label(s, "board_0")}, [], order[0])


def programs(card, s, robot):
    objs = [p["args"][0] for p in card.test.predicates
            if p["pred"] == "in_region"]
    out = []
    # The two landing spots are merely seed choices; the rubric accepts any
    # supported placements in the surrounding tabletop polygon.
    for reverse, xoff, spread in ((False, -0.12, 0.13),
                                  (True, -0.10, 0.16),
                                  (False, -0.15, 0.18)):
        order = list(reversed(objs)) if reverse else list(objs)
        stages = []
        for k, obj in enumerate(order):
            gz = GRASP_Z.get(robot.name, 0.05) + max(ext(s, obj)[2] - 0.035, 0.0)
            goal = Goal(obj, "table_0",
                        np.array([xoff, (-1.0 if k == 0 else 1.0) * spread,
                                  ext(s, "table_0")[2] + ext(s, obj)[2] + 0.003]),
                        "place")
            stages += grasp_stages(obj, s, gz, lift=0.16, slow_k=1.2)
            stages += carry_stages(goal, s, gz, ext(s, obj)[2], True)
        out.append(Program(stages))
    return out

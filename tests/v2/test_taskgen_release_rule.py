"""Release rule (oracle.search.arm_release) on taskgen arm types: bridge_supports exempts every logged entity,
clear_cutting_board has two subjects that start on a board; and turn_in_place_on_table's wrist references turn the
hand from its reset orientation."""
import numpy as np
import pytest

from spec2mpc.oracle.search import arm_release, ground_truth_scene
from spec2mpc.taskgen import check, registry


@pytest.fixture(scope="module", autouse=True)
def _types():
    registry.register_all()


def _card(name):
    rob = check.robot("panda", 7000)
    card = check.make(name, rob, 7000, "neutral")
    return rob, card, ground_truth_scene(card)


def test_all_exempt_clearance_is_unconstrained():
    # bridge: box_0 (subject) and both piers (set_down destinations) are every logged entity; the held box's
    # clearance (min_clearance_m = 0) must not fail the floor
    _, c, scene = _card("bridge_supports")
    tr = {"contacts": [[["box_0", "table_0"]], [["robot:finger", "box_0"]]],
          "clearance_m/box_0": np.array([0.1, -0.002]), "clearance_m/pier_0": np.array([0.2, 0.01]),
          "clearance_m/pier_1": np.array([0.2, 0.01]), "min_clearance_m": np.array([0.1, -0.002])}
    assert arm_release(tr, c.test.predicates, scene) == ({}, float("inf"))


def test_every_subject_and_its_start_support_may_be_touched():
    # clear board: both blocks are subjects and start on board_0; a fixture that is neither still counts
    _, c, scene = _card("clear_cutting_board")
    start = [["block_0", "board_0"], ["block_1", "board_0"]]
    tr = {"contacts": [start, start + [["robot:finger", "block_1"]], [["robot:finger", "board_0"]],
                       [["robot:finger", "block_0"]], [["robot:hand", "table_0"]]],
          "min_clearance_m": np.array([0.1] * 5)}
    assert arm_release(tr, c.test.predicates, scene)[0] == {}
    # the board the blocks start on may be touched, so its clearance does not count either
    tr2 = {**tr, "clearance_m/board_0": np.full(5, -0.001), "clearance_m/block_0": np.full(5, -0.002),
           "clearance_m/block_1": np.full(5, 0.0), "min_clearance_m": np.full(5, -0.002)}
    assert arm_release(tr2, c.test.predicates, scene) == ({}, float("inf"))
    tr["contacts"].append([["robot:hand", "floor"], ["robot:link7", "pier_x"]])
    assert arm_release(tr, c.test.predicates, scene)[0] == {"pier_x": 1}
    # MjSimEnv traces hold contacts as an object array of per-step lists
    arr = np.empty(len(tr["contacts"]), object)
    arr[:] = [[tuple(x) for x in cs] for cs in tr["contacts"]]
    assert arm_release({**tr, "contacts": arr}, c.test.predicates, scene)[0] == {"pier_x": 1}


def test_turn_in_place_wrist_targets_start_at_hand_orientation():
    # wrist_0 is the hand's reset orientation and wrist_4 that orientation turned about z by the block's turn
    from spec2mpc.taskgen.api import ee_home
    from spec2mpc.rubric.v2.predicates import quat_angle
    rob, c, scene = _card("turn_in_place_on_table")
    e = {x.id: np.asarray(x.pose, float) for x in scene.entities}
    q0 = ee_home(rob)[3:]
    assert quat_angle(e["wrist_0"][None, 3:], q0[None])[0] == pytest.approx(0.0, abs=1e-6)
    turn = quat_angle(e["desired_0"][None, 3:], e["block_0"][None, 3:])[0]
    assert quat_angle(e["wrist_4"][None, 3:], q0[None])[0] == pytest.approx(turn, abs=1e-4)

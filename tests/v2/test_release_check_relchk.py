"""Label release check, relchk: contact exemption, drawer/door handle contact, knocked-over pick (synthetic traces)."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from spec2mpc.core import load_json
from spec2mpc.oracle.search import ground_truth_scene, localize_card

CHECK = Path(os.environ.get("SPEC2MPC_RELCHK", "/home/shay/languagespec-ops/relchk/check.py"))
TRAIN = Path(__file__).parents[2] / "data/v2/cards/train"
if not CHECK.exists():
    pytest.skip("release check script not on this machine", allow_module_level=True)
spec = importlib.util.spec_from_file_location("relchk_check", CHECK)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

FINGER, HAND, HANDLE, PART = "robot:left_finger", "robot:hand", "drawer_0_handle", "drawer_0"


# ------------------------------------------------------------------ a. contact exemption

def exempt(stem: str) -> set[str]:
    card = localize_card(load_json(TRAIN / f"{stem}.json"))
    gt = ground_truth_scene(card)
    return set().union(*(gt.attached(e) for e in check.moved_subjects(card.test.predicates, card.public.robot.frames)))


@pytest.mark.parametrize("stem, want", [
    ("stow-neutral-panda-5ada3a-s0", {"block_0"}),
    ("insert-neutral-panda-5ada3a-s0", {"peg_0"}),
    ("rearrange-neutral-panda-5ada3a-s0", {"block_0", "mug_0"}),
    ("open_drawer-neutral-panda-5ada3a-s0", {"drawer_0", "drawer_0_handle"}),
    ("reach-neutral-panda-a478c2-s4000", set()),
])
def test_exempt_set_per_goal(stem, want):
    assert exempt(stem) == want


def test_destination_and_bystander_stay_non_exempt():
    stow = [{"pred": "inside", "args": ["block_0", "drawer_1"]}, {"pred": "undisturbed", "args": ["mug_0"], "tol_m": 0.05}]
    assert check.moved_subjects(stow) == {"block_0"}
    stack = [{"pred": "on", "args": ["a", "b"]}, {"pred": "inside", "args": ["b", "box"]}]
    assert check.moved_subjects(stack) == {"a"}  # b is a destination of the first predicate


# ------------------------------------------------------------------ b. handle contact

def opening(pairs: list, n: int = 10) -> tuple[np.ndarray, list]:
    """open_frac 0 to 1 in n equal steps; step k has the contact pairs pairs[k] (contacts[0] precedes the motion)."""
    return np.linspace(0.0, 1.0, n + 1), [[]] + [[[r, e, 1.0] for r, e in p] for p in pairs]


def verdict(pairs: list, need: float = 0.8) -> bool:
    f, cont = opening(pairs)
    return check.handle_ok(check.handle_travel(f, cont, PART, need))


def test_grip_on_the_handle_passes():
    assert verdict([[(FINGER, HANDLE)]] * 10)


def test_short_coast_after_a_pull_passes():
    assert verdict([[(FINGER, HANDLE)]] * 6 + [[]] * 4)


def test_push_from_inside_fails():
    assert not verdict([[(FINGER, PART)]] * 10)


def test_push_from_inside_after_a_start_on_the_handle_fails():
    assert not verdict([[(FINGER, HANDLE)]] * 5 + [[(FINGER, PART)]] * 5)


def test_flick_then_coast_fails():
    assert not verdict([[(FINGER, HANDLE)]] * 2 + [[]] * 8)


def test_handle_moved_by_another_link_fails():
    assert not verdict([[(HAND, HANDLE)]] * 10)


def test_no_robot_contact_fails():
    assert not verdict([[]] * 10)


def test_contact_pair_order_does_not_matter():
    assert verdict([[(HANDLE, FINGER)]] * 10)


def test_travel_past_the_required_opening_only_counts_for_the_touched_share():
    f, cont = opening([[(FINGER, HANDLE)]] * 8 + [[]] * 2)
    h = check.handle_travel(f, cont, PART, 0.8)
    assert h["of_travel"] == pytest.approx(1.0) and h["of_touched"] == pytest.approx(1.0)


# ------------------------------------------------------------------ c. knocked-over pick

def quat_y(a: float) -> list[float]:
    return [float(np.cos(a / 2)), 0.0, float(np.sin(a / 2)), 0.0]


def pick(tilts: list[float], rest: list[bool], support: str = "table_0") -> bool:
    pose = np.array([[0.0, 0.0, 0.0, *quat_y(a)] for a in tilts])
    cont = [[["mug_0", support, 1.0]] if r else [[FINGER, "mug_0", 1.0]] for r in rest]
    return check.knocked_over(pose, cont, "mug_0")


def test_upright_pick_passes():
    assert not pick([0.0, 0.1, 0.2, 0.2], [True, True, False, False])


def test_knocked_over_before_the_lift_fails():
    assert pick([0.0, 0.8, 1.57, 1.57, 1.57], [True, True, True, True, False])


def test_knocked_over_to_the_floor_fails():
    pose = np.array([[0.0, 0.0, 0.0, *quat_y(a)] for a in (0.0, 0.8, 1.6)])
    cont = [[["mug_0", "table_0", 1.0]], [], [["floor", "mug_0", 1.0]]]
    assert check.knocked_over(pose, cont, "mug_0")


def test_tilt_in_the_hand_after_the_lift_passes():
    assert not pick([0.0, 0.1, 1.2, 1.57], [True, True, False, False])


def test_yaw_on_the_support_is_not_a_fall():
    pose = np.array([[0.0, 0.0, 0.0, np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)] for a in (0.0, 1.5, 3.1)])
    assert not check.knocked_over(pose, [[["mug_0", "table_0", 1.0]]] * 3, "mug_0")

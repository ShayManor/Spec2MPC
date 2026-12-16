"""T53: the release min-clearance floor skips the card's subjects, their destinations and the supports (the pairs
the release contact rule allows); undisturbed bystanders still count."""
from __future__ import annotations

from spec2mpc.rubric.v2.graded import clearance_subjects, release_clearance_exempt

PLACE = [{"pred": "on", "args": ["box_0", "plate_0"], "tol_m": 0.02},
         {"pred": "set_down", "args": ["box_0", "plate_0"], "max_drop_m": 0.03},
         {"pred": "undisturbed", "args": ["block_0", "mug_0"], "tol_m": 0.05}]
POUR = [{"pred": "held", "args": ["mug_0"]}, {"pred": "tipped", "args": ["mug_0", "bowl_0"], "min_tilt_rad": 1.0},
        {"pred": "undisturbed", "args": ["can_0"], "tol_m": 0.05}]


def test_destination_exempt_from_release_floor_only():
    ex = release_clearance_exempt(PLACE)
    assert {"box_0", "plate_0", "table_0", "floor"} <= ex
    assert not ex & {"block_0", "mug_0"}
    assert "plate_0" not in clearance_subjects(PLACE)  # the graded clearance term keeps destinations


def test_pour_bowl_exempt_bystander_counts():
    ex = release_clearance_exempt(POUR)
    assert {"mug_0", "bowl_0", "counter_0"} <= ex and "can_0" not in ex

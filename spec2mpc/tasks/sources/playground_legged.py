"""MuJoCo Playground locomotion envs that the playground source (joystick go-to) leaves out (quadruped family).

Assets: the same sparse Playground clone as spec2mpc.tasks.sources.playground; this module reads no files from it,
only the env constants quoted below. The 12 joystick envs are cards of the playground source; this module covers
the other 7 registry envs:
  Go1Handstand   Go1 lifts its rear feet and raises the trunk (z_des 0.55 m from a 0.31 m home pose): rear feet in
                 a raised box over the start, base in a higher box; the hold-for-the-episode reward is judged at the
                 last step.
  Go1Footstand   the same with the front feet (z_des 0.53 m).
  SpotJoystickGaitTracking  joystick command (|vx| <= 1, |vy| <= 0.5, |yaw rate| <= 1) held for a window and
                 integrated into an arc; reach its end without falling; the commanded gait is dropped.
  Go1Getup, SpotGetup  skipped: they start fallen and TaskPublic has no initial-state field.
  H1InplaceGaitTracking, H1JoystickGaitTracking  skipped: H1 standing and walking duplicate HumanoidBench tasks.
Humanoid getup, handstand and footstand envs do not exist in Playground (registry checked at commit 12ad7f38).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spec2mpc.core import TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _legged as L
from spec2mpc.tasks.sources import _nav as N
from spec2mpc.tasks.sources import playground as P

SOURCE = "playground_legged"
GO1_HOME_Z_M = 0.31  # Go1 "home" keyframe trunk height
RAISE_TOL = 0.9  # fraction of the source's raised trunk height the base must reach
FOOT_RAISE_FRAC = 1.0  # raised feet: at least the member's standing base height above the floor
RAISED_HALF_XY_M, RAISED_HALF_Z_M = 1.5, 1.0
POSTURE_S = 10.0  # episode_length 500 * ctrl_dt 0.02
SPOT_CMD = [(-1.0, 1.0), (-0.5, 0.5), (-1.0, 1.0)]  # lin_vel_x, lin_vel_y, ang_vel_yaw
WINDOW_S = (4.0, 8.0)
MIN_GOAL_M = 1.0
GO1_MEMBERS = ("go2", "anymal_c")  # as in the playground source


@dataclass(frozen=True)
class Posture:
    z_des_m: float
    lifted: tuple[str, str]  # frames that leave the ground


POSTURES = {"Go1Handstand": Posture(0.55, ("foot_rl", "foot_rr")),
            "Go1Footstand": Posture(0.53, ("foot_fl", "foot_fr"))}
SPECS: dict[str, L.Spec] = {
    "Go1Handstand": L.Spec("quadruped", GO1_MEMBERS, "handstand", "posture", "handstand",
                           ("hold_reward: the posture is judged at the last step",)),
    "Go1Footstand": L.Spec("quadruped", GO1_MEMBERS, "footstand", "posture", "footstand",
                           ("hold_reward: the posture is judged at the last step",)),
    "SpotJoystickGaitTracking": L.Spec("quadruped", ("spot",), "walk", "walk_to", "goal",
                                       ("gait_and_foot_height_tracking: gait pattern not checked",
                                        "velocity_tracking_reward: approximated by reaching the arc end")),
}
SKIPPED: dict[str, str] = {
    "Go1Getup": "initial_state: starts fallen; TaskPublic has no initial-state field",
    "SpotGetup": "initial_state: starts fallen; TaskPublic has no initial-state field",
    "H1InplaceGaitTracking": "heldout_overlap: H1 stand duplicates a HumanoidBench task",
    "H1JoystickGaitTracking": "heldout_overlap: H1 walk duplicates a HumanoidBench task",
}


def available() -> bool:
    return P.available()


def _posture_preds(p: Posture) -> list[dict]:
    return [pred("in_region", f, "raised_feet") for f in p.lifted] + [pred("in_region", "base", "raised_base")]


def _build(pub: TaskPublic) -> L.Built:
    _, task, sseed = N.parse_task_id(pub.task_id)
    rng = np.random.default_rng(sseed)
    w = N.World(f"{SOURCE}_{task}", floor_half_m=20.0)
    ents = [N.start([0, 0, 0], 0.0)]
    if task in POSTURES:
        p = POSTURES[task]
        h = L.stand_height_m(pub.family, pub.robot.name)
        z_base = RAISE_TOL * p.z_des_m / GO1_HOME_Z_M * h
        for id, z_lo in (("raised_feet", FOOT_RAISE_FRAC * h), ("raised_base", z_base)):
            ents.append(N.box_region(id, np.array([0.0, 0.0, z_lo + RAISED_HALF_Z_M]),
                                     np.array([RAISED_HALF_XY_M, RAISED_HALF_XY_M, RAISED_HALF_Z_M])))
        return L.Built(w.xml(), N.scene_of(ents), _posture_preds(p), POSTURE_S)
    pts, win = L.command_arc(rng, SPOT_CMD, WINDOW_S, None, MIN_GOAL_M)
    end = pts[-1, :2]
    ents += [N.region("goal", N.circle(end, min(L.GOAL_R_M, 0.4 * float(np.hypot(*end)))),
                      z=L.stand_height_m(pub.family, pub.robot.name)), N.path("route", pts)]
    preds = [pred("in_region", "base", "goal"), pred("not_fallen", "robot")]
    return L.Built(w.xml(), N.scene_of(ents), preds, max(win, N.arclen(pts) / L.v_nom_mps("quadruped")))


def scene(card: TaskCard | TaskPublic):
    """MJCF world xml (no robot) and the Scene for a playground_legged card."""
    b = _build(card.public if isinstance(card, TaskCard) else card)
    return b.xml, b.scene


def translations() -> list[Translation]:
    out = []
    for k, sp in sorted(SPECS.items()):
        if k in POSTURES:
            preds, ents = _posture_preds(POSTURES[k]), list(POSTURES[k].lifted) + ["base", "raised_feet",
                                                                                    "raised_base"]
        else:
            preds, ents = [pred("in_region", "base", "goal"), pred("not_fallen", "robot")], ["base", "goal"]
        out.append(Translation(k, preds, ents, L.first_command(sp.command), sp.goal,
                               L.SLACK * POSTURE_S + 5.0, list(sp.dropped), sp.members[0]))
    return out


def coverage() -> dict:
    return write_coverage(SOURCE, sorted(SPECS) + sorted(SKIPPED), translations(), SKIPPED,
                          {"families": L.family_counts(SPECS),
                           "members": {k: list(sp.members) for k, sp in sorted(SPECS.items())}})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated envs (handstand, footstand, Spot gait-tracking go-to)."""
    if not available():
        raise RuntimeError(f"MuJoCo Playground assets missing under {P.ROOT}")
    coverage()
    return L.legged_cards(SOURCE, SPECS, _build, n, seed)

"""gym-pybullet-drones (Panerati et al. 2021, MIT) task definitions for the quadrotor family; scenes rebuilt in MuJoCo.

Assets: <ASSET_ROOT>/drones/gym-pybullet-drones (main branch clone) and gym-pybullet-drones-v0.5.2 (the v0.5.2
tag's envs, which still hold the FlyThruGate and Takeoff tasks). HoverAviary constants (target, episode length)
are read from the main-branch source by static AST analysis. FlyThruGateAviary's gate is two stacks of ten 5 cm
cubes at x = +-0.3 m and a 0.8 m architrave at height 0.55 m, all at y = -1 m; its reward pulls the drone to
(0, -2, 0.75) by the end of the episode, which becomes the goal box. PyBullet decor meshes (temple, duck, cube,
sphere) are dropped. Both tasks run on both quadrotor members, scaled per member.
"""
from __future__ import annotations

import functools

import numpy as np

from spec2mpc.core import Entity, Scene, TaskCard, TaskPublic
from spec2mpc.tasks.sources import Translation, pred, write_coverage
from spec2mpc.tasks.sources import _air as A
from spec2mpc.tasks.sources import _nav as N

SOURCE = "pbdrones"
ROOT = N.ASSET_ROOT / "drones" / "gym-pybullet-drones"
LEGACY = N.ASSET_ROOT / "drones" / "gym-pybullet-drones-v0.5.2"
HOVER_PY = ROOT / "gym_pybullet_drones" / "envs" / "HoverAviary.py"
GATE_PY = LEGACY / "gym_pybullet_drones" / "envs" / "single_agent_rl" / "FlyThruGateAviary.py"
BASE_SA_PY = LEGACY / "gym_pybullet_drones" / "envs" / "single_agent_rl" / "BaseSingleAgentAviary.py"
QUAD_SCALE = {"crazyflie2": 1.0, "skydio_x2": 4.0}  # source tasks are Crazyflie-sized
MEMBERS = ("crazyflie2", "skydio_x2")
START = np.array([0.0, 0.0, 0.1])  # BaseAviary default start for one drone (collision height + 0.1 m)
GOAL_BOX_M = 0.1
HOVER_TILT_RAD = 0.4  # HoverAviary truncates beyond this roll or pitch
# FlyThruGateAviary._addObstacles: (center, half-size) of the gate parts
CUBE_M = 0.05
GATE_PARTS = [(np.array([-0.3, -1.0, 0.02 + 4.5 * CUBE_M]), np.array([CUBE_M / 2, CUBE_M / 2, 5 * CUBE_M])),
              (np.array([0.3, -1.0, 0.02 + 4.5 * CUBE_M]), np.array([CUBE_M / 2, CUBE_M / 2, 5 * CUBE_M])),
              (np.array([0.0, -1.0, 0.55]), np.array([0.4, 0.025, 0.025]))]
GATE_TARGET = np.array([0.0, -2.0, 0.75])  # end point of the reward's moving target
GATE_PASS_Z_M = 0.3  # route height through the opening (below the architrave)
SKIPPED = {
    "TakeoffAviary": "no_success_target: reward grows with altitude, no target state",
    "VelocityAviary": "velocity_tracking: no velocity-tracking predicate",
    "MultiHoverAviary": "multi_agent: several controlled drones",
    "LeaderFollowerAviary": "multi_agent: several controlled drones",
    "MeetupAviary": "multi_agent: several controlled drones",
    "FlockAviary": "multi_agent: several controlled drones",
}


def available() -> bool:
    return HOVER_PY.exists() and GATE_PY.exists()


@functools.lru_cache(maxsize=None)
def consts() -> dict[str, dict]:
    hv = A.class_consts(str(HOVER_PY), "HoverAviary")
    sa = A.class_consts(str(BASE_SA_PY), "BaseSingleAgentAviary")
    return {"hover": {"target": np.asarray(hv["TARGET_POS"], np.float64), "episode_s": float(hv["EPISODE_LEN_SEC"])},
            "gate": {"episode_s": float(sa["EPISODE_LEN_SEC"])}}


def task_names() -> list[str]:
    return [f"{t}@{m}" for t in ("HoverAviary", "FlyThruGateAviary") for m in MEMBERS]


def _build(pub: TaskPublic) -> tuple[str, Scene, dict]:
    _, task, _ = N.parse_task_id(pub.task_id)
    env, member = task.split("@")
    s = QUAD_SCALE[member]
    c = consts()
    w = N.World(f"{SOURCE}_{env}", floor_half_m=5.0 * s + 5.0)
    ents: list[Entity] = [N.start(START * s, 0.0), A.floor_entity(w.floor_half_m)]
    if env == "HoverAviary":
        tgt = c["hover"]["target"]
        pts = np.vstack([START, tgt])
        ents.append(N.box_region("goal", tgt * s, np.full(3, GOAL_BOX_M * s)))
        info = {"kind": "hover", "episode_s": c["hover"]["episode_s"]}
    else:
        pts = np.vstack([START, [0.0, 0.0, GATE_PASS_Z_M], [0.0, -1.0, GATE_PASS_Z_M], GATE_TARGET])
        ents.append(A.add_obstacles(w, "gate", "gate", [("box", ctr * s, half * s, 0.0) for ctr, half in GATE_PARTS],
                                    "0.5 0.5 0.5 1"))
        ents.append(N.box_region("goal", GATE_TARGET * s, np.full(3, GOAL_BOX_M * s)))
        info = {"kind": "gate", "episode_s": c["gate"]["episode_s"]}
    ents.insert(1, N.path("route", A.route(pts, 1.0) * s))
    info["len_m"] = A.length3(pts) * s
    return w.xml(), N.scene_of(ents), info


def scene(card: TaskCard | TaskPublic) -> tuple[str, Scene]:
    """MJCF world xml (no robot) and the Scene for a pbdrones card."""
    xml, sc, _ = _build(card.public if isinstance(card, TaskCard) else card)
    return xml, sc


def _preds(env: str) -> list[dict]:
    p = [pred("in_region", "base", "goal"), pred("no_contact", "robot", "floor")]
    if env == "HoverAviary":
        return p + [pred("upright", "base", tol_rad=HOVER_TILT_RAD)]
    return p + [pred("no_contact", "robot", "gate")]


def translations() -> list[Translation]:
    c = consts()
    out = []
    for t in task_names():
        env, member = t.split("@")
        hover = env == "HoverAviary"
        out.append(Translation(t, _preds(env), ["base", "goal", "floor"] + ([] if hover else ["gate"]),
                               A.STYLES["hover" if hover else "gate"]["default"][0], "hover" if hover else "fly_to",
                               c["hover" if hover else "gate"]["episode_s"],
                               ["geofence"] if hover else ["decor_meshes", "moving_target: end point only"], member))
    return out


def coverage() -> dict:
    tr = translations() if available() else []
    fam = {"quadrotor": {"translated": len(tr), "skipped": len(SKIPPED)}}
    return write_coverage(SOURCE, [t.task for t in tr] + sorted(SKIPPED), tr, dict(SKIPPED), {"per_family": fam})


def cards(n: int, seed: int) -> list[TaskCard]:
    """n cards cycling through the translated (task, member) pairs, seeded styles."""
    if not available():
        raise RuntimeError(f"gym-pybullet-drones sources missing under {ROOT.parent}")
    names = task_names()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    coverage()
    out = []
    for j in range(n):
        task = names[int(order[j % len(names)])]
        env, member = task.split("@")
        sseed = int(rng.integers(0, 2**31 - 1))
        rb = N.robot("quadrotor", member, sseed)
        pub = TaskPublic(N.task_id(SOURCE, task, sseed), rb.family, rb, sseed, "", None)
        _, _, info = _build(pub)
        kind = "hover" if env == "HoverAviary" else "gate"
        styles = {k: v for k, v in A.STYLES[kind].items() if k != "careful"}  # no obstacles besides the gate
        style = N.pick(rng, sorted(styles))
        extra, graded = A.quad_graded(style, info["len_m"], member, kind)
        out.append(N.card(SOURCE, task, sseed, rb, N.pick(rng, styles[style]), "hover" if kind == "hover" else
                          "fly_to", _preds(env) + extra, graded, info["episode_s"]))
    return out

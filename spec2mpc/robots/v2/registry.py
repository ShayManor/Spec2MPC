from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import yaml

from spec2mpc.core import Entity, RobotSpec, load_family_config
from spec2mpc.core.io import ROBOT_CFG_DIR
from spec2mpc.robots.v2.describe import actuator_limits, actuator_names
from spec2mpc.robots.v2.randomize import apply_params, sample_ranges

FAMILIES = ("arm", "mobile_manipulator", "mobile_base", "rover2d", "kart", "quadruped", "humanoid", "quadrotor")
LOCK_PATH = ROBOT_CFG_DIR.parent / "menagerie.lock"
MODELS_DIR = Path(__file__).parent / "models"
_OBJ = {"body": mujoco.mjtObj.mjOBJ_BODY, "site": mujoco.mjtObj.mjOBJ_SITE, "geom": mujoco.mjtObj.mjOBJ_GEOM}


def menagerie_path() -> Path:
    # env MENAGERIE_PATH, else the path recorded in configs/v2/menagerie.lock
    env = os.environ.get("MENAGERIE_PATH")
    return Path(env) if env else Path(yaml.safe_load(LOCK_PATH.read_text())["path"])


@lru_cache(maxsize=None)
def _member(family: str, name: str) -> dict:
    for m in load_family_config(family)["members"]:
        if m["name"] == name:
            return m
    raise KeyError(f"{family}/{name}")


def _resolve_mjcf(ref: str) -> str:
    src, _, rel = ref.partition(":")
    if src == "menagerie":
        return str(menagerie_path() / rel)
    if src == "generated":
        return str(MODELS_DIR / rel)
    raise ValueError(f"unknown mjcf source {ref!r}")


def relative_mjcf_path(path: str) -> str:
    # absolute MJCF path -> path relative to the assets root ("mujoco_menagerie/...") or the repo
    # ("spec2mpc/robots/v2/models/..."), the form cards store
    for key in ("mujoco_menagerie/", "spec2mpc/robots/v2/models/"):
        if key in path:
            return key + path.split(key, 1)[1]
    return path


def resolve_mjcf_path(path: str) -> str:
    # stored (relative, or another machine's absolute) MJCF path -> this machine's checkout
    if "mujoco_menagerie/" in path:
        return str(menagerie_path() / path.split("mujoco_menagerie/", 1)[1])
    if "robots/v2/models/" in path:
        return str(MODELS_DIR / path.split("robots/v2/models/", 1)[1])
    return path


def list_robots(family: str) -> list[str]:
    return [m["name"] for m in load_family_config(family)["members"]]


@lru_cache(maxsize=None)
def _added_sites(path: str) -> tuple:
    # (name, body, pos) per site a member whose MJCF is this resolved path adds at load (member sites:)
    real = os.path.realpath(path)
    return tuple((n, s["body"], tuple(s["pos"])) for fam in FAMILIES for m in load_family_config(fam)["members"]
                 if os.path.realpath(_resolve_mjcf(m["mjcf"])) == real for n, s in m.get("sites", {}).items())


@lru_cache(maxsize=None)
def _set_gains(path: str) -> tuple:
    # (actuators, joints) a member whose MJCF is this resolved path sets at load (member actuators: {name: {kp, kv}}
    # plus an optional control gain, joints: {name: {damping}}), as sorted item tuples
    real = os.path.realpath(path)
    ms = [m for fam in FAMILIES for m in load_family_config(fam)["members"]
          if os.path.realpath(_resolve_mjcf(m["mjcf"])) == real]
    return (tuple((n, v["kp"], v["kv"], v.get("gain", v["kp"])) for m in ms
                  for n, v in sorted(m.get("actuators", {}).items())),
            tuple((n, v["damping"]) for m in ms for n, v in sorted(m.get("joints", {}).items())))


def robot_mjspec(mjcf_path: str) -> mujoco.MjSpec:
    # MjSpec of a stored MJCF path with the member's added sites (the panda TCP) and set gains (the panda servos)
    path = resolve_mjcf_path(mjcf_path)
    spec = mujoco.MjSpec.from_file(path)
    for name, body, pos in _added_sites(path):
        spec.body(body).add_site(name=name, pos=list(pos))
    acts, joints = _set_gains(path)
    for name, kp, kv, gain in acts:  # affine position servo: force = gain ctrl - kp q - kv qdot (gain = kp unless
        a = spec.actuator(name)       # the control has other units, as the panda gripper's 0 to 255)
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = gain, -kp, -kv
    for name, damping in joints:
        spec.joint(name).damping[0] = damping
    return spec


@lru_cache(maxsize=None)
def _nominal_model(mjcf_path: str) -> mujoco.MjModel:
    if _added_sites(resolve_mjcf_path(mjcf_path)) or any(_set_gains(resolve_mjcf_path(mjcf_path))):
        return robot_mjspec(mjcf_path).compile()
    return mujoco.MjModel.from_xml_path(resolve_mjcf_path(mjcf_path))


def build_model(robot: RobotSpec) -> mujoco.MjModel:
    # fresh MjModel with robot.params (mass, friction, damping scales) applied
    return apply_params(copy.copy(_nominal_model(robot.mjcf_path)), robot.params)


def load_robot(family: str, name: str, seed: int | None) -> RobotSpec:
    cfg = load_family_config(family)
    member = _member(family, name)
    mjcf_path = _resolve_mjcf(member["mjcf"])
    nominal = _nominal_model(mjcf_path)
    params, perception, runtime = sample_ranges(cfg["ranges"], seed, f"{family}/{name}")
    perception.update(member.get("perception", {}))  # fixed per-member perception (stretch sensor_yaw_rad)
    params["mass_kg"] = float(nominal.body_mass.sum()) * params["mass_scale"]
    return RobotSpec(family=family, name=name, mjcf_path=mjcf_path, params=params,
                     frames=list(member["frames"]), actuators=actuator_names(nominal),
                     limits=actuator_limits(nominal), floors=dict(cfg["floors"]), runtime=runtime,
                     perception=perception)


def frame_ref(robot: RobotSpec, frame: str) -> tuple[str, str]:
    # canonical frame -> (kind, MJCF name), kind in body, site, geom
    kind, _, ref = _member(robot.family, robot.name)["frames"][frame].partition(":")
    return kind, ref


def frame_pose(model: mujoco.MjModel, data: mujoco.MjData, kind: str, ref: str) -> np.ndarray:
    # [7] xyz + quaternion wxyz, world frame; data must have kinematics computed
    i = mujoco.mj_name2id(model, _OBJ[kind], ref)
    if i < 0:
        raise KeyError(f"{kind}:{ref}")
    if kind == "body":
        return np.concatenate([data.xpos[i], data.xquat[i]])
    xmat = data.site_xmat[i] if kind == "site" else data.geom_xmat[i]
    xpos = data.site_xpos[i] if kind == "site" else data.geom_xpos[i]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, xmat)
    return np.concatenate([xpos, q])


def robot_frames_as_entities(robot: RobotSpec, qpos: np.ndarray) -> list[Entity]:
    # qpos: [nq] -> one robot_frame entity per robot.frames entry, in order
    model = _nominal_model(robot.mjcf_path)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return [Entity(f, f, "robot_frame", frame_pose(model, data, *frame_ref(robot, f)), None, None, None)
            for f in robot.frames]

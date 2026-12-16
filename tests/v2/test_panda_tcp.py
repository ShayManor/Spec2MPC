"""The panda ee is a TCP site at its fingertip pad centre (as xarm7 link_tcp, vx300s pinch), added at load."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.robots.v2.registry import _member, _nominal_model, frame_pose, frame_ref, resolve_mjcf_path, robot_mjspec

GRIPPER_ARMS = ("panda", "xarm7", "vx300s")


def _pad_centre(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    # world centre of the two main fingertip pad boxes (fingertip_pad_collision_1, the largest box per finger)
    pads = []
    for f in ("left_finger", "right_finger"):
        b = m.body(f).id
        boxes = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        pads.append(d.geom_xpos[max(boxes, key=lambda g: float(np.prod(m.geom_size[g])))])
    return np.mean(pads, axis=0)


@pytest.mark.parametrize("which", ["nominal", "planning", "composed"])
def test_panda_tcp_sits_at_the_pad_centre(which):
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.mpc.sampling.solver import planning_model
    r = load_robot("arm", "panda", 0)
    assert frame_ref(r, "ee") == ("site", "tcp")
    m = {"nominal": lambda: _nominal_model(r.mjcf_path), "planning": lambda: planning_model(r),
         "composed": lambda: compose("<mujoco/>", r)[0]}[which]()
    d = mujoco.MjData(m)
    d.qpos[:9] = m.key_qpos[0][:9] if m.nkey else 0.0
    d.qpos[:7] += [0.4, -0.3, 0.2, 0.5, -0.6, 0.9, 0.3]  # hand tilted away from vertical
    mujoco.mj_kinematics(m, d)
    ee = frame_pose(m, d, "site", "tcp")
    assert np.allclose(ee[:3], _pad_centre(m, d), atol=1e-4)
    hand = m.body("hand").id
    assert np.allclose(ee[3:], d.xquat[hand], atol=1e-6) or np.allclose(ee[3:], -d.xquat[hand], atol=1e-6)


def test_added_sites_leave_other_robots_unchanged():
    from spec2mpc.robots.v2.registry import FAMILIES
    for fam in FAMILIES:
        for n in list_robots(fam):
            if n == "panda":
                continue
            p = resolve_mjcf_path(load_robot(fam, n, None).mjcf_path)
            assert robot_mjspec(p).to_xml() == mujoco.MjSpec.from_file(p).to_xml(), (fam, n)


def test_gripper_arms_share_the_tcp_conventions():
    # pad-centre TCP ee: grasp offset 0 (xarm7's link_tcp is past its pads, vx300s's pinch 2 cm short); finger
    # bodies are not clear_links (they must touch the grasped object; the ee point covers the pads)
    from spec2mpc.oracle import seeds
    assert seeds.GRASP_Z["panda"] == 0.0 and abs(seeds.GRASP_Z["xarm7"]) <= 0.03 and abs(seeds.GRASP_Z["vx300s"]) <= 0.03
    for n in GRIPPER_ARMS:
        assert not any("finger" in b for b in _member("arm", n)["clear_links"]), n

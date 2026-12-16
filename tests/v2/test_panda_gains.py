"""The panda's arm servos are menagerie's MJX panda gains (mjx_panda.xml), set at load, so the 0.02 s planning model
predicts the joint speeds the 0.002 s plant produces, as it does for every other arm."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from spec2mpc.robots.v2 import list_robots, load_robot
from spec2mpc.robots.v2.registry import _nominal_model, menagerie_path

PLAN_DT, PLANT_DT = 0.02, 0.002  # the oracle's planning rollout step (EVAL_PLAN_DT), the plant step
# (sampling std, planning joint speed limit) at limit(speed, 0.25) and at the arm speed floor 0.5: the limit is
# the fraction x 2.0 rad/s x safety_margin 0.97, the std the limit x servo_lead_s 0.02 s
STEPS = [(0.01, 0.485), (0.02, 0.97)]


def _arm_servos(m: mujoco.MjModel) -> list[int]:
    # joint position servos of the arm (not the gripper)
    return [i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
            and m.actuator_biasprm[i, 1] < 0 and not any(k in m.joint(m.actuator_trnid[i, 0]).name
                                                          for k in ("finger", "left_driver", "gripper"))
            and "gripper" not in m.actuator(i).name]


def _servo_params(m: mujoco.MjModel) -> np.ndarray:
    # [n, 3] kp, kv, joint damping per arm servo
    return np.array([[m.actuator_gainprm[i, 0], -m.actuator_biasprm[i, 2],
                      m.dof_damping[m.jnt_dofadr[m.actuator_trnid[i, 0]]]] for i in _arm_servos(m)])


@pytest.mark.parametrize("which", ["nominal", "planning", "composed"])
def test_panda_servos_are_the_menagerie_mjx_panda_servos(which):
    from spec2mpc.mpc.sampling.env import compose
    from spec2mpc.mpc.sampling.solver import planning_model
    r = load_robot("arm", "panda", None)
    m = {"nominal": lambda: _nominal_model(r.mjcf_path), "planning": lambda: planning_model(r),
         "composed": lambda: compose("<mujoco/>", r)[0]}[which]()
    ref = mujoco.MjModel.from_xml_path(str(menagerie_path() / "franka_emika_panda" / "mjx_panda.xml"))
    assert np.allclose(_servo_params(m), _servo_params(ref))
    assert np.allclose(m.actuator_biasprm[_arm_servos(m), 1], -m.actuator_gainprm[_arm_servos(m), 0])
    panda = mujoco.MjModel.from_xml_path(str(menagerie_path() / "franka_emika_panda" / "panda.xml"))
    assert np.allclose(m.actuator_forcerange, panda.actuator_forcerange)  # force limits stay panda.xml's
    assert np.allclose(m.actuator_ctrlrange, panda.actuator_ctrlrange)


def _peak_speeds(m: mujoco.MjModel, dt: float, step: float) -> np.ndarray:
    # [n] peak arm joint speed over 0.5 s after a target step on each servo, from the gravity hold at the keyframe
    from spec2mpc.mpc.sampling.stages import hold_ctrl
    m.opt.timestep = dt
    q0 = m.key_qpos[0] if m.nkey else m.qpos0
    servos = _arm_servos(m)
    dofs = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in servos]
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    u0 = hold_ctrl(m, d, True)
    out = []
    for i in servos:
        d = mujoco.MjData(m)
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        d.ctrl[:] = u0
        d.ctrl[i] += step
        peak = 0.0
        for _ in range(round(0.5 / dt)):
            mujoco.mj_step(m, d)
            peak = max(peak, float(np.abs(d.qvel[dofs]).max()))
        out.append(peak)
    return np.array(out)


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(
    strict=True, reason="ur10e (held-out robot) wrist servos: the 0.02 s model predicts 6.5 to 8 rad/s where the "
    "plant moves at 0.9 to 1.1; left unchanged")) if n == "ur10e" else n for n in list_robots("arm")])
def test_planning_step_predicts_the_plant_joint_speed(name):
    # a sample step must not put the 0.02 s planning model above the planner's joint speed limit where the plant
    # stays below it. Before the gains were set, panda.xml's servos saturated their force range 6 to 25 mrad from
    # target and the 0.02 s model predicted 1.2 to 12 rad/s where the plant moved at 0.1 to 0.3, so the speed
    # limit rejected almost every sample
    from spec2mpc.mpc.sampling.solver import planning_model
    r = load_robot("arm", name, None)
    for step, lim in STEPS:
        coarse = _peak_speeds(planning_model(r), PLAN_DT, step)
        fine = _peak_speeds(planning_model(r), PLANT_DT, step)
        assert np.all((coarse <= lim) | (fine > lim)), (name, step, coarse.round(2), fine.round(2))


def _finger_squeeze(m: mujoco.MjModel, q: float, ctrl: float) -> float:
    # total closing actuator force on the two finger joints held at opening q each, at rest, under control ctrl
    d = mujoco.MjData(m)
    j = [m.joint(f"finger_joint{k}").id for k in (1, 2)]
    for i in j:
        d.qpos[m.jnt_qposadr[i]] = q
    d.ctrl[m.actuator("actuator8").id] = ctrl
    mujoco.mj_forward(m, d)
    return -float(sum(d.qfrc_actuator[m.jnt_dofadr[i]] for i in j))


@pytest.mark.parametrize("q", [0.0125, 0.025])
def test_panda_gripper_squeezes_as_the_menagerie_mjx_panda(q):
    # panda.xml's tendon servo squeezed 3.5x weaker than mjx_panda.xml's finger servo (1.25 N a finger on a 5 cm mug);
    # the registry panda matches mjx_panda's squeeze and keeps panda.xml's 0..255 control (255 opens to 0.04 m)
    r = load_robot("arm", "panda", None)
    m = _nominal_model(r.mjcf_path)
    ref = mujoco.MjModel.from_xml_path(str(menagerie_path() / "franka_emika_panda" / "mjx_panda.xml"))
    assert _finger_squeeze(m, q, 0.0) == pytest.approx(_finger_squeeze(ref, q, 0.0), rel=1e-6)
    assert _finger_squeeze(m, 0.04, 255.0) == pytest.approx(0.0, abs=1e-6)
    panda = mujoco.MjModel.from_xml_path(str(menagerie_path() / "franka_emika_panda" / "panda.xml"))
    assert _finger_squeeze(m, q, 0.0) == pytest.approx(3.5 * _finger_squeeze(panda, q, 0.0), rel=1e-6)

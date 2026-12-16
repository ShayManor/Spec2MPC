"""Pretrained MuJoCo Playground joystick policy as a low-level controller in an arbitrary plant model.

The policy outputs joint targets q* = default + 0.5 a at 50 Hz. In the plant every sim step we produce the
Playground PD torque tau = kp_pg (q* - q) - (d_pg - d_plant) qd through the plant's own actuators:
position servos get ctrl = q + (tau + kv qd) / kp, motors get ctrl = tau.
"""
import numpy as np
import mujoco

G1_KP = {"ankle_pitch": 20.0, "ankle_roll": 2.0, "wrist": 2.0}
G1_D = {"ankle_pitch": 1.0, "ankle_roll": 0.2, "wrist": 0.2}
G1_JOINTS = ("left_hip_pitch left_hip_roll left_hip_yaw left_knee left_ankle_pitch left_ankle_roll "
             "right_hip_pitch right_hip_roll right_hip_yaw right_knee right_ankle_pitch right_ankle_roll "
             "waist_yaw waist_roll waist_pitch left_shoulder_pitch left_shoulder_roll left_shoulder_yaw left_elbow "
             "left_wrist_roll left_wrist_pitch left_wrist_yaw right_shoulder_pitch right_shoulder_roll "
             "right_shoulder_yaw right_elbow right_wrist_roll right_wrist_pitch right_wrist_yaw").split()
G1_DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0.073,
                       0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])
# Go1 joystick: FR FL RR RL (hip, thigh, calf); Kp 35, Kd 0.5 (go1 joystick.py), default "home" keyframe
GO1_JOINTS = ["FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
              "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf"]
GO1_DEFAULT = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8])
# H1JoystickGaitTracking (h1/joystick_gait_tracking.py): incremental targets q* = clip(q*_prev + 0.3 a), q*_0 = 0;
# position servos kp 800 legs / 400 torso and arms, kv from dampratio 1 (compiled Playground XML), joint damping 1
H1_JOINTS = ("left_hip_yaw left_hip_roll left_hip_pitch left_knee left_ankle right_hip_yaw right_hip_roll "
             "right_hip_pitch right_knee right_ankle torso left_shoulder_pitch left_shoulder_roll left_shoulder_yaw "
             "left_elbow right_shoulder_pitch right_shoulder_roll right_shoulder_yaw right_elbow").split()
H1_DEFAULT = np.array([0, 0, -0.267, 0.8, -0.543, 0, 0, -0.267, 0.8, -0.543, 0, 0, 0.2, 0, 1.14, 0, -0.2, 0, 1.14])
H1_KP = np.array([800.0] * 10 + [400.0] * 9)
H1_KV = np.array([20.966, 45.53, 35.861, 21.417, 18.273, 20.965, 45.516, 35.869, 21.417, 18.273, 20.579,
                  19.455, 19.706, 13.814, 13.854, 19.427, 19.707, 13.814, 13.853])
H1_GAIT = {"freq": 1.25, "foot_height": 0.12}  # fixed at deployment; trained on U[0.5, 2.0] Hz, U[0.08, 0.4] m
# SpotFlatTerrainJoystick (spot/joystick.py): q* = default + 0.3 a; Kp 300, actuator kv 20, joint damping Kd 1
SPOT_JOINTS = [f"{leg}_{j}" for leg in ("fl", "fr", "hl", "hr") for j in ("hx", "hy", "kn")]
SPOT_DEFAULT = np.array([0.0, 1.04, -1.8] * 4)


class MLP:
    def __init__(self, path):
        z = np.load(path)
        self.mean, self.inv = z["mean"].astype(np.float64), z["inv_std"].astype(np.float64)
        n = sum(1 for k in z.files if k.startswith("W"))  # g1/go1: 4 layers, h1/spot: 5
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(n)]

    def __call__(self, obs):
        h = (obs - self.mean) * self.inv
        for k in range(len(self.W)):
            h = h @ self.W[k] + self.b[k]
            if k < len(self.W) - 1:
                h = h * 0.5 * (1.0 + np.tanh(0.5 * h))  # swish, overflow safe
        return np.tanh(h[: h.shape[0] // 2])


class LowLevel:
    """robot: 'g1', 'go1', 'h1' or 'spot'. m: the plant model (robot joints found by name, with optional prefix)."""

    def __init__(self, robot, m, policy_path, prefix="", act_ids=None, base_body=None):
        self.robot, self.m = robot, m
        self.pi = MLP(policy_path)
        if robot == "g1":
            names, self.default, self.scale = [f"{n}_joint" for n in G1_JOINTS], G1_DEFAULT, 0.5
            def g(tbl, n, dflt):
                return next((v for k, v in tbl.items() if k in n), dflt)
            self.kp = np.array([g(G1_KP, n, 75.0) for n in names])
            self.dpg = np.array([g(G1_D, n, 2.0) for n in names])
            self.kd = np.zeros(len(names))
        elif robot == "h1":
            names, self.default, self.scale = H1_JOINTS, H1_DEFAULT, 0.3
            self.kp, self.kd, self.dpg = H1_KP, H1_KV, np.ones(19)
        elif robot == "spot":
            names, self.default, self.scale = SPOT_JOINTS, SPOT_DEFAULT, 0.3
            self.kp, self.kd, self.dpg = np.full(12, 300.0), np.full(12, 20.0), np.ones(12)
        else:
            names, self.default, self.scale = [f"{n}_joint" for n in GO1_JOINTS], GO1_DEFAULT, 0.5
            self.kp, self.kd, self.dpg = np.full(12, 35.0), np.zeros(12), np.full(12, 0.5)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + n) for n in names]
        assert min(jid) >= 0, [n for n, j in zip(names, jid) if j < 0]
        self.qa = np.array([m.jnt_qposadr[j] for j in jid]); self.va = np.array([m.jnt_dofadr[j] for j in jid])
        # plant actuator driving each policy joint
        acts = range(m.nu) if act_ids is None else act_ids
        amap = {int(m.actuator_trnid[a, 0]): a for a in acts if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self.act = np.array([amap[j] for j in jid])
        self.servo = m.actuator_biastype[self.act] == mujoco.mjtBias.mjBIAS_AFFINE
        self.pkp = m.actuator_gainprm[self.act, 0]; self.pkv = -m.actuator_biasprm[self.act, 2]
        self.dplant = m.dof_damping[self.va].copy()
        self.lo = np.array([m.actuator_ctrlrange[a, 0] if m.actuator_ctrllimited[a] else -np.inf for a in self.act])
        self.hi = np.array([m.actuator_ctrlrange[a, 1] if m.actuator_ctrllimited[a] else np.inf for a in self.act])
        fr = np.array([m.jnt_actfrcrange[j] for j in jid])
        self.flim = np.where(np.array([m.jnt_actfrclimited[j] for j in jid])[:, None], fr, np.array([-1e9, 1e9]))
        self.free_q = m.jnt_qposadr[m.dof_jntid[self.va[0] - 6]] if base_body is None else None
        bj = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and
              (prefix == "" or (m.joint(j).name or "").startswith(prefix) or True)]
        # free joint of the robot: the one whose body is an ancestor of the first policy joint
        b = int(m.jnt_bodyid[jid[0]])
        while m.body_parentid[b] != 0:
            b = int(m.body_parentid[b])
        self.base = b
        self.fq = m.jnt_qposadr[m.body_jntadr[b]]; self.fv = m.jnt_dofadr[m.body_jntadr[b]]
        self.imu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + ("imu_in_pelvis" if robot == "g1" else "imu"))
        self.jlo, self.jhi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]  # Playground ctrlrange = joint range (h1, spot)
        if robot == "spot":  # foot geoms FL FR HL HR (Playground foot sites sit at the same points)
            self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, prefix + n) for n in ("FL", "FR", "HL", "HR")]
        self.reset()

    def reset(self):
        self.last = np.zeros(len(self.default)); self.target = self.default.copy()
        self.phase = np.array([0.0, np.pi]); self.phase_dt = 2 * np.pi * 1.5 * 0.02
        self.cmd = np.zeros(3)
        if self.robot in ("h1", "spot"):  # Playground resets: motor_targets 0, error history 0
            self.mt = np.zeros(len(self.default))
            self.qerr = np.zeros(len(self.default) * (1 if self.robot == "h1" else 3))
            if self.robot == "h1":
                self.target = np.zeros(len(self.default))  # data.ctrl = 0 at reset
                self.phase_dt = 2 * np.pi * H1_GAIT["freq"] * 0.02

    def obs(self, d):
        m = self.m
        q = d.qpos[self.fq + 3:self.fq + 7]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        if self.imu >= 0:  # site frame (pelvis imu)
            R = d.site_xmat[self.imu].reshape(3, 3)
            v6 = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.imu, v6, 1)
            linvel, gyro = v6[3:], v6[:3]
        else:
            v6 = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.base, v6, 1)
            linvel, gyro = v6[3:], v6[:3]
        grav = R.T @ np.array([0, 0, -1.0])
        ja, jv = d.qpos[self.qa] - self.default, d.qvel[self.va]
        if self.robot in ("h1", "spot"):
            up = R[:, 2]  # framezaxis "upvector" of the imu (spot: base body frame, the Playground imu site)
            n = len(self.default)
            self.qerr = np.roll(self.qerr, n)
            self.qerr[:n] = d.qpos[self.qa] - self.mt
            if self.robot == "spot":
                p = d.xpos[self.base]
                feet = np.concatenate([R.T @ (d.geom_xpos[g] - p) for g in self.feet])
                return np.concatenate([gyro, up, ja, self.qerr, feet, self.last, self.cmd])
            c = np.ones(2)  # Playground's MJX foot-floor "found" sensors read 1 at every step, so the policy saw ones
            ph = np.concatenate([np.cos(self.phase), np.sin(self.phase)])
            return np.concatenate([gyro, up, ja, jv, self.last, self.cmd, jv, self.qerr, c, ph,
                                   [H1_GAIT["freq"], 0.0, H1_GAIT["foot_height"]]])
        if self.robot == "g1":
            ph = np.concatenate([np.cos(self.phase), np.sin(self.phase)])
            return np.concatenate([linvel, gyro, grav, self.cmd, ja, jv, self.last, ph])
        return np.concatenate([linvel, gyro, grav, ja, jv, self.last, self.cmd])

    def policy_step(self, d, cmd):
        self.cmd = np.asarray(cmd, np.float64)
        a = self.pi(self.obs(d))
        self.last = a
        if self.robot == "h1":
            self.target = np.clip(self.target + self.scale * a, self.jlo, self.jhi)
        elif self.robot == "spot":
            self.target = np.clip(self.default + self.scale * a, self.jlo, self.jhi)
        else:
            self.target = self.default + self.scale * a
        if self.robot in ("h1", "spot"):
            self.mt = self.target
        self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi

    def ctrl(self, d):
        q, qd = d.qpos[self.qa], d.qvel[self.va]
        tau = self.kp * (self.target - q) - self.kd * qd
        if self.dpg is not None:
            tau = tau - (self.dpg - self.dplant) * qd
        tau = np.clip(tau, self.flim[:, 0], self.flim[:, 1])
        u = np.where(self.servo, q + (tau + self.pkv * qd) / np.where(self.servo, self.pkp, 1.0), tau)
        return np.clip(u, self.lo, self.hi)

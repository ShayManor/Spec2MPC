"""LaMPilot-Bench (Ma et al., arXiv 2312.04372) as a BenchEnv: the benchmark's highway-env car is the plant, a
MuJoCo kart replica runs the MPC, and LaMPilot's own evaluator scores the episode.

The plant runs in LaMPilot's venv (envs/lampilot/worker.py, JSON lines over a pipe). Perception is ground truth in
the highway-source convention of spec2mpc/tasks/sources/highway.py: origin at the ego start, y flipped, scale 1 for
the kart, and the time stretch k (kart seconds per plant second) of _drive.stretch, here taken from the lane speed
limit and rounded so one plant step (0.1 s) is a whole number of kart control periods. Plant speeds are k times kart
speeds; distances are equal.

Controls: the MPC drives a shadow kart (the MPC's own floor model) for one plant step. The plant then gets the
acceleration and steering that reproduce the shadow's end speed (times k) and its yaw change on highway-env's
kinematic bicycle, and the shadow is reset to the plant state. Other cars are boxes inflated by the size difference
between LaMPilot's car (5 x 2 m) and the kart, so the kart's clearance is the car's.
"""
from __future__ import annotations

import base64
import io
import json
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from spec2mpc.bench.client import BenchObs
from spec2mpc.core import Entity, RobotSpec, Scene

BENCH = "lampilot"
LAMPILOT_DIR = Path.home() / "languagespec-ops/bench2/LaMPilot"
VENV_PY = Path.home() / "languagespec-ops/bench2/venv_lampilot/bin/python"
WORKER = Path(__file__).parent.parent.parent / "envs/lampilot/worker.py"
V_MAX_KART_MPS = 17.5  # _drive.stretch: highway speeds map to 0.6 of the kart's top speed
WHEEL_R_M = 0.14
CAR_HALF_H_M = 0.75  # _drive.OBST_HALF_H_M at scale 1


class LaMPilotWorker:
    """The plant process: LaMPilot's highway-env fork and evaluator (envs/lampilot/worker.py)."""

    def __init__(self, lampilot_dir: Path = LAMPILOT_DIR, python: Path = VENV_PY):
        self.p = subprocess.Popen([str(python), "-I", str(WORKER)], cwd=str(lampilot_dir), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def call(self, **req) -> dict:
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"LaMPilot worker exited ({self.p.poll()})")
        return json.loads(line)

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(timeout=30)


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class LaMPilotEnv:
    """One DbLv1 item (e.g. left_lc_s2_c1). robot: the kart RobotSpec with its runtime control rate."""

    def __init__(self, worker: LaMPilotWorker, iid: str, robot: RobotSpec, max_plant_s: float = 120.0):
        from spec2mpc.mpc.sampling.solver import with_floor

        self.worker, self.name, self.robot = worker, iid, robot
        self.control_dt_s = 1.0 / float(robot.runtime["control_rate_hz"])
        self.m = with_floor(robot)
        self.d = mujoco.MjData(self.m)
        self.n_phys = int(round(self.control_dt_s / self.m.opt.timestep))
        self.max_plant_s = max_plant_s
        self.info: dict = {}

    # ---- frames ----
    def _xy(self, p) -> np.ndarray:  # highway-env xy -> kart scene xy
        return np.array([p[0] - self.o[0], -(p[1] - self.o[1])])

    def _hw_xy(self, xy) -> np.ndarray:  # kart scene xy -> highway-env xy
        return np.array([xy[0] + self.o[0], self.o[1] - xy[1]])

    # ---- BenchEnv ----
    def reset(self, seed: int) -> BenchObs:
        r = self.worker.call(cmd="reset", iid=self.name)
        self.info = {k: r[k] for k in ("command", "context", "env", "eval", "speed_limit", "steering_range")}
        self.command, self.context, self.dt_p = r["command"], r["context"], float(r["dt_s"])
        self.a_max, self.steer_max = float(r["accel_range"][1]), float(r["steering_range"][1])
        k = max(1.0, r["speed_limit"] / (0.6 * V_MAX_KART_MPS))
        self.n_sub = max(1, round(k * self.dt_p / self.control_dt_s))
        self.k = self.n_sub * self.control_dt_s / self.dt_p  # kart s per plant s
        self.max_s = self.max_plant_s * self.k
        self.o = np.array(r["ego"]["xy"])
        self.L_p = float(r["ego"]["length"])
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = 0.16
        self.state, self.yaw_rate_p, self.t_s, self.sub, self.done = r, 0.0, 0.0, 0, bool(r["done"])
        self._sync()
        return self._obs()

    def _sync(self) -> None:
        # shadow kart <- plant ego (pose, forward speed / k, yaw rate / k); steer and wheel angles kept
        e = self.state["ego"]
        yaw, v = -e["heading"], e["speed"] / self.k
        self.d.qpos[0:2] = self._xy(e["xy"])
        self.d.qpos[3:7] = _yaw_quat(yaw)
        self.d.qvel[:] = 0.0
        self.d.qvel[0:2] = v * math.cos(yaw), v * math.sin(yaw)
        self.d.qvel[5] = self.yaw_rate_p / self.k
        for j in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"):
            self.d.qvel[self.m.joint(j).dofadr[0]] = v / WHEEL_R_M
        mujoco.mj_forward(self.m, self.d)
        self.yaw0 = yaw

    def _obs(self) -> BenchObs:
        return BenchObs(None, None, None, None, self.d.qpos.copy(), self.d.qvel.copy(), self.t_s)

    def step(self, ctrl: np.ndarray) -> tuple[BenchObs, bool]:
        self.d.ctrl[:] = ctrl
        for _ in range(self.n_phys):
            mujoco.mj_step(self.m, self.d)
        self.t_s += self.control_dt_s
        self.sub += 1
        if self.sub == self.n_sub:
            self.sub = 0
            self._plant_step()
        return self._obs(), self.done

    def plant_action(self) -> np.ndarray:
        # shadow window -> highway-env [accel, steering] normalised to [-1, 1]
        yaw = _quat_yaw(self.d.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        v_k = c * self.d.qvel[0] + s * self.d.qvel[1]  # forward speed, kart frame
        e = self.state["ego"]
        v_p = e["speed"]
        a = (v_k * self.k - v_p) / self.dt_p
        yaw_rate = -_wrap(yaw - self.yaw0) / self.dt_p  # highway-env heading grows clockwise in the kart frame
        sin_b = np.clip(yaw_rate * (self.L_p / 2) / max(v_p, 0.5), -0.99, 0.99)
        delta = math.atan(2 * math.tan(math.asin(sin_b)))
        return np.clip([a / self.a_max, delta / self.steer_max], -1.0, 1.0)

    def _plant_step(self) -> None:
        h0 = self.state["ego"]["heading"]
        self.last_action = self.plant_action()
        self.state = self.worker.call(cmd="step", action=self.last_action.tolist())
        self.yaw_rate_p = -_wrap(self.state["ego"]["heading"] - h0) / self.dt_p
        self.done = bool(self.state["done"]) or self.state["t_s"] >= self.max_plant_s
        self._sync()

    def result(self) -> dict:
        r = self.worker.call(cmd="result", iid=self.name)
        info = {k: r[k] for k in ("collision", "ttc_score", "speed_variance_score", "time_efficiency_score",
                                  "overall_score", "frames", "t_s")}
        info.update(k=self.k, command=self.command)
        return {"success": bool(r["success"]), "score": float(r["overall_score"]), "info": info}

    # ---- perception: ground truth in the kart frame ----
    def scene(self, image: bool = False) -> Scene:
        from spec2mpc.robots.v2 import robot_frames_as_entities
        from spec2mpc.tasks.sources import _nav as N

        kart_half = np.array([0.9, 0.55])  # kart.xml body half length and width
        ents = list(robot_frames_as_entities(self.robot, self.d.qpos))
        for v in self.state["vehicles"]:
            xy = self._xy(v["xy"])
            half = np.r_[np.array([v["length"], v["width"]]) / 2 + (np.array([self.L_p / 2, 1.0]) - kart_half),
                         CAR_HALF_H_M]
            ents.append(Entity(f"car_{v['id']}", "car", "object", N.pose7([xy[0], xy[1], CAR_HALF_H_M], -v["heading"]),
                               half, None, None))
        for name, pts in self.state["lanes"].items():
            p = np.array([self._xy(q) for q in pts])
            ents.append(N.path(name, np.c_[p, np.zeros(len(p))]))
        img = None
        if image:
            png = base64.b64decode(self.worker.call(cmd="render")["png"])
            from PIL import Image
            img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        return Scene(ents, img, self.t_s)

    def scene_note(self) -> str:
        """What LaMPilot's own LLM baselines get (get_context_info), plus the kart speed scale."""
        return (f"{self.context.strip()} Speeds in this scene are scaled for the robot: a road speed of X m/s is "
                f"{1 / self.k:.3f} * X m/s for the robot, so send every speed already divided by {self.k:.2f}. "
                f"Distances are unscaled.")

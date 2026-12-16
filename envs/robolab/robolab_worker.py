"""RoboLab worker: one Isaac Sim app serving RoboLabEnv over a local TCP socket (JSON lines).

Runs inside the Isaac Lab 2.2.0 container (see run_bench.sh); the client (orchestrator, perception, MPC) runs in the
project venv and talks to it through spec2mpc.bench.robolab.RoboLabWorkerEnv. Isaac writes its log to stdout, so
replies go over the socket. Camera frames are written to --shm-dir as .npy (write, then rename) so the client can
memory-map them without copying every step.
Commands: {"cmd": "open", "task", "seed"} | {"cmd": "reset", "seed"} | {"cmd": "step", "ctrl": [8]} |
{"cmd": "result"} | {"cmd": "bodies"} | {"cmd": "close"}.
usage: python robolab_worker.py --port 8766 --shm-dir /dev/shm/robolab --headless
"""
import argparse
import json
import os
import socket
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8766)
parser.add_argument("--shm-dir", default="/dev/shm/robolab")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402

from spec2mpc.bench.robolab import RoboLabEnv, register  # noqa: E402
from spec2mpc.core import RobotSpec  # noqa: E402

# the worker only steps the benchmark; the replica spec lives on the client
STUB = RobotSpec("arm", "panda", "", {}, [], [f"actuator{i}" for i in range(1, 9)], {}, {}, {}, {})


class Worker:
    def __init__(self, shm_dir: str):
        self.shm, self.env, self.task, self.n = shm_dir, None, None, 0
        os.makedirs(shm_dir, exist_ok=True)
        register(None)

    def _save(self, name: str, a: np.ndarray) -> str:
        path = os.path.join(self.shm, f"{name}_{self.n % 4}.npy")  # 4 slots: the client maps the newest ones
        tmp = path + ".tmp.npy"
        np.save(tmp, a)
        os.replace(tmp, path)
        return path

    def _obs(self, o, done: bool = False) -> dict:
        self.n += 1
        r = {"qpos": o.qpos.tolist(), "qvel": o.qvel.tolist(), "t_s": o.t_s, "done": done,
             "rgb": self._save("rgb", o.rgb), "state": self.env.state()}
        if o.depth is not None:
            r.update(depth=self._save("depth", o.depth), K=np.asarray(o.K).tolist(),
                     cam_pose=np.asarray(o.cam_pose).tolist())
        return r

    def open(self, task: str, seed: int = 0) -> dict:
        from robolab.core.environments.factory import get_envs

        if self.env is not None:
            self.env.close()
            self.env = None
        name = get_envs(task=task)[0]
        self.env, self.task = RoboLabEnv(name, STUB, device=args.device or "cuda:0", seed=seed), task
        return {"name": name, "instruction": self.env.instruction, "control_dt_s": self.env.control_dt_s,
                "max_s": self.env.max_s}

    def reset(self, seed: int) -> dict:
        return self._obs(self.env.reset(seed))

    def step(self, ctrl: list) -> dict:
        o, done = self.env.step(np.asarray(ctrl, dtype=np.float64))
        return self._obs(o, done)

    def result(self) -> dict:
        return self.env.result()

    def bodies(self) -> dict:
        # robot body world positions (diagnostics: gripper TCP offset against the replica hand)
        robot = self.env.env.scene["robot"]
        pos = robot.data.body_pos_w[0] - self.env.env.scene.env_origins[0]
        return {"names": list(robot.data.body_names), "pos": pos.detach().cpu().numpy().tolist(),
                "quat": robot.data.body_quat_w[0].detach().cpu().numpy().tolist(),
                "root_pos": (robot.data.root_pos_w[0] - self.env.env.scene.env_origins[0]).cpu().numpy().tolist(),
                "root_quat": robot.data.root_quat_w[0].cpu().numpy().tolist(),
                "joint_names": list(robot.data.joint_names), "joint_pos": robot.data.joint_pos[0].cpu().numpy().tolist()}


def _plain(x):
    # tensors and numpy scalars in RoboLab results
    return x.item() if hasattr(x, "item") and getattr(x, "ndim", 0) == 0 else np.asarray(x.cpu() if hasattr(x, "cpu") else x).tolist()


def serve(w: Worker, port: int) -> None:
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    print(f"WORKER_READY {port}", flush=True)
    while True:
        conn, _ = srv.accept()
        f = conn.makefile("rw")
        for line in f:
            req = json.loads(line)
            cmd = req.pop("cmd")
            if cmd == "close":
                f.write(json.dumps({"ok": True}) + "\n")
                f.flush()
                return
            try:
                rep = getattr(w, cmd)(**req)
            except Exception as e:  # noqa: BLE001  report to the client, keep serving
                traceback.print_exc()
                rep = {"error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(rep, default=_plain) + "\n")
            f.flush()
        conn.close()


try:
    serve(Worker(args.shm_dir), args.port)
    rc = 0
except Exception:
    traceback.print_exc()
    rc = 1
sys.stdout.flush()
os._exit(rc)  # app.close() can hang or mask the exit code

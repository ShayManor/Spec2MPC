"""VLAExecutor: the fine-tuned pi0.5 as an Executor that returns action chunks (Baseline A).

act() returns a VLAChunks source; SimEnv.run_actions (through the orchestrator) and benchmark adapters call
next_chunk(scene, qpos) whenever the previous chunk is spent. Each call runs one policy inference on the scene's
camera image, the normalized padded qpos, and the prompt, and returns HORIZON actions, each held hold_steps(robot)
control steps: [HORIZON * hold, nu]. The orchestrator's feedback string is not used (the VLA takes the command only).
"""
from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from spec2mpc.core import ExecutorError, RobotSpec, Scene
from spec2mpc.baselines.vla_v2.dataset import (IMG_PX, denormalize_actions, embodiment, hold_steps,
                                               normalize_state, prompt_text)


class Policy(Protocol):
    def infer(self, obs: dict) -> dict: ...  # {"actions": [H, ACTION_DIM]}


class VLAChunks:
    def __init__(self, policy: Policy, stats: dict, robot: RobotSpec, command: str):
        self.policy, self.stats = policy, stats
        self.emb, self.hold = embodiment(robot), hold_steps(robot)
        self.prompt = prompt_text(command, robot)

    def next_chunk(self, scene: Scene, qpos: np.ndarray) -> np.ndarray:
        img = scene.image if scene.image is not None else np.zeros((IMG_PX, IMG_PX, 3), np.uint8)
        obs = {"observation/image": np.asarray(img, np.uint8),
               "observation/state": normalize_state(self.stats, self.emb, qpos),
               "prompt": self.prompt}
        a = np.asarray(self.policy.infer(obs)["actions"], np.float64)  # [H, ACTION_DIM]
        return np.repeat(denormalize_actions(self.stats, self.emb, a), self.hold, axis=0)  # [H * hold, nu]


class VLAExecutor:
    name = "vla"

    def __init__(self, policy: Policy, stats: dict):
        self.policy, self.stats = policy, stats

    def act(self, command: str, robot: RobotSpec, scene: Scene, feedback: str | None) -> VLAChunks:
        if embodiment(robot) not in self.stats:
            raise ExecutorError("unknown_embodiment", embodiment(robot))
        return VLAChunks(self.policy, self.stats, robot, command)


def _npz(d: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in d.items()})
    return buf.getvalue()


class RemotePolicy:
    """Policy served by `modal_train serve` (POST /infer, npz in and out), so the sim needs no openpi venv."""

    def __init__(self, url: str, timeout_s: float = 60.0):
        self.url, self.timeout_s = url.rstrip("/"), timeout_s

    def infer(self, obs: dict) -> dict:
        req = urllib.request.Request(self.url + "/infer", _npz(obs), {"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            z = np.load(io.BytesIO(r.read()))
            return {k: z[k] for k in z.files}


def load_policy(checkpoint_dir: str | Path, *, steps: int = 0) -> Any:
    # openpi policy of the training config in modal_train.py (needs the openpi venv)
    from openpi.policies import policy_config
    from spec2mpc.baselines.vla_v2 import modal_train
    return policy_config.create_trained_policy(modal_train.train_config(steps or 1), str(checkpoint_dir))


def load_executor(checkpoint_dir: str | Path, norm_path: str | Path) -> VLAExecutor:
    return VLAExecutor(load_policy(checkpoint_dir), json.loads(Path(norm_path).read_text()))

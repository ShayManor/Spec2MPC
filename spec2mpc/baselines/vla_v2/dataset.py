"""Multi-embodiment data layout for the pi0.5 VLA baseline: per-robot normalization, padding to the model's action
and state width, the prompt, and the LeRobot dataset openpi trains on.

Every robot (embodiment = "<family>/<name>") keeps its own action width (its actuators) and state width (its qpos).
Actions and states are z-scored with that robot's statistics, then zero-padded to ACTION_DIM / STATE_DIM, so one
model serves all robots and pad -> unpad is the identity. The VLA acts at VLA_HZ: each predicted action is held for
hold_steps(robot) control steps. No openpi import here (the openpi config is in modal_train.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from spec2mpc.core import RobotSpec

ACTION_DIM = 32  # pi0.5 action width
STATE_DIM = 32
HORIZON = 10  # actions per chunk
VLA_HZ = 20.0  # policy rate; demos are recorded at this rate
IMG_PX = 224
STD_FLOOR = 1e-3
# agent card reviews (*.json / *.jsonl records {"task_id", "verdict": "approve" | ...} or {"task_id", "approved": bool});
# only approved cards reach the training set
REVIEWS_DIR = Path(os.environ.get("VLA_REVIEWS", Path(__file__).resolve().parents[3] / "data" / "v2" / "reviews"))


def embodiment(robot: RobotSpec) -> str:
    return f"{robot.family}/{robot.name}"


def hold_steps(robot: RobotSpec) -> int:
    # control steps per VLA action (control rates are 20 to 200 Hz)
    rate = float(robot.runtime.get("control_rate_hz", VLA_HZ))
    return max(1, round(rate / VLA_HZ))


def prompt_text(command: str, robot: RobotSpec) -> str:
    # the embodiment is named in the prompt so one model can tell the robots apart
    return f"{robot.family} {robot.name}: {command}"


def pad(x: np.ndarray, n: int) -> np.ndarray:
    # [..., d] -> [..., n], zeros after d
    x = np.asarray(x, np.float32)
    if x.shape[-1] > n:
        raise ValueError(f"width {x.shape[-1]} exceeds {n}")
    out = np.zeros(x.shape[:-1] + (n,), np.float32)
    out[..., :x.shape[-1]] = x
    return out


def unpad(x: np.ndarray, d: int) -> np.ndarray:
    return np.asarray(x)[..., :d]


def fit_stats(states: np.ndarray, actions: np.ndarray) -> dict:
    # states [N, nq], actions [N, nu] of one embodiment -> JSON-able stats
    s, a = np.asarray(states, np.float64), np.asarray(actions, np.float64)
    return {"nq": int(s.shape[-1]), "nu": int(a.shape[-1]),
            "state_mean": s.mean(0).tolist(), "state_std": np.maximum(s.std(0), STD_FLOOR).tolist(),
            "act_mean": a.mean(0).tolist(), "act_std": np.maximum(a.std(0), STD_FLOOR).tolist()}


def normalize_state(stats: dict, emb: str, q: np.ndarray) -> np.ndarray:
    # q [..., nq] -> [..., STATE_DIM]
    st = stats[emb]
    return pad((np.asarray(q) - np.asarray(st["state_mean"])) / np.asarray(st["state_std"]), STATE_DIM)


def normalize_actions(stats: dict, emb: str, a: np.ndarray) -> np.ndarray:
    # a [..., nu] -> [..., ACTION_DIM]
    st = stats[emb]
    return pad((np.asarray(a) - np.asarray(st["act_mean"])) / np.asarray(st["act_std"]), ACTION_DIM)


def denormalize_actions(stats: dict, emb: str, a: np.ndarray) -> np.ndarray:
    # a [..., ACTION_DIM] -> [..., nu]
    st = stats[emb]
    return unpad(a, st["nu"]) * np.asarray(st["act_std"]) + np.asarray(st["act_mean"])


# ---- recorded episodes (record.py output) ----

def approved_ids(reviews_dir: str | Path = REVIEWS_DIR) -> set[str]:
    # task ids whose latest review (files in name order, records in file order) approves the card
    verdict: dict[str, bool] = {}
    for p in sorted(Path(reviews_dir).rglob("*.json*")):
        txt = p.read_text()
        recs = [json.loads(l) for l in txt.splitlines() if l.strip()] if p.suffix == ".jsonl" else json.loads(txt)
        for r in recs if isinstance(recs, list) else [recs]:
            if "task_id" in r:
                ok = r.get("approved", str(r.get("verdict", "")).lower() in ("approve", "approved"))
                verdict[r["task_id"]] = ok is True
    return {t for t, ok in verdict.items() if ok}


def episodes(demo_dir: str | Path, ids: set[str] | None = None) -> list[tuple[dict, Path]]:
    # kept episodes (of cards in ids, if given): (meta, npz path)
    out = []
    for p in sorted((Path(demo_dir) / "episodes").glob("*.json")):
        m = json.loads(p.read_text())
        if m.get("kept") and (ids is None or m["task_id"] in ids):
            out.append((m, p.with_suffix(".npz")))
    return out


def compute_stats(demo_dir: str | Path, ids: set[str] | None = None) -> dict:
    # per-embodiment stats over every kept episode (of cards in ids) -> {emb: fit_stats}; written to <demo_dir>/norm.json
    by: dict[str, tuple[list, list]] = {}
    for m, npz in episodes(demo_dir, ids):
        z = np.load(npz)
        s, a = by.setdefault(m["embodiment"], ([], []))
        s.append(z["state"])
        a.append(z["actions"])
    stats = {e: fit_stats(np.concatenate(s), np.concatenate(a)) for e, (s, a) in sorted(by.items())}
    (Path(demo_dir) / "norm.json").write_text(json.dumps(stats, indent=1))
    return stats


def counts(demo_dir: str | Path) -> dict:
    # {family: {"cards", "episodes", "frames"}} over kept episodes
    c: dict[str, dict] = {}
    cards: dict[str, set] = {}
    for m, _ in episodes(demo_dir):
        f = c.setdefault(m["family"], {"cards": 0, "episodes": 0, "frames": 0})
        f["episodes"] += 1
        f["frames"] += int(m["n_frames"])
        cards.setdefault(m["family"], set()).add(m["task_id"])
    for f, ids in cards.items():
        c[f]["cards"] = len(ids)
    return c


def build_lerobot(demo_dir: str | Path, repo_id: str, stats: dict | None = None,
                  reviews_dir: str | Path = REVIEWS_DIR) -> Path:
    """Write the LeRobot dataset openpi reads (under HF_LEROBOT_HOME/repo_id; needs lerobot, i.e. the openpi venv).
    Only cards an agent review approved (reviews_dir) are written; there is no bypass. Frames: image
    [IMG_PX, IMG_PX, 3] uint8, state [STATE_DIM], actions [ACTION_DIM] (normalized, padded), task = the prompt."""
    ids = approved_ids(reviews_dir)
    eps = episodes(demo_dir, ids)
    if not eps:
        raise ValueError(f"no approved episodes in {demo_dir} ({len(ids)} approved cards in {reviews_dir})")
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    stats = stats or compute_stats(demo_dir, ids)
    ds = LeRobotDataset.create(repo_id=repo_id, robot_type="multi", fps=int(VLA_HZ), features={
        "image": {"dtype": "image", "shape": (IMG_PX, IMG_PX, 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (STATE_DIM,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (ACTION_DIM,), "names": ["actions"]}},
        image_writer_threads=8, image_writer_processes=4)
    for m, npz in eps:
        z = np.load(npz)
        s = normalize_state(stats, m["embodiment"], z["state"])
        a = normalize_actions(stats, m["embodiment"], z["actions"])
        for k in range(len(a)):
            ds.add_frame({"image": z["images"][k], "state": s[k], "actions": a[k], "task": m["prompt"]})
        ds.save_episode()
    return Path(ds.root)

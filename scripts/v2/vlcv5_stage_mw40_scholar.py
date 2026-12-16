"""Stage Meta-World MT40 (STRICTLY non-MT10 40 tasks x 15 seeds = 600 tasks) on Scholar venv_mw.

Zero-leakage invariant: asserts task_name not in MT10_TASKS for every single task!
Matches metaworld_env.py's exact Sawyer RobotSpec and public Scene(obj, goal, table[, fixture]).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

L = Path("/scratch/scholar/manors/languagespec")
sys.path.insert(0, str(L / "vlc_v5/scripts"))
sys.path.insert(0, str(L / "code_repo_head"))
sys.path.insert(0, str(L / "benchmarks/metaworld"))

import metaworld  # noqa: E402
import numpy as np  # noqa: E402
from metaworld_env import sawyer_robot_spec  # noqa: E402
from spec2mpc.core import Entity, Scene, to_jsonable  # noqa: E402
from spec2mpc.tasks.sources.metaworld import TASKS as MW_TASKS  # noqa: E402
from vlcv5_holdout import MT10_TASKS  # noqa: E402

OUT_DIR = L / "vlc_v5/rft_mw"
N_SEEDS = 15  # 40 non-MT10 tasks x 15 seeds = 600 manipulation tasks


def obj_label_for(task_name: str) -> str:
    if "button" in task_name:
        return "button"
    if "door" in task_name:
        return "door handle"
    if "drawer" in task_name:
        return "drawer handle"
    if "window" in task_name:
        return "window handle"
    if "faucet" in task_name:
        return "faucet handle"
    if "dial" in task_name:
        return "dial"
    if "lever" in task_name:
        return "lever handle"
    if "handle" in task_name:
        return "handle"
    if "coffee" in task_name:
        return "coffee mug"
    if "plate" in task_name:
        return "plate"
    if "hammer" in task_name:
        return "hammer"
    if "stick" in task_name:
        return "stick"
    if "peg" in task_name:
        return "peg"
    if "soccer" in task_name or "basketball" in task_name:
        return "ball"
    if "box" in task_name:
        return "box lid"
    if "assembly" in task_name or "disassemble" in task_name:
        return "ring nut"
    return "object"


def build_mw40_scene(env, obs: np.ndarray, task_name: str) -> Scene:
    obj_pos = np.asarray(obs[4:7], dtype=np.float64).copy()
    q = np.asarray(obs[7:11], dtype=np.float64)
    n = float(np.linalg.norm(q))
    obj_quat = (q / n) if n > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    goal_pos = np.asarray(obs[36:39], dtype=np.float64).copy()

    ents = [
        Entity(
            id="obj",
            kind="object",
            label=obj_label_for(task_name),
            pose=np.concatenate([obj_pos, obj_quat]),
            extent=np.array([0.025, 0.025, 0.025], dtype=np.float64),
            points=None,
            parent=None,
        ),
        Entity(
            id="goal",
            kind="region",
            label="target goal",
            pose=np.concatenate([goal_pos, np.array([1.0, 0.0, 0.0, 0.0])]),
            extent=np.array([0.03, 0.03, 0.03], dtype=np.float64),
            points=None,
            parent=None,
        ),
        Entity(
            id="table",
            kind="fixture",
            label="tabletop",
            pose=np.array([0.0, 0.6, -0.025, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            extent=np.array([0.6, 0.5, 0.025], dtype=np.float64),
            points=None,
            parent=None,
        ),
    ]
    return Scene(t_s=0.0, entities=ents, image=None)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mt50 = metaworld.MT50(seed=42)
    mt40_names = sorted(set(mt50.train_classes.keys()) - set(MT10_TASKS))
    assert len(mt40_names) == 40, f"Expected 40 non-MT10 tasks, got {len(mt40_names)}"
    assert not (set(mt40_names) & set(MT10_TASKS)), "MT10 leakage detected!"

    robot = sawyer_robot_spec()
    robot_j = to_jsonable(robot)
    prompts = []

    for task_name in mt40_names:
        assert task_name not in MT10_TASKS
        cmd = MW_TASKS[task_name][4] if task_name in MW_TASKS else f"Complete the {task_name.replace('-v3', '').replace('-', ' ')} task."
        task_list = [t for t in mt50.train_tasks if t.env_name == task_name]
        env = mt50.train_classes[task_name]()
        for seed_idx in range(min(N_SEEDS, len(task_list))):
            env.set_task(task_list[seed_idx])
            obs, _ = env.reset(seed=seed_idx)
            obs = np.asarray(obs, dtype=np.float64)
            scene = build_mw40_scene(env, obs, task_name)
            tid = f"metaworld/{task_name}/s{seed_idx}"
            prompts.append({
                "task_id": tid,
                "stem": f"metaworld__{task_name}__s{seed_idx}",
                "domain": "metaworld",
                "family": "arm",
                "source": "metaworld",
                "mw_env_name": task_name,
                "seed_idx": int(seed_idx),
                "command": cmd,
                "robot": robot_j,
                "scene": to_jsonable(scene),
                "init_tcp": [round(float(x), 4) for x in env.tcp_center],
                "init_obj": [round(float(x), 4) for x in obs[4:7]],
                "init_goal": [round(float(x), 4) for x in obs[36:39]],
            })
        env.close()

    (OUT_DIR / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prompts))
    print(f"[stage_mw40] wrote {len(prompts)} prompts across {len(mt40_names)} non-MT10 tasks to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

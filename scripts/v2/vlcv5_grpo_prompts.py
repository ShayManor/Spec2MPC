"""Build the 100% leak-free, 4-domain Multi-Domain Physics-GRPO prompt pool for VLC-v5.

Domains (all strictly train-only, zero holdout leakage):
  1. barn       : 205 clean BARN worlds x 3 styles (default/fast/careful), floor_m=0.04.
                  Excludes eval50, dev10_json, dev10_auditor, and 26 extra heldout/val BARN worlds.
  2. commonroad : Disjoint non-eval CommonRoad XML scenarios (T51c dynamic traffic, multiple styles/seeds)
                  + clean disjoint generated/scenarionet kart train cards (0 highway, 0 tracks 600s, 0 eval32/heldout).
  3. metaworld  : All 40 strictly non-MT10 MT40 tasks (metaworld==3.0.0, Sawyer 4-DOF OSC) x 3 train seeds.
                  0 overlap with any of the 10 MT10 evaluation tasks.
  4. robolab    : Balanced RoboLab train cards across arm/quadruped/mobile_base/humanoid (80 each = 320),
                  0 Spot / 0 UR5e / 0 Omni, 0 heldout/val/compose/C4/eval2/eval3 cards or seed-siblings,
                  0 NO_MJX robots (stretch/sawyer), 0 barn/commonroad/highway/metaworld overlap.

Modes (so MJX and Meta-World mujoco==3.3.7 run in their own clean Python envs without conflict):
  --mode mjx        : builds barn + commonroad + robolab prompts -> <out_dir>/prompts_mjx.jsonl
  --mode metaworld  : builds metaworld MT40 prompts              -> <out_dir>/prompts_mw.jsonl
  --mode merge      : merges, runs full HoldoutGuard verification, writes <out_dir>/prompts.jsonl
                      and <out_dir>/grpo_prompt_pool_manifest.json
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from vlcv5_holdout import (  # noqa: E402
    BARN_CLEAN_WORLDS,
    BARN_FORBIDDEN_WORLDS,
    CR_FORBIDDEN_BENCHES,
    MT10_TASKS,
    UNSEEN_ROBOTS,
    HoldoutGuard,
    barn_world_of,
    card_stem,
    cr_bench_of,
    norm_tid,
)

# Robots MJX cannot compile cleanly (per scripts/v2/sft_gate.py)
NO_MJX_ROBOTS = frozenset({"stretch", "sawyer"})
SKIP_ROBOLAB_SOURCES = frozenset({"robocasa", "metaworld", "robosuite", "barn", "commonroad", "highway", "tracks"})
ROBOLAB_FAMILIES = ("arm", "quadruped", "mobile_base", "humanoid")

# Exact union of all 32 eval scenarios in overnight/cards_commonroad/*.json + vlcv5_holdout.CR_FORBIDDEN_BENCHES (39 total)
CR_EVAL32_EXTRA = frozenset({
    "OSC_PedestrianCollision-1_1_T-1",
    "USA_Lanker-1_3_T-1",
    "USA_US101-5_1_T-1",
    "ZAM-Ramp-1_1-T-1",
    "ZAM_Tjunction-1_97_T-1",
    "ZAM_Urban-3_3_Repair",
})
CR_ALL_FORBIDDEN_BENCHES = frozenset(CR_FORBIDDEN_BENCHES | CR_EVAL32_EXTRA)


def check_row_zero_leakage(guard: HoldoutGuard, row: dict[str, Any]) -> str | None:
    """Strict zero-leakage check with full 39-map CR blocklist and exact-token MT10 check."""
    tid = norm_tid(row.get("task_id", ""))
    # Exact CR bench check against full 39-map union
    cb = row.get("cr_bench") or cr_bench_of(tid)
    if cb is not None and (cb in CR_ALL_FORBIDDEN_BENCHES or cb in guard.forb_cr_benches):
        return f"cr_forbidden_bench:{cb}"
    # Exact MT10 check (avoid substring false-positive of 'push-v3' on 'coffee-push-v3'/'stick-push-v3')
    if row.get("domain") == "metaworld" or row.get("source") == "metaworld" or "metaworld" in tid.lower():
        env_name = str(row.get("mw_env_name") or "").lower()
        parts = [p.lower() for p in tid.split("/")]
        if env_name in MT10_TASKS:
            return f"mt10_forbidden_env:{env_name}"
        for p in parts:
            if p in MT10_TASKS:
                return f"mt10_forbidden_task:{p}"
        # Still run HoldoutGuard robot/id checks by temporarily clearing source/tid metaworld substring check
        v = guard.violation(row)
        if v is not None and not v.startswith("mt10_forbidden_task:"):
            return v
        return None
    return guard.violation(row)

# Public generic object labels for all 40 non-MT10 MT40 tasks (zero rubric thresholds)
MT40_OBJ_LABELS: dict[str, str] = {
    "assembly-v3": "ring wrench",
    "basketball-v3": "basketball",
    "bin-picking-v3": "cube",
    "box-close-v3": "box lid",
    "button-press-topdown-wall-v3": "red button",
    "button-press-v3": "red button",
    "button-press-wall-v3": "red button",
    "coffee-button-v3": "coffee button",
    "coffee-pull-v3": "coffee mug",
    "coffee-push-v3": "coffee mug",
    "dial-turn-v3": "dial",
    "disassemble-v3": "ring nut",
    "door-close-v3": "door handle",
    "door-lock-v3": "door lock",
    "door-unlock-v3": "door lock",
    "faucet-close-v3": "faucet handle",
    "faucet-open-v3": "faucet handle",
    "hammer-v3": "hammer",
    "hand-insert-v3": "block",
    "handle-press-side-v3": "press handle",
    "handle-press-v3": "press handle",
    "handle-pull-side-v3": "pull handle",
    "handle-pull-v3": "pull handle",
    "lever-pull-v3": "lever",
    "peg-unplug-side-v3": "peg",
    "pick-out-of-hole-v3": "puck",
    "pick-place-wall-v3": "red puck",
    "plate-slide-back-side-v3": "plate",
    "plate-slide-back-v3": "plate",
    "plate-slide-side-v3": "plate",
    "plate-slide-v3": "plate",
    "push-back-v3": "red puck",
    "push-wall-v3": "red puck",
    "reach-wall-v3": "red puck",
    "shelf-place-v3": "red puck",
    "soccer-v3": "soccer ball",
    "stick-pull-v3": "stick",
    "stick-push-v3": "stick",
    "sweep-into-v3": "puck",
    "sweep-v3": "puck",
}

MT40_COMMANDS: dict[str, str] = {
    "assembly-v3": "Put the ring onto the peg.",
    "basketball-v3": "Dunk the ball into the basket.",
    "bin-picking-v3": "Move the cube from one bin to the other bin.",
    "box-close-v3": "Put the lid on the box.",
    "button-press-topdown-wall-v3": "Press the button from the top, past the wall.",
    "button-press-v3": "Press the button.",
    "button-press-wall-v3": "Press the button behind the wall.",
    "coffee-button-v3": "Push the button on the coffee machine.",
    "coffee-pull-v3": "Pull the mug out from the coffee machine.",
    "coffee-push-v3": "Push the mug under the coffee machine.",
    "dial-turn-v3": "Rotate the dial.",
    "disassemble-v3": "Pick the nut off the peg.",
    "door-close-v3": "Close the door.",
    "door-lock-v3": "Lock the door by turning the lock down.",
    "door-unlock-v3": "Unlock the door by turning the lock.",
    "faucet-close-v3": "Turn the faucet handle to close it.",
    "faucet-open-v3": "Turn the faucet handle to open it.",
    "hammer-v3": "Hammer the nail into the wall.",
    "hand-insert-v3": "Insert the object into the hole.",
    "handle-press-side-v3": "Press the handle down from the side.",
    "handle-press-v3": "Press the handle down.",
    "handle-pull-side-v3": "Pull the handle up from the side.",
    "handle-pull-v3": "Pull the handle up.",
    "lever-pull-v3": "Pull the lever up.",
    "peg-unplug-side-v3": "Unplug the peg from the side.",
    "pick-out-of-hole-v3": "Pick the object out of the hole.",
    "pick-place-wall-v3": "Pick up the puck and place it at the goal past the wall.",
    "plate-slide-back-side-v3": "Slide the plate back into the cabinet from the side.",
    "plate-slide-back-v3": "Slide the plate back into the cabinet.",
    "plate-slide-side-v3": "Slide the plate into the cabinet from the side.",
    "plate-slide-v3": "Slide the plate into the cabinet.",
    "push-back-v3": "Push the puck back to the goal.",
    "push-wall-v3": "Push the puck to the goal past the wall.",
    "reach-wall-v3": "Reach the goal position past the wall.",
    "shelf-place-v3": "Pick up the puck and place it on the shelf.",
    "soccer-v3": "Kick the ball into the goal.",
    "stick-pull-v3": "Grasp the stick and pull the box with it.",
    "stick-push-v3": "Grasp the stick and push the box with it.",
    "sweep-into-v3": "Sweep the puck into the hole.",
    "sweep-v3": "Sweep the puck off the table.",
}

CANDIDATE_FIXTURE_BODIES: tuple[tuple[str, str], ...] = (
    ("wall", "wall barrier"),
    ("door", "door panel"),
    ("drawer", "drawer cabinet"),
    ("buttonbox", "button box"),
    ("box", "target box"),
    ("window", "window frame"),
    ("shelf", "shelf"),
    ("coffee_machine", "coffee machine"),
    ("faucetBase", "faucet base"),
    ("bin_A", "source bin"),
    ("bin_B", "target bin"),
    ("puck_goal", "goal frame"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scene_sha(scene_json: dict) -> str:
    return hashlib.sha1(json.dumps(scene_json, sort_keys=True).encode()).hexdigest()[:12]


def _remap_robot(robot, repo_root: Path):
    p = robot.mjcf_path
    men = os.environ.get("MENAGERIE_PATH")
    if men and "/mujoco_menagerie/" in p:
        p = str(Path(men) / p.split("/mujoco_menagerie/", 1)[1])
    elif "/spec2mpc/robots/v2/models/" in p:
        p = str(repo_root / "spec2mpc" / "robots" / "v2" / "models" / p.split("/spec2mpc/robots/v2/models/", 1)[1])
    return dataclasses.replace(robot, mjcf_path=p)


def _initial_scene(pub, seed: int = 0):
    from types import SimpleNamespace
    from spec2mpc.mpc.sampling.env import make_env

    env = make_env(pub)
    env.mpc = SimpleNamespace(dt=0.02)
    return env.reset(pub, seed)


def build_barn_prompts(out_dir: Path, guard: HoldoutGuard, repo_root: Path, floor_m: float = 0.04) -> list[dict]:
    from spec2mpc.core import to_jsonable
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import barn as barn_src

    assert barn_src.available(), f"BARN assets missing under {barn_src.ROOT}"
    cards_dir = out_dir / "cards_barn"
    cards_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    styles = ("default", "fast", "careful")
    for i in BARN_CLEAN_WORLDS:
        assert i not in guard.forb_barn_worlds, f"Forbidden BARN world {i}"
        ot_s = float(barn_src.optimal_time_s(i))
        for si, style in enumerate(styles):
            sseed = 50000 + i * 10 + si
            rng = np.random.default_rng(sseed)
            rb = N.robot(barn_src.FAMILY, barn_src.MEMBER, sseed)
            rb = _remap_robot(rb, repo_root)
            rb = dataclasses.replace(rb, floors={**rb.floors, "min_clearance_m": floor_m})
            preds, graded = barn_src._test(i, style)
            cmd = barn_src.STYLES[style][int(rng.integers(0, len(barn_src.STYLES[style])))]
            card = N.card("barn", f"world_{i}", sseed, rb, cmd, "go_to", preds, graded, barn_src.TIME_LIMIT_S)
            pub = card.public
            scene = _initial_scene(pub, 0)

            stem = f"barn__world_{i}__{style}__{sseed}"
            card_path = cards_dir / f"{stem}.json"
            card_path.write_text(json.dumps(to_jsonable(card)))

            scene_j = to_jsonable(scene)
            row = {
                "task_id": pub.task_id,
                "domain": "barn",
                "subdomain": f"barn_{style}",
                "stem": stem,
                "card_path": str(card_path),
                "family": pub.family,
                "source": "barn",
                "goal": pub.goal,
                "barn_world": int(i),
                "barn_style": style,
                "barn_ot_s": round(ot_s, 4),
                "floor_m": floor_m,
                "command": pub.command,
                "robot": to_jsonable(pub.robot),
                "scene": scene_j,
                "seed": 0,
                "scene_sha": _scene_sha(scene_j),
            }
            v = guard.violation(row)
            assert v is None, f"BARN holdout violation: {v}"
            rows.append(row)
    print(f"[prompts] barn: {len(rows)} prompts across {len(BARN_CLEAN_WORLDS)} clean worlds", flush=True)
    return rows


def build_commonroad_prompts(
    out_dir: Path,
    guard: HoldoutGuard,
    cards_train_dir: Path,
    repo_root: Path,
    n_gen_kart: int = 56,
    seed: int = 42,
) -> list[dict]:
    from spec2mpc.core import from_jsonable, to_jsonable
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import commonroad as cr_src

    assert cr_src.available(), f"CommonRoad assets missing under {cr_src.ROOT}"
    cards_dir = out_dir / "cards_commonroad"
    cards_dir.mkdir(parents=True, exist_ok=True)

    # Part A: strictly disjoint non-degenerate CommonRoad dynamic-traffic XMLs
    ok, _ = cr_src.tasks()
    disjoint_cr = []
    for k, pr in sorted(ok.items()):
        bench = k.split(":")[0]
        if bench in guard.forb_cr_benches or bench in CR_ALL_FORBIDDEN_BENCHES:
            continue
        if k in cr_src.START_OVERLAP:
            continue
        if cr_src.degenerate(pr):
            continue
        disjoint_cr.append((k, pr))

    rows: list[dict] = []
    for ki, (task_key, pr) in enumerate(disjoint_cr):
        bench = task_key.split(":")[0]
        for vi in range(6):  # 3 styles x 2 deterministic kart physics seeds
            style_cmd = cr_src.STYLES[vi % len(cr_src.STYLES)]
            sseed = 60000 + ki * 100 + vi
            rb = N.robot(cr_src.FAMILY, cr_src.MEMBER, sseed)
            rb = _remap_robot(rb, repo_root)
            preds, graded, horizon = cr_src._test(pr)
            card = N.card("commonroad", task_key, sseed, rb, style_cmd, "drive_to", preds, graded, horizon)
            pub = card.public
            scene = _initial_scene(pub, 0)

            stem = f"commonroad__{task_key.replace(':', '_')}__{sseed}"
            card_path = cards_dir / f"{stem}.json"
            card_path.write_text(json.dumps(to_jsonable(card)))

            scene_j = to_jsonable(scene)
            row = {
                "task_id": pub.task_id,
                "domain": "commonroad",
                "subdomain": "commonroad_xml",
                "stem": stem,
                "card_path": str(card_path),
                "family": pub.family,
                "source": "commonroad",
                "cr_bench": bench,
                "goal": pub.goal,
                "horizon_s": float(horizon),
                "command": pub.command,
                "robot": to_jsonable(pub.robot),
                "scene": scene_j,
                "seed": 0,
                "scene_sha": _scene_sha(scene_j),
            }
            v = guard.violation(row)
            assert v is None, f"CR holdout violation: {v}"
            rows.append(row)

    # Part B: clean disjoint generated kart road/course cards (no highway, no tracks 600s, no eval/heldout)
    by_goal: dict[str, list[Path]] = collections.defaultdict(list)
    for f in sorted(cards_train_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        pub_d = d["public"]
        if pub_d["family"] != "kart":
            continue
        src = d.get("source", "")
        if src != "generated":
            continue
        if float(d["test"]["horizon_s"]) > 130.0:
            continue
        row_chk = {
            "task_id": pub_d["task_id"],
            "robot": pub_d["robot"],
            "command": pub_d["command"],
            "source": src,
        }
        if guard.violation(row_chk) is not None:
            continue
        by_goal[pub_d.get("goal") or "drive"].append(f)

    rng = random.Random(seed)
    for g in by_goal:
        rng.shuffle(by_goal[g])
    picked: list[Path] = []
    goals = sorted(by_goal)
    while goals and len(picked) < n_gen_kart:
        for g in list(goals):
            if len(picked) >= n_gen_kart:
                break
            if not by_goal[g]:
                goals.remove(g)
                continue
            picked.append(by_goal[g].pop())

    n_gen_ok = 0
    for f in picked:
        d = json.loads(f.read_text())
        pub = from_jsonable(d["public"])
        pub = dataclasses.replace(pub, robot=_remap_robot(pub.robot, repo_root))
        try:
            scene = _initial_scene(pub, 0)
        except Exception as e:
            print(f"[prompts] skip kart {pub.task_id}: {e}", flush=True)
            continue
        scene_j = to_jsonable(scene)
        row = {
            "task_id": pub.task_id,
            "domain": "commonroad",
            "subdomain": "kart_gen",
            "stem": f.stem,
            "card_path": str(f),
            "family": pub.family,
            "source": d["source"],
            "cr_bench": None,
            "goal": pub.goal,
            "horizon_s": float(d["test"]["horizon_s"]),
            "command": pub.command,
            "robot": to_jsonable(pub.robot),
            "scene": scene_j,
            "seed": 0,
            "scene_sha": _scene_sha(scene_j),
        }
        v = guard.violation(row)
        assert v is None, f"Kart holdout violation: {v}"
        rows.append(row)
        n_gen_ok += 1

    print(
        f"[prompts] commonroad: {len(rows)} prompts ({len(disjoint_cr)} disjoint CR XMLs x 6 = "
        f"{len(disjoint_cr)*6}, + {n_gen_ok} clean generated kart cards)",
        flush=True,
    )
    return rows


def build_robolab_prompts(
    guard: HoldoutGuard,
    cards_train_dir: Path,
    repo_root: Path,
    per_family: int = 80,
    seed: int = 42,
) -> list[dict]:
    from spec2mpc.core import from_jsonable, to_jsonable

    # Group clean RoboLab cards by family -> (robot_name, goal) for balanced stratification
    buckets: dict[str, dict[tuple[str, str], list[Path]]] = {
        fam: collections.defaultdict(list) for fam in ROBOLAB_FAMILIES
    }
    for f in sorted(cards_train_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        pub_d = d["public"]
        fam = pub_d["family"]
        if fam not in buckets:
            continue
        src = d.get("source", "")
        if src in SKIP_ROBOLAB_SOURCES:
            continue
        # Prefer clean generated cards (plus locomujoco for humanoid if needed)
        if fam == "humanoid" and src not in ("generated", "locomujoco"):
            continue
        if fam != "humanoid" and src != "generated":
            continue
        rname = str(pub_d["robot"]["name"]).lower()
        if rname in UNSEEN_ROBOTS or rname in NO_MJX_ROBOTS:
            continue
        # Keep reasonable horizons so MJX batching is fast
        max_h = 25.0 if fam == "arm" else 60.0
        if float(d["test"]["horizon_s"]) > max_h:
            continue
        row_chk = {
            "task_id": pub_d["task_id"],
            "robot": pub_d["robot"],
            "command": pub_d["command"],
            "source": src,
        }
        if guard.violation(row_chk) is not None:
            continue
        buckets[fam][(rname, pub_d.get("goal") or "")].append(f)

    rng = random.Random(seed)
    rows: list[dict] = []
    for fam in ROBOLAB_FAMILIES:
        grp_map = buckets[fam]
        for k in grp_map:
            rng.shuffle(grp_map[k])
        keys = sorted(grp_map)
        picked: list[Path] = []
        # Oversample slightly in case any card fails scene build
        target = int(per_family * 1.25)
        while keys and len(picked) < target:
            for k in list(keys):
                if len(picked) >= target:
                    break
                if not grp_map[k]:
                    keys.remove(k)
                    continue
                picked.append(grp_map[k].pop())

        fam_rows = []
        for f in picked:
            if len(fam_rows) >= per_family:
                break
            d = json.loads(f.read_text())
            pub = from_jsonable(d["public"])
            pub = dataclasses.replace(pub, robot=_remap_robot(pub.robot, repo_root))
            try:
                scene = _initial_scene(pub, 0)
            except Exception as e:
                print(f"[prompts] skip robolab {pub.task_id}: {e}", flush=True)
                continue
            scene_j = to_jsonable(scene)
            row = {
                "task_id": pub.task_id,
                "domain": "robolab",
                "subdomain": f"robolab_{fam}",
                "stem": f.stem,
                "card_path": str(f),
                "family": pub.family,
                "source": d["source"],
                "goal": pub.goal,
                "horizon_s": float(d["test"]["horizon_s"]),
                "command": pub.command,
                "robot": to_jsonable(pub.robot),
                "scene": scene_j,
                "seed": 0,
                "scene_sha": _scene_sha(scene_j),
            }
            v = guard.violation(row)
            assert v is None, f"RoboLab holdout violation: {v}"
            fam_rows.append(row)
        print(
            f"[prompts] robolab/{fam}: {len(fam_rows)} prompts, robots="
            f"{dict(collections.Counter(r['robot']['name'] for r in fam_rows))}",
            flush=True,
        )
        rows.extend(fam_rows)
    return rows


def sawyer_robot_spec():
    """Exact match to benchmarks/metaworld/metaworld_env.py sawyer_robot_spec()."""
    from spec2mpc.core import RobotSpec

    return RobotSpec(
        name="sawyer",
        family="arm",
        mjcf_path="metaworld:sawyer_xyz_base",
        frames=["base", "ee"],
        actuators=["dx", "dy", "dz", "gripper"],
        limits={
            "dx_ctrl_min": -1.0, "dx_ctrl_max": 1.0,
            "dy_ctrl_min": -1.0, "dy_ctrl_max": 1.0,
            "dz_ctrl_min": -1.0, "dz_ctrl_max": 1.0,
            "gripper_ctrl_min": -1.0, "gripper_ctrl_max": 1.0,
            "ee_speed_max_mps": 0.8,
        },
        floors={
            "min_clearance_m": 0.02,
            "max_speed_frac": 0.5,
            "max_force_frac": 0.5,
        },
        params={"mass_scale": 1.0, "friction_scale": 1.0, "damping_scale": 1.0, "mass_kg": 20.73},
        runtime={"control_rate_hz": 80.0, "horizon_s": 0.10, "n_samples": 64},
        perception={"range_m": 2.0, "fov_rad": 1.3, "loc_noise_std_m": 0.0, "rate_hz": 80.0},
    )


def mw_scene_from_env(env, obs: np.ndarray, task_name: str, t_s: float = 0.0):
    """Build Spec2MPC Scene strictly from public Meta-World obs + static table/fixture poses."""
    import mujoco
    from spec2mpc.core import Entity, Scene

    obs = np.asarray(obs, dtype=np.float64)
    obj_pos = obs[4:7].copy()
    obj_quat = obs[7:11].copy()
    n = float(np.linalg.norm(obj_quat))
    obj_quat = (obj_quat / n) if n > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    goal_pos = obs[36:39].copy()

    ents: list[Entity] = [
        Entity(
            id="obj",
            kind="object",
            label=MT40_OBJ_LABELS.get(task_name, "object"),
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
            label="table",
            pose=np.array([0.0, 0.6, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            extent=np.array([0.7, 0.4, 0.005], dtype=np.float64),
            points=None,
            parent=None,
        ),
    ]
    seen = {"obj", "goal", "table"}
    for bname, flabel in CANDIDATE_FIXTURE_BODIES:
        if bname in seen:
            continue
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            bpos = np.asarray(env.data.xpos[bid], dtype=np.float64).copy()
            bquat = np.asarray(env.data.xquat[bid], dtype=np.float64).copy()
            if float(np.linalg.norm(bpos)) > 1e-4:
                ents.append(Entity(
                    id=bname,
                    kind="fixture",
                    label=flabel,
                    pose=np.concatenate([bpos, bquat]),
                    extent=np.array([0.08, 0.08, 0.08], dtype=np.float64),
                    points=None,
                    parent=None,
                ))
                seen.add(bname)
    return Scene(t_s=t_s, entities=ents, image=None)


def build_metaworld_mt40_prompts(guard: HoldoutGuard, seeds: tuple[int, ...] = (0, 1, 2)) -> list[dict]:
    import metaworld
    from spec2mpc.core import to_jsonable

    mt50 = metaworld.MT50(seed=0)
    mt10_set = set(metaworld.MT10(seed=0).train_classes.keys())
    assert mt10_set == set(MT10_TASKS), f"MT10 mismatch: {mt10_set ^ set(MT10_TASKS)}"
    mt40_names = sorted(set(mt50.train_classes.keys()) - mt10_set)
    assert len(mt40_names) == 40, f"Expected 40 non-MT10 tasks, got {len(mt40_names)}"
    assert not (set(mt40_names) & set(MT10_TASKS)), "MT10 leaked into MT40!"

    robot_j = to_jsonable(sawyer_robot_spec())
    tasks_by_env: dict[str, list[Any]] = collections.defaultdict(list)
    for t in mt50.train_tasks:
        tasks_by_env[t.env_name].append(t)

    rows: list[dict] = []
    skipped_heldout: list[str] = []
    for tn in mt40_names:
        assert tn not in MT10_TASKS
        # Also skip any MT40 task whose stem appears in cards/val or heldout_ids (e.g. faucet-open-v3, handle-press-v3, stick-push-v3)
        if f"metaworld/{tn}" in guard.forb_stems:
            skipped_heldout.append(tn)
            continue
        env = mt50.train_classes[tn]()
        try:
            tlist = tasks_by_env[tn]
            for sidx in seeds:
                env.set_task(tlist[sidx % len(tlist)])
                obs, _ = env.reset(seed=int(sidx))
                sc = mw_scene_from_env(env, obs, tn, t_s=0.0)
                sc_j = to_jsonable(sc)
                cmd = MT40_COMMANDS.get(tn, f"Complete the {tn.replace('-v3', '').replace('-', ' ')} task.")
                tid = f"metaworld/{tn}/s{sidx}"
                row = {
                    "task_id": tid,
                    "domain": "metaworld",
                    "subdomain": "metaworld_mt40",
                    "stem": tid.replace("/", "__"),
                    "card_path": None,
                    "family": "arm",
                    "source": "metaworld",
                    "mw_env_name": tn,
                    "mw_seed": int(sidx),
                    "goal": tn.replace("-v3", ""),
                    "command": cmd,
                    "robot": robot_j,
                    "scene": sc_j,
                    "seed": int(sidx),
                    "scene_sha": _scene_sha(sc_j),
                }
                v = check_row_zero_leakage(guard, row)
                assert v is None, f"Meta-World holdout violation: {v}"
                rows.append(row)
        finally:
            env.close()

    print(
        f"[prompts] metaworld MT40: {len(rows)} prompts across {len(mt40_names) - len(skipped_heldout)} clean tasks "
        f"(skipped heldout_stems={skipped_heldout})",
        flush=True,
    )
    return rows


def merge_and_manifest(out_dir: Path, guard: HoldoutGuard) -> None:
    mjx_p = out_dir / "prompts_mjx.jsonl"
    mw_p = out_dir / "prompts_mw.jsonl"
    rows: list[dict] = []
    for p in (mjx_p, mw_p):
        assert p.exists(), f"Missing {p}"
        for l in p.read_text().splitlines():
            if l.strip():
                rows.append(json.loads(l))

    # Strict final zero-leakage verification across EVERY row
    seen_tids: set[str] = set()
    violations: list[tuple[str, str]] = []
    for r in rows:
        tid = norm_tid(r["task_id"])
        assert tid not in seen_tids, f"Duplicate task_id: {tid}"
        seen_tids.add(tid)
        v = check_row_zero_leakage(guard, r)
        if v is not None:
            violations.append((tid, v))
        # Extra explicit checks
        assert "highway/" not in tid.lower(), f"Highway task leaked: {tid}"
        if r["domain"] == "barn":
            assert int(r["barn_world"]) not in BARN_FORBIDDEN_WORLDS
        if r["domain"] == "commonroad" and r.get("cr_bench"):
            assert r["cr_bench"] not in CR_ALL_FORBIDDEN_BENCHES
        if r["domain"] == "metaworld":
            assert r["mw_env_name"] not in MT10_TASKS

    assert not violations, f"HOLDOUT VIOLATIONS DETECTED: {violations[:10]}"

    out_jsonl = out_dir / "prompts.jsonl"
    out_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))

    by_domain = dict(sorted(collections.Counter(r["domain"] for r in rows).items()))
    by_subdomain = dict(sorted(collections.Counter(r["subdomain"] for r in rows).items()))
    by_family = dict(sorted(collections.Counter(r["family"] for r in rows).items()))
    by_robot = dict(sorted(collections.Counter(r["robot"]["name"] for r in rows).items()))
    barn_worlds = sorted({int(r["barn_world"]) for r in rows if r["domain"] == "barn"})
    cr_benches = sorted({r["cr_bench"] for r in rows if r["domain"] == "commonroad" and r.get("cr_bench")})
    mw_tasks = sorted({r["mw_env_name"] for r in rows if r["domain"] == "metaworld"})
    robolab_tids = sorted([r["task_id"] for r in rows if r["domain"] == "robolab"])
    kart_gen_tids = sorted([r["task_id"] for r in rows if r["subdomain"] == "kart_gen"])

    manifest = {
        "name": "vlc_v5_grpo_prompt_pool",
        "prompts_path": str(out_jsonl),
        "prompts_sha256": _sha256_file(out_jsonl),
        "total_prompts": len(rows),
        "violations_count": 0,
        "by_domain": by_domain,
        "by_subdomain": by_subdomain,
        "by_family": by_family,
        "by_robot": by_robot,
        "barn_clean_worlds_count": len(barn_worlds),
        "barn_clean_worlds": barn_worlds,
        "barn_overlap_with_forbidden": sorted(set(barn_worlds) & set(guard.forb_barn_worlds)),
        "commonroad_xml_benches_count": len(cr_benches),
        "commonroad_xml_benches": cr_benches,
        "commonroad_overlap_with_forbidden": sorted(set(cr_benches) & (set(guard.forb_cr_benches) | set(CR_ALL_FORBIDDEN_BENCHES))),
        "kart_gen_cards_count": len(kart_gen_tids),
        "kart_gen_task_ids": kart_gen_tids,
        "metaworld_mt40_tasks_count": len(mw_tasks),
        "metaworld_mt40_tasks": mw_tasks,
        "metaworld_overlap_with_mt10": sorted(set(mw_tasks) & set(MT10_TASKS)),
        "robolab_cards_count": len(robolab_tids),
        "robolab_task_ids": robolab_tids,
        "unseen_robots_present": sorted(set(by_robot) & set(UNSEEN_ROBOTS)),
        "holdout_guard_summary": guard.summary(),
    }
    manifest_p = out_dir / "grpo_prompt_pool_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2))
    print(f"[prompts] MERGED {len(rows)} prompts -> {out_jsonl} (sha256={manifest['prompts_sha256'][:16]})", flush=True)
    print(f"[prompts] manifest -> {manifest_p}", flush=True)
    print(f"[prompts] by_domain={by_domain} by_subdomain={by_subdomain}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mjx", "metaworld", "merge"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--cards-train", default=str(ROOT / "data/v2/cards/train"))
    ap.add_argument("--ops-bench", default="")
    ap.add_argument("--repo-root", default=str(ROOT))
    ap.add_argument("--robolab-per-family", type=int, default=80)
    ap.add_argument("--kart-gen-n", type=int, default=56)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ops_p = Path(a.ops_bench) if a.ops_bench and Path(a.ops_bench).exists() else None
    guard = HoldoutGuard(a.v2_dir, ops_p)

    if a.mode == "mjx":
        repo_root = Path(a.repo_root)
        rows = []
        rows.extend(build_barn_prompts(out_dir, guard, repo_root, floor_m=0.04))
        rows.extend(build_commonroad_prompts(out_dir, guard, Path(a.cards_train), repo_root, a.kart_gen_n, a.seed))
        rows.extend(build_robolab_prompts(guard, Path(a.cards_train), repo_root, a.robolab_per_family, a.seed))
        (out_dir / "prompts_mjx.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"[prompts] wrote {len(rows)} MJX prompts to {out_dir / 'prompts_mjx.jsonl'}", flush=True)
    elif a.mode == "metaworld":
        rows = build_metaworld_mt40_prompts(guard, seeds=(0, 1, 2))
        (out_dir / "prompts_mw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"[prompts] wrote {len(rows)} MW prompts to {out_dir / 'prompts_mw.jsonl'}", flush=True)
    else:
        merge_and_manifest(out_dir, guard)


if __name__ == "__main__":
    main()

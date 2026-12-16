"""Build the >= 10,000-prompt 100% leak-free 8-stratum GRPO pool + 64-prompt val batch for VLC-v6.

Reads ONLY:
  - 120 approved robots from data/taskgen/robots/manifest_v6_120.jsonl (@robot-architect)
  - APPROVED task types from data/taskgen/types_v6/review_ledger.jsonl (@task-reviewer)
  - Leak-free core benchmarks (BARN 205 clean worlds, CommonRoad non-eval XMLs, Meta-World MT40 non-MT10)

8 balanced strata (target ~10,100 prompts):
  1. barn              (~1,200): 205 clean worlds x styles across 16 rovers (0 BARN_FORBIDDEN_WORLDS)
  2. commonroad_kart   (~1,200): clean CR XMLs + procedural kart tasks across 18 karts (0 CR_ALL_FORBIDDEN_BENCHES)
  3. metaworld           (~600): clean non-MT10 MT40 tasks x train seeds (0 MT10_TASKS, 0 val stems)
  4. arm               (~1,800): all 30 arms x APPROVED arm tasks
  5. quadruped         (~1,500): all 12 non-Spot quadrupeds x APPROVED legged tasks (>= 60% pure pose_to, no route)
  6. mobile_base_rover (~2,000): 22 diffdrive bases (~1,200, 0 omni!) + 16 rovers (~800)
  7. quadrotor         (~1,000): all 14 quadrotors x APPROVED air tasks
  8. humanoid            (~800): all 8 humanoids x APPROVED legged tasks (>= 60% pure pose_to, no route)

Modes (so MuJoCo/taskgen and Meta-World mujoco==3.3.7 run in their own clean Python envs):
  --mode main      : builds the 7 MuJoCo/taskgen strata + 56 MuJoCo val_64 rows -> prompts_main.jsonl, val_64_main.jsonl
  --mode metaworld : builds 600 MT40 prompts + 8 MT40 val_64 rows             -> prompts_mw.jsonl, val_64_mw.jsonl
  --mode merge     : merges, runs full HoldoutGuard + zero-omni + overlap checks -> prompts_10k.jsonl,
                     val_64_v6.jsonl, holdout_proof_v6.json, prompt_pool_manifest_v6.json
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
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v2"))

from vlcv5_grpo_prompts import (  # noqa: E402
    CR_ALL_FORBIDDEN_BENCHES,
    MT40_COMMANDS,
    build_metaworld_mt40_prompts,
    check_row_zero_leakage,
)
from vlcv5_holdout import (  # noqa: E402
    BARN_CLEAN_WORLDS,
    BARN_FORBIDDEN_WORLDS,
    MT10_TASKS,
    UNSEEN_ROBOTS,
    HoldoutGuard,
    barn_world_of,
    card_stem,
    cr_bench_of,
    norm_tid,
)

STRATA = (
    "barn",
    "commonroad_kart",
    "metaworld",
    "arm",
    "quadruped",
    "mobile_base_rover",
    "quadrotor",
    "humanoid",
)
STYLES = ("neutral", "fast", "careful", "gentle", "energy_saving")
# Never generate from heldout_goals (configs/v2/goals.yaml)
HELDOUT_GOALS = frozenset({"stack", "close_drawer", "dock", "climb"})
EXPECTED_FAMILY_COUNTS = {
    "arm": 30,
    "mobile_base": 22,
    "kart": 18,
    "rover2d": 16,
    "quadrotor": 14,
    "quadruped": 12,
    "humanoid": 8,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scene_sha(scene_json: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(scene_json, sort_keys=True).encode()).hexdigest()[:12]


def _has_route(scene_j: dict[str, Any]) -> bool:
    return any(e.get("kind") == "path" or e.get("id") == "route" for e in scene_j.get("entities", []))


def cap_quadrotor_runtime(robot):
    """Enforce VLC-v6 Option B quadrotor runtime cap (horizon_s <= 0.5, n_samples >= 128)."""
    if getattr(robot, "family", None) == "quadrotor" and isinstance(robot.runtime, dict):
        rt = dict(robot.runtime)
        rt["horizon_s"] = min(float(rt.get("horizon_s", 0.5)), 0.5)
        rt["n_samples"] = max(int(rt.get("n_samples", 128)), 128)
        return dataclasses.replace(robot, runtime=rt)
    return robot


def _remap_robot(robot, repo_root: Path, robots_ops_dir: Path | None = None):
    p = robot.mjcf_path
    men = os.environ.get("MENAGERIE_PATH")
    if men and "/mujoco_menagerie/" in p:
        p = str(Path(men) / p.split("/mujoco_menagerie/", 1)[1])
    elif "/spec2mpc/robots/v2/models/" in p:
        p = str(repo_root / "spec2mpc" / "robots" / "v2" / "models" / p.split("/spec2mpc/robots/v2/models/", 1)[1])
    elif robots_ops_dir is not None and ("/taskgen/robots/mjcf/" in p or "/vlc_v6/robots/mjcf/" in p):
        fname = p.rsplit("/mjcf/", 1)[1]
        p = str(robots_ops_dir / "mjcf" / fname)
    return cap_quadrotor_runtime(dataclasses.replace(robot, mjcf_path=p))


def _initial_scene(pub, seed: int = 0):
    from types import SimpleNamespace
    from spec2mpc.mpc.sampling.env import make_env

    env = make_env(pub)
    env.mpc = SimpleNamespace(dt=0.02)
    return env.reset(pub, seed)


def load_manifest_120(manifest_path: Path, strict: bool = True) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
    by_fam = collections.Counter(r["family"] for r in rows)
    for r in rows:
        name = str(r["name"]).lower()
        mjcf = str(r.get("mjcf", "")).lower()
        assert name not in UNSEEN_ROBOTS, f"Forbidden unseen robot in manifest: {name}"
        assert not any(u in mjcf for u in UNSEEN_ROBOTS), f"Forbidden unseen mjcf in manifest: {mjcf}"
        if r["family"] == "mobile_base":
            gen = r.get("gen") or {}
            kind = gen.get("kind", "diffdrive" if name == "diffdrive" else "")
            assert kind == "diffdrive", f"Non-diffdrive mobile_base forbidden: {name} kind={kind!r}"
    if strict:
        assert len(rows) == 120, f"Expected 120 robots in {manifest_path}, got {len(rows)}"
        assert dict(by_fam) == EXPECTED_FAMILY_COUNTS, (
            f"Robot family counts {dict(by_fam)} != expected {EXPECTED_FAMILY_COUNTS}"
        )
    return rows


def register_v6_robots(manifest_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    from spec2mpc.taskgen.robots import register_robots

    register_robots(manifest_rows)
    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in manifest_rows:
        by_fam[r["family"]].append(r)
    return dict(by_fam)


def load_approved_types(
    ledger_path: Path,
    types_dirs: list[Path],
    min_approved: int = 45,
) -> dict[str, dict[str, Any]]:
    """Load strictly APPROVED task-type modules from review_ledger.jsonl."""
    approved_entries: dict[str, dict[str, Any]] = {}
    for l in ledger_path.read_text().splitlines():
        if not l.strip():
            continue
        rec = json.loads(l)
        status = str(rec.get("verdict") or rec.get("status") or rec.get("decision") or "").upper()
        is_ok = (status == "APPROVED") or (rec.get("approved") is True)
        is_rej = (status == "REJECTED") or (rec.get("approved") is False)
        name = ""
        for k in ("name", "stem", "module", "type", "task_type"):
            if rec.get(k):
                name = Path(str(rec[k])).stem if k == "module" and "/" in str(rec[k]) else str(rec[k]).strip()
                break
        if not name and rec.get("path"):
            name = Path(str(rec["path"])).stem
        if not name:
            continue
        if is_ok:
            approved_entries[name] = rec
        elif is_rej:
            approved_entries.pop(name, None)

    assert len(approved_entries) >= min_approved, (
        f"Expected >= {min_approved} APPROVED task types in {ledger_path}, found {len(approved_entries)}"
    )

    from spec2mpc.taskgen import registry as treg

    py_by_stem: dict[str, Path] = {}
    for d in types_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.py")):
            if p.name.startswith("_"):
                continue
            py_by_stem[p.stem] = p

    loaded: dict[str, dict[str, Any]] = {}
    for name in sorted(approved_entries):
        rec = approved_entries[name]
        p = Path(rec["path"]) if rec.get("path") and Path(rec["path"]).exists() else py_by_stem.get(name)
        if p is None:
            # Also try matching by NAME inside python files if filename differs
            for cand in py_by_stem.values():
                if f'NAME = "{name}"' in cand.read_text() or f"NAME = '{name}'" in cand.read_text():
                    p = cand
                    break
        assert p is not None and p.exists(), f"Missing .py file for APPROVED task type {name!r}"
        mod = treg.load_module(p)
        treg.unregister(mod.NAME)
        treg.register(mod)
        # Check if arm module supports gripper=False arms
        src = p.read_text()
        needs_grip = getattr(mod, "NEEDS_GRIPPER", None)
        if needs_grip is None:
            if "arm" in mod.FAMILIES:
                handles_nongrip = any(tok in src for tok in ("has_grip", "has_gripper", "gripper_actuators"))
                uses_grip = any(tok in src for tok in ("gripper", "grasp_stages", "carry_stages"))
                needs_grip = (uses_grip and not handles_nongrip)
            else:
                needs_grip = False
        loaded[mod.NAME] = {
            "mod": mod,
            "path": p,
            "families": tuple(mod.FAMILIES),
            "horizon_s": float(mod.HORIZON_S),
            "needs_gripper": bool(needs_grip),
            "ledger": rec,
        }
    return loaded


_POOL_W_INIT = False
_POOL_W_GUARD: HoldoutGuard | None = None
_POOL_W_REPO_ROOT: Path = ROOT
_POOL_W_ROBOTS_OPS: Path | None = None


def _pool_worker_init(
    manifest_path: str,
    ledger_path: str,
    types_dirs: list[str],
    v2_dir: str,
    ops_bench: str | None,
    repo_root: str,
    robots_ops: str | None,
) -> None:
    global _POOL_W_INIT, _POOL_W_GUARD, _POOL_W_REPO_ROOT, _POOL_W_ROBOTS_OPS
    if _POOL_W_INIT:
        return
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _POOL_W_REPO_ROOT = Path(repo_root)
    _POOL_W_ROBOTS_OPS = Path(robots_ops) if robots_ops else None
    if _POOL_W_ROBOTS_OPS is not None and _POOL_W_ROBOTS_OPS.exists():
        os.environ["TASKGEN_ROBOTS_OPS"] = str(_POOL_W_ROBOTS_OPS)
    m_rows = load_manifest_120(Path(manifest_path), strict=False)
    register_v6_robots(m_rows)
    load_approved_types(Path(ledger_path), [Path(p) for p in types_dirs], min_approved=1)
    _POOL_W_GUARD = HoldoutGuard(v2_dir, ops_bench if ops_bench and Path(ops_bench).exists() else None)
    _POOL_W_INIT = True


def _pool_worker_barn(job: tuple[int, str, str, int, float, str]) -> dict[str, Any] | None:
    i, style, rname, sseed, floor_m, cards_dir_s = job
    from spec2mpc.core import to_jsonable
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import barn as barn_src

    ot_s = float(barn_src.optimal_time_s(i))
    rng = np.random.default_rng(sseed)
    rb = load_robot("rover2d", rname, sseed)
    rb = _remap_robot(rb, _POOL_W_REPO_ROOT, _POOL_W_ROBOTS_OPS)
    rb = dataclasses.replace(rb, floors={**rb.floors, "min_clearance_m": floor_m})
    preds, graded = barn_src._test(i, style)
    cmd = barn_src.STYLES[style][int(rng.integers(0, len(barn_src.STYLES[style])))]
    card = N.card("barn", f"world_{i}", sseed, rb, cmd, "go_to", preds, graded, barn_src.TIME_LIMIT_S)
    pub = card.public
    try:
        scene = _initial_scene(pub, 0)
    except Exception:
        return None
    cards_dir = Path(cards_dir_s)
    cards_dir.mkdir(parents=True, exist_ok=True)
    stem = f"barn__world_{i}__{style}__{rname}__{sseed}"
    card_path = cards_dir / f"{stem}.json"
    card_path.write_text(json.dumps(to_jsonable(card)))
    scene_j = to_jsonable(scene)
    row = {
        "task_id": pub.task_id,
        "domain": "barn",
        "stratum": "barn",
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
        "horizon_s": float(barn_src.TIME_LIMIT_S),
        "has_route": True,
        "command": pub.command,
        "robot": to_jsonable(pub.robot),
        "scene": scene_j,
        "seed": 0,
        "scene_sha": _scene_sha(scene_j),
    }
    assert _POOL_W_GUARD is not None and check_row_zero_leakage(_POOL_W_GUARD, row) is None
    return row


def _pool_worker_make(job: tuple[str, str, str, int, str, str, str, str, str, bool]) -> dict[str, Any] | None:
    goal_name, family, rname, sseed, style, domain, stratum, subdomain, cards_dir_s, check_arm_view = job
    from spec2mpc.robots.v2 import load_robot

    try:
        rb = cap_quadrotor_runtime(load_robot(family, rname, sseed))
    except Exception:
        return None
    assert _POOL_W_GUARD is not None
    return _make_card_and_row(
        goal_name, rb, sseed, style, domain, stratum, subdomain,
        Path(cards_dir_s), _POOL_W_GUARD, _POOL_W_REPO_ROOT, _POOL_W_ROBOTS_OPS,
        source="taskgen_v6", check_arm_view=check_arm_view,
    )


def _make_card_and_row(
    goal_name: str,
    robot,
    scene_seed: int,
    style: str,
    domain: str,
    stratum: str,
    subdomain: str,
    cards_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops_dir: Path | None,
    source: str = "taskgen_v6",
    check_arm_view: bool = True,
) -> dict[str, Any] | None:
    from spec2mpc.core import to_jsonable
    from spec2mpc.taskgen import check as tg_check
    from spec2mpc.taskgen import robots as tg_robots
    from spec2mpc.tasks.cards import make_card, out_of_view

    try:
        card = make_card(goal_name, robot, scene_seed, style, "train", source=source)
    except Exception:
        return None
    pub = card.public
    pub = dataclasses.replace(pub, robot=_remap_robot(pub.robot, repo_root, robots_ops_dir))
    card = dataclasses.replace(card, public=pub)

    if check_arm_view and pub.family == "arm":
        try:
            if out_of_view(card):
                return None
        except Exception:
            return None

    try:
        errs = tg_check.check_card(card) if goal_name in sys.modules["spec2mpc.taskgen.registry"].MODULES else []
        if errs:
            return None
        scene = _initial_scene(pub, 0)
        if hasattr(tg_robots, "fit_errors"):
            if tg_robots.fit_errors(pub.robot, card, scene):
                return None
    except Exception:
        return None

    stem = f"{pub.task_id}"
    row_chk = {
        "task_id": pub.task_id,
        "domain": domain,
        "stratum": stratum,
        "subdomain": subdomain,
        "stem": stem,
        "family": pub.family,
        "source": source,
        "goal": pub.goal,
        "command": pub.command,
        "robot": to_jsonable(pub.robot),
    }
    if check_row_zero_leakage(guard, row_chk) is not None:
        return None

    cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = cards_dir / f"{stem}.json"
    card_path.write_text(json.dumps(to_jsonable(card)))
    scene_j = to_jsonable(scene)
    return {
        "task_id": pub.task_id,
        "domain": domain,
        "stratum": stratum,
        "subdomain": subdomain,
        "stem": stem,
        "card_path": str(card_path),
        "family": pub.family,
        "source": source,
        "goal": pub.goal,
        "horizon_s": float(card.test.horizon_s),
        "has_route": _has_route(scene_j),
        "command": pub.command,
        "robot": row_chk["robot"],
        "scene": scene_j,
        "seed": 0,
        "scene_sha": _scene_sha(scene_j),
    }


def build_barn_stratum(
    out_dir: Path,
    rovers: list[dict[str, Any]],
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops_dir: Path | None,
    target_n: int = 1200,
    floor_m: float = 0.04,
    seed_offset: int = 0,
    ex: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    from spec2mpc.core import to_jsonable
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import barn as barn_src

    assert barn_src.available(), f"BARN assets missing under {barn_src.ROOT}"
    cards_dir = out_dir / "cards_v6" / "barn"
    cards_dir.mkdir(parents=True, exist_ok=True)
    styles = ("default", "fast", "careful")
    rows: list[dict[str, Any]] = []

    def _emit_barn(i: int, style: str, rname: str, sseed: int) -> dict[str, Any] | None:
        ot_s = float(barn_src.optimal_time_s(i))
        rng = np.random.default_rng(sseed)
        rb = load_robot("rover2d", rname, sseed)
        rb = _remap_robot(rb, repo_root, robots_ops_dir)
        rb = dataclasses.replace(rb, floors={**rb.floors, "min_clearance_m": floor_m})
        preds, graded = barn_src._test(i, style)
        cmd = barn_src.STYLES[style][int(rng.integers(0, len(barn_src.STYLES[style])))]
        card = N.card("barn", f"world_{i}", sseed, rb, cmd, "go_to", preds, graded, barn_src.TIME_LIMIT_S)
        pub = card.public
        try:
            scene = _initial_scene(pub, 0)
        except Exception:
            return None
        stem = f"barn__world_{i}__{style}__{rname}__{sseed}"
        card_path = cards_dir / f"{stem}.json"
        card_path.write_text(json.dumps(to_jsonable(card)))
        scene_j = to_jsonable(scene)
        row = {
            "task_id": pub.task_id,
            "domain": "barn",
            "stratum": "barn",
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
            "horizon_s": float(barn_src.TIME_LIMIT_S),
            "has_route": True,
            "command": pub.command,
            "robot": to_jsonable(pub.robot),
            "scene": scene_j,
            "seed": 0,
            "scene_sha": _scene_sha(scene_j),
        }
        assert check_row_zero_leakage(guard, row) is None
        return row

    jobs: list[tuple[int, str, str, int, float, str]] = []
    # 1) All 205 clean worlds x 3 styles on nominal rover2d (= 615) when target_n >= 615
    if target_n >= 615:
        for i in BARN_CLEAN_WORLDS:
            for si, style in enumerate(styles):
                sseed = 50000 + seed_offset + i * 10 + si
                jobs.append((i, style, "rover2d", sseed, floor_m, str(cards_dir)))

    # 2) Distribute remaining quota evenly across all procedural rovers
    proc_rovers = [r["name"] for r in rovers if r["name"] != "rover2d"] or ["rover2d"]
    rng = random.Random(202606 + seed_offset)
    pairs = [(i, style) for i in BARN_CLEAN_WORLDS for style in styles]
    rng.shuffle(pairs)
    idx = 0
    while len(jobs) < target_n and idx < len(pairs) * 4:
        rname = proc_rovers[idx % len(proc_rovers)]
        i, style = pairs[idx % len(pairs)]
        sseed = 70000 + seed_offset + idx
        idx += 1
        jobs.append((i, style, rname, sseed, floor_m, str(cards_dir)))

    if ex is not None:
        for row in ex.map(_pool_worker_barn, jobs):
            if row is not None and len(rows) < target_n:
                rows.append(row)
    else:
        for j in jobs:
            row = _emit_barn(j[0], j[1], j[2], j[3])
            if row is not None and len(rows) < target_n:
                rows.append(row)

    per_r = collections.Counter(r["robot"]["name"] for r in rows)
    print(f"[pool] stratum=barn total={len(rows)} robots={len(per_r)}", flush=True)
    return rows


def build_commonroad_kart_stratum(
    out_dir: Path,
    karts: list[dict[str, Any]],
    approved_types: dict[str, dict[str, Any]],
    cards_train_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops_dir: Path | None,
    target_n: int = 1200,
    seed_offset: int = 0,
    ex: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    from spec2mpc.core import from_jsonable, to_jsonable
    from spec2mpc.robots.v2 import load_robot
    from spec2mpc.tasks.sources import _nav as N
    from spec2mpc.tasks.sources import commonroad as cr_src

    assert cr_src.available(), f"CommonRoad assets missing under {cr_src.ROOT}"
    cards_dir = out_dir / "cards_v6" / "commonroad_kart"
    cards_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    seen_tids: set[str] = set()

    # Part A: Clean non-eval CommonRoad XMLs across all 18 karts
    ok, _ = cr_src.tasks()
    disjoint_cr = [
        (k, pr)
        for k, pr in sorted(ok.items())
        if k.split(":")[0] not in guard.forb_cr_benches
        and k.split(":")[0] not in CR_ALL_FORBIDDEN_BENCHES
        and k not in cr_src.START_OVERLAP
        and not cr_src.degenerate(pr)
    ]

    cr_target = max(8, min(288, target_n // 4))
    kart_names = [r["name"] for r in karts]
    # Nominal kart gets 6 variants per XML when building full pool; each procedural kart gets up to 3 variants per XML
    vi_seed = 0
    for ki, (task_key, pr) in enumerate(disjoint_cr):
        bench = task_key.split(":")[0]
        for rname in kart_names:
            n_v = 6 if (rname == "kart" and target_n >= 200) else 3
            for vi in range(n_v):
                if len(rows) >= cr_target:
                    break
                style_cmd = cr_src.STYLES[(vi + ki) % len(cr_src.STYLES)]
                sseed = 60000 + seed_offset + vi_seed
                vi_seed += 1
                try:
                    rb = load_robot("kart", rname, sseed)
                    rb = _remap_robot(rb, repo_root, robots_ops_dir)
                    preds, graded, horizon = cr_src._test(pr)
                    card = N.card("commonroad", task_key, sseed, rb, style_cmd, "drive_to", preds, graded, horizon)
                    pub = card.public
                    scene = _initial_scene(pub, 0)
                except Exception:
                    continue
                stem = f"commonroad__{task_key.replace(':', '_')}__{rname}__{sseed}"
                card_path = cards_dir / f"{stem}.json"
                card_path.write_text(json.dumps(to_jsonable(card)))
                scene_j = to_jsonable(scene)
                row = {
                    "task_id": pub.task_id,
                    "domain": "commonroad",
                    "stratum": "commonroad_kart",
                    "subdomain": "commonroad_xml",
                    "stem": stem,
                    "card_path": str(card_path),
                    "family": "kart",
                    "source": "commonroad",
                    "cr_bench": bench,
                    "goal": pub.goal,
                    "horizon_s": float(horizon),
                    "has_route": _has_route(scene_j),
                    "command": pub.command,
                    "robot": to_jsonable(pub.robot),
                    "scene": scene_j,
                    "seed": 0,
                    "scene_sha": _scene_sha(scene_j),
                }
                if check_row_zero_leakage(guard, row) is None and pub.task_id not in seen_tids:
                    seen_tids.add(pub.task_id)
                    rows.append(row)

    # Part B: Clean existing generated kart cards from data/v2/cards/train (up to 60)
    if target_n >= 200 and cards_train_dir.exists():
        for f in sorted(cards_train_dir.glob("*.json")):
            if len(rows) >= cr_target + 60:
                break
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            pub_d = d["public"]
            if pub_d["family"] != "kart" or d.get("source") != "generated":
                continue
            if float(d["test"]["horizon_s"]) > 80.0:
                continue
            pub = from_jsonable(pub_d)
            pub = dataclasses.replace(pub, robot=_remap_robot(pub.robot, repo_root, robots_ops_dir))
            if pub.task_id in seen_tids:
                continue
            try:
                scene = _initial_scene(pub, 0)
            except Exception:
                continue
            scene_j = to_jsonable(scene)
            row = {
                "task_id": pub.task_id,
                "domain": "commonroad",
                "stratum": "commonroad_kart",
                "subdomain": "kart_gen_train",
                "stem": f.stem,
                "card_path": str(f),
                "family": "kart",
                "source": "generated",
                "cr_bench": None,
                "goal": pub.goal,
                "horizon_s": float(d["test"]["horizon_s"]),
                "has_route": _has_route(scene_j),
                "command": pub.command,
                "robot": to_jsonable(pub.robot),
                "scene": scene_j,
                "seed": 0,
                "scene_sha": _scene_sha(scene_j),
            }
            if check_row_zero_leakage(guard, row) is None:
                seen_tids.add(pub.task_id)
                rows.append(row)

    # Part C: Procedural kart cards across ALL 18 karts using APPROVED kart types (+ clean built-in kart goals)
    kart_approved = [n for n, info in sorted(approved_types.items()) if "kart" in info["families"]]
    clean_builtin_kart = ["follow_course", "lane_follow", "park", "drive_lap"]
    kart_goals = kart_approved + [g for g in clean_builtin_kart if g not in kart_approved]
    assert kart_goals, "No kart goals available"

    rng = random.Random(202607 + seed_offset)
    attempt = 0
    max_attempts = target_n * 8
    while len(rows) < target_n and attempt < max_attempts:
        need = target_n - len(rows)
        batch_sz = min(max(need + 16, 32), max_attempts - attempt) if ex is not None else 1
        jobs = []
        for _ in range(batch_sz):
            if attempt >= max_attempts:
                break
            rname = kart_names[attempt % len(kart_names)]
            goal_name = kart_goals[(attempt // len(kart_names)) % len(kart_goals)]
            style = STYLES[attempt % len(STYLES)]
            sseed = 100000 + seed_offset + attempt * 7 + rng.randint(0, 5)
            attempt += 1
            jobs.append((
                goal_name, "kart", rname, sseed, style, "commonroad", "commonroad_kart",
                f"kart_{goal_name}", str(cards_dir), False,
            ))
        if ex is not None:
            results = list(ex.map(_pool_worker_make, jobs))
        else:
            results = []
            for j in jobs:
                try:
                    rb = load_robot("kart", j[2], j[3])
                    results.append(_make_card_and_row(
                        j[0], rb, j[3], j[4], j[5], j[6], j[7],
                        cards_dir, guard, repo_root, robots_ops_dir,
                        source="taskgen_v6", check_arm_view=False,
                    ))
                except Exception:
                    results.append(None)
        for row in results:
            if len(rows) >= target_n:
                break
            if row is None or row["horizon_s"] > 90.0 or row["task_id"] in seen_tids:
                continue
            seen_tids.add(row["task_id"])
            rows.append(row)

    print(
        f"[pool] stratum=commonroad_kart total={len(rows)} "
        f"cr_xml={sum(1 for r in rows if r['subdomain'] == 'commonroad_xml')} "
        f"robots={len({r['robot']['name'] for r in rows})}",
        flush=True,
    )
    return rows


def build_procedural_stratum(
    stratum: str,
    family: str,
    robots: list[dict[str, Any]],
    approved_types: dict[str, dict[str, Any]],
    builtin_fallback_goals: list[str],
    out_dir: Path,
    guard: HoldoutGuard,
    repo_root: Path,
    robots_ops_dir: Path | None,
    target_n: int,
    seed_offset: int = 0,
    min_pure_pose_frac: float = 0.0,
    ex: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Build balanced procedural prompts across every robot in `robots` and APPROVED types for `family`."""
    from spec2mpc.robots.v2 import load_robot

    cards_dir = out_dir / "cards_v6" / stratum
    cards_dir.mkdir(parents=True, exist_ok=True)
    fam_approved = [n for n, info in sorted(approved_types.items()) if family in info["families"]]
    all_goals = fam_approved + [g for g in builtin_fallback_goals if g not in fam_approved and g not in HELDOUT_GOALS]
    assert all_goals, f"No goals for stratum={stratum} family={family}"

    robot_names = [r["name"] for r in robots]
    pure_goals: list[str] = []
    route_goals: list[str] = []
    if min_pure_pose_frac > 0.0:
        probe_rb = load_robot(family, robot_names[0], 101)
        for g in all_goals:
            probed = _make_card_and_row(
                g, probe_rb, 9000 + seed_offset, "neutral", "robolab", stratum,
                f"probe_{g}", cards_dir / "_probe", guard, repo_root, robots_ops_dir,
            )
            if probed is not None:
                if probed["has_route"]:
                    route_goals.append(g)
                else:
                    pure_goals.append(g)
        if not pure_goals:
            pure_goals = list(all_goals)
    else:
        pure_goals = list(all_goals)

    arm_has_grip: dict[str, bool] = {}
    if family == "arm":
        for r in robots:
            if "gripper" in (r.get("gen") or {}):
                arm_has_grip[r["name"]] = bool(r["gen"]["gripper"])
            else:
                acts = load_robot("arm", r["name"], 0).actuators
                arm_has_grip[r["name"]] = any(
                    w in a.lower() for a in acts for w in ("grip", "finger", "hand", "actuator8")
                )

    rows: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    pure_count = 0
    attempt = 0
    per_robot_cap = max(1, (target_n + len(robot_names) - 1) // len(robot_names) + 2)
    per_robot_cnt: collections.Counter = collections.Counter()
    max_attempts = max(target_n * 15, 2000)
    stratum_crc = zlib.crc32(stratum.encode()) % 997

    pure_target = int(round(target_n * min_pure_pose_frac)) if min_pure_pose_frac > 0.0 else 0

    while len(rows) < target_n and attempt < max_attempts:
        need = target_n - len(rows)
        batch_sz = min(max(need + 16, 32), max_attempts - attempt) if ex is not None else 1
        jobs: list[tuple[tuple, bool]] = []
        pure_rem = max(0, pure_target - pure_count)
        for bi in range(batch_sz):
            if attempt >= max_attempts:
                break
            rname = robot_names[attempt % len(robot_names)]
            if per_robot_cnt[rname] >= per_robot_cap and len(rows) < target_n - len(robot_names):
                attempt += 1
                continue
            want_pure = min_pure_pose_frac > 0.0 and (bi < pure_rem or not route_goals)
            cand_goals = pure_goals if want_pure else (route_goals or all_goals)
            if family == "arm" and not arm_has_grip.get(rname, True):
                nongrip = [
                    g for g in cand_goals
                    if (g in approved_types and not approved_types[g]["needs_gripper"])
                    or g in ("reach", "push", "slide")
                ]
                cand_goals = nongrip or cand_goals
            goal_name = cand_goals[(attempt // len(robot_names)) % len(cand_goals)]
            style = STYLES[attempt % len(STYLES)]
            sseed = 200000 + seed_offset + attempt * 13 + stratum_crc
            attempt += 1
            jobs.append(((
                goal_name, family, rname, sseed, style, "robolab", stratum,
                f"{family}_{goal_name}", str(cards_dir), family == "arm",
            ), want_pure))

        if not jobs:
            continue
        if ex is not None:
            results = list(ex.map(_pool_worker_make, [j for j, _ in jobs]))
        else:
            results = []
            for j, _ in jobs:
                try:
                    rb = load_robot(j[1], j[2], j[3])
                    results.append(_make_card_and_row(
                        j[0], rb, j[3], j[4], j[5], j[6], j[7],
                        Path(j[8]), guard, repo_root, robots_ops_dir,
                        source="taskgen_v6", check_arm_view=j[9],
                    ))
                except Exception:
                    results.append(None)

        for (_, want_pure), row in zip(jobs, results):
            if len(rows) >= target_n:
                break
            if row is None or row["task_id"] in seen_tids:
                continue
            if want_pure and min_pure_pose_frac > 0.0 and row["has_route"] and len(pure_goals) > 0:
                continue
            seen_tids.add(row["task_id"])
            rows.append(row)
            per_robot_cnt[row["robot"]["name"]] += 1
            if not row["has_route"]:
                pure_count += 1

    probe_dir = cards_dir / "_probe"
    if probe_dir.exists():
        for pf in probe_dir.glob("*.json"):
            pf.unlink()
        probe_dir.rmdir()

    pure_pct = 100.0 * sum(1 for r in rows if not r["has_route"]) / max(len(rows), 1)
    print(
        f"[pool] stratum={stratum} family={family} total={len(rows)} "
        f"robots={len(per_robot_cnt)}/{len(robot_names)} pure_pose_to={pure_pct:.1f}%",
        flush=True,
    )
    return rows


def build_metaworld_clean_600(guard: HoldoutGuard, target_n: int = 600, seed_offset: int = 0) -> list[dict[str, Any]]:
    """Build 600 strictly leak-free MT40 prompts (0 MT10, 0 HoldoutGuard stems)."""
    # 37 clean non-MT10 non-val tasks x 17 seeds = 629 -> pick 600 cleanly balanced across all 37 tasks
    seeds = tuple(range(seed_offset, seed_offset + 17))
    raw = build_metaworld_mt40_prompts(guard, seeds=seeds)
    # Round-robin across mw_env_name so every clean MT40 task has 16-17 seeds totaling target_n
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in raw:
        r["stratum"] = "metaworld"
        r["has_route"] = False
        by_task[r["mw_env_name"]].append(r)
    out: list[dict[str, Any]] = []
    keys = sorted(by_task)
    idx = 0
    while len(out) < target_n and any(by_task.values()):
        k = keys[idx % len(keys)]
        idx += 1
        if by_task[k]:
            out.append(by_task[k].pop(0))
    print(f"[pool] stratum=metaworld total={len(out)} tasks={len(keys)}", flush=True)
    return out


def verify_pool_zero_leakage(rows: list[dict[str, Any]], guard: HoldoutGuard) -> dict[str, Any]:
    seen_tids: set[str] = set()
    violations: list[tuple[str, str]] = []
    omni_violations: list[str] = []
    for r in rows:
        tid = norm_tid(r["task_id"])
        assert tid not in seen_tids, f"Duplicate task_id: {tid}"
        seen_tids.add(tid)
        v = check_row_zero_leakage(guard, r)
        if v is not None:
            violations.append((tid, v))
        assert "highway/" not in tid.lower(), f"Highway task leaked: {tid}"
        rname = str(r["robot"]["name"]).lower()
        assert rname not in UNSEEN_ROBOTS, f"Unseen robot leaked: {rname}"
        if r["family"] == "mobile_base":
            if "omni" in rname or "omni" in str(r["robot"].get("mjcf_path", "")).lower():
                omni_violations.append(tid)
        if r["domain"] == "barn":
            assert int(r["barn_world"]) not in BARN_FORBIDDEN_WORLDS
        if r["domain"] == "commonroad" and r.get("cr_bench"):
            assert r["cr_bench"] not in CR_ALL_FORBIDDEN_BENCHES
        if r["domain"] == "metaworld":
            assert r["mw_env_name"] not in MT10_TASKS

    assert not omni_violations, f"OMNI MOBILE_BASE LEAKED: {omni_violations[:10]}"
    assert not violations, f"HOLDOUT VIOLATIONS DETECTED: {violations[:10]}"

    stems = {card_stem(r["task_id"]) for r in rows}
    assert len(stems & guard.forb_stems) == 0, f"Stem overlap: {sorted(stems & guard.forb_stems)[:10]}"

    barn_worlds = sorted({int(r["barn_world"]) for r in rows if r["domain"] == "barn"})
    cr_benches = sorted({r["cr_bench"] for r in rows if r["domain"] == "commonroad" and r.get("cr_bench")})
    mw_tasks = sorted({r["mw_env_name"] for r in rows if r["domain"] == "metaworld"})
    robots_used = sorted({r["robot"]["name"] for r in rows})
    by_stratum = dict(sorted(collections.Counter(r["stratum"] for r in rows).items()))
    by_family = dict(sorted(collections.Counter(r["family"] for r in rows).items()))
    by_robot = dict(sorted(collections.Counter(r["robot"]["name"] for r in rows).items()))

    quad_rows = [r for r in rows if r["stratum"] == "quadruped"]
    quad_pure_pct = 100.0 * sum(1 for r in quad_rows if not r.get("has_route", False)) / max(len(quad_rows), 1)
    hum_rows = [r for r in rows if r["stratum"] == "humanoid"]
    hum_pure_pct = 100.0 * sum(1 for r in hum_rows if not r.get("has_route", False)) / max(len(hum_rows), 1)

    return {
        "status": "VERIFIED_ZERO_LEAKAGE",
        "total_prompts": len(rows),
        "violations_count": 0,
        "omni_mobile_base_count": 0,
        "unseen_robots_overlap": sorted(set(robots_used) & set(UNSEEN_ROBOTS)),
        "heldout_id_overlap_count": len({norm_tid(r["task_id"]) for r in rows} & guard.forb_ids),
        "heldout_stem_overlap_count": len(stems & guard.forb_stems),
        "barn_worlds_used_count": len(barn_worlds),
        "barn_forbidden_overlap": sorted(set(barn_worlds) & set(guard.forb_barn_worlds)),
        "cr_benches_used_count": len(cr_benches),
        "cr_forbidden_overlap": sorted(set(cr_benches) & (set(guard.forb_cr_benches) | set(CR_ALL_FORBIDDEN_BENCHES))),
        "mw_tasks_used_count": len(mw_tasks),
        "mw_mt10_overlap": sorted(set(mw_tasks) & set(MT10_TASKS)),
        "robots_used_count": len(robots_used),
        "robots_used": robots_used,
        "by_stratum": by_stratum,
        "by_family": by_family,
        "by_robot": by_robot,
        "quadruped_pure_pose_to_pct": round(quad_pure_pct, 2),
        "humanoid_pure_pose_to_pct": round(hum_pure_pct, 2),
        "guard_summary": guard.summary(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "metaworld", "merge"], required=True)
    ap.add_argument("--out-dir", default="/scratch/scholar/manors/languagespec/vlc_v6")
    ap.add_argument("--manifest", default=str(ROOT / "data/taskgen/robots/manifest_v6_120.jsonl"))
    ap.add_argument("--ledger", default=str(ROOT / "data/taskgen/types_v6/review_ledger.jsonl"))
    ap.add_argument("--types-dirs", default=f"{ROOT / 'data/taskgen/types'},{ROOT / 'data/taskgen/types_v6'}")
    ap.add_argument("--v2-dir", default=str(ROOT / "data/v2"))
    ap.add_argument("--cards-train", default=str(ROOT / "data/v2/cards/train"))
    ap.add_argument("--ops-bench", default="/scratch/scholar/manors/languagespec/benchmarks")
    ap.add_argument("--robots-ops", default="/scratch/scholar/manors/languagespec/vlc_v6/robots")
    ap.add_argument("--repo-root", default=str(ROOT))
    ap.add_argument("--min-approved-types", type=int, default=41)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--strict-120", action="store_true", default=True)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ops_p = Path(a.ops_bench) if a.ops_bench and Path(a.ops_bench).exists() else None
    guard = HoldoutGuard(a.v2_dir, ops_p)

    if a.mode == "main":
        robots_ops = Path(a.robots_ops) if a.robots_ops else None
        if robots_ops is not None and robots_ops.exists():
            os.environ["TASKGEN_ROBOTS_OPS"] = str(robots_ops)
        manifest_rows = load_manifest_120(Path(a.manifest), strict=a.strict_120)
        by_fam = register_v6_robots(manifest_rows)
        t_dirs = [Path(p.strip()) for p in a.types_dirs.split(",") if p.strip()]
        approved = load_approved_types(Path(a.ledger), t_dirs, min_approved=a.min_approved_types)
        repo_root = Path(a.repo_root)

        with ProcessPoolExecutor(
            max_workers=max(1, a.workers),
            initializer=_pool_worker_init,
            initargs=(
                a.manifest, a.ledger, [str(p) for p in t_dirs], a.v2_dir,
                a.ops_bench, a.repo_root, a.robots_ops,
            ),
        ) as ex:
            # Build the 7 MuJoCo/taskgen strata (target: 9,500; + 600 MT40 = 10,100)
            pool_rows: list[dict[str, Any]] = []
            pool_rows.extend(build_barn_stratum(out_dir, by_fam["rover2d"], guard, repo_root, robots_ops, target_n=1200, ex=ex))
            pool_rows.extend(build_commonroad_kart_stratum(
                out_dir, by_fam["kart"], approved, Path(a.cards_train), guard, repo_root, robots_ops, target_n=1200, ex=ex,
            ))
            pool_rows.extend(build_procedural_stratum(
                "arm", "arm", by_fam["arm"], approved, ["reach", "pick", "place", "push", "slide"],
                out_dir, guard, repo_root, robots_ops, target_n=1800, ex=ex,
            ))
            pool_rows.extend(build_procedural_stratum(
                "quadruped", "quadruped", by_fam["quadruped"], approved, ["walk_to", "follow_course"],
                out_dir, guard, repo_root, robots_ops, target_n=1500, min_pure_pose_frac=0.65, ex=ex,
            ))
            mb_rows = build_procedural_stratum(
                "mobile_base_rover", "mobile_base", by_fam["mobile_base"], approved, ["go_to", "follow_course", "lane_follow"],
                out_dir, guard, repo_root, robots_ops, target_n=1200, min_pure_pose_frac=0.50, ex=ex,
            )
            rv_rows = build_procedural_stratum(
                "mobile_base_rover", "rover2d", by_fam["rover2d"], approved, ["go_to", "follow_course"],
                out_dir, guard, repo_root, robots_ops, target_n=800, min_pure_pose_frac=0.50, ex=ex,
            )
            pool_rows.extend(mb_rows + rv_rows)
            pool_rows.extend(build_procedural_stratum(
                "quadrotor", "quadrotor", by_fam["quadrotor"], approved, ["fly_to", "hover", "gate_course", "inspect"],
                out_dir, guard, repo_root, robots_ops, target_n=1000, ex=ex,
            ))
            pool_rows.extend(build_procedural_stratum(
                "humanoid", "humanoid", by_fam["humanoid"], approved, ["walk_to"],
                out_dir, guard, repo_root, robots_ops, target_n=800, min_pure_pose_frac=0.65, ex=ex,
            ))
            (out_dir / "prompts_main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool_rows))
            print(f"[pool] wrote {len(pool_rows)} rows -> {out_dir / 'prompts_main.jsonl'}", flush=True)

            # Also build 56 disjoint val_64 rows (8 per each of the 7 MuJoCo strata, seed_offset=900000)
            val_rows: list[dict[str, Any]] = []
            val_rows.extend(build_barn_stratum(
                out_dir / "val64_cards", by_fam["rover2d"], guard, repo_root, robots_ops, target_n=8, seed_offset=900000, ex=ex,
            ))
            val_rows.extend(build_commonroad_kart_stratum(
                out_dir / "val64_cards", by_fam["kart"], approved, Path(a.cards_train), guard, repo_root, robots_ops,
                target_n=8, seed_offset=900000, ex=ex,
            ))
            val_rows.extend(build_procedural_stratum(
                "arm", "arm", by_fam["arm"], approved, ["reach", "pick", "place", "push"],
                out_dir / "val64_cards", guard, repo_root, robots_ops, target_n=8, seed_offset=900000, ex=ex,
            ))
            val_rows.extend(build_procedural_stratum(
                "quadruped", "quadruped", by_fam["quadruped"], approved, ["walk_to"],
                out_dir / "val64_cards", guard, repo_root, robots_ops, target_n=8, seed_offset=900000, min_pure_pose_frac=0.65, ex=ex,
            ))
            val_rows.extend(build_procedural_stratum(
                "mobile_base_rover", "mobile_base", by_fam["mobile_base"], approved, ["go_to"],
                out_dir / "val64_cards", guard, repo_root, robots_ops, target_n=4, seed_offset=900000, ex=ex,
            ))
            val_rows.extend(build_procedural_stratum(
                "mobile_base_rover", "rover2d", by_fam["rover2d"], approved, ["go_to"],
                out_dir / "val64_cards", guard, repo_root, robots_ops, target_n=4, seed_offset=900000, ex=ex,
            ))
            val_rows.extend(build_procedural_stratum(
                "quadrotor", "quadrotor", by_fam["quadrotor"], approved, ["fly_to", "hover"],
                out_dir / "val64_cards", guard, repo_root, robots_ops, target_n=8, seed_offset=900000, ex=ex,
            ))
            val_rows.extend(build_procedural_stratum(
                "humanoid", "humanoid", by_fam["humanoid"], approved, ["walk_to"],
                out_dir / "val64_cards", guard, repo_root, robots_ops, target_n=8, seed_offset=900000, min_pure_pose_frac=0.65, ex=ex,
            ))
            (out_dir / "val_64_main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_rows))
            print(f"[pool] wrote {len(val_rows)} val64 main rows -> {out_dir / 'val_64_main.jsonl'}", flush=True)

    elif a.mode == "metaworld":
        mw_rows = build_metaworld_clean_600(guard, target_n=600, seed_offset=0)
        (out_dir / "prompts_mw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mw_rows))
        val_mw = build_metaworld_clean_600(guard, target_n=8, seed_offset=20)
        (out_dir / "val_64_mw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_mw))
        print(f"[pool] wrote {len(mw_rows)} MT40 prompts + {len(val_mw)} val rows", flush=True)

    else:
        rows: list[dict[str, Any]] = []
        for fname in ("prompts_main.jsonl", "prompts_mw.jsonl"):
            p = out_dir / fname
            assert p.exists(), f"Missing {p}"
            rows.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())
        assert len(rows) >= 10000, f"Pool size {len(rows)} < 10,000!"

        proof = verify_pool_zero_leakage(rows, guard)
        assert proof["quadruped_pure_pose_to_pct"] >= 60.0, (
            f"Quadruped pure pose_to pct {proof['quadruped_pure_pose_to_pct']} < 60%"
        )

        out_p = out_dir / "prompts_10k.jsonl"
        out_p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        proof["prompts_path"] = str(out_p)
        proof["prompts_sha256"] = _sha256_file(out_p)

        # Merge disjoint val_64_v6.jsonl if parts exist
        val_parts = [out_dir / "val_64_main.jsonl", out_dir / "val_64_mw.jsonl"]
        if all(p.exists() for p in val_parts):
            vrows = [json.loads(l) for p in val_parts for l in p.read_text().splitlines() if l.strip()]
            train_tids = {norm_tid(r["task_id"]) for r in rows}
            robolab_train_stems = {card_stem(r["task_id"]) for r in rows if r.get("domain") == "robolab"}
            robolab_val_stems = {card_stem(r["task_id"]) for r in vrows if r.get("domain") == "robolab"}
            assert not (train_tids & {norm_tid(r["task_id"]) for r in vrows}), "val_64 overlaps prompts_10k!"
            assert not (robolab_train_stems & robolab_val_stems), "val_64 procedural stems overlap prompts_10k!"
            v_proof = verify_pool_zero_leakage(vrows, guard)
            val_p = out_dir / "val_64_v6.jsonl"
            val_p.write_text("".join(json.dumps(r) + "\n" for r in vrows))
            proof["val_64_path"] = str(val_p)
            proof["val_64_by_stratum"] = v_proof["by_stratum"]

        (out_dir / "holdout_proof_v6.json").write_text(json.dumps(proof, indent=2))
        print(f"[pool MERGE DONE] total={len(rows)} sha256={proof['prompts_sha256'][:16]}", flush=True)
        print(json.dumps({"by_stratum": proof["by_stratum"], "by_family": proof["by_family"],
                          "robots_used_count": proof["robots_used_count"],
                          "quadruped_pure_pose_to_pct": proof["quadruped_pure_pose_to_pct"]}, indent=2))


if __name__ == "__main__":
    main()

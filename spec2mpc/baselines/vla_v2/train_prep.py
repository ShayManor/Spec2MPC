"""Training-readiness and preflight CLI for pi0.5 (openpi LoRA) and SmolVLA (lerobot).

Validates Spec2MPC multi-embodiment and Meta-World demo directories, normalization stats,
unseen-embodiment holdout exclusion (zero Spot/UR5e/Omni leakage), LeRobot export format, and
HF/Colab/Scholar Slurm training command generation — without ever executing training.

Supports `--smoke-check` in a temporary directory to verify the full offline pipeline:
  record -> norm -> dataset-pack -> config-build -> inference-loop (5-seed E2E).
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spec2mpc.baselines.vla_v2.dataset import (
    ACTION_DIM,
    HORIZON,
    IMG_PX,
    STATE_DIM,
    STD_FLOOR,
    compute_stats,
    denormalize_actions,
    embodiment,
    episodes,
    fit_stats,
    hold_steps,
    normalize_actions,
    normalize_state,
    prompt_text,
)
from spec2mpc.baselines.vla_v2.executor import VLAExecutor
from spec2mpc.baselines.vla_v2.smolvla import (
    DEFAULT_ACTION_KEY,
    DEFAULT_CAMERA_KEY,
    DEFAULT_STATE_KEY,
    EVAL_SEEDS,
    FORBIDDEN_UNSEEN_ROBOTS,
    PLAN_SEEDS,
    SmolVLAExecutor,
    SmolVLASpecConfig,
    VLABaselineAdapter,
    build_lerobot_train_cli,
    convert_spec2mpc_to_lerobot,
    is_holdout_leak,
    load_smolvla_spec_config,
)
from spec2mpc.core import RobotSpec, Scene

MT10_TASKS: frozenset[str] = frozenset(
    {
        "reach-v3",
        "push-v3",
        "pick-place-v3",
        "door-open-v3",
        "drawer-open-v3",
        "drawer-close-v3",
        "button-press-topdown-v3",
        "peg-insert-side-v3",
        "window-open-v3",
        "window-close-v3",
    }
)

REQUIRED_META_KEYS = ("task_id", "seed", "family", "embodiment", "prompt", "n_frames", "kept")


def _load_demo_arrays(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    with np.load(npz_path) as z:
        if "state" not in z.files or "actions" not in z.files:
            raise ValueError(f"{npz_path} missing required 'state' or 'actions' array")
        state = np.asarray(z["state"])
        actions = np.asarray(z["actions"])
        if "images" in z.files:
            images = np.asarray(z["images"])
        else:
            img_npy = Path(str(npz_path).replace(".npz", ".img.npy"))
            images = np.asarray(np.load(img_npy)) if img_npy.exists() else None
    return state, actions, images


def check_mt10_leak(meta: dict[str, Any]) -> str | None:
    """Return violation reason if a Meta-World demo row overlaps held-out MT10 tasks."""
    tid = str(meta.get("task_id", "")).lower()
    src = str(meta.get("source", "")).lower()
    if "metaworld" in tid or src == "metaworld":
        for seg in tid.replace("__", "/").split("/"):
            if seg in MT10_TASKS:
                return f"mt10_forbidden_task:{seg}"
        env_name = str(meta.get("mw_env_name", "")).lower()
        if env_name in MT10_TASKS:
            return f"mt10_forbidden_env:{env_name}"
    return None


def validate_demo_dir(
    demo_dir: str | Path,
    *,
    require_images: bool = True,
    check_holdout: bool = True,
    forbid_mt10: bool = False,
) -> dict[str, Any]:
    """Validate recorded VLA demo metadata, array schemas, and zero-leakage holdout rules."""
    d = Path(demo_dir)
    ep_dir = d / "episodes"
    errors: list[str] = []
    if not ep_dir.is_dir():
        return {
            "ok": False,
            "demo_dir": str(d),
            "n_meta": 0,
            "n_kept": 0,
            "n_frames": 0,
            "embodiments": [],
            "families": [],
            "errors": [f"missing episodes directory: {ep_dir}"],
        }

    meta_files = sorted(ep_dir.glob("*.json"))
    n_kept = 0
    n_frames = 0
    embs: set[str] = set()
    fams: set[str] = set()

    for mp in meta_files:
        try:
            meta = json.loads(mp.read_text())
        except Exception as exc:
            errors.append(f"{mp.name}: invalid JSON ({exc})")
            continue
        missing = [k for k in REQUIRED_META_KEYS if k not in meta]
        if missing:
            errors.append(f"{mp.name}: missing metadata keys {missing}")
            continue
        if not meta.get("kept"):
            continue

        n_kept += 1
        embs.add(str(meta["embodiment"]))
        fams.add(str(meta["family"]))

        if check_holdout:
            leak = is_holdout_leak(meta, FORBIDDEN_UNSEEN_ROBOTS)
            if leak is not None:
                errors.append(f"{mp.name}: {leak}")
        if forbid_mt10:
            mt_leak = check_mt10_leak(meta)
            if mt_leak is not None:
                errors.append(f"{mp.name}: {mt_leak}")

        npz_path = mp.with_suffix(".npz")
        if not npz_path.exists():
            errors.append(f"{mp.name}: missing companion {npz_path.name}")
            continue

        try:
            state, actions, images = _load_demo_arrays(npz_path)
        except Exception as exc:
            errors.append(f"{mp.name}: {exc}")
            continue

        expected_t = int(meta["n_frames"])
        if expected_t <= 0:
            errors.append(f"{mp.name}: n_frames must be > 0, got {expected_t}")
        if state.ndim != 2 or state.shape[0] != expected_t or not (1 <= state.shape[1] <= STATE_DIM):
            errors.append(f"{mp.name}: invalid state shape {tuple(state.shape)} for n_frames={expected_t}")
        if actions.ndim != 2 or actions.shape[0] != expected_t or not (1 <= actions.shape[1] <= ACTION_DIM):
            errors.append(f"{mp.name}: invalid actions shape {tuple(actions.shape)} for n_frames={expected_t}")
        if not (np.isfinite(state).all() and np.isfinite(actions).all()):
            errors.append(f"{mp.name}: non-finite values in state or actions")
        if require_images:
            if images is None:
                errors.append(f"{mp.name}: missing images array")
            elif images.ndim != 4 or images.shape[0] != expected_t or images.shape[3] != 3:
                errors.append(f"{mp.name}: invalid images shape {tuple(images.shape)}")
            elif images.dtype != np.uint8:
                errors.append(f"{mp.name}: images dtype must be uint8, got {images.dtype}")
        n_frames += expected_t

    if n_kept == 0:
        errors.append(f"no kept episodes found in {ep_dir}")

    return {
        "ok": len(errors) == 0,
        "demo_dir": str(d),
        "n_meta": len(meta_files),
        "n_kept": n_kept,
        "n_frames": n_frames,
        "embodiments": sorted(embs),
        "families": sorted(fams),
        "errors": errors,
    }


def validate_norm_stats(
    norm_path: str | Path,
    *,
    expected_embodiments: set[str] | list[str] | None = None,
    check_holdout: bool = True,
) -> dict[str, Any]:
    """Validate `norm.json` per-embodiment statistics schema, bounds, and holdout exclusion."""
    p = Path(norm_path)
    errors: list[str] = []
    if not p.is_file():
        return {"ok": False, "norm_path": str(p), "embodiments": [], "errors": [f"missing norm file: {p}"]}

    try:
        stats = json.loads(p.read_text())
    except Exception as exc:
        return {"ok": False, "norm_path": str(p), "embodiments": [], "errors": [f"invalid JSON: {exc}"]}

    if not isinstance(stats, dict) or not stats:
        return {"ok": False, "norm_path": str(p), "embodiments": [], "errors": ["norm.json is empty or not a dict"]}

    for emb, st in stats.items():
        if check_holdout and is_holdout_leak({"embodiment": emb}) is not None:
            errors.append(f"heldout embodiment in norm.json: {emb}")
        for req in ("nq", "nu", "state_mean", "state_std", "act_mean", "act_std"):
            if req not in st:
                errors.append(f"{emb}: missing key {req}")
        if any(req not in st for req in ("nq", "nu", "state_mean", "state_std", "act_mean", "act_std")):
            continue
        nq, nu = int(st["nq"]), int(st["nu"])
        if not (1 <= nq <= STATE_DIM) or not (1 <= nu <= ACTION_DIM):
            errors.append(f"{emb}: invalid dims nq={nq}, nu={nu}")
        s_mean = np.asarray(st["state_mean"], dtype=np.float64)
        s_std = np.asarray(st["state_std"], dtype=np.float64)
        a_mean = np.asarray(st["act_mean"], dtype=np.float64)
        a_std = np.asarray(st["act_std"], dtype=np.float64)
        if s_mean.shape != (nq,) or s_std.shape != (nq,):
            errors.append(f"{emb}: state mean/std length mismatch with nq={nq}")
        if a_mean.shape != (nu,) or a_std.shape != (nu,):
            errors.append(f"{emb}: act mean/std length mismatch with nu={nu}")
        if not (np.isfinite(s_mean).all() and np.isfinite(s_std).all() and np.isfinite(a_mean).all() and np.isfinite(a_std).all()):
            errors.append(f"{emb}: non-finite values in norm stats")
        if np.any(s_std < STD_FLOOR - 1e-12) or np.any(a_std < STD_FLOOR - 1e-12):
            errors.append(f"{emb}: std below STD_FLOOR={STD_FLOOR}")

    if expected_embodiments is not None:
        missing_embs = sorted(set(expected_embodiments) - set(stats.keys()))
        if missing_embs:
            errors.append(f"norm.json missing embodiments: {missing_embs}")

    return {"ok": len(errors) == 0, "norm_path": str(p), "embodiments": sorted(stats.keys()), "errors": errors}


def validate_lerobot_export(
    lerobot_dir: str | Path,
    *,
    expected_camera_key: str | None = None,
) -> dict[str, Any]:
    """Validate an exported LeRobot dataset layout (`meta/info.json`, features, episodes, tasks)."""
    root = Path(lerobot_dir)
    errors: list[str] = []
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        return {"ok": False, "root": str(root), "errors": [f"missing {info_path}"]}

    info = json.loads(info_path.read_text())
    feats = info.get("features") or {}
    has_state = DEFAULT_STATE_KEY in feats or "state" in feats
    has_action = DEFAULT_ACTION_KEY in feats or "actions" in feats
    img_keys = [k for k, v in feats.items() if v.get("dtype") in ("image", "video")]
    if not has_state:
        errors.append("features missing 'observation.state' or 'state'")
    if not has_action:
        errors.append("features missing 'action' or 'actions'")
    if not img_keys:
        errors.append("features missing an image/video key")
    if expected_camera_key and expected_camera_key not in feats:
        errors.append(f"features missing expected camera key '{expected_camera_key}'")
    if int(info.get("total_episodes", 0)) <= 0 or int(info.get("total_frames", 0)) <= 0:
        errors.append("total_episodes and total_frames must be > 0")
    if not (root / "data").is_dir():
        errors.append(f"missing data directory under {root}")

    return {
        "ok": len(errors) == 0,
        "root": str(root),
        "codebase_version": info.get("codebase_version"),
        "total_episodes": int(info.get("total_episodes", 0)),
        "total_frames": int(info.get("total_frames", 0)),
        "feature_keys": sorted(feats.keys()),
        "errors": errors,
    }


def _render_slurm_script(
    *,
    job_name: str,
    account: str,
    partition: str,
    gpus: int,
    time_limit: str,
    commands: list[str],
    env_vars: dict[str, str],
) -> str:
    exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env_vars.items())
    body = "\n".join(commands)
    return (
        "#!/bin/bash\n"
        f"#SBATCH --job-name={job_name}\n"
        f"#SBATCH --account={account}\n"
        f"#SBATCH --partition={partition}\n"
        f"#SBATCH --gres=gpu:{gpus}\n"
        "#SBATCH --cpus-per-task=8\n"
        "#SBATCH --mem=64G\n"
        f"#SBATCH --time={time_limit}\n"
        "set -euo pipefail\n\n"
        f"{exports}\n\n"
        f"{body}\n"
    )


def generate_training_commands(
    model: str,
    *,
    repo_id: str,
    demo_dir: str | Path,
    out_dir: str | Path,
    steps: int = 5000,
    batch_size: int = 32,
    hf_prefix: str = "v2/vla/r0",
    hf_repo: str = "ShayManor/Spec2MPC",
    partition: str = "gpu",
    account: str = "scholar",
    gpus: int = 1,
    time_limit: str = "04:00:00",
    smolvla_spec: SmolVLASpecConfig | None = None,
) -> dict[str, Any]:
    """Generate HF, Colab, and Scholar Slurm training commands WITHOUT executing training."""
    if model not in ("pi05", "smolvla", "both"):
        raise ValueError(f"unsupported model '{model}', expected 'pi05', 'smolvla', or 'both'")

    out: dict[str, Any] = {}
    if model in ("pi05", "both"):
        pi_cmds = {
            "lerobot_export": f"VLA_REPO={shlex.quote(repo_id)} python -m spec2mpc.baselines.vla_v2.modal_train lerobot {shlex.quote(str(demo_dir))}",
            "norm_stats": f"VLA_REPO={shlex.quote(repo_id)} python -m spec2mpc.baselines.vla_v2.modal_train norm",
            "colab_train": f"VLA_REPO={shlex.quote(repo_id)} BATCH={batch_size} python -m spec2mpc.baselines.vla_v2.modal_train train {steps}",
            "hf_sync": f"python -m spec2mpc.baselines.vla_v2.modal_train sync {shlex.quote(hf_prefix)} --once",
            "hf_restore": f"python -m spec2mpc.baselines.vla_v2.modal_train restore {shlex.quote(hf_prefix)}",
            "serve": f"python -m spec2mpc.baselines.vla_v2.modal_train serve {shlex.quote(str(out_dir))}/checkpoints/pi05_vla_v2/r0/{steps} 8765",
        }
        pi_slurm = _render_slurm_script(
            job_name="spec2mpc_pi05_lora",
            account=account,
            partition=partition,
            gpus=gpus,
            time_limit=time_limit,
            commands=[
                pi_cmds["lerobot_export"],
                pi_cmds["norm_stats"],
                pi_cmds["colab_train"],
                pi_cmds["hf_sync"],
            ],
            env_vars={
                "VLA_REPO": repo_id,
                "BATCH": str(batch_size),
                "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9",
            },
        )
        out["pi05"] = {"commands": pi_cmds, "slurm_script": pi_slurm}

    if model in ("smolvla", "both"):
        spec = smolvla_spec or SmolVLASpecConfig(steps=steps, batch_size=batch_size)
        train_cli = build_lerobot_train_cli(
            spec,
            repo_id=repo_id,
            output_dir=Path(out_dir) / "smolvla_ckpt",
            job_name="spec2mpc_smolvla",
            seed=0,
        )
        train_cmd = " ".join(shlex.quote(t) for t in train_cli)
        convert_cmd = (
            "python -c "
            + shlex.quote(
                f"from spec2mpc.baselines.vla_v2.smolvla import convert_spec2mpc_to_lerobot; "
                f"convert_spec2mpc_to_lerobot({str(demo_dir)!r}, {repo_id!r})"
            )
        )
        hf_upload_cmd = (
            f"huggingface-cli upload {shlex.quote(hf_repo)} "
            f"{shlex.quote(str(Path(out_dir) / 'smolvla_ckpt'))} {shlex.quote(hf_prefix + '/smolvla')} --repo-type dataset"
        )
        smol_cmds = {
            "lerobot_export": convert_cmd,
            "colab_train": train_cmd,
            "hf_sync": hf_upload_cmd,
            "serve": f"lerobot-policy-server --policy.path={shlex.quote(str(Path(out_dir) / 'smolvla_ckpt'))}",
        }
        smol_slurm = _render_slurm_script(
            job_name="spec2mpc_smolvla",
            account=account,
            partition=partition,
            gpus=gpus,
            time_limit=time_limit,
            commands=[convert_cmd, train_cmd, hf_upload_cmd],
            env_vars={"TOKENIZERS_PARALLELISM": "false"},
        )
        out["smolvla"] = {"commands": smol_cmds, "slurm_script": smol_slurm}

    return out


def _write_synthetic_smoke_demos(base_dir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Create tiny multi-embodiment + Meta-World-like synthetic demos and approved reviews."""
    demo_dir = base_dir / "demos"
    ep_dir = demo_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    reviews_dir = base_dir / "reviews"
    reviews_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "metaworld/reach_train_0",
            "arm",
            RobotSpec(
                family="arm",
                name="sawyer",
                mjcf_path="metaworld:sawyer_xyz_base",
                params={},
                frames=["base", "ee"],
                actuators=["dx", "dy", "dz", "gripper"],
                limits={},
                floors={},
                runtime={"control_rate_hz": 20.0},
                perception={},
            ),
            7,
            4,
            "Reach the target position on the table.",
            "generated",
        ),
        (
            "barn/world_12_train",
            "rover2d",
            RobotSpec(
                family="rover2d",
                name="rover2d",
                mjcf_path="rover2d.xml",
                params={},
                frames=["base"],
                actuators=["v", "w"],
                limits={},
                floors={},
                runtime={"control_rate_hz": 100.0},
                perception={},
            ),
            3,
            2,
            "Navigate around the obstacles to the goal region.",
            "generated",
        ),
    ]

    rng = np.random.default_rng(42)
    review_lines: list[str] = []
    tasks: list[dict[str, Any]] = []
    t_steps = 6
    for task_id, family, robot, nq, nu, cmd, source in specs:
        stem = task_id.replace("/", "__") + "__s0"
        states = rng.normal(0.0, 0.5, size=(t_steps, nq)).astype(np.float32)
        actions = rng.normal(0.5, 0.25, size=(t_steps, nu)).astype(np.float32)
        images = rng.integers(0, 255, size=(t_steps, IMG_PX, IMG_PX, 3), dtype=np.uint8)
        np.savez_compressed(ep_dir / f"{stem}.npz", state=states, actions=actions, images=images)
        meta = {
            "task_id": task_id,
            "seed": 0,
            "family": family,
            "robot": robot.name,
            "embodiment": embodiment(robot),
            "source": source,
            "command": cmd,
            "prompt": prompt_text(cmd, robot),
            "hold": hold_steps(robot),
            "status": "done",
            "n_frames": t_steps,
            "kept": True,
        }
        (ep_dir / f"{stem}.json").write_text(json.dumps(meta))
        review_lines.append(json.dumps({"task_id": task_id, "verdict": "approve"}))
        tasks.append({"task_id": task_id, "robot": robot, "command": cmd, "nq": nq, "nu": nu})

    (reviews_dir / "approved.jsonl").write_text("\n".join(review_lines) + "\n")
    return demo_dir, reviews_dir, tasks


def run_smoke_check(
    model: str = "both",
    *,
    pi05_config: str | Path | None = None,
    smolvla_config: str | Path | None = None,
) -> dict[str, Any]:
    """Run offline E2E smoke check in a temp dir: record -> norm -> pack -> config -> 5-seed inference."""
    with tempfile.TemporaryDirectory(prefix="vla_v2_smoke_") as tmp:
        base = Path(tmp)
        demo_dir, reviews_dir, tasks = _write_synthetic_smoke_demos(base)

        # 1) Record & schema validation + zero-leakage guard verification
        demo_report = validate_demo_dir(demo_dir, require_images=True, check_holdout=True, forbid_mt10=True)
        if not demo_report["ok"]:
            raise RuntimeError(f"smoke demo validation failed: {demo_report['errors']}")
        leak_msg = is_holdout_leak({"embodiment": "quadruped/spot", "task_id": "spot_walk"})
        if leak_msg is None:
            raise RuntimeError("holdout leak detector failed to flag quadruped/spot")

        # 2) Norm computation & round-trip check
        stats = compute_stats(demo_dir)
        norm_report = validate_norm_stats(
            demo_dir / "norm.json", expected_embodiments=set(demo_report["embodiments"])
        )
        if not norm_report["ok"]:
            raise RuntimeError(f"smoke norm validation failed: {norm_report['errors']}")

        for t in tasks:
            emb = embodiment(t["robot"])
            raw_q = np.ones((2, t["nq"]), dtype=np.float32) * 0.25
            raw_a = np.ones((2, t["nu"]), dtype=np.float32) * 0.75
            nq_pad = normalize_state(stats, emb, raw_q)
            na_pad = normalize_actions(stats, emb, raw_a)
            assert nq_pad.shape == (2, STATE_DIM) and na_pad.shape == (2, ACTION_DIM)
            np.testing.assert_allclose(denormalize_actions(stats, emb, na_pad), raw_a, atol=1e-5)

        # 3) LeRobot dataset pack & validation
        lr_export = convert_spec2mpc_to_lerobot(
            demo_dir,
            "spec2mpc/smoke_vla_v2",
            out_dir=base / "lerobot_export",
            stats=stats,
            reviews_dir=reviews_dir,
            use_lerobot_writer=False,
        )
        lr_report = validate_lerobot_export(lr_export["root"], expected_camera_key=DEFAULT_CAMERA_KEY)
        if not lr_report["ok"]:
            raise RuntimeError(f"smoke LeRobot export validation failed: {lr_report['errors']}")

        # 4) Config build & dry-run training command generation
        smol_spec = (
            load_smolvla_spec_config(smolvla_config)
            if smolvla_config is not None and Path(smolvla_config).is_file()
            else SmolVLASpecConfig()
        )
        pi_cfg_loaded = (
            yaml.safe_load(Path(pi05_config).read_text())
            if pi05_config is not None and Path(pi05_config).is_file()
            else {"model": {"action_horizon": HORIZON}}
        )
        commands = generate_training_commands(
            model,
            repo_id="spec2mpc/smoke_vla_v2",
            demo_dir=demo_dir,
            out_dir=base / "train_out",
            steps=100,
            batch_size=8,
            smolvla_spec=smol_spec,
        )

        # 5) Inference loop (pi0.5 VLAExecutor + SmolVLA SmolVLAExecutor) across EVAL_SEEDS=(0,1,2,3,4)
        class _DeterministicStubPolicy:
            def infer(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
                assert obs["observation/state"].shape == (STATE_DIM,)
                assert obs["observation/image"].shape == (IMG_PX, IMG_PX, 3)
                assert isinstance(obs["prompt"], str) and ":" in obs["prompt"]
                return {"actions": np.zeros((HORIZON, ACTION_DIM), dtype=np.float32)}

        stub = _DeterministicStubPolicy()
        eval_summaries: dict[str, list[dict[str, Any]]] = {}

        def _rollout(executor: Any, task: dict[str, Any], seed: int) -> dict[str, Any]:
            sc = Scene([], np.zeros((IMG_PX, IMG_PX, 3), dtype=np.uint8), 0.0)
            src = executor.act(task["command"], task["robot"], sc, None)
            chunk = src.next_chunk(sc, np.zeros(task["nq"], dtype=np.float32))
            expected_rows = HORIZON * hold_steps(task["robot"])
            assert chunk.shape == (expected_rows, task["nu"])
            return {
                "success": True,
                "final_success": True,
                "score": 1.0,
                "collisions": 0,
                "min_clearance_m": 0.25,
                "metadata": {"chunk_rows": int(chunk.shape[0]), "horizon": HORIZON},
            }

        if model in ("pi05", "both"):
            pi_adapter = VLABaselineAdapter(VLAExecutor(stub, stats), model_family="pi05", eval_seeds=EVAL_SEEDS)
            eval_summaries["pi05"] = pi_adapter.evaluate_5seed(tasks, _rollout, benchmark="smoke")
        if model in ("smolvla", "both"):
            smol_adapter = VLABaselineAdapter(
                SmolVLAExecutor(stub, stats, n_action_steps=smol_spec.n_action_steps),
                model_family="smolvla",
                eval_seeds=EVAL_SEEDS,
            )
            eval_summaries["smolvla"] = smol_adapter.evaluate_5seed(tasks, _rollout, benchmark="smoke")

        return {
            "ok": True,
            "model": model,
            "steps_verified": ["record", "norm", "dataset-pack", "config-build", "inference-loop"],
            "demo_report": demo_report,
            "norm_report": norm_report,
            "lerobot_export": lr_report,
            "pi05_config_horizon": pi_cfg_loaded.get("model", {}).get("action_horizon", HORIZON),
            "generated_command_models": sorted(commands.keys()),
            "eval_episodes_per_model": {k: len(v) for k, v in eval_summaries.items()},
            "eval_seeds": list(EVAL_SEEDS),
            "plan_seeds": list(PLAN_SEEDS),
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Spec2MPC VLA (pi0.5 + SmolVLA) training-readiness & preflight CLI.")
    ap.add_argument("--model", choices=("pi05", "smolvla", "both"), default="both")
    ap.add_argument("--demo-dir", type=Path, default=None)
    ap.add_argument("--norm-path", type=Path, default=None)
    ap.add_argument("--lerobot-dir", type=Path, default=None)
    ap.add_argument("--pi05-config", type=Path, default=Path("configs/v2/baselines/vla_pi05.yaml"))
    ap.add_argument("--smolvla-config", type=Path, default=Path("configs/v2/baselines/vla_smolvla.yaml"))
    ap.add_argument("--holdout-check", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--forbid-mt10", action="store_true")
    ap.add_argument("--smoke-check", action="store_true")
    ap.add_argument("--emit-commands", action="store_true")
    ap.add_argument("--repo-id", default="spec2mpc/vla_v2_r0")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/vla_train"))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    result: dict[str, Any] = {"ok": True, "model": args.model}

    if args.smoke_check:
        result["smoke_check"] = run_smoke_check(
            args.model,
            pi05_config=args.pi05_config,
            smolvla_config=args.smolvla_config,
        )
        result["ok"] = result["ok"] and bool(result["smoke_check"]["ok"])

    if args.demo_dir is not None:
        demo_rep = validate_demo_dir(
            args.demo_dir,
            check_holdout=args.holdout_check,
            forbid_mt10=args.forbid_mt10,
        )
        result["demo_validation"] = demo_rep
        result["ok"] = result["ok"] and bool(demo_rep["ok"])
        norm_p = args.norm_path or (args.demo_dir / "norm.json")
        if norm_p.exists():
            norm_rep = validate_norm_stats(
                norm_p,
                expected_embodiments=set(demo_rep["embodiments"]),
                check_holdout=args.holdout_check,
            )
            result["norm_validation"] = norm_rep
            result["ok"] = result["ok"] and bool(norm_rep["ok"])
    elif args.norm_path is not None:
        norm_rep = validate_norm_stats(args.norm_path, check_holdout=args.holdout_check)
        result["norm_validation"] = norm_rep
        result["ok"] = result["ok"] and bool(norm_rep["ok"])

    if args.lerobot_dir is not None:
        lr_rep = validate_lerobot_export(args.lerobot_dir)
        result["lerobot_validation"] = lr_rep
        result["ok"] = result["ok"] and bool(lr_rep["ok"])

    if args.emit_commands:
        smol_spec = (
            load_smolvla_spec_config(args.smolvla_config)
            if args.smolvla_config.is_file()
            else SmolVLASpecConfig(steps=args.steps, batch_size=args.batch_size)
        )
        result["commands"] = generate_training_commands(
            args.model,
            repo_id=args.repo_id,
            demo_dir=args.demo_dir or Path("data/v2/vla/r0"),
            out_dir=args.out_dir,
            steps=args.steps,
            batch_size=args.batch_size,
            smolvla_spec=smol_spec,
        )

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(f"VLA train_prep [{args.model}]: {status}")
        if "smoke_check" in result:
            sc = result["smoke_check"]
            print("  smoke_check steps:", " -> ".join(sc["steps_verified"]))
            print("  eval_episodes_per_model:", sc["eval_episodes_per_model"])
        for key in ("demo_validation", "norm_validation", "lerobot_validation"):
            if key in result and not result[key]["ok"]:
                print(f"  {key} errors:", result[key]["errors"])

    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

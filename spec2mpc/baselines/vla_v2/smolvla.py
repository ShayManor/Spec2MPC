"""SmolVLA (Hugging Face LeRobot) baseline adapter for Spec2MPC multi-embodiment tasks.

Provides:
1. `SmolVLASpecConfig` and `build_smolvla_config()` for official LeRobot `SmolVLAConfig` construction
   (with lazy `lerobot` imports so Mac `.venv` offline tests run without `lerobot` installed).
2. `convert_spec2mpc_to_lerobot()` reusing `vla_v2.dataset` per-embodiment z-scoring, 32-D padding,
   embodiment tags, and approved-card filtering to export dot-delimited LeRobot datasets.
3. `SmolVLAChunks`, `SmolVLAExecutor`, `LocalSmolVLAPolicy`, and `VLABaselineAdapter` matching the
   `VLAExecutor` / `ActionChunkSource` protocols for local or HTTP `RemotePolicy` closed-loop
   rollouts and deterministic 5-seed evaluation (`EVAL_SEEDS = (0, 1, 2, 3, 4)`).
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from spec2mpc.baselines.vla_v2.dataset import (
    ACTION_DIM,
    HORIZON,
    IMG_PX,
    REVIEWS_DIR,
    STATE_DIM,
    VLA_HZ,
    approved_ids,
    compute_stats,
    denormalize_actions,
    embodiment,
    episodes,
    hold_steps,
    normalize_actions,
    normalize_state,
    prompt_text,
)
from spec2mpc.baselines.vla_v2.executor import Policy, RemotePolicy
from spec2mpc.core import ExecutorError, RobotSpec, Scene

EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
PLAN_SEEDS: tuple[int, ...] = (100, 101)

SMOLVLA_BASE_MODEL_ID = "lerobot/smolvla_base"
SMOLVLM2_BACKBONE_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

DEFAULT_CAMERA_KEY = "observation.images.base"
DEFAULT_STATE_KEY = "observation.state"
DEFAULT_ACTION_KEY = "action"
SMOLVLA_RESIZE_HW: tuple[int, int] = (512, 512)

FORBIDDEN_UNSEEN_ROBOTS = frozenset({"spot", "ur5e", "omni"})
NONCOMMERCIAL_SOURCES = frozenset({"locomujoco", "scenarionet"})
_UNSEEN_RE = re.compile(r"(^|[^a-z0-9])(spot|ur5e|omni)([^a-z0-9]|$)", re.IGNORECASE)


def validate_disjoint_eval_seeds(
    eval_seeds: tuple[int, ...] | list[int],
    plan_seeds: tuple[int, ...] = PLAN_SEEDS,
) -> tuple[int, ...]:
    """Validate that evaluation seeds are non-empty and strictly disjoint from planning seeds."""
    seeds = tuple(int(s) for s in eval_seeds)
    if not seeds:
        raise ValueError("eval_seeds must not be empty")
    overlap = set(seeds) & set(plan_seeds)
    if overlap:
        raise ValueError(f"evaluation seeds {sorted(overlap)} overlap planning seeds {sorted(plan_seeds)}")
    return seeds


def is_holdout_leak(meta: dict[str, Any], forbidden_robots: frozenset[str] = FORBIDDEN_UNSEEN_ROBOTS) -> str | None:
    """Return a violation reason if a demo metadata row touches a held-out robot or noncommercial source."""
    src = str(meta.get("source", "")).lower()
    if src in NONCOMMERCIAL_SOURCES:
        return f"noncommercial_source:{src}"
    fields = (
        str(meta.get("embodiment", "")),
        str(meta.get("robot", "")),
        str(meta.get("task_id", "")),
        str(meta.get("prompt", "")),
        str(meta.get("command", "")),
        str(meta.get("mjcf_path", "")),
    )
    for text in fields:
        m = _UNSEEN_RE.search(text)
        if m and m.group(2).lower() in forbidden_robots:
            return f"heldout_embodiment:{m.group(2).lower()}"
    return None


@dataclass(frozen=True)
class SmolVLASpecConfig:
    """YAML-serializable specification mirroring LeRobot's `SmolVLAConfig`."""

    pretrained_path: str = SMOLVLA_BASE_MODEL_ID
    vlm_model_name: str = SMOLVLM2_BACKBONE_ID
    chunk_size: int = 50
    n_action_steps: int = HORIZON
    max_state_dim: int = STATE_DIM
    max_action_dim: int = ACTION_DIM
    resize_imgs_with_padding: tuple[int, int] = SMOLVLA_RESIZE_HW
    empty_cameras: int = 0
    tokenizer_max_length: int = 48
    num_steps: int = 10
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    train_state_proj: bool = True
    load_vlm_weights: bool = True
    num_vlm_layers: int = 16
    self_attn_every_n_layers: int = 2
    expert_width_multiplier: float = 0.75
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10.0
    scheduler_warmup_steps: int = 1000
    scheduler_decay_steps: int = 30000
    scheduler_decay_lr: float = 2.5e-6
    batch_size: int = 64
    steps: int = 100000
    camera_key: str = DEFAULT_CAMERA_KEY
    eval_seeds: tuple[int, ...] = EVAL_SEEDS

    def __post_init__(self) -> None:
        if self.n_action_steps <= 0 or self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) must be in [1, chunk_size ({self.chunk_size})]"
            )
        if self.max_state_dim != STATE_DIM or self.max_action_dim != ACTION_DIM:
            raise ValueError(
                f"Spec2MPC requires max_state_dim={STATE_DIM} and max_action_dim={ACTION_DIM}, "
                f"got ({self.max_state_dim}, {self.max_action_dim})"
            )
        validate_disjoint_eval_seeds(self.eval_seeds, PLAN_SEEDS)


def load_smolvla_spec_config(yaml_path: str | Path | None = None, **overrides: Any) -> SmolVLASpecConfig:
    """Load `SmolVLASpecConfig` from a Spec2MPC YAML file (`configs/v2/baselines/vla_smolvla.yaml`)."""
    params: dict[str, Any] = {}
    if yaml_path is not None:
        raw = yaml.safe_load(Path(yaml_path).read_text()) or {}
        model_sec = raw.get("model", {})
        train_sec = raw.get("training", {})
        data_sec = raw.get("data", {})
        eval_sec = raw.get("evaluation", {})
        mapping = {
            "pretrained_path": model_sec.get("pretrained_path"),
            "vlm_model_name": model_sec.get("vlm_model_name"),
            "chunk_size": model_sec.get("chunk_size"),
            "n_action_steps": model_sec.get("n_action_steps"),
            "max_state_dim": model_sec.get("max_state_dim"),
            "max_action_dim": model_sec.get("max_action_dim"),
            "resize_imgs_with_padding": (
                tuple(model_sec["resize_imgs_with_padding"])
                if model_sec.get("resize_imgs_with_padding") is not None
                else None
            ),
            "empty_cameras": model_sec.get("empty_cameras"),
            "tokenizer_max_length": model_sec.get("tokenizer_max_length"),
            "num_steps": model_sec.get("num_flow_steps"),
            "freeze_vision_encoder": train_sec.get("freeze_vision_encoder"),
            "train_expert_only": train_sec.get("train_expert_only"),
            "train_state_proj": train_sec.get("train_state_proj"),
            "load_vlm_weights": train_sec.get("load_vlm_weights"),
            "num_vlm_layers": model_sec.get("num_vlm_layers"),
            "self_attn_every_n_layers": model_sec.get("self_attn_every_n_layers"),
            "expert_width_multiplier": model_sec.get("expert_width_multiplier"),
            "optimizer_lr": train_sec.get("optimizer_lr"),
            "optimizer_betas": (
                tuple(train_sec["optimizer_betas"]) if train_sec.get("optimizer_betas") is not None else None
            ),
            "optimizer_eps": train_sec.get("optimizer_eps"),
            "optimizer_weight_decay": train_sec.get("optimizer_weight_decay"),
            "optimizer_grad_clip_norm": train_sec.get("optimizer_grad_clip_norm"),
            "scheduler_warmup_steps": train_sec.get("scheduler_warmup_steps"),
            "scheduler_decay_steps": train_sec.get("scheduler_decay_steps"),
            "scheduler_decay_lr": train_sec.get("scheduler_decay_lr"),
            "batch_size": train_sec.get("batch_size"),
            "steps": train_sec.get("steps"),
            "camera_key": data_sec.get("camera_key"),
            "eval_seeds": tuple(eval_sec["eval_seeds"]) if eval_sec.get("eval_seeds") is not None else None,
        }
        params.update({k: v for k, v in mapping.items() if v is not None})
    params.update({k: v for k, v in overrides.items() if v is not None})
    return SmolVLASpecConfig(**params)


def build_smolvla_config(
    spec: SmolVLASpecConfig | None = None,
    *,
    input_features: dict[str, Any] | None = None,
    output_features: dict[str, Any] | None = None,
    img_size: int = IMG_PX,
) -> Any:
    """Build an official `lerobot.policies.smolvla.configuration_smolvla.SmolVLAConfig` (lazy import)."""
    spec = spec or SmolVLASpecConfig()
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    in_feats = input_features or {
        spec.camera_key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, img_size, img_size)),
        DEFAULT_STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(spec.max_state_dim,)),
    }
    out_feats = output_features or {
        DEFAULT_ACTION_KEY: PolicyFeature(type=FeatureType.ACTION, shape=(spec.max_action_dim,)),
    }
    cfg = SmolVLAConfig(
        n_obs_steps=1,
        chunk_size=spec.chunk_size,
        n_action_steps=spec.n_action_steps,
        max_state_dim=spec.max_state_dim,
        max_action_dim=spec.max_action_dim,
        resize_imgs_with_padding=spec.resize_imgs_with_padding,
        empty_cameras=spec.empty_cameras,
        tokenizer_max_length=spec.tokenizer_max_length,
        num_steps=spec.num_steps,
        freeze_vision_encoder=spec.freeze_vision_encoder,
        train_expert_only=spec.train_expert_only,
        train_state_proj=spec.train_state_proj,
        optimizer_lr=spec.optimizer_lr,
        optimizer_betas=spec.optimizer_betas,
        optimizer_eps=spec.optimizer_eps,
        optimizer_weight_decay=spec.optimizer_weight_decay,
        optimizer_grad_clip_norm=spec.optimizer_grad_clip_norm,
        scheduler_warmup_steps=spec.scheduler_warmup_steps,
        scheduler_decay_steps=spec.scheduler_decay_steps,
        scheduler_decay_lr=spec.scheduler_decay_lr,
        vlm_model_name=spec.vlm_model_name,
        load_vlm_weights=spec.load_vlm_weights,
        num_vlm_layers=spec.num_vlm_layers,
        self_attn_every_n_layers=spec.self_attn_every_n_layers,
        expert_width_multiplier=spec.expert_width_multiplier,
        input_features=in_feats,
        output_features=out_feats,
    )
    cfg.validate_features()
    return cfg


def build_lerobot_train_cli(
    spec: SmolVLASpecConfig,
    repo_id: str,
    output_dir: str | Path,
    *,
    dataset_root: str | Path | None = None,
    job_name: str = "spec2mpc_smolvla",
    seed: int = 0,
    push_to_hub: bool = False,
) -> list[str]:
    """Generate the official `lerobot-train` CLI command without executing training."""
    cmd = [
        "lerobot-train",
        f"--policy.path={spec.pretrained_path}",
        f"--dataset.repo_id={repo_id}",
        f"--output_dir={output_dir}",
        f"--job_name={job_name}",
        f"--batch_size={spec.batch_size}",
        f"--steps={spec.steps}",
        f"--seed={seed}",
        f"--policy.chunk_size={spec.chunk_size}",
        f"--policy.n_action_steps={spec.n_action_steps}",
        f"--policy.max_state_dim={spec.max_state_dim}",
        f"--policy.max_action_dim={spec.max_action_dim}",
        f"--policy.num_steps={spec.num_steps}",
        f"--policy.freeze_vision_encoder={str(spec.freeze_vision_encoder).lower()}",
        f"--policy.train_expert_only={str(spec.train_expert_only).lower()}",
        f"--policy.train_state_proj={str(spec.train_state_proj).lower()}",
        f"--policy.optimizer_lr={spec.optimizer_lr}",
        f"--policy.scheduler_warmup_steps={spec.scheduler_warmup_steps}",
        f"--policy.scheduler_decay_steps={spec.scheduler_decay_steps}",
        f"--policy.scheduler_decay_lr={spec.scheduler_decay_lr}",
        f"--policy.push_to_hub={str(push_to_hub).lower()}",
    ]
    if dataset_root is not None:
        cmd.append(f"--dataset.root={dataset_root}")
    return cmd


def _load_episode_images(npz_path: Path, z: Any) -> np.ndarray:
    """Load RGB frames from `.npz` (`images` key) or companion `.img.npy` (closed_loop.py layout)."""
    if "images" in z.files:
        return np.asarray(z["images"], np.uint8)
    img_npy = Path(str(npz_path).replace(".npz", ".img.npy"))
    if img_npy.exists():
        return np.asarray(np.load(img_npy), np.uint8)
    raise FileNotFoundError(f"Neither 'images' in {npz_path} nor {img_npy} found")


def _try_import_lerobot_dataset() -> Any | None:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset
    except ImportError:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

            return LeRobotDataset
        except ImportError:
            return None


def _write_offline_lerobot_export(
    root: Path,
    repo_id: str,
    eps: list[tuple[dict, Path]],
    stats: dict,
    camera_key: str,
) -> tuple[int, tuple[int, int, int]]:
    """Write a LeRobot v2.1-compatible dataset directory when `lerobot` is not installed."""
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    task_to_idx: dict[str, int] = {}
    ep_rows: list[str] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    img_shape: tuple[int, int, int] | None = None
    total_frames = 0

    for ep_idx, (meta, npz_path) in enumerate(eps):
        with np.load(npz_path) as z:
            images = _load_episode_images(npz_path, z)
            if img_shape is None:
                img_shape = (int(images.shape[1]), int(images.shape[2]), int(images.shape[3]))
            s = normalize_state(stats, meta["embodiment"], z["state"][:, :STATE_DIM]).astype(np.float32)
            a = normalize_actions(stats, meta["embodiment"], z["actions"][:, :ACTION_DIM]).astype(np.float32)
        task_text = str(meta["prompt"])
        if task_text not in task_to_idx:
            task_to_idx[task_text] = len(task_to_idx)
        n_frames = len(a)
        total_frames += n_frames
        all_states.append(s)
        all_actions.append(a)
        np.savez_compressed(
            root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.npz",
            **{
                camera_key: images,
                DEFAULT_STATE_KEY: s,
                DEFAULT_ACTION_KEY: a,
                "task_index": np.full((n_frames,), task_to_idx[task_text], dtype=np.int64),
                "episode_index": np.full((n_frames,), ep_idx, dtype=np.int64),
                "frame_index": np.arange(n_frames, dtype=np.int64),
                "timestamp": (np.arange(n_frames, dtype=np.float32) / float(VLA_HZ)),
            },
        )
        ep_rows.append(
            json.dumps(
                {
                    "episode_index": ep_idx,
                    "tasks": [task_text],
                    "length": n_frames,
                    "task_id": meta["task_id"],
                    "embodiment": meta["embodiment"],
                    "family": meta.get("family", meta["embodiment"].split("/")[0]),
                    "seed": int(meta.get("seed", 0)),
                }
            )
        )

    assert img_shape is not None
    info = {
        "codebase_version": "v2.1",
        "repo_id": repo_id,
        "robot_type": "multi",
        "fps": int(VLA_HZ),
        "total_episodes": len(eps),
        "total_frames": total_frames,
        "total_tasks": len(task_to_idx),
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.npz",
        "features": {
            camera_key: {
                "dtype": "image",
                "shape": list(img_shape),
                "names": ["height", "width", "channel"],
            },
            DEFAULT_STATE_KEY: {"dtype": "float32", "shape": [STATE_DIM], "names": ["state"]},
            DEFAULT_ACTION_KEY: {"dtype": "float32", "shape": [ACTION_DIM], "names": ["action"]},
        },
    }
    st_cat = np.concatenate(all_states, axis=0)
    ac_cat = np.concatenate(all_actions, axis=0)
    ds_stats = {
        DEFAULT_STATE_KEY: {
            "mean": st_cat.mean(0).tolist(),
            "std": np.maximum(st_cat.std(0), 1e-6).tolist(),
            "min": st_cat.min(0).tolist(),
            "max": st_cat.max(0).tolist(),
        },
        DEFAULT_ACTION_KEY: {
            "mean": ac_cat.mean(0).tolist(),
            "std": np.maximum(ac_cat.std(0), 1e-6).tolist(),
            "min": ac_cat.min(0).tolist(),
            "max": ac_cat.max(0).tolist(),
        },
        "embodiment_norm": stats,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (root / "meta" / "stats.json").write_text(json.dumps(ds_stats, indent=2))
    (root / "meta" / "episodes.jsonl").write_text("\n".join(ep_rows) + "\n")
    task_rows = [json.dumps({"task_index": idx, "task": txt}) for txt, idx in task_to_idx.items()]
    (root / "meta" / "tasks.jsonl").write_text("\n".join(task_rows) + "\n")
    return total_frames, img_shape


def convert_spec2mpc_to_lerobot(
    demo_dir: str | Path,
    repo_id: str,
    *,
    out_dir: str | Path | None = None,
    stats: dict | None = None,
    reviews_dir: str | Path = REVIEWS_DIR,
    require_approved: bool = True,
    exclude_embodiments: frozenset[str] | set[str] = FORBIDDEN_UNSEEN_ROBOTS,
    camera_key: str = DEFAULT_CAMERA_KEY,
    use_lerobot_writer: bool | None = None,
) -> dict[str, Any]:
    """Convert Spec2MPC demos into a LeRobot dataset formatted for SmolVLA.

    Reuses `vla_v2.dataset` per-embodiment z-scoring and 32-D padding, enforces approved-card
    filtering (when `require_approved=True`) and unseen-embodiment holdout exclusion.
    """
    ids = approved_ids(reviews_dir) if require_approved else None
    eps = episodes(demo_dir, ids)
    if not eps:
        raise ValueError(
            f"no {'approved ' if require_approved else ''}episodes in {demo_dir}"
            + (f" ({len(ids or ())} approved cards in {reviews_dir})" if require_approved else "")
        )

    forb = frozenset(str(x).lower() for x in exclude_embodiments)
    for meta, _ in eps:
        leak = is_holdout_leak(meta, forb)
        if leak is not None:
            raise ValueError(f"holdout leakage detected in {meta.get('task_id')}: {leak}")

    stats = stats or compute_stats(demo_dir, ids)
    embodiments = sorted({m["embodiment"] for m, _ in eps})

    lr_cls = None if use_lerobot_writer is False else _try_import_lerobot_dataset()
    if use_lerobot_writer is True and lr_cls is None:
        raise ImportError("lerobot package is required when use_lerobot_writer=True")

    if lr_cls is not None:
        with np.load(eps[0][1]) as z0:
            im0 = _load_episode_images(eps[0][1], z0)
            img_shape = (int(im0.shape[1]), int(im0.shape[2]), int(im0.shape[3]))
        create_kw: dict[str, Any] = {
            "repo_id": repo_id,
            "robot_type": "multi",
            "fps": int(VLA_HZ),
            "features": {
                camera_key: {
                    "dtype": "image",
                    "shape": img_shape,
                    "names": ["height", "width", "channel"],
                },
                DEFAULT_STATE_KEY: {"dtype": "float32", "shape": (STATE_DIM,), "names": ["state"]},
                DEFAULT_ACTION_KEY: {"dtype": "float32", "shape": (ACTION_DIM,), "names": ["action"]},
            },
            "image_writer_threads": 4,
            "image_writer_processes": 0,
        }
        if out_dir is not None:
            create_kw["root"] = str(out_dir)
        ds = lr_cls.create(**create_kw)
        total_frames = 0
        for meta, npz_path in eps:
            with np.load(npz_path) as z:
                images = _load_episode_images(npz_path, z)
                s = normalize_state(stats, meta["embodiment"], z["state"][:, :STATE_DIM]).astype(np.float32)
                a = normalize_actions(stats, meta["embodiment"], z["actions"][:, :ACTION_DIM]).astype(np.float32)
            for k in range(len(a)):
                ds.add_frame(
                    {
                        camera_key: images[k],
                        DEFAULT_STATE_KEY: s[k],
                        DEFAULT_ACTION_KEY: a[k],
                        "task": str(meta["prompt"]),
                    }
                )
            ds.save_episode()
            total_frames += len(a)
        root = Path(ds.root)
        writer_mode = "lerobot"
    else:
        if out_dir is None:
            base = Path(os.environ.get("HF_LEROBOT_HOME", Path(demo_dir) / "lerobot_smolvla"))
            root = base / repo_id.replace("/", "__")
        else:
            root = Path(out_dir)
        total_frames, img_shape = _write_offline_lerobot_export(root, repo_id, eps, stats, camera_key)
        writer_mode = "offline_v21"

    return {
        "repo_id": repo_id,
        "root": str(root),
        "writer_mode": writer_mode,
        "n_episodes": len(eps),
        "n_frames": total_frames,
        "embodiments": embodiments,
        "camera_key": camera_key,
        "image_shape": list(img_shape),
        "norm_path": str(Path(demo_dir) / "norm.json"),
    }


def _extract_action_chunk(out: Any) -> np.ndarray:
    """Normalize dict / tensor / ndarray outputs from local or remote VLA policies to [H, ACTION_DIM]."""
    if isinstance(out, dict):
        if "actions" in out:
            arr = out["actions"]
        elif DEFAULT_ACTION_KEY in out:
            arr = out[DEFAULT_ACTION_KEY]
        else:
            raise KeyError(f"policy output missing 'actions' or '{DEFAULT_ACTION_KEY}': {list(out.keys())}")
    else:
        arr = out
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        a = a[0]
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[-1] < ACTION_DIM:
        padded = np.zeros((a.shape[0], ACTION_DIM), dtype=np.float64)
        padded[:, : a.shape[-1]] = a
        return padded
    return a


class LocalSmolVLAPolicy:
    """Lazy-loaded local Hugging Face LeRobot `SmolVLAPolicy` implementing `Policy.infer(obs)`."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        camera_key: str = DEFAULT_CAMERA_KEY,
        device: str = "cpu",
        seed: int = 0,
    ):
        self.checkpoint_dir = str(checkpoint_dir)
        self.camera_key = camera_key
        self.device = device
        self.seed = int(seed)
        self._policy: Any = None
        self._preprocess: Any = None
        self._postprocess: Any = None

    def _ensure_loaded(self) -> None:
        if self._policy is not None:
            return
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

        torch.manual_seed(self.seed)
        self._policy = SmolVLAPolicy.from_pretrained(self.checkpoint_dir).to(self.device)
        self._policy.eval()
        self._preprocess, self._postprocess = make_smolvla_pre_post_processors(self._policy.config)

    def infer(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        self._ensure_loaded()
        import torch

        img = np.asarray(obs["observation/image"], dtype=np.uint8)
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        task = str(obs["prompt"])
        batch = {
            self.camera_key: torch.from_numpy(img).permute(2, 0, 1).float().div(255.0),
            DEFAULT_STATE_KEY: torch.from_numpy(state),
            "task": task,
        }
        if self._preprocess is not None:
            batch = self._preprocess(batch)
        with torch.no_grad():
            chunk = self._policy.predict_action_chunk(batch)
        if self._postprocess is not None:
            chunk = self._postprocess(chunk)
        return {"actions": _extract_action_chunk(chunk).astype(np.float32)}


class SmolVLAChunks:
    """`ActionChunkSource` returned by `SmolVLAExecutor.act(...)`."""

    def __init__(
        self,
        policy: Policy,
        stats: dict[str, Any],
        robot: RobotSpec,
        command: str,
        *,
        n_action_steps: int | None = None,
        seed: int = 0,
    ):
        self.policy = policy
        self.stats = stats
        self.emb = embodiment(robot)
        self.hold = hold_steps(robot)
        self.prompt = prompt_text(command, robot)
        self.n_action_steps = n_action_steps
        self.seed = int(seed)
        self.n_infer = 0

    def next_chunk(self, scene: Scene, qpos: np.ndarray) -> np.ndarray:
        img = scene.image if scene.image is not None else np.zeros((IMG_PX, IMG_PX, 3), np.uint8)
        nq = int(self.stats[self.emb]["nq"])
        q = np.asarray(qpos, dtype=np.float32)[:nq]
        obs = {
            "observation/image": np.asarray(img, np.uint8),
            "observation/state": normalize_state(self.stats, self.emb, q),
            "prompt": self.prompt,
        }
        a = _extract_action_chunk(self.policy.infer(obs))
        if self.n_action_steps is not None:
            a = a[: self.n_action_steps]
        self.n_infer += 1
        return np.repeat(denormalize_actions(self.stats, self.emb, a), self.hold, axis=0)


class SmolVLAExecutor:
    """SmolVLA closed-loop action-chunk Executor matching `VLAExecutor`."""

    name = "smolvla"

    def __init__(
        self,
        policy: Policy,
        stats: dict[str, Any],
        *,
        n_action_steps: int | None = HORIZON,
        seed: int = 0,
    ):
        self.policy = policy
        self.stats = stats
        self.n_action_steps = n_action_steps
        self.seed = int(seed)

    def act(self, command: str, robot: RobotSpec, scene: Scene, feedback: str | None) -> SmolVLAChunks:
        emb = embodiment(robot)
        if emb not in self.stats:
            raise ExecutorError("unknown_embodiment", emb)
        return SmolVLAChunks(
            self.policy,
            self.stats,
            robot,
            command,
            n_action_steps=self.n_action_steps,
            seed=self.seed,
        )


def load_smolvla_executor(
    checkpoint_or_url: str | Path,
    norm_path: str | Path,
    *,
    config_path: str | Path | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> SmolVLAExecutor:
    """Load a `SmolVLAExecutor` backed by HTTP `RemotePolicy` or local `SmolVLAPolicy`."""
    spec = load_smolvla_spec_config(config_path) if config_path is not None else SmolVLASpecConfig()
    stats = json.loads(Path(norm_path).read_text())
    target = str(checkpoint_or_url)
    if target.startswith(("http://", "https://")):
        policy: Policy = RemotePolicy(target)
    else:
        policy = LocalSmolVLAPolicy(target, camera_key=spec.camera_key, device=device, seed=seed)
    return SmolVLAExecutor(policy, stats, n_action_steps=spec.n_action_steps, seed=seed)


def make_vla_episode_record(
    *,
    baseline: str,
    variant: str,
    benchmark: str,
    episode_id: str,
    seed: int,
    success: bool,
    final_success: bool | None,
    score: float,
    collisions: int = 0,
    min_clearance_m: float | None = None,
    wall_s: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized baseline episode dict (shared schema across all Spec2MPC baselines)."""
    validate_disjoint_eval_seeds((seed,), PLAN_SEEDS)
    return {
        "baseline": str(baseline),
        "variant": str(variant),
        "benchmark": str(benchmark),
        "episode_id": str(episode_id),
        "seed": int(seed),
        "success": bool(success),
        "final_success": None if final_success is None else bool(final_success),
        "score": float(score),
        "collisions": int(collisions),
        "min_clearance_m": None if min_clearance_m is None else float(min_clearance_m),
        "wall_s": float(wall_s),
        "api_cost_usd": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "metadata": dict(metadata or {}),
    }


RolloutFn = Callable[[Any, dict[str, Any], int], dict[str, Any]]


class VLABaselineAdapter:
    """Deterministic 5-seed evaluator wrapping either `VLAExecutor` (pi0.5) or `SmolVLAExecutor`."""

    def __init__(
        self,
        executor: Any,
        *,
        model_family: str = "smolvla",
        variant: str | None = None,
        eval_seeds: tuple[int, ...] = EVAL_SEEDS,
    ):
        self.executor = executor
        self.model_family = model_family
        self.variant = variant or (
            "pi0.5 LoRA fine-tuned VLA (20 Hz, 10-step horizon)"
            if model_family == "pi05"
            else "SmolVLA fine-tuned VLA (450M, 20 Hz, 10-step horizon)"
        )
        self.eval_seeds = validate_disjoint_eval_seeds(eval_seeds, PLAN_SEEDS)

    def run_episode(
        self,
        task: dict[str, Any],
        seed: int,
        rollout_fn: RolloutFn,
        *,
        benchmark: str = "spec2mpc",
    ) -> dict[str, Any]:
        validate_disjoint_eval_seeds((seed,), PLAN_SEEDS)
        t0 = time.perf_counter()
        res = rollout_fn(self.executor, task, int(seed))
        wall_s = float(res.get("wall_s", time.perf_counter() - t0))
        robot = task["robot"]
        meta = {
            "model_family": self.model_family,
            "embodiment": embodiment(robot),
            "control_rate_hz": float(robot.runtime.get("control_rate_hz", VLA_HZ)),
            "policy_rate_hz": float(VLA_HZ),
            "hold_steps": hold_steps(robot),
            "action_dim": ACTION_DIM,
            "state_dim": STATE_DIM,
            **dict(res.get("metadata") or {}),
        }
        return make_vla_episode_record(
            baseline="finetuned_vla",
            variant=self.variant,
            benchmark=benchmark,
            episode_id=str(task["task_id"]),
            seed=int(seed),
            success=bool(res["success"]),
            final_success=res.get("final_success", bool(res["success"])),
            score=float(res.get("score", 1.0 if res["success"] else 0.0)),
            collisions=int(res.get("collisions", 0)),
            min_clearance_m=res.get("min_clearance_m"),
            wall_s=wall_s,
            metadata=meta,
        )

    def evaluate_5seed(
        self,
        tasks: list[dict[str, Any]],
        rollout_fn: RolloutFn,
        *,
        benchmark: str = "spec2mpc",
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for task in tasks:
            for seed in self.eval_seeds:
                records.append(self.run_episode(task, seed, rollout_fn, benchmark=benchmark))
        return records


__all__ = [
    "DEFAULT_ACTION_KEY",
    "DEFAULT_CAMERA_KEY",
    "DEFAULT_STATE_KEY",
    "EVAL_SEEDS",
    "FORBIDDEN_UNSEEN_ROBOTS",
    "LocalSmolVLAPolicy",
    "NONCOMMERCIAL_SOURCES",
    "PLAN_SEEDS",
    "SMOLVLA_BASE_MODEL_ID",
    "SMOLVLM2_BACKBONE_ID",
    "SmolVLAChunks",
    "SmolVLAExecutor",
    "SmolVLASpecConfig",
    "VLABaselineAdapter",
    "build_lerobot_train_cli",
    "build_smolvla_config",
    "convert_spec2mpc_to_lerobot",
    "is_holdout_leak",
    "load_smolvla_executor",
    "load_smolvla_spec_config",
    "make_vla_episode_record",
    "validate_disjoint_eval_seeds",
]

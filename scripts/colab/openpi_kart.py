"""pi0 LoRA fine-tune for the VLA baseline: the kart data config and train config, registered into openpi's config
table, and the openpi entry points that use them.

Runs in the openpi venv with cwd = the openpi checkout. Usage:
  python openpi_kart.py norm                      norm stats of the LeRobot dataset REPO_ID
  python openpi_kart.py train STEPS [resume]      LoRA fine-tune; checkpoints under ./checkpoints/pi0_kart_lora/run1
Batch size comes from env BATCH (default 8).
"""
import dataclasses
import os
import pathlib
import sys

import numpy as np

import openpi.models.pi0_config as pi0_config
import openpi.training.config as _config
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
from openpi.policies.libero_policy import _parse_image

NAME = "pi0_kart_lora"
REPO_ID = "spec2mpc/kart_vla"
D_ACTION = 2
HORIZON = 10


@dataclasses.dataclass(frozen=True)
class KartInputs(_transforms.DataTransformFn):
    # one egocentric render as the base image; the wrist slots are zero and masked out
    def __call__(self, data: dict) -> dict:
        img = _parse_image(data["observation/image"])
        out = {"state": data["observation/state"],
               "image": {"base_0_rgb": img, "left_wrist_0_rgb": np.zeros_like(img),
                         "right_wrist_0_rgb": np.zeros_like(img)},
               "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.False_, "right_wrist_0_rgb": np.False_}}
        if "actions" in data:
            out["actions"] = data["actions"]
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class KartOutputs(_transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :D_ACTION])}


@dataclasses.dataclass(frozen=True)
class KartDataConfig(_config.DataConfigFactory):
    # actions are absolute normalized actuator targets, so no delta transform
    def create(self, assets_dirs: pathlib.Path, model_config) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform(
            {"observation/image": "image", "observation/state": "state", "actions": "actions", "prompt": "prompt"})])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                   data_transforms=_transforms.Group(inputs=[KartInputs()], outputs=[KartOutputs()]),
                                   model_transforms=_config.ModelTransformFactory()(model_config))


def train_config(steps: int = 30_000, resume: bool = False) -> _config.TrainConfig:
    model = pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
                                 action_horizon=HORIZON)
    return _config.TrainConfig(
        name=NAME, exp_name="run1", model=model,
        data=KartDataConfig(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=steps, batch_size=int(os.environ.get("BATCH", "8")), freeze_filter=model.get_freeze_filter(),
        ema_decay=None, save_interval=int(os.environ.get("SAVE_INTERVAL", "500")), keep_period=None,
        log_interval=50, wandb_enabled=False, resume=resume, overwrite=not resume)


_config._CONFIGS_DICT[NAME] = train_config()


def main() -> None:
    sys.path.insert(0, str(pathlib.Path.cwd() / "scripts"))
    if sys.argv[1] == "norm":
        import compute_norm_stats
        compute_norm_stats.main(NAME)
    elif sys.argv[1] == "train":
        import train
        cfg = train_config(int(sys.argv[2]), len(sys.argv) > 3 and sys.argv[3] == "resume")
        _config._CONFIGS_DICT[NAME] = cfg
        train.main(cfg)


if __name__ == "__main__":
    main()

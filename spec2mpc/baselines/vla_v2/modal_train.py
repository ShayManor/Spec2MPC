"""pi0.5 LoRA fine-tune for the VLA baseline: the openpi multi-embodiment data config and train config, the openpi
entry points that use them, HF checkpoint sync, and a Modal fallback.

GPU order: Colab H100 first (run the CLI below in the openpi venv, cwd = the openpi checkout), Modal only after Colab
units run out. Checkpoints every 1000 steps; `sync` uploads each finished step to the HF dataset
ShayManor/Spec2MPC under <prefix>/ckpt/<step> (newest KEEP kept) so a recycled runtime resumes from `restore`.

  python -m spec2mpc.baselines.vla_v2.modal_train lerobot DEMO_DIR      LeRobot dataset REPO_ID from record.py output
  python -m spec2mpc.baselines.vla_v2.modal_train norm                  openpi norm stats of REPO_ID
  python -m spec2mpc.baselines.vla_v2.modal_train train STEPS [resume]  LoRA fine-tune, ./checkpoints/NAME/r0
  python -m spec2mpc.baselines.vla_v2.modal_train sync PREFIX [--once]  upload new checkpoints, norm stats, train log
  python -m spec2mpc.baselines.vla_v2.modal_train restore PREFIX        pull the newest checkpoint and norm stats
  python -m spec2mpc.baselines.vla_v2.modal_train serve CKPT_DIR [PORT]  policy over HTTP for executor.RemotePolicy
  modal run spec2mpc/baselines/vla_v2/modal_train.py::train_modal --steps 5000   (budget-guarded fallback)
Env: VLA_REPO (LeRobot repo id), VLA_EXP (run name, r0), VLA_INIT (initial params, default pi0.5 base; r1 starts
from r0's final params), BATCH (32), HF_TOKEN for sync.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import sys
import time

import numpy as np

NAME = "pi05_vla_v2"
EXP = os.environ.get("VLA_EXP", "r0")
REPO_ID = os.environ.get("VLA_REPO", "spec2mpc/vla_v2_r0")
HF_REPO = "ShayManor/Spec2MPC"
BASE_PARAMS = os.environ.get("VLA_INIT", "gs://openpi-assets/checkpoints/pi05_base/params")
SAVE_EVERY = 1000

try:
    import openpi.models.pi0_config as pi0_config
    import openpi.training.config as _config
    import openpi.training.optimizer as _optimizer
    import openpi.training.weight_loaders as weight_loaders
    import openpi.transforms as _transforms
    from openpi.policies.libero_policy import _parse_image
    HAVE_OPENPI = True
except ImportError:
    HAVE_OPENPI = False

if HAVE_OPENPI:
    @dataclasses.dataclass(frozen=True)
    class V2Inputs(_transforms.DataTransformFn):
        # one camera as the base image; both wrist slots zero and masked out
        def __call__(self, data: dict) -> dict:
            img = _parse_image(data["observation/image"])
            out = {"state": np.asarray(data["observation/state"], np.float32),
                   "image": {"base_0_rgb": img, "left_wrist_0_rgb": np.zeros_like(img),
                             "right_wrist_0_rgb": np.zeros_like(img)},
                   "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.False_,
                                  "right_wrist_0_rgb": np.False_}}
            if "actions" in data:
                out["actions"] = np.asarray(data["actions"], np.float32)
            if "prompt" in data:
                out["prompt"] = data["prompt"]
            return out

    @dataclasses.dataclass(frozen=True)
    class V2Outputs(_transforms.DataTransformFn):
        # padded actions; the executor unpads per embodiment
        def __call__(self, data: dict) -> dict:
            return {"actions": np.asarray(data["actions"])}

    @dataclasses.dataclass(frozen=True)
    class V2DataConfig(_config.DataConfigFactory):
        # actions are per-robot normalized absolute actuator commands (dataset.py), so no delta transform
        def create(self, assets_dirs: pathlib.Path, model_config) -> _config.DataConfig:
            repack = _transforms.Group(inputs=[_transforms.RepackTransform(
                {"observation/image": "image", "observation/state": "state", "actions": "actions",
                 "prompt": "prompt"})])
            return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                       data_transforms=_transforms.Group(inputs=[V2Inputs()], outputs=[V2Outputs()]),
                                       model_transforms=_config.ModelTransformFactory()(model_config))


def train_config(steps: int = 5000, resume: bool = False) -> "_config.TrainConfig":
    from spec2mpc.baselines.vla_v2.dataset import HORIZON
    model = pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
                                 action_horizon=HORIZON)
    return _config.TrainConfig(
        name=NAME, exp_name=EXP, model=model,
        data=V2DataConfig(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE_PARAMS),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(500, steps // 10), peak_lr=5e-5,
                                                   decay_steps=steps, decay_lr=5e-6),
        num_train_steps=steps, batch_size=int(os.environ.get("BATCH", "32")), freeze_filter=model.get_freeze_filter(),
        ema_decay=None, save_interval=SAVE_EVERY, keep_period=SAVE_EVERY, log_interval=50, wandb_enabled=False,
        resume=resume, overwrite=not resume)


def _register(cfg) -> None:
    _config._CONFIGS_DICT[NAME] = cfg


# ---- HF sync (Colab: runtimes are disposable) ----

def _ckpt_root() -> pathlib.Path:
    return pathlib.Path.cwd() / "checkpoints" / NAME / EXP


def sync(prefix: str, once: bool = False, keep: int = 2, period_s: float = 120.0) -> None:
    # upload each finished checkpoint step (orbax writes it to a temp dir and renames), the norm stats and the train
    # log; drop all but the newest `keep` steps on HF
    from huggingface_hub import HfApi
    api = HfApi()
    assets = pathlib.Path.cwd() / "assets" / NAME
    while True:
        try:
            have = {f[len(prefix) + 1:] for f in api.list_repo_files(HF_REPO, repo_type="dataset")
                    if f.startswith(prefix + "/")}
            if assets.is_dir() and not any(f.startswith("norm/") for f in have):
                api.upload_folder(folder_path=str(assets), path_in_repo=f"{prefix}/norm", repo_id=HF_REPO,
                                  repo_type="dataset")
            root = _ckpt_root()
            steps = sorted(int(p.name) for p in root.iterdir() if p.name.isdigit()) if root.is_dir() else []
            for s in steps:
                if not any(f.startswith(f"ckpt/{s}/") for f in have):
                    api.upload_folder(folder_path=str(root / str(s)), path_in_repo=f"{prefix}/ckpt/{s}",
                                      repo_id=HF_REPO, repo_type="dataset")
                    print(time.strftime("%H:%M:%S"), f"uploaded ckpt {s}", flush=True)
            on_hf = sorted({int(f.split("/")[1]) for f in have if f.startswith("ckpt/")} | set(steps))
            for old in on_hf[:-keep]:
                if any(f.startswith(f"ckpt/{old}/") for f in have):
                    api.delete_folder(path_in_repo=f"{prefix}/ckpt/{old}", repo_id=HF_REPO, repo_type="dataset")
            log = pathlib.Path(os.environ.get("TRAIN_LOG", "/content/vla_train.log"))
            if log.exists():
                api.upload_file(path_or_fileobj=str(log), path_in_repo=f"{prefix}/train.log", repo_id=HF_REPO,
                                repo_type="dataset")
        except Exception as e:  # a failed upload retries next period
            print(time.strftime("%H:%M:%S"), f"sync error {e!r}", flush=True)
        if once:
            return
        time.sleep(period_s)


def restore(prefix: str) -> int:
    # newest HF checkpoint and norm stats into the openpi checkout; -> restored step or -1
    import shutil
    from huggingface_hub import HfApi, snapshot_download
    fs = [f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset") if f.startswith(prefix + "/")]
    steps = sorted({int(f[len(prefix) + 6:].split("/")[0]) for f in fs if f.startswith(prefix + "/ckpt/")})
    pats = [f"{prefix}/norm/*"] + ([f"{prefix}/ckpt/{steps[-1]}/*"] if steps else [])
    d = pathlib.Path(snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=pats)) / prefix
    for src, dst in [(d / "norm", pathlib.Path.cwd() / "assets" / NAME)] + (
            [(d / "ckpt" / str(steps[-1]), _ckpt_root() / str(steps[-1]))] if steps else []):
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
    return steps[-1] if steps else -1


def policy_server(policy, port: int = 8765):
    # POST /infer: npz {observation/image, observation/state, prompt} -> npz {actions [H, ACTION_DIM]}
    # (executor.RemotePolicy is the client; the sim side then needs no openpi venv) -> unstarted server
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            z = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
            obs = {k: z[k] for k in z.files}
            obs["prompt"] = str(obs["prompt"])
            with lock:
                act = np.asarray(policy.infer(obs)["actions"], np.float32)
            buf = io.BytesIO()
            np.savez(buf, actions=act)
            self.send_response(200)
            self.send_header("Content-Length", str(buf.tell()))
            self.end_headers()
            self.wfile.write(buf.getvalue())

        def log_message(self, *a) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), H)


def serve(checkpoint_dir: str, port: int = 8765) -> None:
    from spec2mpc.baselines.vla_v2.executor import load_policy
    srv = policy_server(load_policy(checkpoint_dir), port)
    print(f"serving {checkpoint_dir} on :{port}", flush=True)
    srv.serve_forever()


def main(argv: list[str] | None = None) -> None:
    a = list(sys.argv[1:] if argv is None else argv)
    if a[0] == "lerobot":
        from spec2mpc.baselines.vla_v2.dataset import build_lerobot
        print(build_lerobot(a[1], REPO_ID))
    elif a[0] == "norm":
        sys.path.insert(0, str(pathlib.Path.cwd() / "scripts"))
        import compute_norm_stats
        _register(train_config())
        compute_norm_stats.main(NAME)
    elif a[0] == "train":
        sys.path.insert(0, str(pathlib.Path.cwd() / "scripts"))
        import train
        cfg = train_config(int(a[1]), len(a) > 2 and a[2] == "resume")
        _register(cfg)
        train.main(cfg)
    elif a[0] == "sync":
        sync(a[1], once="--once" in a)
    elif a[0] == "restore":
        print(restore(a[1]))
    elif a[0] == "serve":
        serve(a[1], int(a[2]) if len(a) > 2 else 8765)
    else:
        raise SystemExit(__doc__)


# ---- Modal fallback (only after Colab units run out); every run passes the $100 budget guard ----

try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    app = modal.App("languagespec-vla-v2")
    vol = modal.Volume.from_name("languagespec-vla-v2", create_if_missing=True)
    image = (modal.Image.debian_slim(python_version="3.11").apt_install("git", "git-lfs", "build-essential")
             .pip_install("uv")
             .run_commands("git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git /openpi",
                           "cd /openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11")
             .add_local_python_source("spec2mpc"))
    H100_USD_PER_H = 3.95

    @app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/vol": vol},
                  secrets=[modal.Secret.from_name("huggingface")])
    def _train_remote(steps: int, prefix: str) -> None:
        import subprocess
        env = dict(os.environ, HF_LEROBOT_HOME="/vol/lerobot", OPENPI_DATA_HOME="/vol/openpi_data",
                   TRAIN_LOG="/vol/train.log", XLA_PYTHON_CLIENT_MEM_FRACTION="0.9")
        os.makedirs("/vol/checkpoints", exist_ok=True)
        if not os.path.exists("/openpi/checkpoints"):
            os.symlink("/vol/checkpoints", "/openpi/checkpoints")
        py, m = "/openpi/.venv/bin/python", "spec2mpc.baselines.vla_v2.modal_train"
        sub = subprocess.Popen([py, "-m", m, "sync", prefix], cwd="/openpi", env=env)
        resume = ["resume"] if (pathlib.Path("/vol/checkpoints") / NAME / EXP).exists() else []
        with open("/vol/train.log", "a") as f:
            subprocess.run([py, "-m", m, "train", str(steps)] + resume, cwd="/openpi", env=env, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
        subprocess.run([py, "-m", m, "sync", prefix, "--once"], cwd="/openpi", env=env, check=True)
        sub.terminate()
        vol.commit()

    @app.local_entrypoint()
    def train_modal(steps: int = 5000, prefix: str = "v2/vla/r0", hours: float = 3.0) -> None:
        # the LeRobot dataset and norm stats must already be on the volume (lerobot / norm commands run there)
        from spec2mpc.executor.modal_app import log_cost, reserve
        run = reserve("vla_v2_train", H100_USD_PER_H * hours, note=f"1x H100 <= {hours} h")
        t0 = time.time()
        try:
            _train_remote.remote(steps, prefix)
        finally:
            log_cost(run, H100_USD_PER_H * (time.time() - t0) / 3600, "final", f"elapsed {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

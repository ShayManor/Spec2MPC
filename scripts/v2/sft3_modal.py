"""SFT3 on Modal: scripts/v2/sft3_train.py on 1xH100 with the training image (fla), output on the volume at
/vol/executor/sft3, through the executor budget guard. The function timeout bounds the run; the caller sizes it to
what is left under the SFT3 stop line. HF_PUSH_REPO and the local HF token go in as an ephemeral secret (never
stored), so the run pulls the newest HF checkpoint when the volume has none and pushes each new one.

Usage: PYTHONPATH=. ~/.local/bin/uv run --with modal --with pyyaml modal run scripts/v2/sft3_modal.py::train \
           --config ~/languagespec-ops/sft3/sft3.yaml --hours 3.0 [--max-steps 4 --out /vol/executor/sft3_smoke]
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

from spec2mpc.executor.modal_app import ROOT, VOL_DIR, app, log_cost, reserve, train_image, vol

GPU = "H100"
DATA = f"{VOL_DIR}/data/sft3"
SCRIPT = ROOT / "scripts" / "v2" / "sft3_train.py"


@app.function(image=train_image, gpu=GPU, timeout=6 * 3600, volumes={VOL_DIR: vol})
def sft3_remote(cfg_text: str, script: str, out: str, max_steps: int, deadline: float,
                data: str = DATA, init: str = f"{VOL_DIR}/executor/sft2/final") -> str:
    import subprocess
    import sys
    import threading

    vol.reload()
    Path("/tmp/sft3.yaml").write_text(cfg_text)
    Path("/tmp/sft3_train.py").write_text(script)
    stop = threading.Event()

    def committer() -> None:  # checkpoints land on the volume as they are written
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:
                print("commit failed", e, flush=True)

    th = threading.Thread(target=committer, daemon=True)
    th.start()
    cmd = [sys.executable, "/tmp/sft3_train.py", "--config", "/tmp/sft3.yaml", "--train", f"{data}/train_fit.jsonl",
           "--val", f"{data}/val_sub.jsonl", "--init", init, "--out", out,
           "--max-steps", str(max_steps), "--deadline", str(deadline)]
    r = subprocess.run(cmd, cwd="/root", env={**__import__("os").environ, "PYTHONPATH": "/root",
                                               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    stop.set()
    vol.commit()
    return f"exit {r.returncode}"


@app.local_entrypoint()
def train(config: str, hours: float, out: str = f"{VOL_DIR}/executor/sft3", max_steps: int = -1,
          run_name: str = "sft3_train", push: str = "ShayManor/languagespec-sft3",
          data: str = DATA, init: str = f"{VOL_DIR}/executor/sft2/final") -> None:
    import yaml

    cfg_text = Path(config).expanduser().read_text()
    mc = yaml.safe_load(cfg_text)["modal"]
    rate = mc["usd_per_gpu_hour"][GPU] + mc["usd_per_cpu_hour"]
    run = reserve(run_name, rate * hours * mc["margin"], mc["cap_usd"], ROOT / mc["budget_path"], f"1x{GPU} <= {hours} h")
    tokf = Path.home() / ".cache" / "huggingface" / "token"
    sec = modal.Secret.from_dict({"HF_TOKEN": tokf.read_text().strip(), "HF_PUSH_REPO": push} if push else {})
    deadline = time.time() + hours * 3600 - 20 * 60  # stop (eval + save) with time left to push
    t0 = time.time()
    try:
        print(sft3_remote.with_options(timeout=int(hours * 3600), secrets=[sec]).remote(
            cfg_text, SCRIPT.read_text(), out, max_steps, deadline, data, init))
    finally:
        el = time.time() - t0
        log_cost(run, rate * el / 3600 * mc["margin"], "final", f"measured {el:.0f} s", ROOT / mc["budget_path"])

"""SFT gate scoring on Modal: replay cached zero-shot programs in the true sim, scored by the hidden test.

Each container runs `sft_gate.py score` for several shards at once (one process per shard, sharing one GPU for
MJX) and writes run_suite's resumable partial rows to the Modal volume languagespec-gate, committed every few
minutes, so a rerun skips finished tasks. Costs go through the executor budget guard (reserve / log_cost).

Usage: PYTHONPATH=. ~/.local/bin/uv run --with modal modal run scripts/v2/sft_gate_score_modal.py::score \
         --containers 10 --per-container 4 [--ids a,b,c] [--timeout-h 2]
Results: modal volume get languagespec-gate /sft_gate/<tag> data/v2/sft_gate/  (tag: --tag, default eval)
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import modal

from spec2mpc.executor.modal_app import ROOT, log_cost, reserve

ASSETS = Path.home() / "languagespec-assets"
MENAGERIE_DIRS = ("franka_emika_panda", "hello_robot_stretch", "kinova_gen3", "kuka_iiwa_14",
                  "rethink_robotics_sawyer", "trossen_vx300s", "ufactory_xarm7", "universal_robots_ur5e")
CODE, VOL = "/root/code", "/vol"
GPUS, CPUS, MEM_GB = ["L4", "A10G", "T4"], 4.0, 16  # first available; L4 capacity is often short
CPU_ONLY = (2.0, 6)  # cores, GB per CPU-only container (one kart process)
USD_H = {"L4": 0.80, "A10G": 1.10, "T4": 0.59, "cpu_core": 0.047, "mem_gb": 0.008}  # Modal list prices per hour
OUT_REL = "data/v2/sft_gate"

app = modal.App("languagespec-gate-score")
vol = modal.Volume.from_name("languagespec-gate", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("jax[cuda12]==0.10.2", "mujoco==3.17.0", "mujoco-mjx==3.17.0", "numpy==2.4.6", "scipy==1.17.1",
                      "pyarrow==26.0.0", "omegaconf==2.3.1", "hydra-core==1.3.7", "pyyaml", "jsonschema",
                      "networkx", "pillow", "trimesh==5.2.0", "flask", "matplotlib==3.11.2")
         .env({"PYTHONPATH": CODE, "MENAGERIE_PATH": "/assets/mujoco_menagerie", "LANGUAGESPEC_ASSETS": "/assets",
               "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "JAX_COMPILATION_CACHE_DIR": "/tmp/jaxcache",
               "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}))
for d in MENAGERIE_DIRS:
    image = image.add_local_dir(ASSETS / "mujoco_menagerie" / d, f"/assets/mujoco_menagerie/{d}")
for d in ("barn/BARN_dataset", "commonroad", "tracks"):
    image = image.add_local_dir(ASSETS / d, f"/assets/{d}")
image = (image.add_local_dir(ROOT / "configs", f"{CODE}/configs")
         .add_local_file(ROOT / "scripts/v2/sft_gate.py", f"{CODE}/scripts/v2/sft_gate.py")
         .add_local_file(ROOT / OUT_REL / "prompts.jsonl", f"{CODE}/{OUT_REL}/prompts.jsonl")
         .add_local_dir(ROOT / "spec2mpc", f"{CODE}/spec2mpc", ignore=["**/__pycache__/**", "**/*.pyc"]))
_cards = Path(tempfile.mkdtemp(prefix="gate_cards_"))  # the picked train cards only, as one image layer
if modal.is_local():
    for _l in (ROOT / OUT_REL / "prompts.jsonl").read_text().splitlines():
        _f = json.loads(_l)["task_id"].replace("/", "__") + ".json"
        shutil.copy(ROOT / "data/v2/cards/train" / _f, _cards / _f)
image = image.add_local_dir(_cards, f"{CODE}/data/v2/cards/train")


def rate_per_h(cpu_only: bool = False) -> float:
    if cpu_only:
        return CPU_ONLY[0] * USD_H["cpu_core"] + CPU_ONLY[1] * USD_H["mem_gb"]
    # bounded by the dearest GPU in the fallback list
    return max(USD_H[g] for g in GPUS) + CPUS * USD_H["cpu_core"] + MEM_GB * USD_H["mem_gb"]


def _score_shards(shards: list[int], n_shards: int, programs: str, ids: str = "", tag: str = "eval") -> dict:
    import subprocess

    prog = Path(f"{CODE}/{OUT_REL}/programs.jsonl")
    prog.write_text(programs)
    root = f"{VOL}/sft_gate/{tag}"
    import os
    import shutil as sh

    # MPS lets the shard processes' small MJX kernels share the GPU instead of time-slicing it, when available
    mps = sh.which("nvidia-cuda-mps-control")
    if mps:
        os.environ["CUDA_MPS_PIPE_DIRECTORY"], os.environ["CUDA_MPS_LOG_DIRECTORY"] = "/tmp/mps", "/tmp/mps_log"
        os.makedirs("/tmp/mps", exist_ok=True), os.makedirs("/tmp/mps_log", exist_ok=True)
        mps = subprocess.run([mps, "-d"], capture_output=True, text=True).returncode == 0
    procs = {}
    for k in shards:
        cmd = ["python", "-u", f"{CODE}/scripts/v2/sft_gate.py", "score", "--programs", str(prog), "--shard", str(k),
               "--n-shards", str(n_shards), "--root", root, "--only-valid"] + (["--ids", ids] if ids else [])
        Path(f"{root}/logs").mkdir(parents=True, exist_ok=True)
        log = open(f"{root}/logs/shard{k}.log", "a")
        procs[k] = subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
    t0, last = time.time(), time.time()
    while any(p.poll() is None for p in procs.values()):
        time.sleep(10)
        if time.time() - last > 180:
            vol.commit()
            last = time.time()
    vol.commit()
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip() if sh.which("nvidia-smi") \
        else "cpu"
    return {"shards": shards, "codes": {k: p.returncode for k, p in procs.items()}, "wall_s": time.time() - t0,
            "gpu": gpu, "mps": bool(mps)}


@app.function(image=image, gpu=GPUS, cpu=CPUS, memory=MEM_GB * 1024, volumes={VOL: vol}, timeout=24 * 3600)
def score_shards(shards: list[int], n_shards: int, programs: str, ids: str = "", tag: str = "eval") -> dict:
    return _score_shards(shards, n_shards, programs, ids, tag)


@app.function(image=image, cpu=CPU_ONLY[0], memory=CPU_ONLY[1] * 1024, volumes={VOL: vol}, timeout=24 * 3600)
def score_shards_cpu(shards: list[int], n_shards: int, programs: str, ids: str = "", tag: str = "eval") -> dict:
    # kart: the v1 torch MPCC runs on CPU, so its cards need no GPU
    return _score_shards(shards, n_shards, programs, ids, tag)


@app.local_entrypoint()
def score(containers: int = 1, per_container: int = 4, ids: str = "", timeout_h: float = 2.0,
          programs_path: str = f"{OUT_REL}/programs.jsonl", tag: str = "eval", cpu_only: bool = False) -> None:
    import yaml

    mc = yaml.safe_load((ROOT / "configs/v2/executor.yaml").read_text())["modal"]
    programs = (ROOT / programs_path).read_text()
    n = containers * per_container
    rate = rate_per_h(cpu_only)
    est = rate * containers * timeout_h * mc["margin"]
    hw = f"{CPU_ONLY[0]:g} cpu" if cpu_only else f"{'|'.join(GPUS)} {CPUS:g} cpu"
    run = reserve("sft_gate_score", est, mc["cap_usd"], ROOT / mc["budget_path"],
                  f"{containers}x {hw} <= {timeout_h} h")
    t0 = time.time()
    walls: list[float] = []
    try:
        jobs = [list(range(c * per_container, (c + 1) * per_container)) for c in range(containers)]
        fn = (score_shards_cpu if cpu_only else score_shards).with_options(timeout=int(timeout_h * 3600))
        for r in fn.map(jobs, kwargs={"n_shards": n, "programs": programs, "ids": ids, "tag": tag}, return_exceptions=True):
            print(json.dumps(r if isinstance(r, dict) else {"error": repr(r)}))
            walls.append(r["wall_s"] if isinstance(r, dict) else timeout_h * 3600)
    finally:
        # bill each container for its own wall time (plus image start), or the whole elapsed time if unknown
        el = time.time() - t0
        cont_h = (sum(walls) + 120 * len(walls)) / 3600 if len(walls) == containers else containers * el / 3600
        log_cost(run, rate * cont_h * mc["margin"], "final", f"{containers} containers, elapsed {el:.0f} s",
                 ROOT / mc["budget_path"])

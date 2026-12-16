#!/bin/bash
# Build oracle-free SFT warmup dataset (~450-550 rows) on Scholar CPU (16 workers, recycled every 8 tasks).
#SBATCH -J vlcv6_warm_data
#SBATCH -A scholar
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=220G
#SBATCH -t 00:45:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/warm_data-%j.out
set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
mkdir -p "$V6/logs"
export LANGUAGESPEC_ASSETS=$L/assets
export MENAGERIE_PATH=$L/assets/mujoco_menagerie
export TASKGEN_ROBOTS_OPS=$V6/robots
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHONPATH=$V6/code:$V6/code/scripts/v2 "$L/venv_v2/bin/python" -u "$V6/code/scripts/v2/vlcv6_build_sft_warm.py" \
  --out-dir "$V6" \
  --v5-train "$L/vlc_v5/data/train.jsonl" \
  --val-64 "$V6/val_64_v6.jsonl" \
  --manifest "$V6/code/data/taskgen/robots/manifest_v6_120.jsonl" \
  --ledger "$V6/code/data/taskgen/types_v6/review_ledger.jsonl" \
  --types-dirs "$V6/code/data/taskgen/types,$V6/code/data/taskgen/types_v6" \
  --v2-dir "$V6/code/data/v2" \
  --ops-bench "$L/benchmarks" \
  --robots-ops "$V6/robots" \
  --workers 32

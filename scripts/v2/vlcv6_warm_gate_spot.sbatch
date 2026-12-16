#!/bin/bash
#SBATCH -J vlcv6_wgate_sp
#SBATCH -A scholar
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH -t 00:20:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/warm_gate_spot-%j.out
set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
export LANGUAGESPEC_ASSETS=$L/assets
export MENAGERIE_PATH=$L/assets/mujoco_menagerie
export UNSEEN_L=$L
export UNSEEN_U=$L/benchmarks/unseen
export TASKGEN_ROBOTS_OPS=$V6/robots
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHONPATH=$L/benchmarks/unseen/code_head_spotfix:$V6/code/scripts/v2 \
  SPEC2MPC_ROOT=$L/benchmarks/unseen/code_head_spotfix \
  "$L/venv_v2/bin/python" -u "$V6/code/scripts/v2/vlcv6_warm_gate.py" \
  --mode eval_spot \
  --gate-dir "$V6/warm_gate" \
  --workers 64

PYTHONPATH=$V6/code:$V6/code/scripts/v2 "$L/venv_v2/bin/python" -u "$V6/code/scripts/v2/vlcv6_warm_gate.py" \
  --mode summarize \
  --gate-dir "$V6/warm_gate"

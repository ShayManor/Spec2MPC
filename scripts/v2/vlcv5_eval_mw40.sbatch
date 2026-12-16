#!/bin/bash
#SBATCH -J vlcv5_ev_mw40
#SBATCH -A scholar
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/logs/eval_mw40-%j.out
set -u
L=/scratch/scholar/manors/languagespec
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$L/vlc_v5/scripts:$L/code_repo_head:$L/benchmarks/metaworld
$L/venv_mw/bin/python -u $L/vlc_v5/scripts/vlcv5_eval_mw40.py --workers 40
echo "$(date -Is) MW40 EVAL DONE ($(wc -l < $L/vlc_v5/rft_mw/verified_all.jsonl) rows)"

#!/bin/bash
#SBATCH -J vlcv5_ev_kart
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH -N 12
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=58G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/logs/eval_kart-%j.out
set -u
L=/scratch/scholar/manors/languagespec
export LANGUAGESPEC_ASSETS=$L/assets
export MENAGERIE_PATH=$L/assets/mujoco_menagerie
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export SPEC2MPC_ROOT=$L/benchmarks/commonroad/code_t51c
export PYTHONPATH=$L/vlc_v5/scripts:$L/benchmarks/commonroad:$L/benchmarks/commonroad/code_t51c:$L/overnight
export JAX_PLATFORMS=cuda,cpu
export JAX_COMPILATION_CACHE_DIR=$L/jaxcache_aarch64
srun --ntasks=12 --ntasks-per-node=1 bash -c '
  /scratch/scholar/manors/languagespec/arm/python -u /scratch/scholar/manors/languagespec/vlc_v5/scripts/vlcv5_eval_kart.py --shard "${SLURM_PROCID}/12"
'
cat $L/vlc_v5/rft_kart/verified_sh*.jsonl > $L/vlc_v5/rft_kart/verified_all.jsonl
echo "$(date -Is) KART EVAL DONE ($(wc -l < $L/vlc_v5/rft_kart/verified_all.jsonl) rows)"

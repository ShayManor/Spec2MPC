#!/bin/bash
# Gautschi copy of the shared worker pool (T30): the same scholar_pool.py serve on one smallgpu node (1 L40 and
# 64 cores, since smallgpu requires 64 CPUs per GPU; 12 h), with its own queue on Gautschi scratch, so no item can be
# claimed by both clusters. Installed as $G/pool/bin/ls_pool_languagespec.sbatch;
# `LS_POOL=$G/pool scholar_pool.py --host gautschi start` submits it.
# Items are Scholar items with /scratch/scholar/manors/languagespec rewritten to $G; they run "$LS_PY".
#SBATCH -J ls_pool_languagespec
#SBATCH -A lilly-rob1
#SBATCH -p smallgpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 64
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --signal=TERM@180
#SBATCH --open-mode=append
#SBATCH -o /scratch/gautschi/manors/languagespec/pool/logs/job-%j.out
set -u
G=/scratch/gautschi/manors/languagespec
export LS_POOL=$G/pool LS_PY=$G/venv/bin/python MENAGERIE_PATH=$G/assets/mujoco_menagerie MUJOCO_GL=egl \
  XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$G/jaxcache_x86_64 HF_HOME=$G/hf \
  UV_CACHE_DIR=/scratch/gautschi/manors/uv-cache
echo "$(date -Is) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} node $SLURM_JOB_NODELIST"
nvidia-smi -L
srun --kill-on-bad-exit=0 "$LS_PY" $G/pool/bin/scholar_pool.py serve --gpus auto --per-gpu ${LS_POOL_PER_GPU:-3} \
  --cpus ${LS_POOL_CPUS:-2}

#!/bin/bash
# Shared Scholar worker pool (scripts/v2/scholar_pool.py serve on every node of the job). Submitted by
# `scholar_pool.py start` (and by any submit when no pool job runs); its --sbatch-args override these defaults
# (e.g. "-N 4", spark-batch "-p spark-batch --mem=100G", or the MIG fallback
# "-p gpu -w scholar-h002 --gres=gpu:8 -c 64 -t 04:00:00").
#SBATCH -J ls_pool_languagespec
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH -N 44
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=58G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --no-kill
#SBATCH --signal=TERM@180
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/pool/logs/job-%j.out
set -u
L=/scratch/scholar/manors/languagespec
export LS_POOL=$L/pool MENAGERIE_PATH=$L/assets/mujoco_menagerie MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "$(date -Is) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} nodes $SLURM_JOB_NODELIST"
# per-node python: the aarch64 env on GB10 nodes, the x86 venv elsewhere (items run "$LS_PY")
srun --kill-on-bad-exit=0 bash -c '
  if [ "$(uname -m)" = aarch64 ]; then export LS_PY='$L'/arm/python; else export LS_PY='$L'/venv_v2/bin/python; fi
  export JAX_COMPILATION_CACHE_DIR='$L'/jaxcache_$(uname -m)
  exec python3 '$L'/pool/bin/scholar_pool.py serve --gpus auto --per-gpu ${LS_POOL_PER_GPU:-3} --cpus ${LS_POOL_CPUS:-4}'

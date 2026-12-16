#!/bin/bash
# Slot-2 Unified Parallel Guardrail & Final Evaluation on Scholar (`-p spark-interactive -N 2`).
# Runs concurrently with Slot-1 20-node GRPO training (respects sacctmgr MaxJobs=2!).
#
# Guardrail watch mode (evaluates r0 and every keep_every=4 rounds on Spot Panel B + Val64):
#   sbatch --export=ALL,MODE=guardrail,WATCH=1 /scratch/scholar/manors/languagespec/vlc_v6/eval/vlcv6_parallel_eval.sbatch
#
# Full final eval mode on best checkpoint:
#   sbatch --export=ALL,MODE=final,ADAPTER=/scratch/scholar/manors/languagespec/vlc_v6/grpo/run_main/best /scratch/scholar/manors/languagespec/vlc_v6/eval/vlcv6_parallel_eval.sbatch
#
#SBATCH -J vlcv6_eval
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=58G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --no-kill
#SBATCH --signal=B:USR1@240
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/eval-%j.out

set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
C=$V6/code
CFG=${CFG:-$V6/grpo/vlcv6_grpo.yaml}
OUT=${OUT:-/depot/labi/data/manors_vlc_v6/eval}
MODE=${MODE:-guardrail}
WATCH=${WATCH:-0}
ADAPTER=${ADAPTER:-}
TAG=${TAG:-}

export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MENAGERIE_PATH=$L/assets/mujoco_menagerie
export LANGUAGESPEC_ASSETS=$L/assets
export TASKGEN_ROBOTS_OPS=$V6/robots
export VLCV6_MANIFEST=$V6/robots/manifest_v6_120.jsonl
export VLCV6_TYPES_DIR=$C/data/taskgen/types_v6
export SPEC2MPC_ROOT=$C

cd "$C"
EXTRA=""
[ "$WATCH" = "1" ] && EXTRA="$EXTRA --watch"
[ -n "$ADAPTER" ] && EXTRA="$EXTRA --adapter $ADAPTER"
[ -n "$TAG" ] && EXTRA="$EXTRA --tag $TAG"

echo "$(date -Is) Slot-2 eval job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} MODE=$MODE WATCH=$WATCH ADAPTER=$ADAPTER nodes=$SLURM_JOB_NODELIST"
trap 'echo "$(date -Is) USR1 (walltime soon): requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
srun --kill-on-bad-exit=1 --ntasks=${SLURM_NNODES:-2} --ntasks-per-node=1 bash -c "
  set -euo pipefail
  export PYTHONPATH=$C
  export TRITON_CACHE_DIR=/tmp/triton_eval_${SLURM_JOB_ID}_\${SLURM_NODEID}
  $L/sfthr/venv/bin/python -u scripts/v2/vlcv6_parallel_eval.py \
    --mode $MODE --cfg $CFG --out $OUT --val-prompts ${VAL_PROMPTS:-$V6/val_64_v6.jsonl} --workers 10 $EXTRA
" &
wait $!
echo "$(date -Is) Slot-2 eval job $SLURM_JOB_ID DONE"

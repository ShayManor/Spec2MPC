#!/bin/bash
# Short oracle-free SFT warmup from vlc_v5/sft5/final on 8x Scholar GB10 (Slot 1).
#SBATCH -J vlcv6_sft_warm
#SBATCH -A scholar
#SBATCH -p spark-batch
#SBATCH -N 8
#SBATCH --exclude=scholar-k066,scholar-k075
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=105G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/sft_warm-%j.out
set -u
L=/scratch/scholar/manors/languagespec
V5=$L/vlc_v5
V6=$L/vlc_v6
mkdir -p "$V6/logs"
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300
export NCCL_TIMEOUT=300
export PYTHONPATH=$V6/code:$V6/code/scripts/v2

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29526
export MASTER_ADDR MASTER_PORT
echo "$(date -Is) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} nodes=$SLURM_NNODES master=$MASTER_ADDR:$MASTER_PORT"

trap 'echo "$(date -Is) TERM received, requeuing"; kill -TERM $child 2>/dev/null; wait $child 2>/dev/null; scontrol requeue $SLURM_JOB_ID; exit 0' TERM

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash -c '
  L=/scratch/scholar/manors/languagespec
  V5=$L/vlc_v5
  V6=$L/vlc_v6
  export TRITON_CACHE_DIR=/tmp/triton_sft6w_${SLURM_JOB_ID}_${SLURM_NODEID}
  mkdir -p $TRITON_CACHE_DIR
  $L/sfthr/venv/bin/torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --node_rank=$SLURM_NODEID \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    $V6/code/scripts/v2/vlcv6_sft_train.py \
      --config $V6/code/scripts/v2/vlcv6_sft_warm.yaml \
      --train $V6/sft_warm_train.jsonl \
      --val $V6/sft_warm_val.jsonl \
      --init-adapter $V5/sft5/final \
      --promote-mode last \
      --out $V6/sft5_warm
' &
child=$!
wait $child
rc=$?
echo "$(date -Is) sft_warm exit rc=$rc"
exit $rc

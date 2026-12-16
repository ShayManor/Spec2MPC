#!/bin/bash
# Fresh SFT5 LoRA training on 8x Scholar GB10 (DDP via torchrun, 0 SFT4 init!).
#SBATCH -J vlcv5_sft5
#SBATCH -A scholar
#SBATCH -p spark-batch
#SBATCH -N 6
#SBATCH --exclude=scholar-k066,scholar-k075
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=105G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/logs/sft5_train-%j.out
set -u
L=/scratch/scholar/manors/languagespec
V5=$L/vlc_v5
V=$L/sfthr/venv/bin/python
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300
export NCCL_TIMEOUT=300
export PYTHONPATH=$L/code_repo_head:$V5/scripts

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29515
export MASTER_ADDR MASTER_PORT
echo "$(date -Is) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} nodes=$SLURM_NNODES master=$MASTER_ADDR:$MASTER_PORT"

trap 'echo "$(date -Is) TERM received, requeuing"; kill -TERM $child 2>/dev/null; wait $child 2>/dev/null; scontrol requeue $SLURM_JOB_ID; exit 0' TERM

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash -c '
  L=/scratch/scholar/manors/languagespec
  V5=$L/vlc_v5
  export TRITON_CACHE_DIR=/tmp/triton_sft5_${SLURM_JOB_ID}_${SLURM_NODEID}
  mkdir -p $TRITON_CACHE_DIR
  $L/sfthr/venv/bin/torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --node_rank=$SLURM_NODEID \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    $V5/scripts/vlcv5_sft_train.py \
      --config $V5/scripts/vlcv5_sft5.yaml \
      --train $V5/data/train.jsonl \
      --val $V5/data/val_clean.jsonl \
      --out $V5/sft5
' &
child=$!
wait $child
rc=$?
echo "$(date -Is) sft5_train exit rc=$rc"
exit $rc

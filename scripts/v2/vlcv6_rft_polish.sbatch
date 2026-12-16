#!/bin/bash
# 15-minute post-GRPO ReST-EM / RFT polish on 8x Scholar GB10 (`-p spark-interactive`).
# Initializes from GRPO round-16 LoRA (`rounds/0016/adapter`) and distills clean GRPO winning
# rollouts + obstacle-free `pose_to` reference rows (zero Spot/UR5e/Omni, zero oracle).
#SBATCH -J vlcv6_rft
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=58G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/rft_polish-%j.out
set -u
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
RFT=/depot/labi/data/manors_vlc_v6/rft_polish
mkdir -p "$V6/logs" "$RFT/out"
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=300
export NCCL_TIMEOUT=300
export TASKGEN_ROBOTS_OPS=$V6/robots
export VLCV6_MANIFEST=$V6/robots/manifest_v6_120.jsonl
export VLCV6_TYPES_DIR=$V6/code/data/taskgen/types_v6
export PYTHONPATH=$V6/code:$V6/code/scripts/v2

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29536
export MASTER_ADDR MASTER_PORT
echo "$(date -Is) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} nodes=$SLURM_NNODES master=$MASTER_ADDR:$MASTER_PORT"

trap 'echo "$(date -Is) TERM received, requeuing"; kill -TERM $child 2>/dev/null; wait $child 2>/dev/null; scontrol requeue $SLURM_JOB_ID; exit 0' TERM

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash -c '
  L=/scratch/scholar/manors/languagespec
  V6=$L/vlc_v6
  RFT=/depot/labi/data/manors_vlc_v6/rft_polish
  export TRITON_CACHE_DIR=/tmp/triton_rft_${SLURM_JOB_ID}_${SLURM_NODEID}
  mkdir -p $TRITON_CACHE_DIR
  $L/sfthr/venv/bin/torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=1 \
    --node_rank=$SLURM_NODEID \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    $V6/code/scripts/v2/vlcv6_sft_train.py \
      --config $V6/code/scripts/v2/vlcv6_rft_polish.yaml \
      --train $RFT/train.jsonl \
      --val $RFT/val.jsonl \
      --init-adapter /depot/labi/data/manors_vlc_v6/grpo/run_main/rounds/0016/adapter \
      --promote-mode last \
      --out $RFT/out
' &
child=$!
wait $child
rc=$?
echo "$(date -Is) vlcv6_rft exit rc=$rc"
exit $rc

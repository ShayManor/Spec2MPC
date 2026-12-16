#!/bin/bash
#SBATCH -J vlcv6_wgate_gen
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint="A40|A30"
#SBATCH -N 1
#SBATCH -c 12
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH -t 00:35:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/warm_gate_gen-%j.out
set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=0
export FP8_DIR=$(ls -d "$L/hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/"* | head -n 1)
export PYTHONPATH=$V6/code:$V6/code/scripts/v2
export TRITON_CACHE_DIR=/tmp/triton_wgate_${SLURM_JOB_ID}
export VLLM_CACHE_ROOT=/tmp/vllm_wgate_${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

"$L/venv_vllm/bin/python" -u "$V6/code/scripts/v2/vlcv6_warm_gate.py" \
  --mode gen \
  --gate-dir "$V6/warm_gate" \
  --val-64 "$V6/val_64_v6.jsonl" \
  --adapter "$V6/sft5_warm/final"

#!/bin/bash
#SBATCH -J vlcv5_a40_rest
#SBATCH -A scholar
#SBATCH -p gpu
#SBATCH --constraint=A40
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gres=gpu:2
#SBATCH --mem=100G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/logs/a40_rest-%j.out
set -euo pipefail
L=/scratch/scholar/manors/languagespec
V=$L/venv_vllm/bin/python
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$L/vlc_v5/scripts:$L/code_repo_head
export VLLM_USE_FLASHINFER_SAMPLER=0
export FP8_DIR=$(ls -d $L/hf/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/* | head -n 1)
echo "$(date -Is) host=$(hostname) FP8=$FP8_DIR"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader

TRITON_CACHE_DIR=/tmp/triton_rest_g0_$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=0 \
  $V -u $L/vlc_v5/scripts/vlcv5_rft_vllm.py --model-mode fp8 --domains metaworld,kart,robolab --shard 0/2 \
  > $L/vlc_v5/logs/a40_rest_g0-$SLURM_JOB_ID.out 2>&1 &
P0=$!
TRITON_CACHE_DIR=/tmp/triton_rest_g1_$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=1 \
  $V -u $L/vlc_v5/scripts/vlcv5_rft_vllm.py --model-mode fp8 --domains metaworld,kart,robolab --shard 1/2 \
  > $L/vlc_v5/logs/a40_rest_g1-$SLURM_JOB_ID.out 2>&1 &
P1=$!

wait $P0
wait $P1

cat $L/vlc_v5/rft_mw/samples_sh0.jsonl $L/vlc_v5/rft_mw/samples_sh1.jsonl > $L/vlc_v5/rft_mw/samples_all.jsonl
cat $L/vlc_v5/rft_kart/samples_sh0.jsonl $L/vlc_v5/rft_kart/samples_sh1.jsonl > $L/vlc_v5/rft_kart/samples_all.jsonl
cat $L/vlc_v5/rft_robolab/samples_sh0.jsonl $L/vlc_v5/rft_robolab/samples_sh1.jsonl > $L/vlc_v5/rft_robolab/samples_all.jsonl
echo "$(date -Is) DONE mw=$(wc -l < $L/vlc_v5/rft_mw/samples_all.jsonl) kart=$(wc -l < $L/vlc_v5/rft_kart/samples_all.jsonl) robolab=$(wc -l < $L/vlc_v5/rft_robolab/samples_all.jsonl)"

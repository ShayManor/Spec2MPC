#!/bin/bash
#SBATCH -J vlcv5_hf_kr
#SBATCH -A scholar
#SBATCH -p spark-batch
#SBATCH -N 12
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=105G
#SBATCH -t 01:30:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/logs/hf_kr-%j.out
set -euo pipefail
L=/scratch/scholar/manors/languagespec
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export PYTHONPATH=$L/vlc_v5/scripts:$L/code_repo_head
srun --ntasks=12 --ntasks-per-node=1 bash -c '
  set -euo pipefail
  L=/scratch/scholar/manors/languagespec
  V=$L/sfthr/venv/bin/python
  echo "$(date -Is) rank=$SLURM_PROCID host=$(hostname)"
  $V -u $L/vlc_v5/scripts/vlcv5_rft_hf_gb10.py --domains kart,robolab --shard "${SLURM_PROCID}/12" --batch-seqs 20
'
cat $L/vlc_v5/rft_kart/samples_sh*.jsonl > $L/vlc_v5/rft_kart/samples_all.jsonl
cat $L/vlc_v5/rft_robolab/samples_sh*.jsonl > $L/vlc_v5/rft_robolab/samples_all.jsonl
NK=$(wc -l < $L/vlc_v5/rft_kart/samples_all.jsonl)
NR=$(wc -l < $L/vlc_v5/rft_robolab/samples_all.jsonl)
echo "$(date -Is) DONE kart=$NK robolab=$NR"
[ "$NK" -gt 50 ] && [ "$NR" -gt 100 ]

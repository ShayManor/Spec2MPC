#!/bin/bash
# VLC-v5 GRPO apples-to-apples fixed-batch checkpoint selection (SFT5 R0 vs R6 vs R12).
#SBATCH -J vlcv5_select
#SBATCH -A scholar
#SBATCH -p spark-batch
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=114G
#SBATCH -t 02:00:00
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/grpo/logs/select-%j.out

set -u
echo "$(date -Is) select job $SLURM_JOB_ID CFG=${CFG:-unset} OUT=${OUT:-unset} nodes=$SLURM_JOB_NODELIST"
srun --kill-on-bad-exit=0 bash /scratch/scholar/manors/languagespec/vlc_v5/grpo/vlcv5_grpo_select_node.sh
echo "$(date -Is) select job end rc=$?"

#!/bin/bash
# VLC-v5 Multi-Domain Verifiable Physics-GRPO on Scholar GB10 nodes.
# Requeue-safe on USR1 before walltime; resumes automatically from latest finished round on disk.
#
# Launch example (16 GB10 nodes on spark-interactive):
#   sbatch -N 16 -p spark-interactive --export=ALL,CFG=/scratch/scholar/manors/languagespec/vlc_v5/grpo/vlcv5_grpo.yaml,NPOL=16,NMJX=2,NMW=1,MW_WORKERS=8 \
#     /scratch/scholar/manors/languagespec/vlc_v5/grpo/vlcv5_grpo.sbatch
#SBATCH -J vlcv5_grpo
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=114G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --no-kill
#SBATCH --signal=B:USR1@240
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/grpo/logs/job-%j.out

set -u
echo "$(date -Is) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} CFG=${CFG:-unset} NPOL=${NPOL:-16} nodes=$SLURM_JOB_NODELIST"
trap 'echo "$(date -Is) USR1 (walltime soon): requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
srun --kill-on-bad-exit=0 bash /scratch/scholar/manors/languagespec/vlc_v5/grpo/vlcv5_grpo_node.sh &
wait $!
echo "$(date -Is) job end rc=$?"

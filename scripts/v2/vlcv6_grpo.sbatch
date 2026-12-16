#!/bin/bash
# VLC-v6 Collapse-Proof 8-Stratum Verifiable Physics-GRPO on Scholar GB10 nodes.
# Requeue-safe on USR1 before walltime; resumes automatically from latest finished round on disk.
#
# Launch example (20 GB10 nodes on spark-interactive, Slot 1):
#   sbatch -N 20 -p spark-interactive --export=ALL,CFG=/scratch/scholar/manors/languagespec/vlc_v6/grpo/vlcv6_grpo.yaml,NPOL=20,NMJX=1,NCPU=1,NMW=1,CPU_WORKERS=3,MW_WORKERS=2 \
#     /scratch/scholar/manors/languagespec/vlc_v6/grpo/vlcv6_grpo.sbatch
#SBATCH -J vlcv6_grpo
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=58G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --no-kill
#SBATCH --signal=B:USR1@240
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/job-%j.out

set -u
echo "$(date -Is) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} CFG=${CFG:-unset} NPOL=${NPOL:-20} nodes=$SLURM_JOB_NODELIST"
trap 'echo "$(date -Is) USR1 (walltime soon): requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
srun --kill-on-bad-exit=0 bash /scratch/scholar/manors/languagespec/vlc_v6/grpo/vlcv6_grpo_node.sh &
wait $!
echo "$(date -Is) job end rc=$?"

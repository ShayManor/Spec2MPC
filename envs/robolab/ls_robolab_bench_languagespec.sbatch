#!/bin/bash
#SBATCH -J ls_robolab_languagespec
#SBATCH -p gpu
#SBATCH -A scholar
#SBATCH --gres=gpu:2
#SBATCH --constraint=A40
#SBATCH -N 1
#SBATCH -c 24
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --signal=TERM@120
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/robolab/logs/%x-%j.out
# RoboLab-120 with the full system (envs/robolab/run_bench.sh); resumes from finished tasks after a requeue.
# usage: RUN=pilot TASKS="A B" sbatch ls_robolab_bench_languagespec.sbatch
set -u
date -Is; hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
bash /scratch/scholar/manors/languagespec/robolab/code/envs/robolab/run_bench.sh ${RUN:-pilot}

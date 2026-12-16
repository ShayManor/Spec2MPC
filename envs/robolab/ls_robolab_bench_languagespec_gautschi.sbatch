#!/bin/bash
#SBATCH -p smallgpu
#SBATCH -A lilly-rob1
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 64
#SBATCH -t 12:00:00
#SBATCH --signal=TERM@120
#SBATCH --open-mode=append
#SBATCH -o /scratch/gautschi/manors/languagespec/robolab/logs/%x-%j.out
# RoboLab-120 on Gautschi L40s as two 1-GPU jobs (smallgpu: 64 cores per GPU, 64 cores per job at most):
# ROLE=executor serves SFT3; ROLE=sim (PEER=<executor job>) runs Isaac, perception, MPC and the orchestrator client.
# Resumes from finished tasks. Submit with envs/robolab/submit_gautschi.sh.
set -u
date -Is; hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
L=/scratch/gautschi/manors/languagespec bash /scratch/gautschi/manors/languagespec/robolab/code/envs/robolab/run_bench.sh ${RUN:-pilot}

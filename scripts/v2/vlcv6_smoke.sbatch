#!/bin/bash
#SBATCH -J vlcv6_smoke
#SBATCH -A scholar
#SBATCH -p spark-interactive
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=58G
#SBATCH -t 00:25:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/smoke-%j.out

set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
C=$V6/code
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export MENAGERIE_PATH=$L/assets/mujoco_menagerie LANGUAGESPEC_ASSETS=$L/assets
export TASKGEN_ROBOTS_OPS=$V6/robots VLCV6_MANIFEST=$V6/robots/manifest_v6_120.jsonl VLCV6_TYPES_DIR=$C/data/taskgen/types_v6
export SPEC2MPC_ROOT=$C

echo "=== PART 2: 4-NODE 1-ROUND GRPO SMOKE TEST ==="
export CFG=$V6/grpo/vlcv6_smoke.yaml NPOL=${SLURM_JOB_NUM_NODES:-4} NMJX=1 NCPU=1 NMW=1 CPU_WORKERS=3 MW_WORKERS=2
srun --kill-on-bad-exit=0 bash $V6/grpo/vlcv6_grpo_node.sh
echo "=== SMOKE TEST COMPLETE ==="

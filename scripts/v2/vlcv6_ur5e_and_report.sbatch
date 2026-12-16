#!/bin/bash
# UR5e RoboSuite x86_64 CPU Scoring + Final VLC-v6 Report Aggregation (Scholar -p cpu).
#SBATCH -J vlcv6_report
#SBATCH -A scholar
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH --open-mode=append
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/report-%j.out

set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
C=$V6/code
CFG=${CFG:-$V6/grpo/vlcv6_grpo.yaml}
OUT=${OUT:-/depot/labi/data/manors_vlc_v6/eval}
FINAL_DIR=$OUT/final
[ ! -d "$FINAL_DIR" ] && [ -d "$OUT/final_eval" ] && FINAL_DIR=$OUT/final_eval

export PYTHONUNBUFFERED=1
export SPEC2MPC_ROOT=$C
export TASKGEN_ROBOTS_OPS=$V6/robots
export LANGUAGESPEC_ASSETS=$L/assets
export MENAGERIE_PATH=$L/assets/mujoco_menagerie
export PYTHONPATH=$C

cd "$C"
echo "$(date -Is) UR5e + Final Report job $SLURM_JOB_ID CFG=$CFG OUT=$OUT FINAL_DIR=$FINAL_DIR"

if [ -f "$FINAL_DIR/gen_ur5e.jsonl" ]; then
  $L/benchmarks/unseen/venv_rs/bin/python -u scripts/v2/vlcv6_parallel_eval.py \
    --internal-worker ur5e_cpu \
    --gen-file "$FINAL_DIR/gen_ur5e.jsonl" \
    --out-file "$FINAL_DIR/eval_ur5e.jsonl" \
    --workers 30
else
  echo "$(date -Is) WARNING: $FINAL_DIR/gen_ur5e.jsonl not found; skipping ur5e_cpu scoring"
fi

$L/benchmarks/unseen/venv_rs/bin/python -u scripts/v2/vlcv6_parallel_eval.py \
  --internal-worker report \
  --cfg "$CFG" \
  --out "$OUT"

echo "$(date -Is) Report job $SLURM_JOB_ID DONE -> $OUT/FINAL_VLCV6_REPORT.json"

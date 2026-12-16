#!/bin/bash
# Build >=10k leak-free 8-stratum GRPO pool + 64-prompt val batch + oracle-free SFT warmup dataset on Scholar.
#SBATCH -J vlcv6_pool_warm
#SBATCH -A scholar
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v6/logs/pool_warm-%j.out
set -euo pipefail
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
mkdir -p "$V6/logs"
export LANGUAGESPEC_ASSETS=$L/assets
export MENAGERIE_PATH=$L/assets/mujoco_menagerie
export TASKGEN_ROBOTS_OPS=$V6/robots
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# 1. Build 7 MuJoCo/taskgen strata (9,500 prompts + 56 val64 rows)
PYTHONPATH=$V6/code:$V6/code/scripts/v2 "$L/venv_v2/bin/python" -u "$V6/code/scripts/v2/vlcv6_build_pool.py" \
  --mode main \
  --out-dir "$V6" \
  --manifest "$V6/code/data/taskgen/robots/manifest_v6_120.jsonl" \
  --ledger "$V6/code/data/taskgen/types_v6/review_ledger.jsonl" \
  --types-dirs "$V6/code/data/taskgen/types,$V6/code/data/taskgen/types_v6" \
  --v2-dir "$V6/code/data/v2" \
  --cards-train "$V6/code/data/v2/cards/train" \
  --ops-bench "$L/benchmarks" \
  --robots-ops "$V6/robots" \
  --workers 32 \
  --repo-root "$V6/code"

# 2. Build Meta-World MT40 stratum (600 prompts + 8 val64 rows) in venv_mw if not already built
if [ ! -s "$V6/prompts_mw.jsonl" ] || [ ! -s "$V6/val_64_mw.jsonl" ]; then
  PYTHONPATH=$V6/code:$V6/code/scripts/v2 "$L/venv_mw/bin/python" -u "$V6/code/scripts/v2/vlcv6_build_pool.py" \
    --mode metaworld \
    --out-dir "$V6" \
    --v2-dir "$V6/code/data/v2" \
    --ops-bench "$L/benchmarks" \
    --repo-root "$V6/code"
fi

# 3. Merge + run full HoldoutGuard verification -> prompts_10k.jsonl, val_64_v6.jsonl, holdout_proof_v6.json
PYTHONPATH=$V6/code:$V6/code/scripts/v2 "$L/venv_v2/bin/python" -u "$V6/code/scripts/v2/vlcv6_build_pool.py" \
  --mode merge \
  --out-dir "$V6" \
  --v2-dir "$V6/code/data/v2" \
  --ops-bench "$L/benchmarks" \
  --repo-root "$V6/code"

# 4. Build oracle-free SFT warmup dataset (~450-550 rows) using 32 CPU workers
PYTHONPATH=$V6/code:$V6/code/scripts/v2 "$L/venv_v2/bin/python" -u "$V6/code/scripts/v2/vlcv6_build_sft_warm.py" \
  --out-dir "$V6" \
  --v5-train "$L/vlc_v5/data/train.jsonl" \
  --val-64 "$V6/val_64_v6.jsonl" \
  --manifest "$V6/code/data/taskgen/robots/manifest_v6_120.jsonl" \
  --ledger "$V6/code/data/taskgen/types_v6/review_ledger.jsonl" \
  --types-dirs "$V6/code/data/taskgen/types,$V6/code/data/taskgen/types_v6" \
  --v2-dir "$V6/code/data/v2" \
  --ops-bench "$L/benchmarks" \
  --robots-ops "$V6/robots" \
  --workers 32

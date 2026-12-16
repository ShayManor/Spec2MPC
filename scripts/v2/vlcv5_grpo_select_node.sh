#!/bin/bash
# One GB10 node of VLC-v5 GRPO apples-to-apples fixed-batch checkpoint selection.
set -u
L=/scratch/scholar/manors/languagespec
G=$L/vlc_v5/grpo
C=$G/code_vlcv5
k=$SLURM_NODEID
N=$SLURM_JOB_NUM_NODES

export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MENAGERIE_PATH=$L/assets/mujoco_menagerie
export LANGUAGESPEC_ASSETS=$L/assets
export TRITON_CACHE_DIR=/tmp/triton_${USER}_${SLURM_JOB_ID}_${k}
export SPEC2MPC_ROOT=$C

cd "$C"
log=$G/logs/$SLURM_JOB_ID
mkdir -p "$log"
OUT=${OUT:-$G/select_eval}
mkdir -p "$OUT"

# 1. Policy eval worker (all N nodes)
(
  export PYTHONPATH=$C
  # shellcheck disable=SC2086
  $L/sfthr/venv/bin/python scripts/v2/vlcv5_grpo_select.py \
    --cfg "$CFG" --out "$OUT" --node "$k" --n-nodes "$N" \
    --n-prompts "${NPROMPTS:-32}" --n-sampled "${NSAMPLED:-3}" \
    --temperature "${TEMP:-0.85}" --seed "${SEED:-2026}" \
    --ckpts $CKPTS >> "$log/select_${k}.log" 2>&1
) &

# 2. Meta-World MT40 CPU score worker (isolated mujoco==3.3.7)
(
  export PYTHONPATH=$G/mw_arm_site:$C:$L/benchmarks/metaworld
  export MUJOCO_GL=egl
  while [ ! -e "$OUT/DONE" ] && [ ! -e "$OUT/STOP" ]; do
    $L/arm/py/cpython-3.11.15-linux-aarch64-gnu/bin/python3.11 scripts/v2/vlcv5_grpo_score.py \
      --root "$OUT" --domains metaworld --mw-workers "${MW_WORKERS:-8}" --idle-exit-min 90 \
      >> "$log/score_mw_${k}.log" 2>&1
    sleep 3
  done
) &

# 3. MJX GPU score worker
export MUJOCO_GL=egl JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 JAX_COMPILATION_CACHE_DIR=$L/jaxcache_aarch64
(
  export PYTHONPATH=$C:$L/benchmarks/commonroad
  while [ ! -e "$OUT/DONE" ] && [ ! -e "$OUT/STOP" ]; do
    $L/arm/python scripts/v2/vlcv5_grpo_score.py \
      --root "$OUT" --domains barn,commonroad,robolab --idle-exit-min 90 \
      >> "$log/score_mjx_${k}.log" 2>&1
    sleep 3
  done
) &

wait

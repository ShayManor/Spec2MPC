#!/bin/bash
# One GB10 node of VLC-v5 Multi-Domain Physics-GRPO (srun task per node).
# Nodes 0..NPOL-1 run a policy worker + score workers; nodes >= NPOL run dedicated score workers.
# Every node runs:
#   - NMJX MJX GPU score workers (domains: barn,commonroad,robolab) via $L/arm/python
#   - NMW  Meta-World MT40 CPU score worker (domain: metaworld) via mw_arm_site (mujoco==3.3.7)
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

ROOT=$(python3 -c "import yaml; print(yaml.safe_load(open('$CFG'))['grpo']['root'])" 2>/dev/null || \
       grep -m1 'root:' "$CFG" | awk '{print $2}')
mkdir -p "$ROOT"

# 1. Policy node (0..NPOL-1)
if [ "$k" -lt "${NPOL:-16}" ]; then
  (
    export PYTHONPATH=$C
    for try in 1 2 3; do
      [ -e "$ROOT/DONE" ] || [ -e "$ROOT/STOP" ] && break
      $L/sfthr/venv/bin/python scripts/v2/vlcv5_grpo_train.py "$CFG" "$k" "${NPOL:-16}" >> "$log/policy_${k}.log" 2>&1 && break
      echo "$(date -Is) policy $k exit $? (try $try)" >> "$log/policy_${k}.log"
      sleep 20
    done
  ) &
fi

# 2. Meta-World MT40 CPU score worker (strictly isolated mujoco==3.3.7 + metaworld==3.0.0)
for s in $(seq 0 $((${NMW:-1} - 1))); do
  (
    export PYTHONPATH=$G/mw_arm_site:$C:$L/benchmarks/metaworld
    export MUJOCO_GL=egl
    while [ ! -e "$ROOT/DONE" ] && [ ! -e "$ROOT/STOP" ]; do
      $L/arm/py/cpython-3.11.15-linux-aarch64-gnu/bin/python3.11 scripts/v2/vlcv5_grpo_score.py \
        --root "$ROOT" --domains metaworld --mw-workers "${MW_WORKERS:-8}" --idle-exit-min 240 \
        >> "$log/score_mw_${k}_${s}.log" 2>&1
      sleep 5
    done
  ) &
done

# 3. MJX GPU score worker (1 per GB10 GPU, 12% XLA cap to leave generous unified-RAM headroom for 27B policy)
export MUJOCO_GL=egl JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 JAX_COMPILATION_CACHE_DIR=$L/jaxcache_aarch64
for s in $(seq 0 $((${NMJX:-1} - 1))); do
  (
    export PYTHONPATH=$C:$L/benchmarks/commonroad
    while [ ! -e "$ROOT/DONE" ] && [ ! -e "$ROOT/STOP" ]; do
      $L/arm/python scripts/v2/vlcv5_grpo_score.py \
        --root "$ROOT" --domains barn,commonroad,robolab --idle-exit-min 240 \
        >> "$log/score_mjx_${k}_${s}.log" 2>&1
      sleep 5
    done
  ) &
  sleep 10
done

wait

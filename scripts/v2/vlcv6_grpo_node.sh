#!/bin/bash
# One GB10 node of VLC-v6 8-Stratum Multi-Domain Physics-GRPO (srun task per node).
# Nodes 0..NPOL-1 run a policy worker + hybrid score workers; nodes >= NPOL run dedicated score workers.
# Every node runs:
#   - NMJX MJX GPU score worker (barn,commonroad_kart) via $L/arm/python (12% XLA cap)
#   - NCPU Procedural/Legged/Air/Arm CPU score worker (arm,quadruped,mobile_base_rover,quadrotor,humanoid) via $L/arm/python (JAX_PLATFORMS=cpu)
#   - NMW  Meta-World MT40 CPU score worker (metaworld) via mw_arm_site (mujoco==3.3.7)
set -u
L=/scratch/scholar/manors/languagespec
V6=$L/vlc_v6
G=$V6/grpo
C=$V6/code
k=$SLURM_NODEID
N=$SLURM_JOB_NUM_NODES

export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MENAGERIE_PATH=$L/assets/mujoco_menagerie
export LANGUAGESPEC_ASSETS=$L/assets
export TASKGEN_ROBOTS_OPS=$V6/robots
export VLCV6_MANIFEST=$V6/robots/manifest_v6_120.jsonl
export VLCV6_TYPES_DIR=$C/data/taskgen/types_v6
export TRITON_CACHE_DIR=/tmp/triton_${USER}_${SLURM_JOB_ID}_${k}
export SPEC2MPC_ROOT=$C

cd "$C"
log=$V6/logs/$SLURM_JOB_ID
mkdir -p "$log"

ROOT=$(python3 -c "import yaml; print(yaml.safe_load(open('$CFG'))['grpo']['root'])" 2>/dev/null || \
       grep -m1 'root:' "$CFG" | awk '{print $2}')
mkdir -p "$ROOT"

# 1. Policy node (0..NPOL-1)
if [ "$k" -lt "${NPOL:-20}" ]; then
  (
    export PYTHONPATH=$C
    for try in 1 2 3; do
      [ -e "$ROOT/DONE" ] || [ -e "$ROOT/STOP" ] && break
      $L/sfthr/venv/bin/python scripts/v2/vlcv6_grpo_train.py "$CFG" "$k" "${NPOL:-20}" >> "$log/policy_${k}.log" 2>&1 && break
      echo "$(date -Is) policy $k exit $? (try $try)" >> "$log/policy_${k}.log"
      sleep 20
    done
  ) &
fi

# 2. Meta-World MT40 CPU score worker (strictly isolated mujoco==3.3.7 + metaworld==3.0.0)
for s in $(seq 0 $((${NMW:-1} - 1))); do
  (
    export PYTHONPATH=$L/vlc_v5/grpo/mw_arm_site:$C:$L/benchmarks/metaworld
    export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    while [ ! -e "$ROOT/DONE" ] && [ ! -e "$ROOT/STOP" ]; do
      $L/arm/py/cpython-3.11.15-linux-aarch64-gnu/bin/python3.11 scripts/v2/vlcv6_grpo_score.py \
        --root "$ROOT" --domains metaworld --mw-workers "${MW_WORKERS:-2}" --idle-exit-min 240 \
        >> "$log/score_mw_${k}_${s}.log" 2>&1
      sleep 5
    done
  ) &
done

# 3. Procedural / Legged / Air / Arm CPU score worker (zero MJX GPU recompiles!)
for s in $(seq 0 $((${NCPU:-1} - 1))); do
  (
    export PYTHONPATH=$C:$L/benchmarks/commonroad
    export MUJOCO_GL=egl JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    while [ ! -e "$ROOT/DONE" ] && [ ! -e "$ROOT/STOP" ]; do
      $L/arm/python scripts/v2/vlcv6_grpo_score.py \
        --root "$ROOT" --domains arm,quadruped,mobile_base_rover,quadrotor,humanoid \
        --cpu-workers "${CPU_WORKERS:-3}" --idle-exit-min 240 \
        >> "$log/score_cpu_${k}_${s}.log" 2>&1
      sleep 5
    done
  ) &
done

# 4. Uniform MJX GPU score worker (BARN & CommonRoad only, 12% XLA cap for 27B policy headroom)
for s in $(seq 0 $((${NMJX:-1} - 1))); do
  (
    export PYTHONPATH=$C:$L/benchmarks/commonroad
    export MUJOCO_GL=egl JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
    export XLA_PYTHON_CLIENT_MEM_FRACTION=0.06 JAX_COMPILATION_CACHE_DIR=$L/jaxcache_aarch64
    while [ ! -e "$ROOT/DONE" ] && [ ! -e "$ROOT/STOP" ]; do
      $L/arm/python scripts/v2/vlcv6_grpo_score.py \
        --root "$ROOT" --domains barn,commonroad_kart --idle-exit-min 240 \
        >> "$log/score_mjx_${k}_${s}.log" 2>&1
      sleep 5
    done
  ) &
  sleep 5
done

wait

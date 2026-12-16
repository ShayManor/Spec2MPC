#!/bin/bash
# Task 15: end-to-end smoke on every robot type (Spec2MPC v2). Run from anywhere; works in the repo root.
#   smoke_all.sh [all]                 GPU box: go-to seeds for every family, summarize, every slow v2 test, summarize
#   smoke_all.sh goto FAMILY SEED...   go-to go/no-go in MjSimEnv, one JSON per seed in data/v2/smoke/goto (resumable)
#   smoke_all.sh tests [PYTEST ARGS]   every slow v2 test (sampling MPC, perception image, e2e) with MUJOCO_GL=egl
#   smoke_all.sh summarize             data/v2/smoke.json (per-family verdicts) and data/previews/v2_smoke.png
#   smoke_all.sh pool [FAMILY...]      mini PC: copy the code to Scholar and queue the go-to seeds on the shared pool
#   smoke_all.sh pull                  mini PC: fetch the pool's go-to and e2e JSONs into data/v2/smoke
# Env: PY (python, default python), SMOKE_SEEDS (default 20), SMOKE_TAG (suffix of the go-to JSONs, e.g. _fix).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
N=${SMOKE_SEEDS:-20}
FAMILIES="arm mobile_manipulator mobile_base rover2d kart quadruped humanoid quadrotor"
L=/scratch/scholar/manors/languagespec
CODE=$L/code_t15
export MUJOCO_GL=${MUJOCO_GL:-egl} XLA_PYTHON_CLIENT_PREALLOCATE=false

# seeds per pool item: slow families get one seed per item so the pool spreads them over nodes
per_item() { case $1 in humanoid) echo 1 ;; mobile_manipulator|quadruped) echo 2 ;; *) echo 5 ;; esac; }

case ${1:-all} in
  goto)
    shift; "$PY" -u tests/v2/test_e2e_v2.py goto "$@" ;;
  tests)
    shift; "$PY" -m pytest tests/v2 tests/test_leakage.py -m slow -v -rs "$@" ;;
  summarize)
    "$PY" tests/v2/test_e2e_v2.py summarize ;;
  pool)
    shift; fams=${*:-$FAMILIES}
    ssh scholar "mkdir -p $CODE/data/v2"
    rsync -a --delete --exclude __pycache__ spec2mpc configs tests scripts pyproject.toml scholar:$CODE/
    rsync -a data/v2/llm_program_cache.json scholar:$CODE/data/v2/ 2>/dev/null || true
    for f in $fams; do
      [ "$f" = kart ] && { echo "kart: v1 MPCC needs torch, not in the GB10 env; run 'smoke_all.sh goto kart ...' on a torch box"; continue; }
      k=$(per_item "$f")
      for ((a = 0; a < N; a += k)); do
        seeds=$(seq -s ' ' $a $((a + k - 1 < N - 1 ? a + k - 1 : N - 1)))
        python3 scripts/v2/scholar_pool.py submit --id "t15_goto${SMOKE_TAG:-}_${f}_$a" --gpu --cwd $CODE \
          --max-retries 2 --env PYTHONPATH=$CODE --env SMOKE_TAG="${SMOKE_TAG:-}" -- \
          "\"\$LS_PY\" -u tests/v2/test_e2e_v2.py goto $f $seeds"
      done
    done ;;
  pull)
    mkdir -p data/v2/smoke
    rsync -a scholar:$CODE/data/v2/smoke/ data/v2/smoke/ ;;
  all)
    for f in $FAMILIES; do "$PY" -u tests/v2/test_e2e_v2.py goto "$f" $(seq 0 $((N - 1))); done
    "$PY" tests/v2/test_e2e_v2.py summarize
    "$PY" -m pytest tests/v2 tests/test_leakage.py -m slow -v -rs || true
    "$PY" tests/v2/test_e2e_v2.py summarize ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac

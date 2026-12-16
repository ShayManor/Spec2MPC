#!/bin/bash
# RoboLab-120 with the full system on one 2-GPU node: GPU 1 serves the SFT3 executor (vLLM, FP8 base), GPU 0 runs
# Isaac Sim (robolab_worker.py in the Isaac Lab container), OWLv2 perception, and the client (run_bench.py), whose
# MPC plans with MJX on GPU 0 (venv_v2 needs jax[cuda12]; CPU MJX takes minutes per control step).
# ROLE=executor / ROLE=sim split the two halves over two 1-GPU jobs (Gautschi smallgpu ties 64 cores to each GPU):
# the executor job serves on its node and writes its URL to $OUT/exec_<job>.url; the sim job (PEER=<executor job>)
# waits for that URL, runs, and cancels its peer at the end; the executor job exits once its sim job is gone.
# ROLE=single puts all of it on one 48 GB GPU: vLLM starts first with GPU_UTIL of the memory (default 0.76).
# usage: run_bench.sh RUN_NAME [task ...]   env: L (work dir), TASKS (space-separated, default all), ROLE, PEER
set -u
L=${L:-/scratch/scholar/manors/languagespec}
R=$L/robolab
RUN=$1; shift
OUT=$R/bench/runs/$RUN
mkdir -p $OUT/logs $R/home $R/kit/cache $R/kit/data $R/kit/logs $R/pyuser
SHM=/dev/shm/robolab_${SLURM_JOB_ID:-local}
EPORT=${EPORT:-$((8700 + ${SLURM_JOB_ID:-0} % 500))}; WPORT=${WPORT:-$((9300 + ${SLURM_JOB_ID:-0} % 500))}
ROLE=${ROLE:-both}; EHOST=127.0.0.1; [ $ROLE = executor ] && EHOST=0.0.0.0
EGPU=1; EXTRA=; [ $ROLE = single ] && EXTRA="--gpu-util ${GPU_UTIL:-0.76} --max-model-len ${MAX_LEN:-16384}"
[ $ROLE != both ] && { EGPU=${CUDA_VISIBLE_DEVICES:-0}; SIM_GPU=${CUDA_VISIBLE_DEVICES:-0}; }  # 1-GPU job: Slurm's
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 MENAGERIE_PATH=$L/assets/mujoco_menagerie MUJOCO_GL=egl
ADAPTER=${ADAPTER:-$(ls -d $HF_HOME/hub/models--ShayManor--languagespec-sft3/snapshots/*/run/best | head -1)}
FP8=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/* | head -1)
cd $R/code
EXE=
if [ $ROLE != sim ]; then
  CUDA_VISIBLE_DEVICES=$EGPU VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=$R/code $L/venv_vllm/bin/python \
    envs/robolab/serve_executor.py --model $FP8 --adapter $ADAPTER --host $EHOST --port $EPORT $EXTRA \
    > $OUT/logs/executor-${SLURM_JOB_ID:-0}.log 2>&1 &
  EXE=$!
  for i in $(seq 180); do curl -s -o /dev/null http://127.0.0.1:$EPORT/ && break; kill -0 $EXE || break; sleep 10; done
  curl -s -o /dev/null http://127.0.0.1:$EPORT/ || { echo "executor did not start"; tail -n 30 $OUT/logs/executor-${SLURM_JOB_ID:-0}.log; exit 1; }
  echo "$(date -Is) executor up"
fi
if [ $ROLE = executor ]; then  # serve until the sim job that pairs with this one is gone
  echo "http://$(hostname -f):$EPORT" > $OUT/exec_${SLURM_JOB_ID}.url
  for i in $(seq 60); do [ -s $OUT/pair_${SLURM_JOB_ID}.sim ] && break; sleep 10; done
  SIM=$(cat $OUT/pair_${SLURM_JOB_ID}.sim 2>/dev/null)
  while kill -0 $EXE 2>/dev/null && [ -n "$SIM" ] && squeue -h -j $SIM 2>/dev/null | grep -q .; do sleep 60; done
  kill $EXE; sleep 5; kill -9 $EXE 2>/dev/null
  echo "$(date -Is) executor exit (sim job ${SIM:-none} gone)"
  exit 0
fi
EURL=http://127.0.0.1:$EPORT
if [ $ROLE = sim ]; then  # wait for the peer executor job to publish its URL and answer
  for i in $(seq 1080); do
    [ -s $OUT/exec_$PEER.url ] && curl -s -o /dev/null $(cat $OUT/exec_$PEER.url)/ && break
    squeue -h -j $PEER 2>/dev/null | grep -q . || { echo "peer executor job $PEER gone"; exit 1; }
    sleep 10
  done
  EURL=$(cat $OUT/exec_$PEER.url)
  echo "$(date -Is) executor at $EURL"
fi
SIF=$R/isaaclab_2.2.0.sif
BINDS="-B $L -B $R/kit/cache:/isaac-sim/kit/cache -B $R/kit/data:/isaac-sim/kit/data -B $R/kit/logs:/isaac-sim/kit/logs"
apptainer exec --nv --cleanenv --home $R/home $BINDS \
  --env OMNI_KIT_ACCEPT_EULA=Y,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y,PYTHONUSERBASE=$R/pyuser \
  --env PYTHONPATH=$R/code:$R/RoboLab,CUDA_VISIBLE_DEVICES=${SIM_GPU:-0} \
  $SIF bash -c "cd $R/RoboLab && /workspace/isaaclab/_isaac_sim/python.sh $R/code/envs/robolab/robolab_worker.py \
    --port $WPORT --shm-dir $SHM --headless" > $OUT/logs/worker-${SLURM_JOB_ID:-0}.log 2>&1 &
WRK=$!
[ -n "${COMMANDS:-}" ] || { set -a; . $R/bench/oai.env; set +a; }  # COMMANDS: replayed command list, no OpenAI
CUDA_VISIBLE_DEVICES=${SIM_GPU:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 \
  JAX_COMPILATION_CACHE_DIR=$L/jaxcache_x86_64 \
  PYTHONPATH=$R/code $L/venv_v2/bin/python envs/robolab/run_bench.py --run-dir $OUT --robolab-dir $R/RoboLab \
  --port $WPORT --executor-url $EURL --ledger $R/bench/openai_cost.jsonl ${TASKS:+--tasks $TASKS} \
  ${COMMANDS:+--commands $COMMANDS} "$@"
RC=$?
kill $EXE $WRK 2>/dev/null; sleep 5; kill -9 $EXE $WRK 2>/dev/null; rm -rf $SHM
[ $ROLE = sim ] && scancel $PEER
echo "$(date -Is) exit $RC"
exit $RC

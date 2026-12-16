#!/bin/bash
# Submit one executor+sim job pair for a RoboLab run on Gautschi; AFTER=<sim job> chains the pair after an earlier one.
# Default (SINGLE=1): one 1-GPU job holding executor and simulator; SINGLE=0 submits the executor+sim pair.
# usage: RUN=full [TASKS="A B"] [T=12:00:00] [SINGLE=0 AFTER_E=<exec job>] [AFTER_S=<job>] bash submit_gautschi.sh
set -eu
G=/scratch/gautschi/manors/languagespec/robolab
SB=$G/code/envs/robolab/ls_robolab_bench_languagespec_gautschi.sbatch
OUT=$G/bench/runs/${RUN:?}; mkdir -p $OUT $G/logs
T=${T:-12:00:00}
[ "${SINGLE:-1}" = 1 ] && { S=$(ROLE=single sbatch --parsable -J ls_robolab_languagespec -t $T ${AFTER_S:+-d afterany:$AFTER_S} --export=ALL $SB); echo "single $S"; exit 0; }
E=$(ROLE=executor sbatch --parsable -J ls_robolab_exec_languagespec -t $T ${AFTER_E:+-d afterany:$AFTER_E} --export=ALL $SB)
S=$(ROLE=sim PEER=$E sbatch --parsable -J ls_robolab_languagespec -t $T ${AFTER_S:+-d afterany:$AFTER_S} --export=ALL $SB)
echo $S > $OUT/pair_$E.sim
echo "executor $E sim $S"

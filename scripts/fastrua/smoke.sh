#!/bin/bash
# Fast-RUA's own LIBERO evaluation, one episode: smoke.sh TASK SEED
. "$(dirname "$0")/../../../genv.sh"; cd $FR/Fast-RUA
export API_BASE=http://127.0.0.1:48710/v1 SAM3_URL=http://127.0.0.1:18300 EGL=1 OUT_DIR=$FR/runs/smoke TASK=$1 SEED=$2
exec bash examples/eval/eval_libero.sh > $FR/logs/smoke_$1_s$2.log 2>&1

#!/bin/bash
# One attempt at the demo with the real model: record.sh NAME [CUES_JSON]   -> runs/demo/NAME
. "$(dirname "$0")/../../../genv.sh"; cd $FR; D=duplex/scripts/fastrua; R=runs/demo/$1; mkdir -p $R
sed "s|CLIPS|$FR/duplex/clips|" ${2:-$D/cues_demo.json} > $R/cues.json
PYTHONDONTWRITEBYTECODE=1 $RUA_HARNESS_PYTHON -m pyrualean.skydive.fastrua.play --task ${TASK:-libero_goal_t1} --seed ${SEED:-40} --out $R --cues $R/cues.json ${EXTRA:-} 2>&1 | tee $R/stdout.log | tail -2

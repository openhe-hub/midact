#!/bin/bash
# The adapter in the LIBERO simulator without a model or GPU server: fixed replies, one typed interruption.  -> runs/dry_run
. "$(dirname "$0")/../../../genv.sh"; cd $FR; export PYTHONDONTWRITEBYTECODE=1; O=runs/dry_run; mkdir -p $O
$RUA_HARNESS_PYTHON duplex/scripts/fastrua/fake_llm.py $O/last.json > $O/fake.log 2>&1 & F=$!; trap "kill $F" EXIT
echo '[{"text":"No, put the bowl on the plate!","mode":"redirect","when":"step:25"}]' > $O/cues.json
timeout 120 $RUA_HARNESS_PYTHON -m pyrualean.skydive.fastrua.play --task libero_goal_t1 --seed 40 --out $O --cues $O/cues.json --api-base http://127.0.0.1:18999/v1 --sam3-url "" 2>&1 | tail -15

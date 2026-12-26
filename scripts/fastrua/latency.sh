#!/bin/bash
# The latency table of docs/repro/FASTRUA.md against the running server, to runs/latency.   latency.sh LABEL
# Requests: runs/latency/early from make_early_prompts.py, runs/latency/{long,prime} from pick_long.py.
. "$(dirname "$0")/../../../genv.sh"; cd $FR; L=${1:?label}; B="$RUA_HARNESS_PYTHON duplex/scripts/fastrua/latency_bench.py"; O=runs/latency
$B --requests $O/early --label ${L}_early --out $O/${L}_early.json
$B --requests $O/early --glob "*_s2.json" --warmup 0 --cold --label ${L}_early_cold --out $O/${L}_early_cold.json
$B --requests $O/long --prime $O/prime --warmup-last --label ${L}_long --out $O/${L}_long.json

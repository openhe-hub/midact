#!/bin/bash
# Extra render processes for one run and view.   render_help.sh GPU RUN VIEW "FRACTION ..." [arguments]
cd "$(dirname "$0")/../../.."; export GPU=$1; R=$2; V=$3; F=$4; shift 4
for s in $F; do bash duplex/scripts/fastrua/cycles.sh $R $V --start $s "$@" > logs/help_$(basename $R)_${V}_$s.log 2>&1 & done; wait

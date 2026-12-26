#!/bin/bash
# Pictures for the further videos, one queue per GPU (about 2 GB each).   render_more.sh 0|1
cd "$(dirname "$0")/../../.."; export GPU=$1; C="bash duplex/scripts/fastrua/cycles.sh"; M=runs/more
if [ $1 = 0 ]; then
  $C $M/minds_01 low --wrist; $C $M/chaos_05 low --wrist
else
  $C $M/pair_duplex_1 pair --size 960x1080; $C $M/pair_turns_1 pair --size 960x1080; $C $M/minds_01 close; $C $M/chaos_05 close
fi | grep --line-buffered -v "^Fra:\|^Saved\|^ Time\|^$\|^Time"
echo RENDERDONE

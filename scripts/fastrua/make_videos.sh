#!/bin/bash
# The finished videos from the recordings and their rendered frames, to runs/video.   make_videos.sh pair|minds|chaos|dojo
. "$(dirname "$0")/../../../genv.sh"; cd $FR; export FFMPEG=$($RUA_HARNESS_PYTHON -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
P=work/envs/blender/bin/python; M=runs/more; C="$P duplex/scripts/fastrua/compose.py"; mkdir -p runs/video/master; k=$1; shift
case $k in
pair) $C pair $M/pair_duplex_1 $M/pair_turns_1 runs/video/duplex_vs_turns.mp4 --view pair --others $M/pair_duplex_2 $M/pair_turns_2 --master runs/video/master/pair.mp4 --card 8 "$@" ;;
minds) $C one $M/minds_01 runs/video/changing_minds.mp4 --view low --title "Two changes of mind" --master runs/video/master/minds.mp4 "$@" \
  --note "Recorded four times. All four completed both final instructions in turn; in two of them the bowl was no longer on the cabinet at the end. This is the first take." ;;
chaos) $C one $M/chaos_06 runs/video/long_take.mp4 --view low --title "Long take: three tasks" --master runs/video/master/chaos.mp4 --card 8 "$@" \
  --note "Recorded six times. Four takes did not finish. Take 5 finished each task in turn but undid the first two during the third. This is take 6, the only one with all three true at the end." --note "Each task had 600 control steps here, twice LIBERO-PRO's usual limit. \"Stop\" and \"continue\" handling is ours." ;;
dojo) $C one runs/dojo/voice_03 runs/video/robodojo.mp4 --view rtx --title "Two arms: a spoken correction" --master runs/video/master/dojo.mp4 --card 9 "$@" \
  --note "Three complete takes, all stacked. Only this one, the first, followed the spoken order; in the other two the wooden block was asked for but the white one ended on top. Two more starts were void: out of GPU memory, model server down." ;;
esac

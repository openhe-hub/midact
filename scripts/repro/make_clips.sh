#!/bin/bash
# 用 macOS `say` 生成语音指令(合成语音,不是真人录音)。用法: bash make_clips.sh <out-dir>
set -euo pipefail
out=${1:?usage: make_clips.sh <out-dir>}; mkdir -p "$out"
mk() { say -v "$2" -r "$3" -o "$out/$1.wav" --file-format=WAVE --data-format=LEI16@16000 "$4"; }
mk en_redirect_plate  Samantha 185 "Stop! Put the bowl on the plate instead."
mk en_redirect_short  Samantha 200 "No, put the bowl on the plate!"
mk en_next_cheese     Samantha 180 "Now put the cream cheese in the bowl."
mk en_next_wine       Samantha 180 "Now put the wine bottle on top of the cabinet."
mk en_next_stove      Samantha 180 "Now turn on the stove."
mk en_stop            Samantha 190 "Stop!"
mk en_go_on           Samantha 180 "Okay, go on."
mk en_good            Samantha 180 "Nice, keep going."
mk zh_stop            Tingting 200 "停！"
mk zh_go_on           Tingting 185 "好，继续吧。"
mk zh_good            Tingting 185 "嗯，不错，继续。"
mk zh_redirect_plate  Tingting 190 "别放炉子上了，把碗放到盘子上。"
mk zh_next_cheese     Tingting 185 "现在把奶油奶酪放进碗里。"
mk zh_next_wine       Tingting 185 "现在把酒瓶放到柜子顶上。"
mk zh_next_stove      Tingting 185 "现在打开炉灶。"
mk en_top_white        Samantha 205 "No! The white one goes on top."
mk en_top_black        Samantha 205 "No! The black one goes on top."
mk en_top_wood         Samantha 205 "No! The wooden one goes on top."

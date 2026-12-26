#!/bin/bash
# The demo's spoken lines, all English, one voice (macOS `say`, synthetic).  Usage: make_clips.sh OUT_DIR [VOICE]
set -euo pipefail
out=${1:?usage: make_clips.sh OUT_DIR [VOICE]}; voice=${2:-Samantha}; mkdir -p "$out"
mk() { say -v "$voice" -r "$2" -o "$out/$1.wav" --file-format=WAVE --data-format=LEI16@16000 "$3"; }
mk redirect_plate 190 "No, put the bowl on the plate!"
mk next_cheese    180 "Now put the cream cheese in the bowl."
mk actually_cabinet 185 "Actually, put the bowl on top of the cabinet!"
mk next_bottle      180 "Now put the wine bottle on top of the cabinet."
mk next_stove       180 "Now turn on the stove."
mk stop             190 "Stop!"
mk go_on            180 "Okay, continue."
mk good             180 "Good, keep going."
mk top_white        205 "No! The white one goes on top."
mk top_black        205 "No! The black one goes on top."
mk top_wood         205 "No! The wooden one goes on top."

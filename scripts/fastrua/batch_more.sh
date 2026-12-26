#!/bin/bash
# All further takes, one after another.  Written before the runs: every take is kept and reported; the side by
# side video uses pair 1 whatever its outcome, the other videos the first take in which everything succeeds.
cd "$(dirname "$0")/../../.."; D=duplex/scripts/fastrua
for n in 1 2; do
  bash $D/record.sh more/pair_duplex_$n $D/cues_pair.json
  EXTRA=--turn-based bash $D/record.sh more/pair_turns_$n $D/cues_pair.json
done
for n in 03 04; do bash $D/record.sh more/minds_$n $D/cues_minds.json; done
for n in 04 05 06; do EXTRA="--steps 600" bash $D/record.sh more/chaos_$n $D/cues_chaos.json; done
echo BATCHDONE

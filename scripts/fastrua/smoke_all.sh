#!/bin/bash
# The ten smoke-test episodes (seed 20), chosen before any was run; three at a time.  Needs vllm, gateway and sam3.
printf "%s\n" libero_goal_t0 libero_goal_t1 libero_goal_t5 libero_goal_t8 libero_spatial_t0 libero_spatial_t5 libero_object_t0 libero_object_t5 libero_10_t0 libero_10_t4 | xargs -P 3 -I{} bash "$(dirname "$0")/smoke.sh" {} 20

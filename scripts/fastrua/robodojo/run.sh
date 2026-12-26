#!/bin/bash
# One RoboDojo episode with a spoken correction.   run.sh NAME [plain]      env: SEED LAYOUT TASK SIMGPU REPLAY PD_FPS PD_AT PD_PATH
# "plain" is Fast-RUA's own policy without speech; REPLAY=NAME only re-renders that run's recording.
. "$(dirname "$0")/../../../../genv.sh"; set -eo pipefail; cd $FR
: "${OMNI_KIT_ACCEPT_EULA:?read the NVIDIA Isaac Sim licence; if you accept it, set OMNI_KIT_ACCEPT_EULA=YES}"
N=${1:?name}; R=$FR/runs/dojo/$N; mkdir -p $R/voice; POL=RuaDuplex; [ "$2" = plain ] && POL=RuaHarness
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA PRIVACY_CONSENT=N PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export ROBODOJO_MAX_BASH_RETRIES=1 ROBODOJO_RUN_ID=$N ROBODOJO_LAYOUT_IDS=${LAYOUT:-0} EVAL_ENV_TYPE=sim NO_PROXY=127.0.0.1,localhost
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export HOME=$WORK_DIR/home OMNI_USER_DIR=$WORK_DIR/home XDG_CACHE_HOME=$WORK_DIR/cache XDG_DATA_HOME=$WORK_DIR/home/data XDG_CONFIG_HOME=$WORK_DIR/home/config
mkdir -p $HOME
export RUA_HARNESS_API_BASE=http://127.0.0.1:18080/v1 RUA_HARNESS_API_KEY_FILE= OPENAI_API_KEY=local-eval RUA_HARNESS_SAM3_URL=http://127.0.0.1:18300
export RUA_HARNESS_RESULT_DIR=$R/policy RUA_HARNESS_MAX_TURNS=${MAX_TURNS:-60} RUA_HARNESS_STREAM=false
export PD_ASR_URL=http://127.0.0.1:18456 PD_CUES=$R/cues.json PD_STEP_LIM=${STEP_LIM:-}
[ $POL = RuaDuplex ] && export PD_VOICE_DIR=$R/voice
sed "s|CLIPS|$FR/duplex/clips|g" duplex/scripts/fastrua/robodojo/${CUES:-cues.json} > $R/cues.json
[ -n "$REPLAY" ] && export PD_REPLAY=$FR/runs/dojo/$REPLAY
export PATH=$FR/robodojo/conda/bin:$WORK_DIR/envs/harness/bin:$PATH
cd robodojo/RoboDojo
exec bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/$POL --task ${TASK:-stack_blocks} --ckpt no-checkpoint --env-cfg arx_x5 \
  --action-type joint --policy-env $WORK_DIR/envs/harness --eval-env $WORK_DIR/envs/robodojo --policy-gpu ${SIMGPU:-0} --env-gpu ${SIMGPU:-0} \
  --eval-num 1 --seed ${SEED:-2} > $R/stdout.log 2>&1

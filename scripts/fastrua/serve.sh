#!/bin/bash
# Our services on the GPU server, all on 127.0.0.1; each PID goes to run/NAME.pid.
#   serve.sh vllm dflash|none     serve.sh gateway     serve.sh sam3     serve.sh asr     serve.sh stop NAME
. "$(dirname "$0")/../../../genv.sh"; cd $FR; mkdir -p run logs runs
bg() { name=$1; shift; setsid nohup "$@" > logs/$name.log 2>&1 < /dev/null & echo $! > run/$name.pid; echo "$name pid $(cat run/$name.pid)"; }
case $1 in
vllm)
  export MODEL_PATH=$FR/weights/Fast-RUA-27B-RL DRAFT_MODEL=$FR/weights/Qwen3.8-27B-DFlash2 SPEC_METHOD=$2 PYTHON_BIN=$WORK_DIR/envs/server/bin/python
  export TEMPERATURE=1.0 TOP_P=0.95 GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85} HOST=127.0.0.1; unset PYTHONPATH
  # as in Fast-RUA/scripts/gpu_process_variables.sh: the CUDA toolkit (nvcc) is inside the environment
  export CUDA_HOME=$WORK_DIR/envs/server/lib/python3.12/site-packages/nvidia/cu13 CUDA_CACHE_PATH=$WORK_DIR/cache/cuda
  export PATH=$WORK_DIR/envs/server/bin:$CUDA_HOME/bin:$PATH
  # "none" gets the same prefix cache as dflash, so the two differ only in speculative decoding
  extra=(); [ "$2" = none ] && extra=(--enable-prefix-caching --mamba-cache-mode align --block-size 128)
  bg vllm bash Fast-RUA/serving/serve_vllm.sh "${extra[@]}" ;;
gateway) bg gateway $RUA_HARNESS_PYTHON -u Fast-RUA/serving/local_gateway.py --model fast-rua-qwen27b --records-dir runs/gateway --temperature 1.0 --top-p 0.95 ;;
sam3) CUDA_VISIBLE_DEVICES=${2:-0} bg sam3 env HF_HUB_OFFLINE=1 MALLOC_ARENA_MAX=4 $RUA_HARNESS_PYTHON Fast-RUA/harness/services/sam3_server.py --port 18300 --checkpoint weights/sam3.pt ;;
asr) N=$WORK_DIR/envs/harness/lib/python3.11/site-packages/nvidia
  LD_LIBRARY_PATH=$N/cublas/lib:$N/cudnn/lib bg asr $RUA_HARNESS_PYTHON duplex/scripts/fastrua/asr_server.py --model-dir weights/fwhisper --port 18456 --gpu 1 ;;
stop) p=$(cat run/$2.pid) || exit 1; kill -- -$p 2>/dev/null
  for i in $(seq 20); do pgrep -g $p > /dev/null || break; sleep 1; done  # vLLM's workers can outlive a crashed server
  pgrep -g $p > /dev/null && kill -9 -- -$p; rm run/$2.pid; echo "stopped $2 ($p)" ;;
esac

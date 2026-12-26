# Environment of the work folder on the GPU server.  Copy to WORK_FOLDER/genv.sh and set FR; every script here
# looks for it there (this repository is WORK_FOLDER/duplex).  All caches stay inside the folder.
export FR=/path/to/work-folder WORK_DIR=/path/to/work-folder/work
export HF_HOME=$WORK_DIR/cache/hf XDG_CACHE_HOME=$WORK_DIR/cache TMPDIR=$WORK_DIR/tmp PIP_CACHE_DIR=$WORK_DIR/cache/pip
export UV_CACHE_DIR=$WORK_DIR/cache/uv UV_PYTHON_INSTALL_DIR=$WORK_DIR/envs/uv-python UV_CREDENTIALS_DIR=$WORK_DIR/cache/uv-credentials
export TORCH_HOME=$WORK_DIR/cache/torch VLLM_CACHE_ROOT=$WORK_DIR/cache/vllm TRITON_CACHE_DIR=$WORK_DIR/cache/triton
export FLASHINFER_WORKSPACE_BASE=$WORK_DIR/cache NUMBA_CACHE_DIR=$WORK_DIR/cache/numba MPLCONFIGDIR=$WORK_DIR/cache/mpl
export PYTHONNOUSERSITE=1 VLLM_NO_USAGE_STATS=1
export RUA_HARNESS_PYTHON=$WORK_DIR/envs/harness/bin/python
export RUA_HARNESS_LIBERO_PYTHON=$FR/Fast-RUA/harness/.venvs/bench-libero/bin/python
export RUA_HARNESS_LIBERO_ENV=$FR/Fast-RUA/harness/.bench-data/libero-pro/env.sh
export PYTHONPATH=$FR/Fast-RUA/harness/src:$FR/duplex/src

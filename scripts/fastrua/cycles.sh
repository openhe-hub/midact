#!/bin/bash
# cycles.sh RUN VIEW [render_cycles arguments]: export the scene once, render to RUN/frames_VIEW  (GPU: env GPU, default 0)
. "$(dirname "$0")/../../../genv.sh"; cd $FR; R=$1; V=$2; shift 2; D=duplex/scripts/fastrua
if [ ! -f $R/scene.npz ]; then (. $RUA_HARNESS_LIBERO_ENV; export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1
  PYTHONPATH=$FR/Fast-RUA/harness/src $RUA_HARNESS_LIBERO_PYTHON $D/export_scene.py $R $R/scene.npz); fi
unset PYTHONPATH; export CUDA_VISIBLE_DEVICES=${GPU:-0} BLENDER_USER_RESOURCES=$WORK_DIR/cache/blender
exec $WORK_DIR/envs/blender/bin/python $D/render_cycles.py $R/scene.npz $R/frames_$V --view $V "$@"

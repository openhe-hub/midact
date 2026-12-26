#!/bin/bash
# Quick video of a LIBERO run with the simulator's own renderer.   render_demo.sh RUN OUT.mp4 [render_demo.py arguments]
. "$(dirname "$0")/../../../genv.sh"; . $RUA_HARNESS_LIBERO_ENV; cd $FR
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 PYTHONDONTWRITEBYTECODE=1 FFMPEG=$($RUA_HARNESS_PYTHON -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
PYTHONPATH=$FR/Fast-RUA/harness/src exec $RUA_HARNESS_LIBERO_PYTHON duplex/scripts/fastrua/render_demo.py "$@"

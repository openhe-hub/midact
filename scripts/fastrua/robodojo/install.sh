#!/bin/bash
# RoboDojo (Isaac Sim 5.1) inside our folder on the GPU server, after RoboDojo's own scripts/install.sh but with
# uv and a venv: no conda, no sudo, nothing outside $FR.   install.sh env | assets
. "$(dirname "$0")/../../../../genv.sh"; set -eo pipefail
: "${OMNI_KIT_ACCEPT_EULA:?read the NVIDIA Isaac Sim licence; if you accept it, set OMNI_KIT_ACCEPT_EULA=YES}"; export OMNI_KIT_ACCEPT_EULA
unset PYTHONPATH; export TERM=xterm-256color UV_HTTP_TIMEOUT=600
export UV_PYTHON_INSTALL_DIR=$WORK_DIR/envs/uv-python
R=$FR/robodojo/RoboDojo; E=$WORK_DIR/envs/robodojo; UV=$WORK_DIR/bin/uv; cd $R
pip() { $UV pip "$1" --python $E/bin/python "${@:2}"; }
case $1 in
env)
  git submodule update --init --depth 1 third_party/IsaacLab third_party/curobo XPolicyLab
  [ -x $E/bin/python ] || $UV venv --seed --python 3.11 $E
  cat > $FR/robodojo/constraints.txt <<C
numpy==1.26.0
packaging==23.0
typing_extensions==4.12.2
filelock==3.13.1
websockets==12.0
scipy==1.15.3
warp-lang==1.11.0
click==8.1.7
psutil==5.9.8
C
  C="-c $FR/robodojo/constraints.txt"
  pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0  # PyPI build (cu126)
  pip install $C "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
  pip install $C huggingface_hub transforms3d open3d msgpack-numpy opencv-python-headless==4.11.0.86 pillow matplotlib scikit-learn
  echo BASEDONE
  for p in isaaclab isaaclab_assets isaaclab_tasks; do pip install $C --no-build-isolation -e third_party/IsaacLab/source/$p; done
  pip install $C --no-build-isolation -e "third_party/curobo[cu12]"
  echo ENVDONE ;;
assets)
  $WORK_DIR/envs/harness/bin/python - <<P
from huggingface_hub import HfApi, snapshot_download
import collections
i = HfApi().dataset_info("RoboDojo-Benchmark/RoboDojo", files_metadata=True)
c = collections.Counter()
for s in i.siblings:
    c["/".join(s.rfilename.split("/")[:2])] += s.size or 0
for k, v in c.most_common(12): print(k, round(v / 1e6), "MB")
P
  ;;
esac

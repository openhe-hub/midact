# 服务器环境怎么装的

2026-12-25 的实际步骤整理，供以后重建。命令按当时用的写，合在一起没有从头重跑过。
都在工作目录 `$FR` 下，先按 `scripts/fastrua/genv.example.sh` 建好 `genv.sh`，再 `. ./genv.sh`。`uv` 在 `$WORK_DIR/bin`。

## 代码和权重

- Fast-RUA：`github.com/roboterax/Fast-RUA`，提交 `e1833be87b76a24d3c88aa76b9a32e22a8a583f8`，放在 `$FR/Fast-RUA`。
- 本仓库：`src/` 和 `scripts/` 放在 `$FR/duplex`。
- 权重在 `$FR/weights`：
  - `Fast-RUA-27B-RL`：Hugging Face `Haodong082399/Fast-RUA-27B-RL`，版本 `5b1079a212feeb20c649c516d46acc64227d5a44`
  - `Qwen3.8-27B-DFlash2`：推测解码用的草稿模型
  - `sam3.pt`：sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`
  - `fwhisper`：faster-whisper 格式的 Whisper large-v3-turbo
- `sam3.pt` 要先在 Hugging Face 的 `facebook/sam3` 页面申请。

## 环境

服务（vLLM，Python 3.12）：先跑 `Fast-RUA/scripts/install.sh server`。网络下载不稳时，可以把 wheel 先放进 `$FR/wheels`，再补装：

```bash
cd Fast-RUA
uv pip install --python $WORK_DIR/envs/server/bin/python --constraint scripts/install/verl/constraints.txt \
  --override scripts/install/verl/overrides.txt --find-links $FR/wheels \
  --find-links https://flashinfer.ai/whl/flashinfer-cubin/ -r pyproject.toml --extra server
uv pip install --python $WORK_DIR/envs/server/bin/python --no-deps -e .
```

overrides 里的 `triton==3.8.0` 当时改成了本地 wheel 的路径。装完还要跑 `scripts/install/common.sh` 里的 `link_cuda_toolkit`。

Harness（SAM3、Whisper、回合进程，Python 3.11）：

```bash
uv venv --seed --python 3.11 $WORK_DIR/envs/harness
uv pip install --python $WORK_DIR/envs/harness/bin/python -r Fast-RUA/harness/requirements.txt torch==2.7.0 torchvision==0.22.0 \
  "sam3 @ git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8" einops==0.8.1 pycocotools==2.0.11 \
  psutil==5.9.8 timm==1.0.30 huggingface_hub==0.36.2 imageio-ffmpeg faster-whisper setuptools h5py msgpack-numpy pydantic
```

LIBERO：`Fast-RUA/harness/scripts/setup/setup_libero.sh`，`BASE_PY` 指向 harness 的 Python。
素材来自 `RLinf/LIBERO-PRO-assets`，版本 `e4b10c9adc5735c9c8776917527178e693ef10b3`。

渲染：`work/envs/blender`，Python 3.11，装 `bpy` 4.5.18、`numpy` 1.26.4、`pillow`。

RoboDojo：`scripts/fastrua/robodojo/install.sh env`，再 `link.sh`。提交是 `d419d611ff7c5541be986c43e63420fa70e792c8`。另外手工改过：

- 环境里多装 `h5py`、`omegaconf`。
- `third_party/IsaacLab/apps/isaaclab.python.kit`：URDF importer 的版本从 2.4.31 改成 2.4.30。
- 为 x5 和 franka 生成 `curobo.yml`。
- 三个要联网取的材质下载到 `Assets/Material/omni/`，再用 `scripts/fastrua/robodojo/relink.py` 改两个 USD 里的引用。原文件留有 `.orig`。

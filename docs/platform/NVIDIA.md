# NVIDIA 环境安装

```bash
# 定位共享环境、训练数据和自己的工作目录。
AFS_MOUNT=${AFS_MOUNT:-/mnt/data}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"
# A800 的实验文件与数据在本机挂载的 AFS 上。
export ASSETS="$DATA_ROOT/assets/main-recipes-20261208"
export CHECKPOINTS="$DATA_ROOT/assets/quickstart-20261209/checkpoints"
export UP_IMAGENET_ROOT="$DATA_ROOT/datasets/imagenet-1k"
export COCO_ROOT="$DATA_ROOT/datasets/coco2017"
export PLATFORM=nvidia TORCH_CUDA_ARCH_LIST=8.0  # A800
export CUDA_VISIBLE_DEVICES=0  # 四卡用 0,1,2,3
```

## 激活已有 A800 环境

```bash
# 定位 AFS 上已有的 Python 和 CUDA 12.6。
ENV="${ENV:-$DATA_ROOT/environments/a800-cu126-up871618a}"

# 激活 Python 环境并加载 CUDA 编译器和共享库。
source "$ENV/venv/bin/activate"
export VIRTUAL_ENV="$ENV/venv"
export CUDA_HOME="$ENV/cuda-12.6"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/gl:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi
```

## 安装新环境

以下命令适用于 Ubuntu 24.04 x86_64，需已安装 NVIDIA 驱动。新环境会建在 AFS 的 `environments/nvidia` 目录。

```bash
# 安装系统依赖和 CUDA 12.6 编译工具。
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
admin=()
if (( EUID != 0 )); then admin=(sudo); fi
"${admin[@]}" apt-get update
"${admin[@]}" apt-get install -y python3.12-venv python3.12-dev build-essential git curl libgl1 libglib2.0-0t64
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  curl -fsSLo /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  "${admin[@]}" dpkg -i /tmp/cuda-keyring.deb
  "${admin[@]}" apt-get update
  "${admin[@]}" apt-get install -y cuda-toolkit-12-6
fi

# 创建并激活 Python 环境，安装 CUDA 版 PyTorch。
mkdir -p "$DATA_ROOT/environments"
ENV="$DATA_ROOT/environments/nvidia"
python3.12 -m venv "$ENV"
source "$ENV/bin/activate"
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi
```

在当前终端继续[安装 UP](../../README.md#安装-up)。

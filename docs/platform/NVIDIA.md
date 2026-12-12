# NVIDIA 环境

## 环境要求

使用 NVIDIA PyTorch 25.06 环境（Ubuntu 24.04、Python 3.12、CUDA 12.9）。使用共享数据时，把 AFS 挂载到 `/mnt/data`，把 ImageNet 和 COCO 所在的 AOSS 挂载到 `/mnt/aoss`。

```bash
# 查看设备，按分配的卡号选卡。
nvidia-smi
export PLATFORM=nvidia
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"  # 四卡示例为 0,1,2,3

# 设置共享目录和个人工作目录。
AFS_MOUNT=${AFS_MOUNT:-/mnt/data}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"
```

以下两种环境任选一种。

## 预装环境（推荐）

```bash
# 激活已安装 UP、CUDA 算子和 YOLO26s 依赖的环境。
ENV="$DATA_ROOT/environments/nvidia-20261212"
source "$ENV/bin/activate"
export LD_LIBRARY_PATH="$ENV/gl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

激活后直接[验证环境](#验证环境)。

## 基础环境

需要 Git、G++、`nvcc` 和 `venv`。共享环境已提供 OpenGL 库。自建环境可用 `apt-get install -y libgl1 libglib2.0-0t64` 安装。

```bash
# 在个人目录创建环境，复用镜像内的 PyTorch 和 torchvision。
mkdir -p "$UP_ROOT/environments"
ENV="$UP_ROOT/environments/nvidia"
python3 -m venv --system-site-packages "$ENV"
source "$ENV/bin/activate"

# 加载 CUDA 工具链和共享目录中的 OpenGL 库。
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MAX_JOBS=4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$DATA_ROOT/environments/nvidia-20261212/gl:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

按 [README 安装 UP](../../README.md#安装)。当前集群可展开“从 GitHub 直接下载源码”。

## 验证环境

```bash
python -c 'import up.extensions._C, torch; from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform, torch.cuda.get_device_name(0))'
```

输出 `nvidia` 和显卡型号后，回到 [Quickstart 选择模型](../../README.md#选择模型)。自备数据见[数据与权重准备](DATA.md)。

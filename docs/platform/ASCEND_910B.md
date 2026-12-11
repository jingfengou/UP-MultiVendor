# 昇腾 910B 环境

## 进入 910B 环境

创建实例时选择 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11`，并把 AFS 挂载到 `/data`。当前终端没有 Docker，镜像由算力平台在创建实例时提供。

```bash
# 设置 AFS 路径和可见卡。
export AFS_MOUNT="${AFS_MOUNT:-/data}"
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"
export DATA_DIR="${DATA_DIR:-$AFS_MOUNT/helandi/train/up-bench/data}"
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"  # 四卡用 0,1,2,3
YOLO26_PLATFORM_TRAIN_OPTS=(runtime.deterministic false dataset.recipe.deterministic false)

# 加载 CANN 并检查设备和挂载。
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
findmnt -T "$AFS_MOUNT"
```

下面两种方式选一种。

## 使用已有环境

```bash
# 激活 AFS 上已装好 UP 和 YOLO26s 依赖的环境。
ENV="$DATA_ROOT/environments/ascend-910b"
source "$ENV/bin/activate"
```

继续 Quickstart 的[准备源码和配置](../../README.md#准备源码和配置)，然后直接[选择模型](../../README.md#选择模型)，跳过两处安装。

## 创建新环境

```bash
# 在 CANN 实例内安装系统依赖。
apt-get update
apt-get install -y python3.11-venv git build-essential libgl1 libglib2.0-0 ca-certificates

# 在 AFS 创建独立环境并安装配套的 PyTorch 和 NPU 扩展。
mkdir -p "$DATA_ROOT/environments"
ENV=$(mktemp -d "$DATA_ROOT/environments/ascend-910b.XXXXXX")
python3.11 -m venv "$ENV"
source "$ENV/bin/activate"
python -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy==1.26.4' torch-npu==2.7.1.post2 \
  attrs cloudpickle decorator ml-dtypes psutil absl-py tornado
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

从 Quickstart 的[准备源码和配置](../../README.md#准备源码和配置)继续，按顺序安装并运行。

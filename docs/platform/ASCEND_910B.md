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

## 使用基础环境安装本项目

适用于已经能正常使用 910B，但还没有安装 UP-MultiVendor 和 YOLO26s 依赖的环境。基础环境需要满足：

- Ubuntu 22.04、Python 3.11。
- CANN 8.5.0 与 910B 驱动可用。
- `torch==2.7.1+cpu`、`torchvision==0.22.1+cpu`、`torch-npu==2.7.1.post2` 已安装。
- `python -c 'import torch, torch_npu; print(torch.npu.device_count())'` 能识别到 NPU。
- `git`、编译工具和 `libgl1` 可用。

例如，使用算力平台提供的 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11` 实例环境，并进入已经装好上述 PyTorch/NPU 组件的 Python 环境：

```bash
# 激活已有的 910B 基础 Python 环境。
ENV=/path/to/ascend-910b-base
source "$ENV/bin/activate"

# 确认 PyTorch、torch_npu 和设备可用。
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

然后从 Quickstart 的[准备源码和配置](../../README.md#准备源码和配置)开始，执行「安装 UP」。选择 YOLO26s 时再执行「安装 YOLO26s 依赖」。

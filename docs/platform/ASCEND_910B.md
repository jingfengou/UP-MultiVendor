# 昇腾 910B 环境

## 1. 进入 910B 环境

创建实例时选择 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11`，并把 AFS 挂载到 `/data`。当前终端没有 Docker，镜像由算力平台在创建实例时提供。

```bash
# 确认 NPU 和 AFS 已挂载。
npu-smi info
findmnt -T /data
```

## 2. 激活已有环境

```bash
# 使用 AFS 上已有的 Python 环境，并加载 CANN 运行库。
export AFS_MOUNT="${AFS_MOUNT:-/data}"
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"  # 可按实际工作目录修改
export ENV="${ENV:-$DATA_ROOT/environments/ascend-910b}"

export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV/bin/activate"

# 设置平台并确认 Python、PyTorch 和 NPU 可用。
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
python -c 'import sys, torch, torch_npu; print(sys.executable, sys.prefix, torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

## 3. 选择实验数据

```bash
# 使用 910B 主实验的数据目录和 YOLO26s 确定性设置。
export DATA_DIR="${DATA_DIR:-$AFS_MOUNT/helandi/train/up-bench/data}"
YOLO26_PLATFORM_TRAIN_OPTS=(runtime.deterministic false dataset.recipe.deterministic false)
```

在当前终端继续[安装 UP](../../README.md#安装-up)。

# 昇腾 910B 环境

## 环境要求

创建实例时选择 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11`，并把 AFS 挂载到 `/data`。在实例终端执行以下命令。

```bash
# 设置 AFS 路径和可见卡。
export AFS_MOUNT="${AFS_MOUNT:-/data}"
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"
export DATA_DIR="${DATA_DIR:-$AFS_MOUNT/helandi/train/up-bench/data}"
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"  # 四卡用 0,1,2,3

# 加载 CANN 并检查设备和挂载。
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
findmnt -T "$AFS_MOUNT"
```

下面两种方式选一种。

## 预装环境（推荐）

```bash
# 激活 AFS 上已装好 UP 和 YOLO26s 依赖的环境。
ENV="$DATA_ROOT/environments/ascend-910b-20261212"
source "$ENV/bin/activate"
```

激活后直接[验证环境](#验证环境)。

## 基础环境

使用已装好 CANN 8.5.0、Python 3.11、`torch==2.7.1+cpu`、`torchvision==0.22.1+cpu`、`torch-npu==2.7.1.post2`、`setuptools` 和 `wheel` 的环境。系统需提供 Git 和 `libgl1`。

```bash
# 激活基础环境，检查 NPU。
source /path/to/ascend-910b-base/bin/activate
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

按 [README 安装 UP](../../README.md#安装)。已安装[运行依赖](../../requirements/runtime.txt)时，也可以下载源码后用下方离线命令安装。

<details>
<summary>使用 AFS 中的 YOLO26s 离线依赖</summary>

```bash
# 在源码目录的上一级执行。
python -m pip install ./UP-MultiVendor --no-build-isolation --no-index \
  --find-links "$DATA_ROOT/assets/quickstart-20261209/pypi-wheels"
```

</details>

## 验证环境

```bash
python -c 'from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform)'
```

输出 `ascend_npu` 后，回到 [Quickstart 选择模型](../../README.md#选择模型)。

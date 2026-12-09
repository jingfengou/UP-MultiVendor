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
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"  # 可按实际工作目录修改
export ENV="${ENV:-$DATA_ROOT/environments/ascend-910b}"

export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV/bin/activate"

# 设置平台并确认 Python、PyTorch 和 NPU 可用。
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
python -c 'import sys, torch, torch_npu; print(sys.executable, sys.prefix, torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

## 3. 设置数据和权重

演示数据目录默认指向 `/data/helandi/train/up-bench/data`（COCO 图像与标注为同盘真实文件，ImageNet-1K 与 YOLO26 标签通过 AFS 软链接到同盘完整数据）。请根据实际情况按需修改 `DATA_DIR`、`UP_IMAGENET_ROOT` 和 `COCO_ROOT`。

```bash
# 指向 AFS 上已整理的数据、实验权重和 DETR 骨干权重缓存。
export ASSETS="${ASSETS:-$DATA_ROOT/assets/quickstart-20261209}"
export CHECKPOINTS="${CHECKPOINTS:-$ASSETS/checkpoints}"
export TORCH_HOME="${TORCH_HOME:-$ASSETS/assets/torch}"
export DATA_DIR="${DATA_DIR:-$AFS_MOUNT/helandi/train/up-bench/data}"  # 示例路径，请根据实际情况修改
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-$DATA_DIR/imagenet}"
export COCO_ROOT="${COCO_ROOT:-$DATA_DIR/coco}"

# 检查训练清单、图像、COCO 标注和推理权重都能读取。
read -r TRAIN_IMAGE _ < "$UP_IMAGENET_ROOT/meta/train.txt"
read -r VAL_IMAGE _ < "$UP_IMAGENET_ROOT/meta/val.txt"
read -r COCO_IMAGE _ < "$COCO_ROOT/val2017.txt"
test -r "$UP_IMAGENET_ROOT/train/$TRAIN_IMAGE"
test -r "$UP_IMAGENET_ROOT/val/$VAL_IMAGE"
test -r "$COCO_ROOT/${COCO_IMAGE#./}"
test -s "$COCO_ROOT/annotations/instances_train2017.json"
test -s "$COCO_ROOT/annotations/instances_val2017.json"
test -s "$COCO_ROOT/coco.yaml"
test -s "$CHECKPOINTS/resnet50.pth"
test -s "$CHECKPOINTS/yolo26s.pth"
test -s "$CHECKPOINTS/detr-r50.pth"

# 使用当前 910B YOLO26s 实测配置。
YOLO26_PLATFORM_TRAIN_OPTS=(runtime.deterministic false dataset.recipe.deterministic false)
```

`DATA_ROOT`、环境、数据集和权重都在 AFS。切换实例后重新挂载 AFS，再执行第 2、3 步。

在当前终端继续 [安装 UP 和运行训练、推理](../../README.md#quickstart)。

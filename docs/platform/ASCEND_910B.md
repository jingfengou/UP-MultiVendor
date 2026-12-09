# 昇腾 910B 安装与运行

在昇腾 910B 上使用官方 CANN 8.5.0 镜像创建容器后，后续环境变量配置、代码拉取、安装 UP 以及训练、推理和评分全部在容器内完成。下面以目标检测和图像分类为例，使用同一组命令跑通完整流程。

## 1. 获取官方镜像并创建容器

实验使用的昇腾官方 CANN 8.5.0 基础镜像如下：

```text
swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
```

实验镜像摘要为 `sha256:3faee0835b3900a2a77dbe02775fd34bc521d12e23eb8603f9c9f16013a9d015`（`linux/amd64` 为 `sha256:2dd3461307d039ccb83c8185ab888f27eefa149171fff02cf704b45088c43b22`）。

- **在算力平台 / 网页控制台**：直接选用上述镜像创建容器并分配 4 张 910B 显卡（建议共享内存不小于 16 GB，并按需挂载数据集与工作目录），创建完成后进入容器终端。
- **在自有宿主机本地准备镜像**：先执行下面命令拉取官方镜像，再按平台或本机规范启动并进入容器。

```bash
IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
docker pull "$IMAGE"
```

以下第 2–7 节的所有命令均在进入容器后的终端中执行。

## 2. 在容器内配置环境变量并拉取代码

进入容器后，先用 `npu-smi info` 确认显卡可见，再加载 CANN 环境并设置昇腾运行所需的环境变量。

```bash
npu-smi info
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PLATFORM=ascend_npu
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export HCCL_EXEC_TIMEOUT=1800
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
```

`ASCEND_RT_VISIBLE_DEVICES` 填写容器内可见的逻辑卡号；若算力平台已在容器内自动注入该变量，上面的写法会保留原值，未设置时默认使用 `0,1,2,3`。

接着在容器的工作目录中克隆代码并进入仓库根目录（已有目录时可先设置 `WORK_DIR`）。

```bash
WORK_DIR="${WORK_DIR:-$PWD/up-work}"
mkdir -p "$WORK_DIR" && cd "$WORK_DIR"
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
```

## 3. 在容器内安装 UP

在 `UP-MultiVendor` 仓库根目录执行。创建独立的 Python 3.11 虚拟环境，安装配套的 PyTorch、`torch-npu` 与 UP 依赖。

```bash
apt-get update && apt-get install -y git curl unzip util-linux build-essential \
  libgl1 libglib2.0-0 ca-certificates
python3.11 -m venv .venv-ascend_npu
source .venv-ascend_npu/bin/activate
python -m pip install --no-deps torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install filelock typing-extensions sympy networkx jinja2 fsspec pillow \
  'numpy==1.26.4' attrs cloudpickle decorator ml-dtypes psutil absl-py tornado \
  torch-npu==2.7.1.post2
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
UP_BUILD_PLATFORM=auto MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

重开终端或重新连接容器后，先恢复 CANN 环境变量和虚拟环境再继续操作：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PLATFORM=ascend_npu ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
cd "$WORK_DIR/UP-MultiVendor" && source .venv-ascend_npu/bin/activate
```

如需自行扩展 `PYTHONPATH`，请以 `export PYTHONPATH="$PWD:${PYTHONPATH:-}"` 追加，不要覆盖 `set_env.sh` 注入的 CANN 路径。

## 4. 选择任务，准备数据

在 `UP-MultiVendor` 根目录初始化本次运行的输出目录。下面以演示路径 `/data/helandi/train/up-bench` 为例（包含 `data/`、`weights/`、`src/`、`torch/`），**请根据实际环境修改 `BENCH_DIR` 或提前 `export DATA_DIR=/你的数据目录`**。

```bash
NG=4
UP_ROOT=$(pwd -P)
WORK_DIR=$(cd .. && pwd -P)
BENCH_DIR="${BENCH_DIR:-/data/helandi/train/up-bench}"  # 示例路径，请根据实际情况修改
DATA_DIR="${DATA_DIR:-$BENCH_DIR/data}"
export TORCH_HOME="${TORCH_HOME:-$BENCH_DIR/torch}"
mkdir -p "$DATA_DIR" "$WORK_DIR/runs"
RUN=$(mktemp -d "$WORK_DIR/runs/run.XXXXXX")
TRAIN_OPTS=()
PREDICT_OPTS=()
```

选择一份任务 YAML，按其 `dataset` 配置放置数据和标注。以下示例任选一组。

**目标检测 · YOLO26s**　若已按示例目录准备好 COCO、固定版本 Ultralytics 源码及 Objects365v1 初始权重，直接执行下面命令即可（首次使用需安装 `requirements/yolo26.txt`）。若从零准备数据与权重，可先克隆 `up-model-verify` 并执行 `UP_BENCH_ROOT="$BENCH_DIR" bash up-model-verify/scripts/main_experiment.sh prepare yolo26-det`。

```bash
python -m pip install --no-deps -r "$UP_ROOT/requirements/yolo26.txt"

CONFIG="$UP_ROOT/configs/det/yolo26/yolo26s.yaml"
export COCO_YOLO_YAML="$DATA_DIR/coco/coco.yaml"
export YOLO26_DETECT_SOURCE="$BENCH_DIR/src/yolo26-det"             # 请按实际源码路径修改
export OBJECTS365_WEIGHTS="$BENCH_DIR/weights/yolo26s-objv1-150.pt" # 请按实际权重路径修改
export YOLO_CONFIG_DIR="$RUN/yolo-settings" YOLO_AUTOINSTALL=false
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
if [ -f "$BENCH_DIR/weights/Arial.ttf" ]; then
  cp "$BENCH_DIR/weights/Arial.ttf" "$YOLO_CONFIG_DIR/Ultralytics/Arial.ttf"
else
  curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf \
    -o "$YOLO_CONFIG_DIR/Ultralytics/Arial.ttf"
fi
IMAGES="$DATA_DIR/coco/images/val2017"
ANNOTATIONS="$DATA_DIR/coco/annotations/instances_val2017.json"
EVALUATOR=coco
TRAIN_OPTS=(runtime.deterministic false dataset.recipe.deterministic false)
PREDICT_OPTS=(dataset.recipe.conf 0.001)
```

上面的 `TRAIN_OPTS` 用于在昇腾 CANN 8.5.0 上关闭确定性算法开关，避免卷积与 BN 反向落入慢速串行核。

**目标检测 · DETR R50**　可复用上面下载的 COCO，也可将 `train2017/`、`val2017/` 和 `annotations/` 放到 `$DATA_DIR/coco/`。首次训练会自动下载 ImageNet 预训练的 ResNet50 骨干权重。[COCO 下载页](https://cocodataset.org/#download)

```bash
CONFIG="$UP_ROOT/configs/det/detr/detr_r50.yaml"
export COCO_ROOT="$DATA_DIR/coco"
export DETR_SOURCE="$UP_ROOT/up/tasks/det/plugins/detr/official"
IMAGES="$COCO_ROOT/val2017"
ANNOTATIONS="$COCO_ROOT/annotations/instances_val2017.json"
EVALUATOR=coco
```

**目标检测 · YOLOX-S**　配置通过当前运行目录下的 `coco/` 读取 COCO 数据集。

```bash
CONFIG="$UP_ROOT/configs/det/yolox/yolox_small.yaml"
ln -s "$DATA_DIR/coco" "$RUN/coco"
IMAGES="$DATA_DIR/coco/val2017"
ANNOTATIONS="$DATA_DIR/coco/annotations/instances_val2017.json"
EVALUATOR=coco
```

**图像分类 · ResNet50（FAIR）**　将 ImageNet-1K 放到 `$DATA_DIR/imagenet/`。配置读取 `train/`、`val/` 和 `meta/{train,val}.txt`，每行标注为相对图片路径和类别编号。

```bash
CONFIG="$UP_ROOT/configs/cls/resnet/res50.yaml"
export UP_IMAGENET_ROOT="$DATA_DIR/imagenet" UP_FAIR_OUTPUT_ROOT="$RUN/outputs"
IMAGES="$UP_IMAGENET_ROOT/val"
ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"
EVALUATOR=imagenet
```

使用自己的数据集时，在任务 YAML 中配置读取方式、训练与验证路径、类别数及类别映射。将 `CONFIG` 指向这份 YAML，`IMAGES` 指向验证图片目录，`ANNOTATIONS` 指向与评测器匹配的标注。`python -m up eval --help` 可以查看已注册的评测器。[自定义评测器](../FRAMEWORK.md#离线评分)

## 5. 训练

`NG` 为训练卡数，此处以四卡为例。每卡 batch、轮数和学习率取自所选 YAML。

```bash
cd "$RUN"
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch \
  --opts runtime.platform "$PLATFORM" "${TRAIN_OPTS[@]}" \
  saver.save_dir "$RUN/outputs/checkpoints" saver.results_dir "$RUN/outputs/results"
```

## 6. 推理

用训练得到的权重预测整个验证集。已有 UP 权重时，可跳过第 5 节，先将 `CHECKPOINT` 设为已有权重路径再执行下面命令。

```bash
CHECKPOINT="${CHECKPOINT:-$RUN/outputs/checkpoints/ckpt_best.pth}"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$IMAGES" --batch-size 8 \
  --output "$RUN/val.jsonl" --opts runtime.platform "$PLATFORM" "${PREDICT_OPTS[@]}"
```

预测单张图片时，将 `--img_path` 换成图片路径，`--output` 换成 `"$RUN/single.jsonl"`。要保存可视化结果，在 `--opts` 前加上 `--vis_dir "$RUN/vis"`。

## 7. 评分

将整个验证集的预测和标注传给所选评测器。上面的检测示例计算 COCO AP，分类示例计算 Top-1 和 Top-5。

```bash
python -m up eval "$EVALUATOR" --predictions "$RUN/val.jsonl" --annotations "$ANNOTATIONS"
```

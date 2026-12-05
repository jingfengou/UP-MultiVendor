# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![厂商平台、数据集、模型配置和任务类型均可扩展。图中勾选沐曦 C500、COCO 2017、YOLOX-S 和目标检测，箭头将所选项汇入一份 YAML 配置，由此构建 BaseRunner，用于训练或验证集推理。](docs/platform/images/up-framework.png)

[框架架构与接口](docs/FRAMEWORK.md)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | C500 精度（相对 NVIDIA） | C500 训练效率（FP32 矩阵 30 TFLOP/s，A800 = 100%） |
| --- | --- | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 73.1% |
| YOLOX-S | COCO AP | 39.336（A800） | 39.406（+0.177%） | 42.1% |
| YOLO26s 检测 | COCO AP | 47.310（A100） | 47.037（−0.576%） | 51.7% |
| YOLO26s 分类 | ImageNet-1K Top-1 | 75.232%（A100） | 75.172%（−0.080%） | 55.0% |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 76.4% |

[主实验结果与复现](docs/platform/MAIN_EXPERIMENTS.md)

## Quickstart

### 安装

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 --branch feat/mlu590-adapter https://github.com/jingfengou/UP-MultiVendor.git
```

**沐曦 C500** · 从沐曦开发者平台获取实验镜像。[C500 安装与运行指南](docs/platform/METAX_C500.md)

**NVIDIA A800 / A100 · 本机环境**（Ubuntu 24.04，`nvidia-smi` 可识别显卡）

```bash
cd UP-MultiVendor
export PLATFORM=nvidia CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}" CUDA_VISIBLE_DEVICES=0,1,2,3
admin=(); if (( EUID != 0 )); then admin=(sudo); fi
"${admin[@]}" apt-get update
"${admin[@]}" apt-get install -y python3.12-venv python3.12-dev build-essential curl unzip util-linux libgl1 libglib2.0-0t64
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  curl -fsSLo /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  "${admin[@]}" dpkg -i /tmp/cuda-keyring.deb
  "${admin[@]}" apt-get update && "${admin[@]}" apt-get install -y cuda-toolkit-12-6
fi
python3.12 -m venv .venv-nvidia
source .venv-nvidia/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
```

**寒武纪 MLU590 · 镜像与环境**

**昇腾 910B · 镜像与环境**

**安装 UP** · 在已激活的厂商 PyTorch 环境中执行。

```bash
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
python -m pip install --no-build-isolation --no-deps -e .
# NVIDIA、沐曦和寒武纪编译各自的专用算子
if [[ $PLATFORM == nvidia || $PLATFORM == metax_cuda || $PLATFORM == cambricon_mlu ]]; then
  UP_BUILD_PLATFORM="$PLATFORM" MAX_JOBS=2 python setup.py build_ext --inplace
fi
```

### 选择平台、任务和数据集

在仓库根目录执行。`PLATFORM` 填当前环境的平台注册名，`NG` 按训练配置填写。下面两份配置都使用四张卡。

```bash
PLATFORM=${PLATFORM:-cambricon_mlu}  # nvidia / metax_cuda / cambricon_mlu / ascend_npu / 已注册的平台
NG=4
UP_ROOT="$PWD"; BENCH="$UP_ROOT/../up-bench"
mkdir -p "$BENCH/runs"
RUN=$(mktemp -d "$BENCH/runs/run.XXXXXX")
```

选一组任务配置，也可以使用自己的 YAML。[更多模型与数据准备](docs/platform/MAIN_EXPERIMENTS.md#3-按所选模型准备输入)

**目标检测 · YOLOX-S · [COCO 2017](https://cocodataset.org/#download)**

```bash
CONFIG="$UP_ROOT/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml"
DATA_ROOT="$BENCH/data/coco"
ln -s "$DATA_ROOT" "$RUN/coco"
IMAGES="$DATA_ROOT/val2017"; ANNOTATIONS="$DATA_ROOT/annotations/instances_val2017.json"
EVALUATOR=coco
```

**图像分类 · ResNet50 · [ImageNet-1K](https://huggingface.co/datasets/ILSVRC/imagenet-1k)**

```bash
CONFIG="$UP_ROOT/configs/benchmarks/reference_aligned/resnet50_fair_native.yaml"
export UP_IMAGENET_ROOT="$BENCH/data/imagenet" UP_FAIR_OUTPUT_ROOT="$RUN/outputs"
IMAGES="$UP_IMAGENET_ROOT/val"; ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"
EVALUATOR=imagenet
```

### 训练

```bash
cd "$RUN"
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch --opts runtime.platform "$PLATFORM" \
  saver.save_dir "$RUN/outputs/checkpoints" saver.results_dir "$RUN/outputs/results"
```

### 单图推理

```bash
CHECKPOINT="$RUN/outputs/checkpoints/ckpt_best.pth"
IMAGE=$(find -L "$IMAGES" -type f \( -iname '*.jpg' -o -iname '*.jpeg' \) -print -quit)  # 可换成自己的图片
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch --ckpt "$CHECKPOINT" --img_path "$IMAGE" \
  --output predictions/single.jsonl --vis_dir predictions --opts runtime.platform "$PLATFORM"
```

### 批量推理与评分

```bash
python -m up inference --config "$CONFIG" --ckpt "$CHECKPOINT" --img_path "$IMAGES" \
  --batch-size 8 --output predictions/val.jsonl --opts runtime.platform "$PLATFORM"
python -m up eval "$EVALUATOR" --predictions predictions/val.jsonl --annotations "$ANNOTATIONS"
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

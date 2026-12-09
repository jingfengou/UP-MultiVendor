# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[中文使用指南](https://jingfengou.github.io/UP-MultiVendor/) · [各层接口与输入输出](docs/FRAMEWORK.md)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | 沐曦 C500 精度 | 沐曦 C500 相对效率 | 昇腾 910B 精度 | 昇腾 910B 相对效率 | 寒武纪 MLU590 精度 | 寒武纪 MLU590 相对效率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 84.38% | 75.524%（+0.101%） | 105.65% |75.414% （-0.45%）|66.48% |
| YOLO26s | COCO AP | 47.310（A100） | 47.037（−0.576%） | 66.66% | | 85.02% | 47.180（-0.275%）| |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 65.23% | | 99.00% | 39.188（-0.824%）| 69.38%|

精度取自主实验的完整训练，括号内百分比为相对 NVIDIA 的精度变化。相对效率按四卡同窗口每步 GPU 计算耗时折算。沐曦 C500 的折算公式为作者源码 A800 步时 ÷ UP C500 步时 × 19.5/30（FP32 矩阵峰值比）；昇腾 910B2C 对照同窗口 A800 前两轮，AMP（YOLO26s）按 FP16 矩阵峰值比（353.89 / 312），FP32 / FP32+HF32（ResNet50、DETR R50）按 A800 实测算子耗时占比做 Amdahl 加权折算。[具体实验情况](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md)

## Quickstart

### 镜像与环境

**沐曦 C500** · 从沐曦开发者平台获取实验镜像，启动并进入容器。[C500 安装与运行指南](docs/platform/METAX_C500.md)

**NVIDIA** · 准备配有 CUDA Toolkit 的 PyTorch 环境，可以直接使用本机环境。[NVIDIA 环境安装指南](docs/platform/NVIDIA.md)

**寒武纪 MLU590** · 启动并进入带有配套 `torch_mlu` 的厂商 PyTorch 容器。 [MLU590 安装与运行指南](docs/platform/CAMBRICON_MLU590.md)

**昇腾 910B** · 使用 CANN 8.5.0 官方镜像启动容器，在容器内安装配套 `torch-npu`。[昇腾 910B 安装与运行指南](docs/platform/ASCEND_910B.md)

### 安装

在上一步进入的容器或 NVIDIA 本机环境中克隆仓库。按平台指南已挂载源码时，直接进入仓库目录。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
```

#### 安装 UP

在仓库根目录执行。`PLATFORM` 按平台填写 `nvidia`、`metax_cuda`、`ascend_npu` 或 `cambricon_mlu`。

```bash
export PLATFORM="${PLATFORM:-nvidia}"  # 其他平台将 nvidia 改为对应注册名
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
UP_BUILD_PLATFORM=auto MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

### 选择任务和数据集

每次运行先在仓库根目录创建输出目录，再选择一个示例。训练使用四卡。

| 任务 | 配置 |
| --- | --- |
| 图像分类 | [ResNet50（FAIR）](configs/cls/resnet/res50.yaml) · [YOLO26s](configs/cls/yolo26/yolo26s.yaml) · [ViT-B/16](configs/cls/vision_transformer/vit_b16_224.yaml) |
| 目标检测 | [YOLO26s](configs/det/yolo26/yolo26s.yaml) · [DETR R50](configs/det/detr/detr_r50.yaml) · [YOLOX-S](configs/det/yolox/yolox_small.yaml) · [YOLO11s](configs/det/yolo11/yolo11s.yaml) |

```bash
NG=4
UP_ROOT=$(pwd -P)
WORK_DIR=$(cd .. && pwd -P)
DATA_DIR="$WORK_DIR/data"
mkdir -p "$WORK_DIR/runs"
RUN=$(mktemp -d "$WORK_DIR/runs/run.XXXXXX")
PREDICT_OPTS=()
```

**目标检测 · YOLO26s**　用实验仓的 `prepare` 下载 COCO 图像和标签、固定版本的 Ultralytics 源码及 Objects365v1 初始权重。准备需要 `curl`、`unzip` 和 `flock`。

```bash
git -C "$WORK_DIR" clone --depth 1 https://github.com/jingfengou/up-model-verify.git
VERIFY="$WORK_DIR/up-model-verify"
UP_BENCH_ROOT="$WORK_DIR" bash "$VERIFY/scripts/main_experiment.sh" prepare yolo26-det
python -m pip install --no-deps -r "$UP_ROOT/requirements/yolo26.txt"

CONFIG="$UP_ROOT/configs/det/yolo26/yolo26s.yaml"
export COCO_YOLO_YAML="$DATA_DIR/coco/coco.yaml"
export YOLO26_DETECT_SOURCE="$VERIFY/vendor/yolo26-detect"
export OBJECTS365_WEIGHTS="$WORK_DIR/weights/yolo26s-objv1-150.pt"
export YOLO_CONFIG_DIR="$RUN/yolo-settings" YOLO_AUTOINSTALL=false
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf \
  -o "$YOLO_CONFIG_DIR/Ultralytics/Arial.ttf"
IMAGES="$DATA_DIR/coco/images/val2017"
ANNOTATIONS="$DATA_DIR/coco/annotations/instances_val2017.json"
EVALUATOR=coco
PREDICT_OPTS=(dataset.recipe.conf 0.001)
```

**目标检测 · DETR R50**　可直接使用上面下载的 COCO，也可将 `train2017/`、`val2017/` 和 `annotations/` 放到 `data/coco/`。首次训练会下载 ImageNet 预训练的 ResNet50 骨干权重。[COCO 下载页](https://cocodataset.org/#download)

```bash
CONFIG="$UP_ROOT/configs/det/detr/detr_r50.yaml"
export COCO_ROOT="$DATA_DIR/coco"
export DETR_SOURCE="$UP_ROOT/up/tasks/det/plugins/detr/official"
IMAGES="$COCO_ROOT/val2017"
ANNOTATIONS="$COCO_ROOT/annotations/instances_val2017.json"
EVALUATOR=coco
```

**图像分类 · ResNet50**　将 ImageNet-1K 放到 `data/imagenet/`。配置读取 `train/`、`val/` 和 `meta/{train,val}.txt`，每行标注为相对图片路径和类别编号。

```bash
CONFIG="$UP_ROOT/configs/cls/resnet/res50.yaml"
export UP_IMAGENET_ROOT="$DATA_DIR/imagenet" UP_FAIR_OUTPUT_ROOT="$RUN/outputs"
IMAGES="$UP_IMAGENET_ROOT/val"
ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"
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
  --batch-size 8 --output predictions/val.jsonl --opts runtime.platform "$PLATFORM" "${PREDICT_OPTS[@]}"
python -m up eval "$EVALUATOR" --predictions predictions/val.jsonl --annotations "$ANNOTATIONS"
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

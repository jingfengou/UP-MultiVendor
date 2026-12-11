# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[中文使用指南](https://jingfengou.github.io/UP-MultiVendor/) · [各层接口与输入输出](docs/FRAMEWORK.md)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | 沐曦 C500 精度 | 沐曦 C500 相对效率 | 昇腾 910B 精度 | 昇腾 910B 相对效率 | 寒武纪 MLU590 精度 | 寒武纪 MLU590 相对效率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 84.38% | 75.524%（+0.101%） | 105.65% | 75.414%（−0.045%） | 66.48% |
| YOLO26s | COCO AP | 47.310（A100） | 47.037（−0.576%） | 66.66% | 47.470（+0.338%） | 85.02% | 47.180（−0.275%） | |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 65.23% | | 99.00% | 39.188（−0.825%） | 69.38% |

精度取自完整训练，括号内为相对 NVIDIA 的精度变化。C500 效率按四卡同窗口的设备步时和 FP32 矩阵峰值比 19.5/30 折算。910B 对照 A800 同窗口的前两轮，YOLO26s 关闭确定性算法并按 FP16 矩阵峰值比折算，ResNet50 和 DETR 按 A800 实测的算子耗时占比加权。[具体实验情况](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md) · [910B 测量配置](https://github.com/jingfengou/UP-MultiVendor/pull/9)

## Quickstart

### 准备环境

| 平台指南 | 已安装本项目 | 基础环境 |
| --- | --- | --- |
| [NVIDIA A800](docs/platform/NVIDIA.md) | 激活带 UP 和 YOLO26s 依赖的环境 | 创建 Python 环境 |
| [昇腾 910B](docs/platform/ASCEND_910B.md) | 激活带 UP 和 YOLO26s 依赖的环境 | 激活可用的 CANN、PyTorch 和 torch_npu 环境，再安装本项目 |
| [沐曦 C500](docs/platform/METAX_C500.md) · [寒武纪 MLU590](docs/platform/CAMBRICON_MLU590.md) | 启动预装训练镜像 | 启动厂商基础镜像 |

在同一个 Bash 终端继续。两种环境都要准备源码和配置。已安装本项目的环境跳过「安装 UP」和「安装 YOLO26s 依赖」，基础环境按顺序执行安装。

### 准备源码和配置

```bash
# 使用环境配套的源码，或在个人目录中拉取 main。
REPO="${REPO:-$UP_ROOT/code/UP-MultiVendor}"
if [[ ! -e "$REPO" ]]; then
  mkdir -p "$(dirname "$REPO")"
  git clone --depth 1 -b main \
    "${REPO_URL:-https://ghfast.top/https://github.com/jingfengou/UP-MultiVendor.git}" "$REPO"
fi
if [[ ! -r "$REPO/configs/quickstart/paths.conf" ]]; then
  echo "找不到 $REPO/configs/quickstart/paths.conf，请检查 REPO" >&2
  return 1 2>/dev/null || exit 1
fi
```

### 安装 UP

```bash
# 安装运行依赖、UP 和当前平台的算子。
python -m pip install -r "$REPO/requirements/runtime.txt" 'setuptools>=64,<81' packaging ninja wheel
UP_BUILD_PLATFORM=auto MAX_JOBS=4 \
  python -m pip install --no-build-isolation --no-deps "$REPO"
```

### 选择模型

`UP_ROOT` 存放个人运行输出，`DATA_ROOT` 存放共享环境、数据和实验权重。数据集和模型文件的默认路径集中在 [Quickstart 配置](configs/quickstart/paths.conf)。

```bash
# 选模型和卡数，为本次运行创建独立目录。
MODEL=resnet50  # resnet50、yolo26s 或 detr-r50
NG=1            # 四卡时改为 4，并按平台指南开放四张卡
mkdir -p "$UP_ROOT/runs"
RUN=$(mktemp -d "$UP_ROOT/runs/$MODEL.XXXXXX")
source "${REPO:?请先准备源码和配置}/configs/quickstart/paths.conf"
cd "$RUN"

# 选择训练配置、验证图像和结果表对应的权重。
CKPT="$CHECKPOINTS/$MODEL.pth"
TRAIN_OPTS=()
INFER_OPTS=()
IMAGE_ROOT="$COCO_ROOT"
IMAGE_LIST="$COCO_ROOT/val2017.txt"
case "$MODEL" in
  resnet50)
    CONFIG="$REPO/configs/cls/resnet/res50.yaml"
    IMAGE_ROOT="$UP_IMAGENET_ROOT/val"
    IMAGE_LIST="$UP_IMAGENET_ROOT/meta/val.txt"
    ;;
  detr-r50) CONFIG="$REPO/configs/det/detr/detr_r50.yaml" ;;
  yolo26s)
    CONFIG="$REPO/configs/det/yolo26/yolo26s.yaml"
    mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
    cp "$ASSETS/assets/settings/Ultralytics/Arial.ttf" "$YOLO_CONFIG_DIR/Ultralytics/"
    awk -v root="$COCO_ROOT" '/^path:/ {$0 = "path: " root} {print}' "$COCO_ROOT/coco.yaml" > "$COCO_YOLO_YAML"
    BATCH=$((32 * NG))
    TRAIN_OPTS=(dataset.recipe.batch "$BATCH" net.official_yolo26-kwargs.recipe.batch "$BATCH"
                trainer.lr_scheduler.kwargs.batch "$BATCH" "${YOLO26_PLATFORM_TRAIN_OPTS[@]}")
    INFER_OPTS=(dataset.recipe.conf 0.001)
    ;;
  *) echo "未知模型 $MODEL" >&2; return 1 2>/dev/null || exit 1 ;;
esac
```

### 安装 YOLO26s 依赖

新环境选择 YOLO26s 时执行。

```bash
python -m pip install --no-index --no-deps --find-links "$ASSETS/pypi-wheels" -r "$REPO/requirements/yolo26.txt"
```

### 全量训练

```bash
# 按任务 YAML 启动训练，权重和验证结果写入本次运行目录。
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch \
  --opts runtime.platform "$PLATFORM" runtime.expected_world_size "$NG" \
  saver.save_dir "$RUN/checkpoints" saver.results_dir "$RUN/results" "${TRAIN_OPTS[@]}"
```

### 批量推理

```bash
# 从验证清单选 8 张图，用已有实验权重预测。
BATCH_IMAGES=$(mktemp -d "$RUN/images.XXXXXX")
head -n 8 "$IMAGE_LIST" | while read -r image_rel _; do
  cp "$IMAGE_ROOT/$image_rel" "$BATCH_IMAGES/" || exit 1
done
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CKPT" --img_path "$BATCH_IMAGES" --batch-size 8 \
  --output "$RUN/batch-predictions.jsonl" --vis_dir "$RUN/batch-vis" \
  --opts runtime.platform "$PLATFORM" "${INFER_OPTS[@]}"
wc -l "$RUN/batch-predictions.jsonl"
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

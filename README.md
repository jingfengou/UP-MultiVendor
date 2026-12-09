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

### 安装 UP

先按对应平台的指南准备并激活环境，再在同一终端继续。[NVIDIA](docs/platform/NVIDIA.md) · [沐曦 C500](docs/platform/METAX_C500.md) · [昇腾 910B](docs/platform/ASCEND_910B.md) · [寒武纪 MLU590](docs/platform/CAMBRICON_MLU590.md)

`UP_ROOT` 由你指定，用来存放源码、UP 安装和运行输出。`DATA_ROOT` 由平台指南设置，用来定位已有环境、数据集和实验权重。需要跨容器保留输出时，把 `UP_ROOT` 设在 AFS 路径下。

```bash
# 创建自己的源码目录和运行目录。
: "${DATA_ROOT:?请先按平台指南设置 DATA_ROOT}"
: "${UP_ROOT:?请设置你自己的 UP_ROOT}"
mkdir -p "$UP_ROOT/code" "$UP_ROOT/runs"

# 创建新目录，从镜像拉取 main。
REPO_URL=${REPO_URL:-https://ghfast.top/https://github.com/jingfengou/UP-MultiVendor.git}
if [[ -z ${REPO:-} ]]; then
  WORK=$(mktemp -d "$UP_ROOT/code/up-install.XXXXXX")
  REPO="$WORK/repo"
  git clone --depth 1 -b main "$REPO_URL" "$REPO"
else
  WORK=${WORK:-$(dirname "$REPO")}
fi
cd "$REPO"

# 安装 UP 的公共运行依赖，保留环境中已有的厂商版 PyTorch。
python -m pip install -r requirements/runtime.txt

# 把当前仓库和所选平台的仓内算子安装到本次工作目录。
UP_BUILD_PLATFORM=auto MAX_JOBS=4 python -m pip install \
  --no-build-isolation --no-deps --target "$WORK/site-packages" .

# 确认 UP 来自本次安装目录，并检查所选平台。
export PYTHONPATH="$WORK/site-packages${PYTHONPATH:+:$PYTHONPATH}"
cd "$WORK"
python - "$WORK/site-packages" <<'PY'
import sys
from pathlib import Path

import up
from up.runtime.backend import setup_runtime

package_file = Path(up.__file__).resolve()
if not package_file.is_relative_to(Path(sys.argv[1]).resolve()):
    raise SystemExit(f"加载了其他 UP 安装: {package_file}")
print(package_file, setup_runtime({}, purpose="inference").platform)
PY
```

### 选卡和准备运行目录

按平台指南设置可见卡。换模型时从这里重新执行。[数据与模型文件](https://github.com/jingfengou/up-model-verify/blob/main/results/artifacts.md)

```bash
# 选择单卡或四卡，创建本次运行目录。
NG=1  # 四卡时改为 4
RUN=$(mktemp -d "$UP_ROOT/runs/$PLATFORM.XXXXXX")

# 使用平台指南指定的实验权重目录，重置模型参数。
: "${CHECKPOINTS:?请先按平台指南设置 CHECKPOINTS}"
TRAIN_OPTS=()
INFER_OPTS=()
```

### 选择模型

**ResNet50**

```bash
# 清空上一项任务的参数。
TRAIN_OPTS=()
INFER_OPTS=()

# 使用 ImageNet-1K 完整训练配置，90 轮，每卡 batch 64。
: "${UP_IMAGENET_ROOT:?请先按平台指南设置 UP_IMAGENET_ROOT}"
CONFIG="$REPO/configs/cls/resnet/res50.yaml"
export UP_FAIR_OUTPUT_ROOT="$RUN"

# 使用 A800 上 Top-1 为 75.448% 的权重，从 ImageNet 验证清单选图。
CKPT="$CHECKPOINTS/resnet50.pth"
IMAGE_ROOT="$UP_IMAGENET_ROOT/val"
IMAGE_LIST="$UP_IMAGENET_ROOT/meta/val.txt"
```

**YOLO26s**

```bash
# 清空上一项任务的参数。
TRAIN_OPTS=()
INFER_OPTS=()

# 使用 COCO 2017 完整训练配置，70 轮，每卡 batch 32。
: "${COCO_ROOT:?请先按平台指南设置 COCO_ROOT}"
: "${ASSETS:?请先按平台指南设置 ASSETS}"
CONFIG="$REPO/configs/det/yolo26/yolo26s.yaml"

# 从 AFS wheelhouse 安装 YOLO26 额外依赖。
python -m pip install --no-index --no-deps \
  --find-links "$ASSETS/pypi-wheels" --target "$WORK/site-packages" \
  -r "$REPO/requirements/yolo26.txt"

export YOLO26_DETECT_SOURCE="$ASSETS/verify/vendor/yolo26-detect"
export OBJECTS365_WEIGHTS="$ASSETS/assets/yolo26s-objv1-150.pt"

# 准备 Ultralytics 的运行设置和绘图字体。
export YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$RUN/yolo-settings"
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
cp "$ASSETS/assets/settings/Ultralytics/Arial.ttf" "$YOLO_CONFIG_DIR/Ultralytics/"

# 生成本次训练用的 COCO 配置，指向当前挂载的数据集。
export COCO_YOLO_YAML="$RUN/coco.yaml"
awk -v root="$COCO_ROOT" '/^path:/ {$0 = "path: " root} {print}' \
  "$COCO_ROOT/coco.yaml" > "$COCO_YOLO_YAML"

# 按训练卡数设置全局 batch。
BATCH=$((32 * NG))
TRAIN_OPTS=(dataset.recipe.batch "$BATCH"
            net.official_yolo26-kwargs.recipe.batch "$BATCH"
            trainer.lr_scheduler.kwargs.batch "$BATCH"
            "${YOLO26_PLATFORM_TRAIN_OPTS[@]}")

# 使用 A100 上达到 47.310 AP 的权重，从 COCO 验证清单选图。
CKPT="$CHECKPOINTS/yolo26s.pth"
IMAGE_ROOT="$COCO_ROOT"
IMAGE_LIST="$COCO_ROOT/val2017.txt"
INFER_OPTS=(dataset.recipe.conf 0.001)
```

**DETR R50**

```bash
# 清空上一项任务的参数。
TRAIN_OPTS=()
INFER_OPTS=()

# 使用 COCO 2017 完整训练配置，150 轮，每卡 batch 8。
: "${COCO_ROOT:?请先按平台指南设置 COCO_ROOT}"
: "${ASSETS:?请先按平台指南设置 ASSETS}"
CONFIG="$REPO/configs/det/detr/detr_r50.yaml"

# 使用仓库内的 DETR 源码和 ResNet50 骨干的 ImageNet 预训练权重缓存。
export DETR_SOURCE="$REPO/up/tasks/det/plugins/detr/official"
export TORCH_HOME="$ASSETS/assets/torch"

# 使用 A800 上达到 39.514 AP 的权重，从 COCO 验证清单选图。
CKPT="$CHECKPOINTS/detr-r50.pth"
IMAGE_ROOT="$COCO_ROOT"
IMAGE_LIST="$COCO_ROOT/val2017.txt"
```

### 全量训练

```bash
# 按所选模型和卡数启动全量训练。重新训练时先从“选卡和准备运行目录”重新执行。
cd "$REPO"
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch \
  --opts runtime.platform "$PLATFORM" runtime.expected_world_size "$NG" \
  saver.save_dir "$RUN/checkpoints" saver.results_dir "$RUN/results" \
  "${TRAIN_OPTS[@]}"
```

### 批量推理

选择模型后可直接用结果表对应的已有权重推理。

```bash
# 从所选模型的验证清单中取前 8 张图。
BATCH_IMAGES=$(mktemp -d "$RUN/batch-images.XXXXXX")
head -n 8 "$IMAGE_LIST" | while read -r image_rel _; do
  cp "$IMAGE_ROOT/$image_rel" "$BATCH_IMAGES/" || exit 1
done

# 在第一张可见卡上批量推理，保存预测和可视化结果。
cd "$REPO"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CKPT" --img_path "$BATCH_IMAGES" --batch-size 8 \
  --output "$RUN/batch-predictions.jsonl" --vis_dir "$RUN/batch-vis" \
  --opts runtime.platform "$PLATFORM" "${INFER_OPTS[@]}"

# 查看预测条数和可视化文件。
wc -l "$RUN/batch-predictions.jsonl"
ls "$RUN/batch-vis"
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

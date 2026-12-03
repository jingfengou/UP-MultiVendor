# 训练与配置

本文说明环境、数据、配置和完整运行流程。首次运行可以从 [README 的 YOLOX-S 示例](../../README.md#quickstart) 开始；复现实验结果时选择本文的正式配置。

## 1. 准备环境

宿主机安装设备驱动，容器或 Python 环境安装与驱动配套的 PyTorch、TorchVision 和厂商 SDK。UP 使用 Python 3.10 及以上版本。

| 设备 | `runtime.platform` | 环境来源 |
| --- | --- | --- |
| 沐曦 C500 | `metax_cuda` | [沐曦开发者社区](https://developer.metax-tech.com/developer/index)、[mcPytorch 安装说明](https://github.com/MetaX-MACA/mcPytorch) |
| 寒武纪 MLU590 | `cambricon_mlu` | [寒武纪开发者社区](https://developer.cambricon.com/)、[torch_mlu 安装与版本配套](https://github.com/Cambricon/torch_mlu) |
| NVIDIA | `nvidia` | [PyTorch 安装入口](https://pytorch.org/get-started/locally/)，CUDA / NCCL |
| 昇腾 NPU | `ascend_npu` | [torch_npu 安装说明](https://github.com/Ascend/pytorch)，CANN / HCCL |

### 沐曦 C500

在沐曦开发者社区下载 C500 的 PyTorch 开发镜像，按镜像说明选择驱动、MACA 和 Torch 版本。镜像需包含配套 TorchVision 和用于编译 UP 扩展的 cuBridge。结果表使用的版本见[实验环境](BENCHMARK_RESULTS.md)。

下面按照 [mcPytorch 的 Docker 安装方式](https://github.com/MetaX-MACA/mcPytorch#111-下载镜像)加载离线镜像；将文件名和镜像名替换为实际下载内容：

```bash
C500_IMAGE_ARCHIVE=/path/to/downloaded-image.container.xz
docker load -i "$C500_IMAGE_ARCHIVE"
# 使用上一条命令输出的 Loaded image 名称及标签
C500_IMAGE=your-c500-pytorch-image:tag

docker run --rm -it --shm-size=16g \
  --device=/dev/dri --device=/dev/mxcd --group-add video \
  -v "$PWD":/workspace -v /data:/data -w /workspace \
  "$C500_IMAGE" /bin/bash
```

进入镜像后使用其 PyTorch 环境。若镜像未设置 MACA 库路径，按官方说明设置：

```bash
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH="$MACA_PATH/mxgpu_llvm/bin"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/ompi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import torch; print(torch.__version__, torch.cuda.device_count()); print(torch.ones(2, device="cuda"))'
```

### 寒武纪 MLU590

从寒武纪开发者社区获取与主机驱动匹配的 **PyTorch Container**，按镜像附带的启动命令分配 MLU 设备并挂载数据目录。官方镜像预装 Neuware 依赖；镜像版本及 Torch、TorchVision、`torch_mlu` 的配套关系以 [torch_mlu 安装说明](https://github.com/Cambricon/torch_mlu#安装)和所选 SDK 的发布说明为准。

已有 Neuware 环境时，也可以安装同一套发行版本的 wheel。将下列路径替换为下载的包；Python ABI 和系统架构需与当前环境一致：

```bash
export NEUWARE_HOME=/usr/local/neuware
export PATH="$NEUWARE_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$NEUWARE_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

TORCH_WHEEL=/path/to/matched-torch.whl
MLU_WHEEL=/path/to/matched-torch_mlu.whl
VISION_WHEEL=/path/to/matched-torchvision.whl
python -m pip install "$TORCH_WHEEL"
python -m pip install --no-deps "$MLU_WHEEL" "$VISION_WHEEL"

python - <<'PY'
import torch
import torch_mlu
print(torch.__version__, torch.mlu.device_count())
print(torch.ones(2, device="mlu"))
PY
```

使用已包含上述组件的官方容器时，直接执行最后的设备检查。

### 安装 UP

在选定的厂商环境内执行：

```bash
git clone https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

C500 编译 UP 专用算子，`CUDA_HOME` 使用该环境中包含 `bin/cucc` 的 cuBridge 工具链目录：

```bash
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
```

NVIDIA 的专用算子使用 `UP_BUILD_PLATFORM=nvidia` 构建；MLU/NPU 当前绑定的共享 Torch 算子随 Python 包安装。C500 构建细节见[平台说明](../../up/platform/metax_cuda/)。

按任务选择附加依赖：

```bash
# YOLO26 检测或分类
python -m pip install --no-deps -r requirements/yolo26.txt
export YOLO_AUTOINSTALL=false

# YOLO11
python -m pip install --no-deps -r requirements/yolo11.txt

# ONNX 导出与输出对照
python -m pip install -r requirements/export.txt
```

## 2. 数据与源码

### 数据目录

| 任务 | 路径设置 | 目录内容 |
| --- | --- | --- |
| ResNet50 FAIR | `UP_IMAGENET_ROOT` | `train/`、`val/`、`meta/train.txt`、`meta/val.txt` |
| YOLOX-S | 当前工作目录中的 `coco/` | `train2017/`、`val2017/`、`annotations/instances_{train,val}2017.json` |
| YOLO26s 检测 | `COCO_YOLO_YAML` | 本地 COCO YAML，指向 YOLO 格式的数据和标签 |
| YOLO26s 分类 | `IMAGENET_ROOT` | `train/<类别>/`、`val/<类别>/` 的 ImageFolder 结构 |
| DETR R50 | `COCO_ROOT` | 与 YOLOX-S 相同的 COCO2017 目录结构 |

ResNet50 的清单每行包含相对图片路径和整数类别，例如 `n01440764/example.JPEG 0`；路径分别相对于 `train/` 和 `val/`。各平台使用相同清单和类别映射。

YOLOX-S 的入门配置和正式配置都读取工作目录中的 `coco/`，可以建立数据链接：

```bash
ln -s /data/coco coco
```

YOLO26s 检测使用固定源码中的 `ultralytics/cfg/datasets/coco.yaml`，复制后将 `path` 改为本机数据根目录。数据需要 `images/`、`labels/`、`train2017.txt`、`val2017.txt` 和 `annotations/instances_val2017.json`；训练使用官方多边形标签，以支持配方中的 CopyPaste。YOLO26 的数据目录需可写，用于生成和更新标签缓存。

配置中的 `${ENV_NAME}` 由环境变量展开。按任务设置相应路径，例如：

```bash
export UP_IMAGENET_ROOT=/data/imagenet
export IMAGENET_ROOT=/data/imagenet
export COCO_ROOT=/data/coco
export COCO_YOLO_YAML=/data/coco-yolo.yaml
export OBJECTS365_WEIGHTS=/data/weights/yolo26s-objv1-150.pt
```

### 外部源码和初始化权重

ResNet50 和 YOLOX-S 使用 UP 自带模型。YOLO26 和 DETR 使用下列固定源码版本，并由 UP `BaseRunner` 执行训练。按任务执行对应的 clone 命令：

```bash
REFERENCE_SOURCES="$PWD/../up-reference-sources"
mkdir -p "$REFERENCE_SOURCES"

export YOLO26_DETECT_SOURCE="$REFERENCE_SOURCES/yolo26-detect"
git clone https://github.com/ultralytics/ultralytics.git "$YOLO26_DETECT_SOURCE"
git -C "$YOLO26_DETECT_SOURCE" checkout --detach 557e95b99c24c5b0d4eb5973d5d54a20a799566a

export YOLO26_CLASSIFY_SOURCE="$REFERENCE_SOURCES/yolo26-classify"
git clone --branch v8.4.0 --depth 1 https://github.com/ultralytics/ultralytics.git "$YOLO26_CLASSIFY_SOURCE"

export DETR_SOURCE="$REFERENCE_SOURCES/detr"
git clone https://github.com/facebookresearch/detr.git "$DETR_SOURCE"
git -C "$DETR_SOURCE" checkout --detach 29901c51d7fe8712168b8d0d64351170bc0f83e0
```

YOLO26s 检测的初始化权重为 [yolo26s-objv1-150.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-objv1-150.pt)，由 `OBJECTS365_WEIGHTS` 指定。配置校验源码和初始化权重的 SHA-256。DETR 使用 TorchVision 的 ImageNet ResNet50 V1 骨干；离线环境提前准备到 `TORCH_HOME` 对应的缓存目录。

## 3. 选择和修改配置

### 正式实验配置

训练和验证使用同一份完整 YAML：

| 任务 | YAML | 轮数 | 4 卡每卡 / 全局 batch | 训练精度 / seed |
| --- | --- | ---: | ---: | --- |
| ResNet50 FAIR | [resnet50_fair_native.yaml](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | 90 | 64 / 256 | FP32 / 0 |
| YOLOX-S | [yolox_s_megvii_aligned.yaml](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | 300 | 16 / 64 | AMP / 未显式设置 |
| YOLO26s 检测 | [yolo26s_detect.yaml](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | 70 | 32 / 128 | AMP / 0 |
| YOLO26s 分类 | [yolo26s_classify.yaml](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | 200 | 64 / 256 | AMP / 0 |
| DETR R50 | [detr_r50.yaml](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | 150 | 8 / 32 | FP32 / 42 + rank |

YOLO11 的配置与依赖见[参考配方](REFERENCE_RECIPES.md)。`configs/cls/` 和 `configs/det/` 提供入门及平台测试配置，README 使用其中的 `yolox_small.yaml`。

### 配置字段

| 字段 | 内容 |
| --- | --- |
| `runtime.platform` | 设备平台，例如 `metax_cuda`、`cambricon_mlu` |
| `runtime.fp16`、`runtime.random_seed` | 混合精度和随机种子 |
| `runtime.expected_world_size` | 本配方要求的训练/验证进程数 |
| `runtime.dnn` | 计算库和 TF32 等策略 |
| `dataset.train`、`dataset.test` | 数据、预处理、batch 和评估器 |
| `net` | 模型与 loss 等注册组件；外部模型还指定源码位置与摘要 |
| `trainer` | 优化器、学习率计划、训练轮数和执行选项 |
| `saver` | checkpoint 和结果目录、恢复训练的权重 |
| `hooks`、`ema` | 训练阶段切换、最佳权重保存及 EMA |
| `export` | 导出输入尺寸和 ONNX opset |

`--opts` 用成对的字段和值覆盖 YAML，例如 `--opts runtime.platform metax_cuda trainer.max_epoch 1`。映射或列表在 YAML 中修改。

全局 batch 等于每卡 batch 乘以进程数。改变正式配方卡数时，同时调整 `runtime.expected_world_size` 和每卡 batch。ResNet50 / YOLOX-S 使用 `dataset.train.batch_sampler.kwargs.batch_size`，YOLO26 / DETR 使用 `dataset.train.batch_size`；需要改变验证 batch 时修改对应 `dataset.test` 字段。配方的学习率、精度、轮数和基础 seed 保持一致，并记录每卡 batch 的变化。

### 正式配方的平台设置

C500 和 NVIDIA 的正式结果见[实验设置与结果](BENCHMARK_RESULTS.md)。MLU590 和 NPU 的适配入口已经提供，正式任务接入时需要处理以下配置：

- **计算库策略**：FAIR ResNet50、YOLOX-S、DETR 显式设置 `runtime.dnn`。在平台的 `Backend.configure_dnn` 中映射到实际 SDK；使用厂商默认策略做初步测试时，在配置副本中设 `runtime.dnn: {}`。
- **YOLO26 AMP**：固定上游源码的 AMP 检查包含 `torch.cuda.get_device_name` 调用。通过 [YOLO26ForUP.check_amp](../../up/tasks/det/plugins/yolo26/models/model.py)接入厂商检查，核对 FP16 前后向和 GradScaler。独立验证厂商 AMP 后，可用 `--opts trainer.execution.amp_check false` 跳过上游探针，同时保留 `runtime.fp16: true`。
- **设备与通信**：先按[新平台验证步骤](ADDING_VENDOR.md)完成单卡、多卡、保存恢复及所用算子的检查，再运行完整任务。

## 4. 训练、验证、推理与导出

### 共用入口

下面与 README 使用同一份 YOLOX-S 入门配置。命令在 UP 仓库根目录执行，`coco/` 已链接到数据集；C500 与 MLU590 只切换厂商环境和 `PLATFORM`：

```bash
PLATFORM=metax_cuda                 # MLU590: cambricon_mlu
CONFIG=configs/det/yolox/yolox_small.yaml
RUN="$PWD/runs/$PLATFORM/yolox-s"

bash scripts/train.sh 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.save_dir "$RUN/checkpoints" saver.results_dir "$RUN/results"
```

训练结束后，使用最佳 checkpoint 运行完整验证集：

```bash
CHECKPOINT="$RUN/checkpoints/ckpt_best.pth"
bash scripts/evaluate.sh 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.resume_model "$CHECKPOINT" \
    saver.save_dir "$RUN/eval/checkpoints" saver.results_dir "$RUN/eval/results"
```

图片或目录推理：

```bash
bash scripts/inference.sh "$CONFIG" "$CHECKPOINT" coco/val2017/000000000139.jpg \
  --vis_dir "$RUN/predictions" --opts runtime.platform "$PLATFORM"
```

恢复训练时，在训练命令末尾指定 `saver.auto_resume false saver.resume_model "$CHECKPOINT"`。沿用原配置和输出目录；YOLO26 和 DETR 从轮次边界恢复。

### 运行正式配置

替换 `CONFIG` 并准备第 2 节列出的路径，即可使用相同入口。ResNet50 还需要设置 `UP_FAIR_OUTPUT_ROOT`，它同时控制 checkpoint、结果和指标文件：

```bash
PLATFORM=metax_cuda
CONFIG=configs/benchmarks/reference_aligned/resnet50_fair_native.yaml
export UP_IMAGENET_ROOT=/data/imagenet
export UP_FAIR_OUTPUT_ROOT="$PWD/runs/$PLATFORM/resnet50-fair"

bash scripts/train.sh 4 "$CONFIG" --opts runtime.platform "$PLATFORM"

CHECKPOINT="$UP_FAIR_OUTPUT_ROOT/checkpoints/ckpt_best.pth"
EVAL="$UP_FAIR_OUTPUT_ROOT/eval"
UP_FAIR_OUTPUT_ROOT="$EVAL" bash scripts/evaluate.sh 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.resume_model "$CHECKPOINT"
```

YOLOX-S 的正式配置将指标文件写到工作目录下的 `outputs/`。为本次运行建立目录，保留配置中的输出布局：

```bash
UP_SOURCE="$PWD"
PLATFORM=metax_cuda
CONFIG="$UP_SOURCE/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml"
RUN="$UP_SOURCE/runs/$PLATFORM/yolox-s-megvii"
mkdir -p "$RUN"
ln -s /data/coco "$RUN/coco"
cd "$RUN"

bash "$UP_SOURCE/scripts/train.sh" 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM"

CHECKPOINT="$RUN/outputs/checkpoints/ckpt_best.pth"
bash "$UP_SOURCE/scripts/evaluate.sh" 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.resume_model "$CHECKPOINT" \
    saver.save_dir "$RUN/eval/checkpoints" saver.results_dir "$RUN/eval/results"
cd "$UP_SOURCE"
```

YOLO26 和 DETR 使用表中 YAML，并像“共用入口”示例一样通过 `saver.save_dir`、`saver.results_dir` 指定运行目录。两个 YOLO26 任务可设置 `YOLO_CONFIG_DIR` 到本次运行目录，保存其本地配置。

### ONNX 导出

下面以 ResNet50 为例；`CHECKPOINT` 指向该配置训练出的权重。导出在 CPU 上生成 ONNX，`--verify` 使用 ONNX Runtime 对照输出：

```bash
PLATFORM=metax_cuda
CONFIG=configs/benchmarks/reference_aligned/resnet50_fair_native.yaml
export UP_IMAGENET_ROOT=/data/imagenet
export UP_FAIR_OUTPUT_ROOT="$PWD/runs/$PLATFORM/resnet50-fair"
CHECKPOINT="$UP_FAIR_OUTPUT_ROOT/checkpoints/ckpt_best.pth"

bash scripts/to_onnx.sh "$CONFIG" "$PWD/exports/resnet50.onnx" \
  --ckpt "$CHECKPOINT" --input_size 3x224x224 --verify \
  --opts runtime.platform "$PLATFORM"
```

脚本参数见 [scripts/](../../scripts/)，ONNX 实现见 [toonnx_helper.py](../../up/utils/general/toonnx_helper.py)。独立模型发布与单图预测见[发布指南](RELEASE.md)。

## 5. 保存实验结果

训练目录保存实际配置 `running_config.json`、checkpoint 和指标。启用 `runtime.audit_recipe` 的配方还记录各 rank 的种子、AMP/scaler、BN/DDP 和数据加载设置。

将代码 commit、外部源码版本、设备/SDK/Torch 版本、训练与评测命令、日志、最佳 checkpoint 及 SHA-256 一并写入实验记录。分类报告 ImageNet-1K 全集 Top-1，检测报告 COCO `val2017` 全集 AP50:95；结果整理与复核在 [up-model-verify](https://github.com/jingfengou/up-model-verify) 完成。

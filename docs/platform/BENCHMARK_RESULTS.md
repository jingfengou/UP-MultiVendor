# 实验设置与结果

README 的精度和效率来自 [up-model-verify](https://github.com/jingfengou/up-model-verify)。本页列出环境、公开配置和启动方式；有效运行配置、源码版本、权重及日志通过[归档索引](https://github.com/jingfengou/up-model-verify/blob/main/results/artifacts.md)取得。

## 1. 环境

| 平台 | 设备 | Python | PyTorch / TorchVision | SDK |
| --- | --- | --- | --- | --- |
| NVIDIA | A100-SXM4-40GB、A800-SXM4-80GB | 3.12.3 | 2.10.0+cu126 / 0.25.0+cu126 | CUDA 12.6（PyTorch 构建版本） |
| 沐曦 | C500 64 GB | 3.12.11 | 2.10.0+metax3.8.1.0 / 0.25.0+metax3.8.1.0 | MACA 3.8.1.3 |

精度记录包含 A100/A800；UP 的四卡训练效率对照使用 A800 与 C500。各任务的环境记录见 [NVIDIA results.json](https://github.com/jingfengou/up-model-verify/blob/main/cuda/results.json) 和 [C500 results.json](https://github.com/jingfengou/up-model-verify/blob/main/mx-c500/results.json)。安装方法见[环境准备](TRAINING.md#1-准备环境)。

## 2. 模型、数据与配置

| 任务 / 配置 | 数据集与指标 | 全局 batch | 轮数 | 训练精度 |
| --- | --- | ---: | ---: | --- |
| [ResNet50 FAIR](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 256 | 90 | FP32 |
| [YOLOX-S](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 64 | 300 | AMP |
| [YOLO26s 检测](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | Objects365v1 预训练后在 COCO 微调 / AP50:95 | 128 | 70 轮微调 | AMP |
| [YOLO26s 分类](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 256 | 200 | AMP |
| [DETR R50](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 32 | 150 | FP32 |

每份 YAML 包含数据集、模型、优化器、学习率、训练轮数、验证与输出设置。路径、预训练权重和外部源码准备见[训练指南](TRAINING.md#2-数据与源码)；官方配方、作者版本和各组实跑差异见[配方对照](https://github.com/jingfengou/up-model-verify/blob/main/results/recipes.md)。

## 3. 训练与验证命令

下面以公开 YOLOX-S 配方为例，在已安装 UP 的 NVIDIA 或 C500 环境中运行。代码在仓库根目录开始执行，`/data/coco` 指向 COCO 数据集。

```bash
UP_SOURCE="$PWD"
PLATFORM=metax_cuda                  # NVIDIA 改为 nvidia
CONFIG="$UP_SOURCE/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml"
RUN="$UP_SOURCE/runs/$PLATFORM/yolox-s-benchmark"
mkdir -p "$RUN"
ln -s /data/coco "$RUN/coco"
cd "$RUN"

bash "$UP_SOURCE/scripts/train.sh" 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM"

bash "$UP_SOURCE/scripts/evaluate.sh" 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.resume_model "$RUN/outputs/checkpoints/ckpt_best.pth" \
    saver.save_dir "$RUN/eval/checkpoints" saver.results_dir "$RUN/eval/results"
```

YOLOX-S 的首页 NVIDIA 精度来自 A800 的 **8 卡 × 每卡 8** 训练，C500 精度来自 **4 卡 × 每卡 16**。上面展示的是四卡配置；NVIDIA 八卡训练需将训练命令改为：

```bash
bash "$UP_SOURCE/scripts/train.sh" 8 "$CONFIG" \
  --opts runtime.platform nvidia runtime.expected_world_size 8 \
    dataset.train.batch_sampler.kwargs.batch_size 8 \
    dataset.test.batch_sampler.kwargs.batch_size 8
```

复验表中已有权重时，使用归档记录里的源码与 `evaluation_config`。完整权重复验、作者源码运行及 COCO 离线计分命令见[验证脚本说明](https://github.com/jingfengou/up-model-verify/blob/main/verification/README.md)。

## 4. 精度评估

- 分类使用 ImageNet-1K val 全部 50,000 张图；检测使用 COCO val2017 全部 5,000 张图。
- UP 结果使用训练期间选出的最佳 checkpoint。作者源码对照中，DETR 使用第 150 轮的末轮 checkpoint。
- YOLOX-S 独立对照采用 FP32、640 输入、置信度阈值 0.001、NMS IoU 阈值 0.65。
- 官方指标和来源保存在 [official.json](https://github.com/jingfengou/up-model-verify/blob/main/results/official.json)，实测结果与权重摘要保存在各平台 `results.json`。

## 5. 训练效率

README 的效率单位是**卡秒/轮**：每卡合并重叠的训练计算内核区间，再求四卡总和，最后取十轮均值。四张卡各计算 1 秒，合计为 4 卡秒。

计时覆盖前向、损失、反向和优化器计算；CPU 数据处理、等待、通信、独立内存复制、验证和保存不计入。YOLOX-S 效率实验两平台均为 4 卡 × 每卡 16；其他任务的全局 batch 和精度见上表。

[跨平台训练效率](https://github.com/jingfengou/up-model-verify/blob/main/results/epoch-efficiency.md)包含 15 组实验的逐卡记录、计时器、准备脚本与训练命令。[ResNet50 单批效率](https://github.com/jingfengou/up-model-verify/blob/main/results/resnet50-fair-efficiency.md)另提供相同输入与初始权重下的训练和算子拆分。

## 6. 其他平台

MLU590、昇腾 NPU 的运行时与基础算子已接入，完整任务结果待实机验收。接入与验证方法见[新显卡指南](ADDING_VENDOR.md)，四模型的专项设置见[模型适配说明](FOUR_MODEL_RUNBOOK.md)。

# UP-MultiVendor

[快速开始](#quickstart) · [新显卡适配](docs/platform/ADDING_VENDOR.md) · [实验设置与结果](docs/platform/BENCHMARK_RESULTS.md) · [文档](docs/README.md)

## 项目简介

[UP（United-Perception）](https://modeltc-up.readthedocs.io/en/latest/index.html) 是基于分布式 PyTorch 的通用感知框架，为分类、检测、分割等任务提供统一的训练和推理方式。

UP-MultiVendor 在 UP 上增加多显卡平台适配。同一套模型、数据处理和训练代码通过 `runtime.platform` 选择设备，适配后的平台共用训练、验证、推理和导出入口。

- **保留 UP 的训练流程**：模型与数据配置、多卡训练、混合精度、checkpoint 保存和恢复。
- **增加设备与算子接口**：统一设备管理、AMP、通信及专用算子，支持扩展新的显卡平台。
- **提供五项对比实验**：ResNet50、YOLOX-S、YOLO26s 检测与分类、DETR R50，包含精度和训练计算耗时。

### 适配结构

![UP 原有框架与多平台适配层](docs/images/accelerator-adapter.svg)

普通 Torch 运算由厂商 PyTorch 执行。设备服务在 `up/runtime/`，专用算子和检测 NMS 在 `up/platform/`；新增平台的主要工作集中在这两处。

### 适配结果

精度使用 ImageNet-1K 或 COCO 完整验证集。计算耗时为 **4 卡每轮 GPU 计算时间之和，取 10 轮平均，单位为卡秒/轮**。

| 模型 / 指标 | 官方精度 | UP NVIDIA 精度 | UP C500 精度 | A800 计算耗时 | C500 计算耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50 FAIR / Top-1 | 75.5% | 75.448% | 75.432% | 2655.6 | 2360.3 |
| YOLOX-S / AP50:95 | 40.5 | 39.345 | 39.406 | 584.3 | 903.0 |
| YOLO26s 检测 / AP50:95 | 47.8 | 47.310 | 47.037 | 627.9 | 790.1 |
| YOLO26s 分类 / Top-1 | 76.0% | 75.232% | 75.172% | 547.9 | 646.9 |
| DETR R50 / AP50:95 | 39.5 | 39.514 | 39.628 | 5602.3 | 4768.1 |

环境版本、配置、训练与评测命令见[实验设置与结果](docs/platform/BENCHMARK_RESULTS.md)，原始记录在 [up-model-verify](https://github.com/jingfengou/up-model-verify)。MLU590 和昇腾的运行时及算子接入已提供，实机验收状态见[平台指南](docs/platform/ADDING_VENDOR.md)。

## Quickstart

### 1. 在沐曦 C500 或寒武纪 MLU590 上运行

先进入对应的厂商 PyTorch 环境；镜像获取、安装和设备检查见[环境准备](docs/platform/TRAINING.md#1-准备环境)。

| 显卡 | `runtime.platform` | 环境 |
| --- | --- | --- |
| 沐曦 C500 | `metax_cuda` | MACA、沐曦 PyTorch / TorchVision、cuBridge |
| 寒武纪 MLU590 | `cambricon_mlu` | PyTorch / TorchVision、`torch_mlu`、Neuware / CNCL |
| NVIDIA | `nvidia` | PyTorch / TorchVision、CUDA / NCCL |

安装代码：

```bash
git clone https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

编译 UP 专用算子：C500 使用 `metax_cuda`，NVIDIA 使用 `nvidia`。MLU 使用已绑定的 Torch 实现。

```bash
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
```

下面用 YOLOX-S 的入门配置运行 COCO 训练。将 `/data/coco` 换成数据集目录，其中包含 `train2017/`、`val2017/` 和 `annotations/`。

```bash
ln -s /data/coco coco
PLATFORM=metax_cuda                 # MLU590 改为 cambricon_mlu
CONFIG=configs/det/yolox/yolox_small.yaml
RUN="$PWD/runs/$PLATFORM/yolox-s"

bash scripts/train.sh 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.save_dir "$RUN/checkpoints" saver.results_dir "$RUN/results"
```

训练完成后，用选出的最佳权重验证或推理：

```bash
CHECKPOINT="$RUN/checkpoints/ckpt_best.pth"

bash scripts/evaluate.sh 4 "$CONFIG" \
  --opts runtime.platform "$PLATFORM" saver.auto_resume false \
    saver.resume_model "$CHECKPOINT" \
    saver.save_dir "$RUN/eval/checkpoints" saver.results_dir "$RUN/eval/results"

bash scripts/inference.sh "$CONFIG" "$CHECKPOINT" coco/val2017/000000000139.jpg \
  --vis_dir "$RUN/predictions" --opts runtime.platform "$PLATFORM"
```

C500 和 MLU590 使用上面同一段代码，只切换厂商环境和 `PLATFORM`。也可以直接修改 YAML 中的 `runtime.platform`。`dataset` 配置数据与预处理，`net` 配置模型，`trainer` 配置优化器和轮数，`saver` 配置权重与输出目录。完整字段和其他任务见[训练与配置](docs/platform/TRAINING.md)；结果表对应的配方在 [`configs/benchmarks/`](configs/benchmarks/)。

### 2. 适配新的显卡

新平台需要提供厂商 PyTorch 环境，并完成两类接口：

- **RuntimeBackend**：设备绑定、AMP、显存和随机状态、通信、SyncBN。
- **NativeOps**：模型使用的 UP 专用算子；检测 NMS 可先复用通用 Torch 实现，再接入厂商内核。

实现并注册后，用新的 `runtime.platform` 运行同一套脚本。[接入指南](docs/platform/ADDING_VENDOR.md)列出了函数签名、实现位置、完整注册示例和验证步骤。

## Citation

引用本项目可使用：

```bibtex
@misc{up_multivendor,
  title = {UP-MultiVendor},
  howpublished = {\url{https://github.com/jingfengou/UP-MultiVendor}}
}
```

基础框架来自 [United-Perception](https://github.com/ModelTC/United-Perception)。各模型的作者项目与配方出处见[参考配方](docs/platform/REFERENCE_RECIPES.md)。贡献方式见[贡献指南](CONTRIBUTING.md)。

## License

框架代码采用 [Apache License 2.0](LICENSE)。模型依赖的许可证见[来源与许可](docs/platform/ARCHITECTURE.md#来源与许可)。

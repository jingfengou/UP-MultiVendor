# UP-MultiVendor

> 基于 [United-Perception (UP)](https://github.com/ModelTC/United-Perception) 的统一视觉训练框架：模型、数据和训练配方走 UP 公共入口，设备差异通过运行时和算子接口隔离。

本仓库的目标是让同一份视觉训练配置在不同加速卡上运行，并能复现、解释硬件带来的结果差异。NVIDIA 和沐曦 C500 已有主要验证；昇腾 NPU、寒武纪 MLU 已提供接口模板，状态见[平台接入指南](docs/platform/ADDING_VENDOR.md)。完整精度表、权重和跨平台复验脚本在 [up-model-verify](https://github.com/jingfengou/up-model-verify)。

## 1. 整体框架

\`\`\`text
YAML / CLI
    ↓
setup_runtime(platform)
    ├─ RuntimeBackend：设备、AMP、显存/RNG、通信、SyncBN
    ↓
UP BaseRunner：数据、模型、loss、优化器、保存、验证
    ├─ 标准 Torch 运算 ─────────► 厂商 PyTorch
    ├─ UP 专用运算 ─► NativeOps ► 厂商算子或共享 Torch
    └─ 连续坐标 NMS ───────────► up/platform/ops.py
    ↓
checkpoint / metrics / inference output
\`\`\`

增加新平台时只实现适配层，不复制训练循环。普通卷积、矩阵乘法、autograd 和数据处理直接交给当前厂商 PyTorch。

## 2. 目录导航

| 位置 | 作用 |
|---|---|
| up/commands | train、inference、to_onnx 命令 |
| up/runner | 公共训练、验证、保存和恢复 |
| up/runtime | RuntimeBackend、平台注册和运行时状态 |
| up/platform | NativeOps、厂商绑定和检测 NMS |
| up/extensions | 原 UP Python 包装及 C++/CUDA 源码 |
| up/tasks | 分类、YOLOX、YOLO11、YOLO26、DETR |
| configs/benchmarks | 正式对比用的完整 YAML |
| scripts | 训练、验证、推理、ONNX 最短入口 |
| tools | 发布、独立预测、归档和检查 |
| docs | 架构、配置、平台接入和交接说明 |

阅读顺序：本文 → [架构](docs/platform/ARCHITECTURE.md) → [训练与配置](docs/platform/TRAINING.md) → [平台接入](docs/platform/ADDING_VENDOR.md) → [正式配方](docs/platform/REFERENCE_RECIPES.md)。

## 3. Get started

### 3.1 安装

每种设备使用与驱动匹配的 PyTorch、TorchVision 和厂商插件。**先安装厂商 PyTorch，再安装本仓库**。

| runtime.platform | Tensor 设备 | 通信 | 状态 |
|---|---|---|---|
| nvidia | cuda | NCCL | 已有验证 |
| metax_cuda | cuda | NCCL | C500 已有主要验证 |
| ascend_npu | npu | HCCL | 接口模板，待真机验收 |
| cambricon_mlu | mlu | CNCL | 接口模板，待真机验收 |

\`\`\`bash
git clone https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
# 厂商 Torch/TorchVision 应在此之前装好
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
# 按任务选择
python -m pip install --no-deps -r requirements/yolo11.txt
python -m pip install --no-deps -r requirements/yolo26.txt
python -m pip install -r requirements/export.txt
\`\`\`

easy_setup.sh 只覆盖 CPU/NVIDIA 快速安装。GPU 原生扩展不会在普通 pip install 时自动编译；沐曦和 NVIDIA 分别使用：

\`\`\`bash
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
UP_BUILD_PLATFORM=nvidia python setup.py build_ext --inplace
\`\`\`

### 3.2 smoke test

\`\`\`bash
python tools/predict_image.py yolo26s-c500.ts 000000000139.jpg
python tools/predict_image.py yolo26s-classify-c500.ts 000000000139.jpg
\`\`\`

该入口只需要推理 PyTorch、NumPy、OpenCV 和 Pillow，不需要训练 YAML、训练集或初始化权重。输入输出见[发布与独立推理](docs/platform/RELEASE.md)。

### 3.3 数据和配置

| 任务 | 配置 | 主要路径/依赖 |
|---|---|---|
| ResNet50 FAIR | configs/benchmarks/reference_aligned/resnet50_fair_native.yaml | UP_IMAGENET_ROOT、UP_FAIR_OUTPUT_ROOT |
| YOLOX-S | configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml | 工作目录下 coco/ |
| YOLO26s 检测 | configs/benchmarks/reference_aligned/yolo26s_detect.yaml | YOLO26_DETECT_SOURCE、OBJECTS365_WEIGHTS、COCO_YOLO_YAML |
| YOLO26s 分类 | configs/benchmarks/reference_aligned/yolo26s_classify.yaml | YOLO26_CLASSIFY_SOURCE、ImageNet ImageFolder |
| DETR-R50 | configs/benchmarks/reference_aligned/detr_r50.yaml | DETR_SOURCE、COCO_ROOT |

YAML 同时决定训练和验证。重点字段是 runtime.platform、runtime.fp16、runtime.expected_world_size、dataset.train/test、net、trainer、saver 和 export。路径支持 \${ENV_NAME}；全局 batch = 每进程 batch × expected_world_size。正式任务使用独立可写输出目录和 YAML 中固定的外部源码版本。

临时覆盖配置：

\`\`\`bash
bash scripts/train.sh 4 configs/benchmarks/reference_aligned/resnet50_fair_native.yaml \
  --opts runtime.platform nvidia saver.save_dir /data/runs/resnet50/checkpoints \
         saver.results_dir /data/runs/resnet50/results
\`\`\`

## 4. 训练、验证、推理、导出

脚本第一个参数是进程数，第二个参数是 YAML：

\`\`\`bash
bash scripts/train.sh 4 configs/benchmarks/reference_aligned/resnet50_fair_native.yaml \
  --opts runtime.platform nvidia

bash scripts/evaluate.sh 4 configs/benchmarks/reference_aligned/resnet50_fair_native.yaml \
  --opts runtime.platform nvidia saver.auto_resume false \
         saver.resume_model /data/runs/resnet50/checkpoints/ckpt_best.pth

bash scripts/inference.sh configs/benchmarks/reference_aligned/resnet50_fair_native.yaml \
  /data/runs/resnet50/checkpoints/ckpt_best.pth /data/images \
  --opts runtime.platform nvidia

bash scripts/to_onnx.sh configs/benchmarks/reference_aligned/resnet50_fair_native.yaml \
  /data/export/resnet50.onnx --ckpt /data/runs/resnet50/checkpoints/ckpt_best.pth \
  --input_size 3x224x224 --verify
\`\`\`

等价 Python 入口是 python -m up train、python -m up inference 和 python -m up to_onnx。一次进程只选择一个 platform；切换设备请进入对应环境并启动新进程。YOLO26 和 DETR 仍由 UP BaseRunner 训练。

## 5. 新显卡的通用适配接口

新平台实现三层：

1. RuntimeBackend：设备、绑卡、AMP、显存/RNG、DNN 策略、SyncBN 和通信 backend。
2. NativeOps：UP 专用操作的输入、输出、dtype、空输入、坐标和反向契约。
3. up/platform/ops.py::nms：连续坐标检测 NMS；它和 NativeOps.naive_nms 是两个接口。

外部插件无需修改核心仓库：

\`\`\`python
from up.runtime import register_backend
from up.runtime.backend import RuntimeBackend
from up.platform.native import NativeOps, register_native_ops

class Backend(RuntimeBackend):
    pass

class VendorOps(NativeOps):
    pass

register_backend("acme_accel", device_type="xpu",
                dist_backend="acme_dist", extension="torch_acme",
                backend_class=Backend)
register_native_ops("acme_accel", VendorOps)
\`\`\`

将文件放在 /opt/up_plugins/acme_backend.py，并在命令前执行：

\`\`\`bash
export PLUGINPATH=/opt/up_plugins/acme_backend
\`\`\`

YAML 只需写 runtime.platform: acme_accel。漏掉 register_native_ops 会在第一次构建 NativeOps 时找不到工厂；只注册 RuntimeBackend 不算完整接入。自定义编译器或厂商内核由插件负责。完整模板和验收顺序见[平台接入指南](docs/platform/ADDING_VENDOR.md)。

## 6. 验收与结果边界

设备探针 → 单卡 FP32 → AMP/GradScaler → NativeOps.capabilities() → 多卡 DDP/SyncBN/resume → 分类与检测 smoke test → 正式 benchmark。记录设备、驱动、Torch/SDK、代码 commit、配置快照、权重 SHA-256、日志和指标。

缺少能力时明确报错；不要静默回退到 CPU、另一家设备或关闭 AMP。单图 CPU 回归不能代替完整验证集，正式精度请看 [up-model-verify](https://github.com/jingfengou/up-model-verify)。

## 7. 文档入口

- [文档总览](docs/README.md)
- [架构](docs/platform/ARCHITECTURE.md)
- [训练与配置](docs/platform/TRAINING.md)
- [平台接入](docs/platform/ADDING_VENDOR.md)
- [正式配方](docs/platform/REFERENCE_RECIPES.md)
- [四模型五任务交接](docs/platform/FOUR_MODEL_RUNBOOK.md)
- [发布与独立推理](docs/platform/RELEASE.md)
- [代码质量与验收映射](docs/platform/CODE_QUALITY_STANDARDS.md)

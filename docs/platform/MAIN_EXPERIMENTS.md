# 主实验复现指南

| 模型（官方源码） · `TASK`（训练 YAML） | 数据集 / 指标 | 卡数 × 每卡 batch · 训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [`resnet50`](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 75.5% | 75.448%（A800） | 75.432%（−0.021%） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [`yolox-s`](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 40.5 AP | 39.336 AP（A800） | 39.406 AP（+0.177%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [`yolo26-det`](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 | 47.8 AP | 47.310 AP（A100） | 47.037 AP（−0.576%） | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [`yolo26-cls`](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 76.0% | 75.232%（A100） | 75.172%（−0.080%） | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [`detr`](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 39.5 AP | 39.514 AP（A800） | 39.628 AP（+0.288%） | 39.819 AP |

C500 括号内的相对精度差 = `(C500 − 改版 UP NVIDIA) / 改版 UP NVIDIA × 100%`。

## 训练效率

### 表 1　原始实验记录（GPU 卡秒/轮）

每轮累加四张卡的训练计算时间，取前十轮均值。计时排除 CPU 读盘与预处理、卡间通信、独立内存复制、验证和保存。

| 任务 | 数据集 / 输入 | 每卡 batch / 精度 | 步/卡/轮 | UP · A800 | UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | ImageNet-1K，224 | 64 / FP32 | 5,005 | 2,655.6 | 2,360.3 | 3,063.9（A800） |
| YOLOX-S | COCO，UP 448–832，作者 480–800 | 16 / AMP | 1,849 | 584.3 | 903.0 | 571.7（A800） |
| YOLO26s 检测 | COCO，640 | 32 / AMP | 925 | 627.9 | 790.1 | 657.8（A100） |
| YOLO26s 分类 | ImageNet-1K，224 | 64 / AMP | 5,005 | 547.9 | 646.9 | 564.6（A100） |
| DETR R50 | COCO，多尺度 | 8 / FP32 | 3,696 | 5,602.3 | 4,768.1 | 3,307.2（A800） |

### 表 2　不同口径的单卡峰值（TFLOP/s）

| 计算口径 | A100 SXM4 40 GB | A800 SXM4 80 GB | C500 | C500 / A800 |
| --- | ---: | ---: | ---: | ---: |
| FP32 矩阵（严格 FP32） | 19.5 | 19.5 | 30 | 1.538× |
| FP32 矢量 | 19.5 | 19.5 | 15 | 0.769× |
| FP16 矩阵 | 312 | 312 | 240 | 0.769× |
| BF16 矩阵 | 312 | 312 | 240 | 0.769× |
| TF32 矩阵 | 156 | 156 | 120 | 0.769× |
| FP16 通用算术 | 78 | — | — | — |
| BF16 通用算术 | 39 | — | — | — |
| 结构化稀疏矩阵（TF32 / FP16 / BF16） | 312 / 624 / 624 | 312 / 624 / 624 | — | — |

NVIDIA 的 19.5 是 CUDA Core FP32 峰值，严格 FP32 矩阵乘也用这条路径。C500 取正睿整机规格，实测板型的分项峰值待沐曦确认。FP16、BF16、TF32 矩阵按稠密规格比较，正睿未注明稀疏性和累加精度。[A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [A800 规格](https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf) · [正睿 C500 规格](https://www.zrway.com/api/product/getFeatureModule/?sku=1004895)

### 表 3　C500 相对 A800 的训练效率（A800 = 100%）

| 任务 | 训练精度 | 速度比 C500/A800 | 按 FP32 矩阵 | 按 FP32 矢量 | 按 FP16 矩阵 |
| --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | FP32 | 1.125× | 73.1% | 146.3% | — |
| YOLOX-S | AMP | 0.647× | 42.1% | 84.1% | 84.1% |
| YOLO26s 检测 | AMP | 0.795× | 51.7% | 103.3% | 103.3% |
| YOLO26s 分类 | AMP | 0.847× | 55.0% | 110.1% | 110.1% |
| DETR R50 | FP32 | 1.175× | 76.4% | 152.7% | — |

速度比 = 表 1 的 UP A800 卡秒 ÷ UP C500 卡秒。相对效率 = 速度比 ÷ 表 2 的同口径峰值比。三项 AMP 的各列共用同一次训练计时。

## 1. 下载仓库，启动容器

```bash
mkdir -p up-reproduction && cd up-reproduction
git clone -b perf/yolo26s-detect-training https://github.com/jingfengou/UP-MultiVendor.git
```

**NVIDIA A800 / A100**（宿主机需支持 CUDA 12.6，并安装 NVIDIA Container Toolkit）

```bash
docker run --rm -it --gpus all --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=nvidia -e CUDA_HOME=/usr/local/cuda -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash
```

**沐曦 C500**（宿主机需 MACA 3.8.1 配套驱动；镜像需要授权时先运行 `docker login cr.metax-tech.com`）

```bash
docker run --rm -it --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=metax_cuda -e CUDA_HOME=/opt/maca/tools/cu-bridge -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 bash
```

**其他已接入的显卡**：用厂商镜像和设备参数启动四卡容器，挂载 `-v "$PWD:/work"`，设置 `-w /work/UP-MultiVendor`，用 `-e PLATFORM=平台注册名` 选择后端。[新显卡接入指南](ADDING_VENDOR.md)

## 2. 安装并激活环境

```bash
set -euo pipefail
export TASK=yolox-s  # 换任务时填写表中 TASK
export UP_BENCH_ROOT=/work/up-bench
VENV="/work/venvs/$PLATFORM-$TASK"

# 上述 Ubuntu 24.04 镜像使用以下系统包
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
  git curl unzip util-linux build-essential libgl1 libglib2.0-0t64 python3.12-dev python3.12-venv ca-certificates
```

| 显卡 | 创建环境 |
| --- | --- |
| NVIDIA A800 / A100 | `/usr/bin/python3.12 -m venv "$VENV"` |
| 沐曦 C500 | `/opt/conda/bin/python3 -m venv --system-site-packages "$VENV"` |
| 其他已接入平台 | `python3 -m venv --system-site-packages "$VENV"`（使用已安装厂商 Torch、TorchVision 和适配插件的 Python） |

```bash
source "$VENV/bin/activate"
bash scripts/main_experiment.sh install "$TASK"
```

`install` 按任务安装依赖。全部任务用 [runtime.txt](../../requirements/runtime.txt)，分类另用 [imagenet-data.txt](../../requirements/imagenet-data.txt)，YOLO26 另用 [yolo26.txt](../../requirements/yolo26.txt)。

## 3. 准备数据，选择精度或效率任务

```bash
# ImageNet-1K 任务先用有数据集访问权限的账号执行 hf auth login
bash scripts/main_experiment.sh prepare "$TASK"
```

按需运行对应实验。五项任务共用[启动脚本](../../scripts/main_experiment.sh)。

```bash
bash scripts/main_experiment.sh run "$TASK" accuracy    # 完整训练并评测最佳权重
bash scripts/main_experiment.sh run "$TASK" efficiency  # 四卡前十轮计时
```

`prepare` 准备数据、权重、标签和计时工具。宿主机 `up-reproduction/up-bench/data/` 下，分类用 `imagenet/{train,val}/`，检测用 `coco/{images,annotations}/`。

两种模式共用页首 `TASK` 对应的训练 YAML。`efficiency` 叠加[四卡十轮计时配置](../../configs/benchmarks/efficiency.yaml)，沿用完整训练的学习率和增强计划。新平台计时需支持设备内核 profiler 事件。

### 复用源码包

在能访问 GitHub 的 Linux 机器上，进入上一步克隆的仓库。`prepare-sources` 下载对应任务的固定版本源码及验证工具。

```bash
UP_BENCH_ROOT="$PWD/up-bench" bash scripts/main_experiment.sh prepare-sources yolo26-det
git bundle create up-training.bundle refs/heads/perf/yolo26s-detect-training
tar czf up-sources.tar.gz -C up-bench downloads/sources
```

将两个文件复制到训练机的 `up-work` 目录，执行下列命令，再按首页安装和运行。脚本在解包前校验每份源码的 SHA-256。数据、权重和 Python 依赖仍按各任务准备。

```bash
git clone -b perf/yolo26s-detect-training up-training.bundle UP-MultiVendor
mkdir -p up-bench && tar xzf up-sources.tar.gz -C up-bench
```

已有固定提交的干净 Git 工作树也可直接使用。在 `prepare`、训练和推理前导出相同的 `DETR_SOURCE`、`YOLO26_DETECT_SOURCE` 或 `YOLO26_CLASSIFY_SOURCE`。

本分支的 `prepare-sources yolo26-det` 在 `$UP_BENCH_ROOT/src/` 内生成独立的检测后端副本，应用目标分配和 MuSGD 优化。`prepare`、`run`、`evaluate` 和图片推理脚本自动选择该副本。直接调用 `python -m up` 时，将 `YOLO26_DETECT_SOURCE` 指向带有 `.up-training-patch` 的副本。上表检测成绩来自优化前的完整训练。

## 4. 查看结果

在终端打印的 `Run directory` 下查看结果。

**效率**　`efficiency.json` 中，`mean_card_s` 对应表 1，`raw_card_s_by_epoch` 为每轮卡秒，`per_rank_s` 为逐轮逐卡秒数。`efficiency-*/gpu-timing/` 保存原始计时，`experiment.yaml`、`efficiency-*/recipe.yaml` 和 `environment.txt` 保存配置与环境。

**精度**　脚本用同一份 YAML [训练](../../scripts/train.sh)并[评测](../../scripts/evaluate.sh)最佳权重。已有 checkpoint 可单独复测，将 `CHECKPOINT` 换为实际文件路径。

```bash
CHECKPOINT=/path/to/outputs/checkpoints/ckpt_best.pth
bash scripts/main_experiment.sh evaluate "$TASK" "$CHECKPOINT"
```

| 任务 | 文件 | 与主表对照的指标 |
| --- | --- | --- |
| `resnet50` | `outputs/results/metrics.json` | 最大 `top1`（%） |
| `yolox-s` | `outputs/results/metrics.json` | 最大 `bbox.AP` × 100 |
| `yolo26-det` | NVIDIA 用 `offline-ap.log`，C500 用 `eval.log` | NVIDIA 用 `ap`，C500 用 `metrics/mAP50-95(B)` × 100 |
| `yolo26-cls` | `eval.log` | `metrics/accuracy_top1` × 100 |
| `detr` | `eval.log` | `bbox.AP` × 100 |

YOLOX-S 主表取训练期间最佳 EMA 验证成绩。用各平台最佳权重独立复测，A800 为 39.331 AP，C500 为 39.401 AP。

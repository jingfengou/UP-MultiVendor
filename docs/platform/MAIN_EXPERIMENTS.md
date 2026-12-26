# MLU590 主实验记录

| 模型（官方源码） · 训练 YAML | 数据集 / 指标 | 卡数 × 每卡 batch · 训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · MLU590 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [参考 YAML](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 75.5% | 75.448%（A800） | 75.414%（-0.45%） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [参考 YAML](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 40.5 AP | 39.336 AP（A800） | 39.308 AP（−0.071%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [参考 YAML](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 | 47.8 AP | 47.310 AP（A100） | 47.180 AP（-0.275%） | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [参考 YAML](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 76.0% | 75.232%（A100） | 75.156% （-0.101%） | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [参考 YAML](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 39.5 AP | 39.514 AP（A800） | 39.188 AP（−0.824%） | 39.819 AP |

MLU590 括号内的相对精度 = (MLU590 − 改版UP NVIDIA) / 改版UP NVIDIA × 100% 。


## 训练效率

### 表 1　原始实验记录（加速卡秒/轮）

每轮累加四张卡的训练计算时间，取前十轮均值。计时排除 CPU 读盘与预处理、卡间通信、独立内存复制、验证和保存。表内 batch、精度和步数对应原 NVIDIA 参考实验。

| 任务 | 数据集 / 输入 | 参考每卡 batch / 精度 | 参考步/卡/轮 | UP · NVIDIA | UP · MLU590 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | ImageNet-1K，224 | 64 / FP32 | 5,005 | 2,655.6（A800） | 3993.6 | 3,063.9（A800） |
| YOLOX-S | COCO，UP 448–832，作者 480–800 | 16 / AMP | 1,849 | 584.3（A800） |  | 571.7（A800） |
| YOLO26s 检测 | COCO，640 | 32 / AMP | 925 | 627.9（A100） |  | 657.8（A100） |
| YOLO26s 分类 | ImageNet-1K，224 | 64 / AMP | 5,005 | 547.9（A100） |  | 564.6（A100） |
| DETR R50 | COCO，多尺度 | 8 / FP32 | 3,696 | 5,602.3（A800） | 8069.3 | 3,307.2（A800） |

### 表 2　单卡峰值（TFLOP/s）

| 计算口径 | A100 SXM4 40 GB | A800 SXM4 80 GB | MLU590 | MLU590/A800|
| --- | ---: | ---: | ---: | ---: |
| FP32 矩阵（严格 FP32） | 19.5 | 19.5 | 62.8 | 3.220|
| FP32 矢量 | 19.5 | 19.5 |  |
| FP16 矩阵 | 312 | 312 | 314 |1.006|
| BF16 矩阵 | 312 | 312 | 314 |1.006|
| TF32 矩阵 | 156 | 156 | 157 |1.006|
| FP16 通用算术 | 78 | — |  |
| BF16 通用算术 | 39 | — |  |
| 结构化稀疏矩阵（TF32 / FP16 / BF16） | 312 / 624 / 624 | 312 / 624 / 624 |  |

服务器识别的板卡为 MLU590-M9D，单卡显存 80 GiB。表内 MLU590 分项峰值待取得该板型可按上述计算口径对照的规格后填写。[寒武纪思元 590 产品发布](https://www.cambricon.com/index.php?a=show&c=index&catid=127&id=51&m=content)

### 表 3　MLU590 相对 NVIDIA 的训练效率（各任务 NVIDIA 基线 = 100%）

| 任务 | NVIDIA 基线 | 参考训练精度 | 速度比 MLU590 / NVIDIA | 按 FP32 矩阵 | 按 FP32 矢量 | 按 FP16 矩阵 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | A800 | FP32 |  |  |  |  |
| YOLOX-S | A800 | AMP |  |  |  |  |
| YOLO26s 检测 | A100 | AMP |  |  |  |  |
| YOLO26s 分类 | A100 | AMP |  |  |  |  |
| DETR R50 | A800 | FP32 |  |  |  |  |

速度比=表1的UP A800卡秒 / UP MLU590卡秒。相对效率=速度比 / 表2的同口径峰值比。三项AMP的各列共用同一次训练计时。

## 1. 下载仓库，启动容器

```bash
mkdir -p up-reproduction && cd up-reproduction
git clone https://github.com/jingfengou/UP-MultiVendor.git
```

**寒武纪 MLU590**（宿主机需安装与镜像配套的寒武纪驱动，并具有 Docker 和四张可用 MLU 卡。以下使用服务器上已准备的训练镜像）

```bash
docker run --rm -it --shm-size=64g --ulimit nofile=65536:65536 \
  --device /dev/cambricon_ctl \
  --device=/dev/cambricon_dev{0..3} --device=/dev/cambricon_ipcm{0..3} \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -v /root/up-model-verify-main:/verify:ro \
  -v /root/Datasets/ImageNet2012:/imagenet:ro \
  -e PLATFORM=cambricon_mlu -e UP_VERIFY_ROOT=/verify -e UP_IMAGENET_ROOT=/imagenet \
  zhangqiao-mlu590-classification:1.0 bash
```

**其他已接入的显卡**：用厂商镜像和设备参数启动四卡容器，挂载 `-v "$PWD:/work"`，设置 `-w /work/UP-MultiVendor`，用 `-e PLATFORM=平台注册名` 选择后端。[新显卡接入指南](ADDING_VENDOR.md)

## 2. 安装并激活环境

在容器中设置任务名和工作目录。

```bash
set -euo pipefail
export TASK=yolox-s
export UP_BENCH_ROOT=/work/up-bench
```

`TASK` 可选 `resnet50`、`yolox-s`、`yolo26-det`、`yolo26-cls` 或 `detr`。

| 显卡 | 创建或激活环境 |
| --- | --- |
| 寒武纪 MLU590 | `source /torch/venv3/pytorch/bin/activate`。

**寒武纪 MLU590** 激活镜像预装的训练环境，再按任务安装 UP 应用依赖。

```bash
source /torch/venv3/pytorch/bin/activate
python -m pip install -r requirements/runtime.txt
case "$TASK" in
  yolo26-det|yolo26-cls) python -m pip install --no-deps -r requirements/yolo26.txt ;;
esac
python - <<'PY'
import torch
import torch_mlu

assert torch.mlu.device_count() == 4, torch.mlu.device_count()
print(torch.mlu.get_device_name(0), torch.__version__, torch_mlu.__version__)
PY
```

MLU590 的 PyTorch、TorchVision 和 `torch_mlu` 由同一镜像提供。应用依赖见 [runtime.txt](../../requirements/runtime.txt)，YOLO26 另用 [yolo26.txt](../../requirements/yolo26.txt)。

MLU590 容器中的 `UP_VERIFY_ROOT` 指向计时工具目录，`UP_IMAGENET_ROOT` 指向 ImageNet 根目录。按第 1 节启动容器时已挂载这两个目录。使用现有目录时，在包含 `UP-MultiVendor-main` 的宿主机父目录执行容器命令，并将容器工作目录改为 `/work/UP-MultiVendor-main`。

## 3. 准备数据，选择精度或效率任务

```bash
# 已挂载 ImageNet-1K 时直接复用本地数据；需要下载时先执行 hf auth login
bash scripts/main_experiment.sh prepare "$TASK"
```

按需运行对应实验。五项任务共用[启动脚本](../../scripts/main_experiment.sh)。

```bash
bash scripts/main_experiment.sh run "$TASK" accuracy    # 完整训练并评测最佳权重
bash scripts/main_experiment.sh run "$TASK" efficiency  # 四卡前十轮计时
```

`prepare` 准备数据、权重、标签和计时工具。宿主机 `up-reproduction/up-bench/data/` 下，分类用 `imagenet/{train,val}/`，检测用 `coco/{images,annotations}/`。

两种模式共用页首 `TASK` 对应的训练 YAML。`efficiency` 叠加[四卡十轮计时配置](../../configs/benchmarks/efficiency.yaml)，沿用完整训练的学习率和增强计划。新平台计时需支持设备内核 profiler 事件。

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
| `resnet50` | [`outputs/resnet50-mlu590/full/console.log`](../../outputs/resnet50-mlu590/full/console.log) | 最大 `top1`（%） |
| `yolox-s` | [`outputs/yolox-s-megvii-mlu590/full/outputs/results/metrics.json`](../../outputs/yolox-s-megvii-mlu590/full/outputs/results/metrics.json) | 最大 `bbox.AP` × 100 |
| `yolo26-det` |  |  |
| `yolo26-cls` |  |  |
| `detr` | [`outputs/detr-r50-mlu590/full/console.log`](../../outputs/detr-r50-mlu590/full/console.log) | 最大 `bbox.AP` × 100 |

YOLOX-S 主表取训练期间最佳 EMA 验证成绩。用各平台最佳权重独立复测，A800 为 39.331 AP，C500 为 39.401 AP。

# 主实验复现指南 · 寒武纪 MLU590

| 模型（官方源码） · 训练 YAML | 数据集 / 指标 | 卡数 × 每卡 batch · 训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · MLU590 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [`resnet50`](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 75.5% | 75.448%（A800） | 75.414%（−0.045%） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [`yolox-s`](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 40.5 AP | 39.336 AP（A800） | 39.308 AP（−0.071%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [`yolo26-det`](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 | 47.8 AP | 47.310 AP（A100） | 47.180 AP（−0.275%） | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [`yolo26-cls`](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 76.0% | 75.232%（A100） | 75.156%（−0.101%） | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [`detr`](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 39.5 AP | 39.514 AP（A800） | 39.188 AP（−0.825%） | 39.819 AP |

MLU590 括号内的相对精度差 = `(MLU590 − 改版 UP NVIDIA) / 改版 UP NVIDIA × 100%`。训练配置列是参考配方。MLU590 的 YOLO26s 分类精度取自提前结束前的最佳验证结果。

## 训练效率

### 当前结果 · MLU590 相对作者源码

每卡 GPU ms/步 = 表 1 的卡秒/轮 ÷ 四张卡 ÷ 每卡每轮步数 × 1000。相对效率 = 作者源码每步计算耗时 ÷ UP MLU590 每步计算耗时 × NVIDIA 峰值 ÷ MLU590 峰值。本节沿用 C500 指南的 FP32 矩阵峰值口径，暂以 19.5 和 62.8 TFLOP/s 试算，MLU590 的 62.8 分项口径仍待确认。

| 任务 | 作者源码参照 | 每卡 GPU ms/步（作者 / MLU590） | MLU590 相对效率（暂算） | 四卡计时窗口 |
| --- | --- | ---: | ---: | --- |
| FAIR ResNet50 | A800 | 153.04 / 61.95 | 76.7% | 前十轮 |
| YOLOX-S | A800 | 77.30 / 84.01 | 28.6% | 前十轮 |
| YOLO26s 检测 | A100 | — | — | 未满十轮 |
| YOLO26s 分类 | A100 | — | — | 未满十轮 |
| DETR R50 | A800 | 223.70 / 169.60 | 41.0% | 前十轮 |

YOLOX-S 的作者与 UP 输入尺度分别为 480–800 和 448–832。DETR R50 的 MLU590 效率实验使用 FP32，配置关闭 TF32。比较时应保留这些设置。

### 表 1　原始实验记录（加速卡秒/轮）

每轮累加四张卡的训练计算时间，取前十轮均值。计时排除 CPU 读盘与预处理、卡间通信、独立内存复制、验证和保存。UP · MLU590 列直接读取 `efficiency.json` 的 `mean_card_s`，数值保留一位小数。

| 任务 | 数据集 / 输入 | 每卡 batch / 精度 | 步/卡/轮 | UP · NVIDIA | UP · MLU590 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | ImageNet-1K，224 | 64 / FP32 | 5,005 | 2,655.6（A800） | 1,240.3 | 3,063.9（A800） |
| YOLOX-S | COCO，UP 448–832，作者 480–800 | 16 / AMP | 1,849 | 584.3（A800） | 621.4 | 571.7（A800） |
| YOLO26s 检测 | COCO，640 | 32 / AMP | 925 | 627.9（A100） |  | 657.8（A100） |
| YOLO26s 分类 | ImageNet-1K，224 | 64 / AMP | 5,005 | 547.9（A100） |  | 564.6（A100） |
| DETR R50 | COCO，多尺度 | 8 / FP32 | 3,696 | 5,602.3（A800） | 2,507.4 | 3,307.2（A800） |

十轮汇总可分别查看 [ResNet-50](../../outputs/resnet50-fair-efficiency-mlu590/runs/cambricon_mlu/resnet50-32b9jXIt/efficiency.json)、[YOLOX-S](../../outputs/yolox-s-efficiency-mlu590/runs/cambricon_mlu/yolox-s-rVoPzjU2/efficiency.json) 和 [DETR R50](../../outputs/detr-r50-efficiency-mlu590-20261204_223520.2yA4Jd3m/runs/cambricon_mlu/detr-Wd3mUE9X/efficiency.json)。

截至 2026-12-09，YOLO26s 检测前 8 个完整轮次的均值为 620.42 加速卡秒/轮，实验仍在运行，见[训练日志](../../outputs/yolo26s-det-efficiency-mlu590-20261208_175629.RkjeraGb/runs/cambricon_mlu/yolo26-det-rwbZwIcg/train.log)。YOLO26s 分类的效率实验提前停止，前 2 个完整轮次的均值为 401.17 加速卡秒/轮，原始记录在 `/data1/UP-MultiVendor-runs/yolo26s-cls-efficiency-mlu590-20261206_093726.IFyri5q9`。这两项的十轮栏暂留空。

### 表 2　不同口径的单卡峰值（TFLOP/s）

| 计算口径 | A100 SXM4 40 GB | A800 SXM4 80 GB | MLU590 | MLU590 / NVIDIA |
| --- | ---: | ---: | ---: | ---: |
| FP32 矩阵（严格 FP32） | 19.5 | 19.5 | 62.8（暂用） | 3.221×（暂算） |
| FP32 矢量 | 19.5 | 19.5 | — | — |
| FP16 矩阵 | 312 | 312 | 314（暂用） | 1.006×（暂算） |
| BF16 矩阵 | 312 | 312 | — | — |
| TF32 矩阵 | 156 | 156 | — | — |
| FP16 通用算术 | 78 | — | — | — |
| BF16 通用算术 | 39 | — | — | — |
| 结构化稀疏矩阵（TF32 / FP16 / BF16） | 312 / 624 / 624 | 312 / 624 / 624 | — | — |

服务器板卡为 MLU590-M9D，单卡显示 80 GiB。62.8 和 314 来自现有项目记录，用于展示折算方法。严格 FP32 的计算路径以及 FP16 的稠密性口径仍待核实。NVIDIA 峰值沿用模板中的 [A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) 和 [A800 规格](https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf)。

### 表 3　相同 UP 实现在两平台的前十轮效率（对应 UP NVIDIA = 100%）

| 任务 | NVIDIA 参照 | 训练精度 | 速度比 MLU590 / NVIDIA | 按 FP32 矩阵（暂算） | 按 FP32 矢量 | 按 FP16 矩阵（暂算） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | A800 | FP32 | 2.141× | 66.5% | — | — |
| YOLOX-S | A800 | AMP | 0.940× | 29.2% | — | 93.4% |
| YOLO26s 检测 | A100 | AMP | — | — | — | — |
| YOLO26s 分类 | A100 | AMP | — | — | — | — |
| DETR R50 | A800 | FP32 | 2.234× | 69.4% | — | — |

速度比 = 表 1 的 UP NVIDIA 卡秒 ÷ UP MLU590 卡秒。相对效率 = 速度比 ÷ 表 2 的同口径峰值比。AMP 各列共用同一次训练计时。表中暂算百分比使用未舍入的 MLU590 原始值。

## 安装与运行

已有适配代码时，进入代码所在目录的父目录。新服务器从公司提供的 MLU590 适配分支下载 UP，并准备实验工具仓库。本项目启动脚本默认使用实验工具的 `b056c2a01f0a9a0be87eb46b01dac16a5f6c9e2c` 修订。

```bash
mkdir -p up-work && cd up-work
git clone --branch "${UP_MLU_BRANCH:?请设置适配分支}" \
  "${UP_MLU_REPO:?请设置适配仓库地址}" UP-MultiVendor
git clone https://github.com/jingfengou/up-model-verify.git up-model-verify
git -C up-model-verify checkout --detach b056c2a01f0a9a0be87eb46b01dac16a5f6c9e2c
```

**NVIDIA A800 / A100**（参考平台）

```bash
docker run --rm -it --gpus all --shm-size=16g -v "$PWD:/work" -w /work \
  -e PLATFORM=nvidia -e CUDA_HOME=/usr/local/cuda -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash
```

**寒武纪 MLU590**　服务器需要安装 Docker 和与镜像匹配的寒武纪驱动。运行 `cnmon`，将 `cards` 改成四张空闲卡的编号。镜像导入和驱动检查见 [MLU590 安装与运行](CAMBRICON_MLU590.md)。

```bash
IMAGE=zhangqiao-mlu590-classification:1.0
cards=(0 1 2 3)
devices=(--device /dev/cambricon_ctl)
for logical in "${!cards[@]}"; do
  physical=${cards[$logical]}
  devices+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  devices+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done
docker run --rm -it --shm-size=64g --ulimit nofile=65536:65536 \
  "${devices[@]}" -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=cambricon_mlu -e OMP_NUM_THREADS=1 "$IMAGE" bash
```

在 MLU590 容器内激活镜像自带的训练环境，再设置任务。两个 YOLO26 任务使用各自的固定源码。

```bash
source /torch/venv3/pytorch/bin/activate
export UP_BENCH_ROOT=/work/up-bench
export UP_VERIFY_ROOT=/work/up-model-verify
export TASK=yolo26-det  # resnet50 / yolox-s / yolo26-det / yolo26-cls / detr
bash scripts/main_experiment.sh install "$TASK"
```

### 准备数据和权重

```bash
# 仅在需要下载 ImageNet-1K 时，先用有数据访问权限的账号执行 hf auth login
bash scripts/main_experiment.sh prepare "$TASK"
```

默认在 `UP_BENCH_ROOT` 下存放数据、权重和 Torch 缓存。分类使用 ImageNet-1K。检测使用 COCO 2017，其中 YOLO26s 检测还需要 YOLO 格式的标签和 `coco.yaml`。DETR 训练使用 TorchVision 的 ResNet50 ImageNet-1K V1 骨干。YOLO26s 检测使用 Objects365v1 初始权重，两项 YOLO26 都需要 `yolo11n.pt` 做 AMP 检查。

已有数据可以复用。ResNet-50 可通过 `UP_IMAGENET_ROOT` 指向含 `train/`、`val/` 和 `meta/{train,val}.txt` 的数据目录。检测任务在数据、标签、源码和权重已准备好时，按任务设置 `COCO_ROOT`、`COCO_YOLO_YAML`、`DETR_SOURCE` 或 `YOLO26_DETECT_SOURCE`、`OBJECTS365_WEIGHTS`，并沿用现有启动脚本。YOLO26 的辅助权重放在 `$UP_BENCH_ROOT/weights/yolo11n.pt`。服务器本次 YOLO26s 检测实验使用的挂载和路径见 [启动脚本](../../outputs/yolo26s-det-efficiency-mlu590-20261208_175629.RkjeraGb/launch.sh)。

### 训练、独立评分与计时

```bash
bash scripts/main_experiment.sh run "$TASK" accuracy
RUN=/path/to/run  # 填上一步输出的 Run directory
bash scripts/main_experiment.sh evaluate "$TASK" "$RUN/outputs/checkpoints/ckpt_best.pth"
bash scripts/main_experiment.sh run "$TASK" efficiency
```

当前 MLU590 项目的 [启动脚本](../../scripts/main_experiment.sh) 和[效率配置](../../configs/benchmarks/efficiency.yaml) 固定使用四卡。效率实验保留原训练日程，只测前十轮。每次运行在 `$UP_BENCH_ROOT/runs/cambricon_mlu/` 下创建新目录。`efficiency.json` 中的 `mean_card_s` 对应表 1，`raw_card_s_by_epoch` 和 `per_rank_s` 可追溯到逐轮及逐卡数据。已有权重也可按 [MLU590 安装与运行](CAMBRICON_MLU590.md) 进行推理和评测。

| 任务 | MLU590 记录 | 与主表对照的指标 |
| --- | --- | --- |
| `resnet50` | [独立评测日志](../../outputs/resnet50-fair-accuracy-mlu590/runs/cambricon_mlu/resnet50-3w2A45yI/eval.log) | `top1`（%） |
| `yolox-s` | [训练验证汇总](../../outputs/yolox-s-megvii-mlu590/full/outputs/results/metrics.json) | 最大 `bbox.AP` × 100 |
| `yolo26-det` | [全量训练日志](../../outputs/yolo26s-detect-mlu590/full/console.log) | 最大 `metrics/mAP50-95(B)` × 100 |
| `yolo26-cls` | [训练日志](../../outputs/yolo26s-classify-mlu590/full/console.log) | 最大 `metrics/accuracy_top1` × 100 |
| `detr` | [全量训练日志](../../outputs/detr-r50-mlu590/full/console.log) | 最大 `bbox.AP` × 100 |

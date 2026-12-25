# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[新机器快速开始](#quickstart) · [数据与权重](docs/platform/DATA.md) · [各层接口与输入输出](docs/FRAMEWORK.md) · [中文使用指南](https://jingfengou.github.io/UP-MultiVendor/)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | 沐曦 C500 精度 | 沐曦 C500 相对效率 | 昇腾 910B 精度 | 昇腾 910B 相对效率 | 寒武纪 MLU590 精度 | 寒武纪 MLU590 相对效率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 84.38% | 75.524%（+0.101%） | 105.65% | 75.414%（−0.045%） | 66.48% |
| YOLO26s | COCO AP | 47.310（A100） | 47.037（−0.576%） | 66.66% | 47.470（+0.338%） | 85.02% | 47.180（−0.275%） | |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 65.23% | | 99.00% | 39.188（−0.825%） | 69.38% |

精度取自完整训练，括号内为相对 NVIDIA 的精度变化。C500 效率按四卡同窗口的设备步时和 FP32 矩阵峰值比 19.5/30 折算。910B 对照 A800 同窗口的前两轮，YOLO26s 关闭确定性算法并按 FP16 矩阵峰值比折算，ResNet50 和 DETR 按 A800 实测的算子耗时占比加权。[具体实验情况](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md) · [910B 测量配置](https://github.com/jingfengou/UP-MultiVendor/pull/9)

## Quickstart

以下以 **DETR-R50** 为例。安装后可直接用官方权重[推理](#推理)，无需训练或下载完整数据集。要[训练](#训练) DETR-R50 或运行 [PAP 训练与搜索](#pap-训练与搜索)，请先[下载数据与初始权重](#下载数据与初始权重)。

### 准备环境

从已安装驱动的 Linux 服务器开始。NVIDIA 和昇腾直接使用 Python 虚拟环境，无需 Docker；沐曦和寒武纪使用厂商镜像。首次使用按第二列操作，已有项目环境或镜像包时可选第三列。

| 平台 | 新机器：准备运行环境 | 可选：复用项目环境 |
| --- | --- | --- |
| NVIDIA | [CUDA 与 PyTorch](docs/platform/NVIDIA.md) | [预装 Python 环境](docs/platform/NVIDIA.md#复用预装环境) |
| 沐曦 C500 | [沐曦开发者平台：登录与拉取](docs/platform/METAX_C500.md) | [UP 镜像包](docs/platform/METAX_C500.md#复用预装镜像) |
| 寒武纪 MLU590 | [寒武纪开发者社区：获取与导入](docs/platform/CAMBRICON_MLU590.md) | [UP 镜像包](docs/platform/CAMBRICON_MLU590.md#复用预装镜像) |
| 昇腾 910B | [CANN 与 torch-npu](docs/platform/ASCEND_910B.md) | [预装 Python 环境](docs/platform/ASCEND_910B.md#复用预装环境) |

### 安装

已安装当前版本的环境可以直接[推理](#推理)。使用旧版环境或镜像时，请按下面的步骤安装当前源码，以支持直接加载官方 DETR 权重。

新环境只需安装一次。保留平台指南设置的 `PLATFORM`，在**同一可写工作目录**执行以下命令，不要进入源码目录。已解压源码包到 `./UP-MultiVendor/` 时跳过 `git clone`。

```bash
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
python -m pip install 'setuptools>=64,<81' wheel ninja
python -m pip install ./UP-MultiVendor --no-build-isolation
python -m up prepare --help
```

安装时按 `PLATFORM` 编译本平台扩展。沐曦 C500 和寒武纪 MLU590 的验证命令见[沐曦](docs/platform/METAX_C500.md#验证环境)和[寒武纪](docs/platform/CAMBRICON_MLU590.md#验证环境)指南。

### 推理

下载 [DETR 官方发布的 COCO 检测权重](https://github.com/facebookresearch/detr#model-zoo)（约 159 MiB）和一张示例图片。已有文件时可跳过对应的下载命令。

```bash
curl -fL https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth -o detr-r50-e632da11.pth
curl -fL https://s3.amazonaws.com/images.cocodataset.org/val2017/000000039769.jpg -o 000000039769.jpg
echo "e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc  detr-r50-e632da11.pth" | sha256sum -c - &&
python -m up inference --model detr-r50 --ckpt detr-r50-e632da11.pth --img_path 000000039769.jpg
```

`--img_path` 可以换成自己的图片或目录。每张图的预测写入 `predictions.jsonl`。默认仅当图中有置信度不低于 0.5 的检测框时，才在 `vis/` 下保存可视化结果。运行目录默认为 `./runs/<模型名>/` 下的独立子目录，设置 `UP_ROOT` 可修改输出根目录。

<details>
<summary>已有 COCO 验证集时批量推理</summary>

按[数据准备](#下载数据与初始权重)配置路径后，使用同一份官方权重推理 8 张图。

```bash
python -m up inference --model detr-r50 --ckpt detr-r50-e632da11.pth \
  --split val --limit 8 --batch-size 8
```

</details>

### 下载数据与初始权重

第一次运行选择数据盘。下例在当前目录下建立 `up-data/`，也可以把 `--root` 改为其他可写路径。COCO 压缩包、解压后的图像和预训练骨干建议预留 **50 GB**，训练输出另计。

```bash
python -m up prepare --model detr-r50 --root "$PWD/up-data" --download
```

命令会下载 COCO 2017 训练集、验证集、实例标注和 ResNet-50 骨干。检查成功后，UP 将绝对路径写入当前目录的 `.up-data-root`。在这里运行 `--model` 命令，无需手填 `DATA_ROOT` 或修改 YAML。已有完整数据时去掉 `--download`；显式设置的环境变量优先。目录结构和其他模型见[数据准备](docs/platform/DATA.md)。

### 选择模型

| `--model` | 数据 | 训练初始化 |
| --- | --- | --- |
| `detr-r50` | COCO 2017，支持上面的自动下载 | ResNet-50 ImageNet 权重 |
| `resnet50` | 自备获授权的 ImageNet-1K | 随机初始化 |
| `yolo26s` | 自备 YOLO 格式 COCO 2017 | 指定版本的源码、Objects365 权重和字体 |

```bash
MODEL=detr-r50
```

### 训练

```bash
python -m up train --model "$MODEL" --ng 1 --opts trainer.run_epochs 1
```

要从头正式训练 DETR-R50，下面的命令会新建运行目录，训练 150 个 epoch。示例使用 **4 张可见卡，每卡 8 张图，全局 batch 32**。只有一张卡时改为 `--ng 1`，全局 batch 变为 8。

```bash
python -m up train --model "$MODEL" --ng 4
```

<details>
<summary>用自己训练的 DETR-R50 权重推理</summary>

将 `RUN` 设为训练启动时打印的 `Run directory`。完成首次验证并生成 `ckpt_best.pth` 后执行。

```bash
RUN=/path/to/runs/detr-r50/train-xxxx
python -m up inference --model detr-r50 \
  --ckpt "$RUN/checkpoints/ckpt_best.pth" --split val --limit 8 --batch-size 8
```

</details>

### PAP 训练与搜索

PAP 使用 [Faster R-CNN R50-FPN](docs/FASTER_RCNN.md) 和内置的 [PAP 配置](configs/det/pap/pap_ppo.yaml)。先完成上面的 `prepare --model detr-r50`，在同一个 Bash 终端准备独立目录。下例适用于沐曦 C500 和寒武纪 MLU590，保留平台指南中的 `PLATFORM`。

```bash
PAP_CFG=$(python -c 'from up.commands.quickstart import CONFIG_ROOT; print(CONFIG_ROOT / "det/pap/pap_ppo.yaml")')
ROOT=${DATA_ROOT:-$(cat .up-data-root)}
COCO=${COCO_ROOT:-${DATA_DIR:-$ROOT/datasets}/coco}
export RESNET50_PRETRAINED="${TORCH_HOME:-$ROOT/pretrained/torch}/hub/checkpoints/resnet50-0676ba61.pth"
PAP_RUN=$(mktemp -d "$PWD/pap-XXXXXXXX")
mkdir -p "$PAP_RUN/coco/annotations"
ln -s "$COCO"/{train2017,val2017} "$PAP_RUN/coco/"
ln -s "$COCO"/annotations/instances_{train,val}2017.json "$PAP_RUN/coco/annotations/"
cd "$PAP_RUN"
```

**用作者参数直接训练。** 四卡每卡 16 张，全局 batch 64，学习率 0.024，训练 100 轮，每轮验证。训练配置保存在 `runs/author/final_policy.yaml`，权重保存在 `runs/author/final_policy_retrain/checkpoints/`。

```bash
PAP_OPTS=(runtime.platform "$PLATFORM" dataset.train.batch_sampler.kwargs.batch_size 16
  dataset.test.dataset.kwargs.include_unannotated True dataset.dataloader.kwargs.num_workers 3
  runtime.dnn.allow_tf32 False runtime.dnn.conv_allow_tf32 False)
if [[ $PLATFORM == cambricon_mlu ]]; then
  PAP_OPTS+=(runtime.channels_last True runtime.ddp.bucket_cap_mb 16
    runtime.ddp.gradient_as_bucket_view True dataset.dataloader.kwargs.prefetch_factor 6
    dataset.dataloader.kwargs.freeze_worker_gc True
    hooks.pap_overlap-type pap_overlap hooks.pap_overlap-kwargs.freeze_gc True)
fi
python -m up train --config "$PAP_CFG" --ng 4 --opts "${PAP_OPTS[@]}" \
  search.kwargs.policy author search.kwargs.work_dir runs/author
```

**用 PPO 搜索策略。** 也可以跳过作者参数训练，先从 train2017 [划分搜索子集](docs/FASTER_RCNN.md#划分搜索子集)。下例只运行一轮、两个候选，导出 `runs/search/final_policy.json` 和 `final_policy.yaml` 后退出。完整搜索、断点恢复和复训见 [PAP 指南](docs/FASTER_RCNN.md#用同一个训练入口搜索-pap-策略)。

```bash
python -m up train --config "$PAP_CFG" --ng 2 --opts runtime.platform "$PLATFORM" \
  search.kwargs.work_dir runs/search search.kwargs.rounds 1 \
  search.kwargs.samples 2 search.kwargs.retrain False
```

## 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

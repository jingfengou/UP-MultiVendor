# Faster R-CNN R50-FPN 训练与推理

[基础配置](../configs/det/faster_rcnn/faster_rcnn_r50_fpn.yaml) 参考原版 UP 的 [R50-FPN 1× 配置](https://github.com/ModelTC/United-Perception/blob/52aaeb9ed27a490820696d7754d19f98cd6ecd11/configs/det/faster_rcnn/faster_rcnn_r50_fpn_1x.yaml)。默认训练 12 轮，每卡 2 张，使用多尺度输入。第 8、11 轮结束时降低学习率。验证按单张输入，最长边 1333，输出最多 100 个检测框。

## 运行基础模型

在安装了对应平台 UP 原生扩展的环境中运行。下例使用 NVIDIA 单卡。将 ImageNet 预训练权重的路径写入 `RESNET50_PRETRAINED`，将 COCO 2017 放在当前目录的 `coco/{annotations,train2017,val2017}`。选择新的运行目录，避免覆盖历史 checkpoint。源码环境可以直接指定仓库 YAML 的绝对路径。安装 wheel 后也可以这样查找配置。

```bash
export RESNET50_PRETRAINED=/path/to/resnet50-0676ba61.pth
CFG=$(python -c 'from up.commands.quickstart import CONFIG_ROOT; print(CONFIG_ROOT / "det/faster_rcnn/faster_rcnn_r50_fpn.yaml")')

python -m up train --config "$CFG" --ng 1
python -m up inference --config "$CFG" \
  --ckpt outputs/faster_rcnn_r50_fpn/checkpoints/ckpt_e12.pth \
  -i "$PWD/coco/val2017" --batch-size 1 --output predictions.jsonl
```

共用 YAML 在加载时会解析 `RESNET50_PRETRAINED`，所以独立推理也要保留该环境变量。推理严格加载 `--ckpt` 指定的整网参数。JSONL 每张图片一行，`bbox` 为原图上的 `[x, y, width, height]`，`class_id` 是从 1 开始的连续前景类别编号。若要与 COCO 标注对照，需映射到 COCO 类别 ID。跨设备对比请固定 batch 和图片顺序。混合尺寸的批次按最大高宽补齐，可能影响边缘特征和预测排名。

## 组件与算子

`ModelHelper` 按 YAML 顺序组装 `resnet50 → FPN → NaiveRPN → rpn_post → BboxFC_Pre → BboxFC → bbox_post`。训练由 `BaseRunner` 管理，输出 RPN 和 RoI 各自的分类、定位损失。推理复用同一套检测头和预测器。

- [检测头](../up/tasks/det/plugins/faster_rcnn/heads.py) 通过 UP 的 `build_generic_roipool` 和 `RoIAlignPool` 调用平台 RoIAlign。
- [监督器](../up/tasks/det/plugins/faster_rcnn/supervisors.py) 复用 UP 的匹配器、采样器和框编码。匹配时由 `bbox_iou_overlaps` 分派 IoU 算子。
- [两阶段处理](../up/tasks/det/plugins/faster_rcnn/postprocess.py) 使用 UP 的 RPN 预测器和注册的 `faster` 框预测器。两个阶段默认通过 `up.extensions.nms` 做抑制。

### 一张图片如何变成检测框

1. [训练入口](../up/commands/train.py) 读取配置。[BaseRunner](../up/runner/base_runner.py) 负责加载数据、前向计算、反向传播和更新参数。[ModelHelper](../up/models/model_helper.py) 按 `net` 里的名称和类型构建网络，模块之间用字典传递张量。
2. ResNet-50 提取图像特征，FPN 生成 5 层特征图。`NaiveRPN` 在每个位置放 3 种形状的锚框，预测前景分数和 4 个坐标偏移量。RPN 只判断有没有物体。训练时 `RPNPost` 计算前景分类和框回归损失，同时解码、裁剪并通过 NMS 筛出候选框。
3. `BboxFCPre` 按框大小分配特征层，用 RoIAlign 为每个候选框取出 `256 × 7 × 7` 特征，并记录恢复原顺序的索引。`BboxFC` 再预测具体类别和坐标修正量。`BboxPost` 在训练时计算第二阶段的两项损失，推理时按类别抑制重复框，输出每图得分最高的至多 100 个结果。

### 沐曦 C500

在匹配 MACA 的 PyTorch 环境中编译，训练时指定 `--opts runtime.platform metax_cuda`。

```bash
UP_BUILD_PLATFORM=metax_cuda python -m pip install --no-build-isolation --no-deps .
python -c 'import torch; from up.platform.metax_cuda import _C; print(_C.naive_nms.grouped_mask)'
```

[RoIAlign 反向](../up/extensions/csrc/roi_align/roi_align_kernel.cu) 在匹配上述尺寸、FP32 和自适应采样时按通道连续的布局累加梯度。[分组 NMS](../up/extensions/csrc/nms/nms_kernel.cu) 复用 UP 的 IoU 计算，在设备上生成抑制掩码并筛选保留框。

### 寒武纪 MLU590

在项目根目录、已安装 torch_mlu 和 CNNL 开发包的训练镜像中编译原生扩展。需要批量目标编码和 RPN 扩展时还须安装 MLU-OPS 开发包。SDK 安装在其他位置时先设置 `NEUWARE_HOME`。

```bash
UP_BUILD_PLATFORM=cambricon_mlu python -m pip install --no-build-isolation --no-deps .
python -c 'import torch, torch_mlu; from up.platform.cambricon_mlu import _batch, _sampling, _rpn'
```

在 YAML 中选择 `runtime.platform: cambricon_mlu`，或在训练命令后加 `--opts runtime.platform cambricon_mlu`。单类 RPN 合并各层解码，按特征层和图片分组。最终检测框按类别分组。两处都使用 [CNNL 批量 NMS](../up/platform/cambricon_mlu/batch.cpp)，保留 UP 的框坐标和排序。没有编译批量扩展时沿用逐组 NMS。

在 PyTorch 2.11.0 和 torch_mlu 1.33.1 下，[采样扩展](../up/platform/cambricon_mlu/sampling.cpp) 从各进程已设种子的 CPU 生成器取随机数，只把需要的索引传到设备。[RPN 扩展](../up/platform/cambricon_mlu/rpn.cpp) 提供锚框 IoU、候选框生成和回归目标编码。四卡训练可追加 `runtime.ddp.bucket_cap_mb 6 runtime.ddp.gradient_as_bucket_view True` 来设置 DDP 梯度桶和梯度视图。

### 算子选择条件

两平台的分组 NMS 使用 FP32。普通模型单图推理和 PAP 按图推理时，默认先处理 2,048 个高分候选，保留框不足时扩大到 4,096 个。如果并列分数可能改变前 100 个结果，或超过阈值的有效框仍不足，则对该图执行完整后处理。

PAP 采用连续坐标，宽度为 `x2 - x1`。普通模型的宽度为 `x2 - x1 + 1`。分组 NMS 和寒武纪的批量 RPN 按坐标约定切换。寒武纪专用锚框 IoU 只支持包含右下端点的坐标，因此 PAP 保留 UP 的通用锚框匹配。训练时，沐曦和寒武纪分别提供 [CUDA](../up/platform/metax_cuda/pap_rank.cu) 和 [BANG C](../up/platform/cambricon_mlu/pap_rank.mlu) 排名曲线算子。

## 划分搜索子集

使用 [Quickstart](../README.md#pap-训练与搜索) 中的独立目录。已有划分时，将两份标注放在当前目录的 `coco/annotations/` 下，文件名见下方代码。作者参数训练无需这一步。

下面的示例仅用于检查搜索流程。它从有标注的 train2017 图像中固定抽取 64 张训练、32 张验证，两个集合互斥。正式搜索请换用实验约定的划分，保留 val2017 用于正式复训的验证。

```bash
python - <<'PY'
import json
import random
from pathlib import Path

root = Path("coco/annotations")
data = json.loads((root / "instances_train2017.json").read_bytes())
ids = sorted({a["image_id"] for a in data["annotations"] if not a.get("iscrowd")})
sample = random.Random(0).sample(ids, 96)
for name, subset in [("train", sample[:64]), ("val", sample[64:])]:
    keep = set(subset)
    part = dict(data)
    part["images"] = [i for i in data["images"] if i["id"] in keep]
    part["annotations"] = [a for a in data["annotations"] if a["image_id"] in keep]
    with (root / f"search_{name}2017.json").open("x", encoding="utf-8") as f:
        json.dump(part, f)
PY
```

回到 [Quickstart](../README.md#pap-训练与搜索) 运行两候选示例。每次独立实验请使用新目录。

## 用同一个训练入口搜索 PAP 策略

[PAP 配置](../configs/det/pap/pap_ppo.yaml) 通过 `!include` 复用 Faster R-CNN。沿用上面的 `RESNET50_PRETRAINED`。搜索前从 COCO train2017 划分互不重叠的训练集和验证集。默认标注是 `coco/annotations/search_train2017.json` 和 `coco/annotations/search_val2017.json`，两者读取 `coco/train2017`。正式复训使用完整训练集和 val2017。

```bash
PAP_CFG=$(python -c 'from up.commands.quickstart import CONFIG_ROOT; print(CONFIG_ROOT / "det/pap/pap_ppo.yaml")')
python -m up train --config "$PAP_CFG" --ng 8
```

一个主进程在初始化分布式训练前调度搜索。默认 40 轮，每轮 8 个候选，每个候选训练 1 个 epoch，验证 bbox AP 作为 PPO 奖励。搜索完成后导出 `runs/pap/final_policy.yaml`，自动用 8 卡复训 100 个 epoch。候选和复训都使用 `BaseRunner`。每卡 8 张图，学习率按各阶段实际总批量计算。

在单机上执行一次命令。`--ng` 表示可用总卡数，`workers` 限制同时运行的候选数，`gpus_per_candidate` 指定每个候选占用的卡数。按平台的可见卡顺序分配互不重叠的组，卡数不足时分批运行。用 `--opts runtime.platform cambricon_mlu` 等常规覆盖项设置基础模型，搜索选项使用 `search.kwargs.*`。

```bash
# 两卡小规模搜索，仅导出配置
python -m up train --config "$PAP_CFG" --ng 2 --opts \
  search.kwargs.work_dir runs/pap_small search.kwargs.rounds 1 \
  search.kwargs.samples 2 search.kwargs.retrain False

# 在相同的两卡规模下单独启动复训
python -m up train --config runs/pap_small/final_policy.yaml --ng 2

# 跳过搜索，用作者策略直接训练。也可以把 author 换成策略 JSON 路径
python -m up train --config "$PAP_CFG" --ng 1 --opts \
  search.kwargs.policy author search.kwargs.work_dir runs/pap_author
```

### 四卡复训作者策略

沐曦和寒武纪的完整四卡命令及各平台性能选项见 [Quickstart](../README.md#pap-训练与搜索)。下面的命令直接加载[作者参数](../configs/det/pap/author_parameters.json)，可使用正式训练集和验证集，无需准备搜索子集。每卡 16 张，总批量 64，初始目标学习率 0.024，训练 100 轮。沐曦环境将平台名换为 `metax_cuda`，使用独立的输出目录。

```bash
python -m up train --config "$PAP_CFG" --ng 4 --opts \
  runtime.platform cambricon_mlu search.kwargs.policy author \
  dataset.train.batch_sampler.kwargs.batch_size 16 \
  search.kwargs.work_dir runs/pap_author_4gpu \
  dataset.test.dataset.kwargs.include_unannotated True
```

### 搜索配置与输出

| 配置项 | 生效范围 |
| --- | --- |
| `base` 和 `override@` | 复用基础模型，定义两个阶段共用的 PAP 训练设置 |
| `search.kwargs.candidate` | 只覆盖候选的 UP 配置。可在此修改数据路径、每卡批量、学习率里程碑和评分阈值 |
| `search.kwargs.metric` | 从 `auto_save_metric` 保存的最后一次验证结果中取奖励，默认为 `bbox.AP` |
| `search.kwargs.outputs` | 设置轮次、候选、复训目录和搜索产物名。目录模板分别用 `{round:03d}`、`{candidate:02d}` 区分轮次和候选 |
| `saver.save_dir` 和 `saver.results_dir` | 每个候选和复训各自工作目录内的权重、结果子目录 |
| `search.kwargs.epochs` 和 `trainer.max_epoch` | 每个候选和正式复训各自的训练轮数 |
| `dataset.train.batch_sampler.kwargs.batch_size` | 正式复训每卡批量。候选的每卡批量由 `search.kwargs.candidate` 设置 |
| `trainer.optimizer.kwargs.lr` | 默认留空，按 `reference_lr × 实际总批量 / reference_batch_size` 计算。显式设置时使用给定学习率 |
| `search.kwargs.policy` | 留空运行 PPO，设为 `author` 或导出的 JSON 路径可跳过搜索 |

UP 先展开 `!include`，再应用 `override@` 和命令行 `--opts`。候选阶段在此基础上应用 `candidate`，正式复训直接使用基础配置。旧命令里的 `search.kwargs.final_epochs` 和 `search.kwargs.final_batch_size_per_gpu` 仍可单独覆盖复训设置。

[候选调度](../up/search/trials.py) 为每个候选分配独立的设备组和输出目录，调用已注册的 `train` 入口。数据加载、训练、评估和存档都由 UP 执行。通过命令行改验证标注时，同时覆盖 `search.kwargs.candidate.dataset.test.dataset.kwargs.meta_file` 和 `search.kwargs.candidate.dataset.test.dataset.kwargs.evaluator.kwargs.gt_file`。

候选的 `auto_save_metric` 钩子和 PPO 从同一项配置取得指标文件路径。下面的命令将第一个候选的验证结果写入 `runs/pap/round-000/candidate-00/eval/ap.json`，并将搜索状态写入 `runs/pap/state/ppo.pt`。

```bash
python -m up train --config configs/det/pap/pap_ppo.yaml --ng 8 --opts \
  search.kwargs.candidate.hooks.auto_save_metric-kwargs.metric_json eval/ap.json \
  search.kwargs.outputs.checkpoint state/ppo.pt
```

恢复搜索时保留原配置和覆盖项，给 `search.kwargs.resume` 传入实际的搜索状态路径，默认是 `runs/pap/search_state.pt`。中断轮次会复用已完成且设置匹配的候选。每次独立实验使用新的 `work_dir`。默认配置下，`final_policy.json` 保存最后一次 PPO 更新后的策略中心，`best_reward_sample.json` 保存验证 AP 最高的候选。推理请给 `--config` 传入复训时的 `final_policy.yaml`，并加载对应的检测器权重。

### PAP 和 PPO 分别改变什么

[配置的 `override@` 部分](../configs/det/pap/pap_ppo.yaml) 按模块名设置数据增强、采样、坐标规则、检测头和训练计划。UP 通过 [检测插件注册表](../up/tasks/det/plugins/__init__.py) 构建 `pap_rpn_post` 和 `pap_bbox_post`。[PAP 插件](../up/tasks/det/plugins/pap/search.py) 将策略中的曲线和回归权重分别写入两阶段的损失配置。普通模型的第二阶段用 81 通道 softmax，背景占一个通道。PAP 采用 80 通道 sigmoid，保留全部参与第二阶段训练的候选框。

[PAPRPNPost 和 PAPBboxPost](../up/tasks/det/plugins/pap/postprocess.py) 继承两个阶段的处理模块。训练时用匹配的真值框计算定位质量 `(GIoU + 1) / 2`，将质量、分数和标签送入[参数化 AP 损失](../up/tasks/det/models/losses/parameterized_ap.py)。例如，一个负样本得分超过正样本时，它会影响该正样本的排名代价。每阶段 5 条曲线调节分数差和框质量的影响，另有 1 个系数缩放回归分支的梯度。推理只用已训练的检测器，跳过损失计算。

[搜索构建器](../up/search/builder.py) 通过注册表选择 PAP 插件。[通用 PPO](../up/search/ppo.py) 采样候选向量，[参数编码器](../up/tasks/det/plugins/pap/codec.py) 将其转换为曲线和系数。每条曲线固定首尾两点，4 个内部点各有两个坐标，所以总维数为 `2 × (5 × 4 × 2 + 1) = 82`。候选训练更新检测器权重，PPO 用各候选的验证 AP 更新采样分布。指定 `policy author` 时直接导出复训配置，跳过采样和 PPO 更新。

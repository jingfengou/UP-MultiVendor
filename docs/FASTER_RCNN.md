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
- [两阶段处理](../up/tasks/det/plugins/faster_rcnn/postprocess.py) 使用 UP 的 RPN 预测器和注册的 `faster` 框预测器。两个阶段都通过 `up.extensions.nms` 做抑制。

## 按需启用 PAP

[UP 命令](../up/commands/pap.py) 将策略搜索与配置导出分开。只有生成的 PAP 配方才通过 `ModelHelper` 加载 [PAP 处理组件](../up/tasks/det/plugins/pap/postprocess.py)。训练时 RPN、RoI 各计算一个联合损失，回归梯度系数只作用于这一阶段的框分支。PAP 采用连续坐标和 80 通道 sigmoid 分类，基础模型采用 81 通道 softmax。每个 checkpoint 配套使用训练时的 YAML。

```bash
# 使用随包提供的作者参数生成正式训练配置。单卡每批 8 张。
python -m up pap apply --config "$CFG" --policy author \
  --global-batch-size 8 --output-config runs/author.yaml
python -m up train --config runs/author.yaml --ng 1
```

[搜索模块](../up/tasks/det/plugins/pap/search/engine.py) 对每个候选调用一次 `up train`，收齐验证 AP 后执行 PPO 更新。每个候选默认训练 1 轮。请提前准备 `coco/annotations/search_train2017.json` 和 `search_val2017.json`，两者均从 train2017 划分。下例指定单卡串行搜索。默认正式搜索为 40 轮，每轮 8 个候选。

```bash
python -m up pap search --config "$CFG" --work-dir runs/search \
  --workers 1 --gpus-per-candidate 1 --final-global-batch-size 8
python -m up train --config runs/search/final_policy.yaml --ng 1
```

`final_policy.yaml` 采用最后一次更新后的策略中心，默认正式复训 100 轮。`best_reward_sample.json` 单独保存最高奖励样本。恢复搜索时，在原命令后追加 `--resume runs/search/search_state.pt`。正式配置默认每卡 8 张，`--global-batch-size` 和 `--final-global-batch-size` 用于计算学习率，需与复训时每卡 batch 乘以总卡数一致。

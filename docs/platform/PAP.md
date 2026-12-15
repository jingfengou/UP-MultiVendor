# Parameterized AP Loss 在 UP 中的接入位置

**PAP Loss 参与每个训练批次的反向传播。PPO 在训练循环之外，按候选模型的验证 AP 更新损失参数的采样分布。** 固定参数复训只需要前者。两个 UP 配置都使用原有的 [BaseRunner](../../up/runner/base_runner.py)，没有新增 Runner。

## 代码目录

![UP 框架与 PAP 源码目录](images/pap-directory.svg)

| 入口 | 训练后处理的实际位置 | 搜索入口 |
| --- | --- | --- |
| [RetinaNet-R50](../../configs/det/retina/retinanet_r50_pap.yaml) | [RetinaHead.forward](../../up/tasks/det/plugins/retina_pap/__init__.py) 调用作者检测头的 `forward_train`，在头内完成锚框匹配与 `paploss` 计算。[reference.py](../../up/tasks/det/plugins/retina_pap/reference.py) 负责加载作者代码。 | [tools/search_pap.py](../../tools/search_pap.py) |
| [Deformable DETR-R50](../../configs/det/detr/deformable_detr_r50.yaml) | [deformable_detr_r50](../../up/tasks/det/plugins/detr/models/deformable.py) 是一个注册节点，内部组装[检测器组件](../../up/tasks/det/plugins/detr/deformable)。[PAPCriterion](../../up/tasks/det/plugins/detr/models/pap.py) 做匈牙利匹配并调用独立注册的 `parameterized_ap` 损失。 | [tools/search_pap.py](../../tools/search_pap.py) |
| [Faster R-CNN-R50](../../tools/pap_faster/live.py) | **独立复现，未接入 BaseRunner**。使用作者的 MMDetection，RPN 和 RoI 检测头各配置一套 PAP 参数，共 82 维。 | [queue_ppo.py](../../tools/pap_faster/queue_ppo.py) 调作者的搜索实现 |

## 训练与搜索

![BaseRunner 训练与 PPO 搜索流程](images/pap-training.svg)

**UP 的 PostProcess 包含训练职责。** 例如 [YOLOX 配置](../../configs/det/yolox/yolox_small.yaml) 在 Head 后单独声明了 [yolox_post](../../up/tasks/det/plugins/yolox/models/postprocess/yolox_postprocess.py)。训练时走 `supervisor.get_targets` 和 `get_loss`，预测时才走 `predictor.predict`。[ModelHelper](../../up/models/model_helper.py) 可以按顺序组装网络节点和后处理节点。这里用 YOLOX 解释 UP 的设计，不表示它已接入 PAP。

本次 PAP 对应训练后处理里的损失计算，但没有新增 `MODULE_PROCESS_REGISTRY` 下的 `pap_post`。可独立复用的是 [SEARCH_POLICY_REGISTRY](../../up/utils/general/registry_factory.py) 中的 [truncated_ppo2](../../up/utils/model/ppo_search.py)。换任务时可以复用 `sample()` 和 `update()`，需要改的是候选参数解码、训练入口和返回标量奖励的评估逻辑。

完整 UP 搜索默认 40 轮，每轮 8 个候选。每组 41 维参数决定 5 条曲线的内部控制点和回归梯度权重。每个候选单独启动一次 1 epoch 训练，从 `train2017` 留出 5,000 张图计算奖励。搜索不用 `val2017`。`best.json` 是已试候选中 AP 最高的一组，`policy.json` 是更新后策略均值对应的参数。

## 运行入口

在 Linux 的 UP 环境下，从仓库根目录运行。`COCO_ROOT` 包含 `annotations`、`train2017` 和 `val2017`。RetinaNet 和 Faster R-CNN 还需 [作者仓库](https://github.com/fundamentalvision/Parameterized-AP-Loss/tree/e0ab2ff12d1e15809b1f9334e8025cac2d0651a2)、MMCV 1.7.2、与平台匹配的 PyTorch / TorchVision、pycocotools，以及 `$TORCH_HOME/hub/checkpoints/resnet50-0676ba61.pth`。以下目录均为示例，各实验使用独立输出目录。

```bash
export COCO_ROOT=/data/coco
export TORCH_HOME=/data/torch
export PAP_SOURCE=/src/Parameterized-AP-Loss
```

### UP 路径

```bash
# RetinaNet：使用 TorchVision NMS，正式复训为 4 卡，每卡 8 张，累积 2 次，100 epoch
export PAP_TV_NMS=1
python -m tools.search_pap --model retinanet --ng 4 --output outputs/search-retina
python -m up train --config configs/det/retina/retinanet_r50_pap.yaml --ng 4 --launch pytorch

# Deformable DETR：搜索时单尺度，正式复训为 4 尺度、8 卡，每卡 4 张，50 epoch
python -m tools.search_pap --model detr --ng 8 --output outputs/search-detr
python -m up train --config configs/det/detr/deformable_detr_r50.yaml --ng 8 --launch pytorch
```

搜索和复训可分别执行。给搜索命令加 `--pilot` 可缩小为 2 轮、每轮 2 组、1,024 张训练图和 512 张奖励图，需另设输出目录。正式复训**不会自动读搜索结果**：RetinaNet 默认读取作者公开配置；Deformable DETR 的默认曲线来自论文补充图的数字化近似，并非作者精确数值。后者可把 `net[0].kwargs.loss` 设为 `null` 运行 Focal + L1 + GIoU 基线。

### Faster R-CNN 独立路径

```bash
export PAP_SHARE=/data/runs/pap-faster-a100
mkdir -p "$PAP_SHARE"
# stage.py 创建新目录，不能指向已有训练目录
python tools/pap_faster/stage.py A100 /data/work/pap-faster-a100
cd /data/work/pap-faster-a100
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python compat.py

# 以下命令按角色选择，每组 4 卡，每卡 16 张
python -m torch.distributed.run --standalone --nproc_per_node=4 live.py fixed leader
python -m torch.distributed.run --standalone --nproc_per_node=4 live.py search leader
```

[stage.py](../../tools/pap_faster/stage.py) 支持 `A100`、`C500`、`MLU590` 和 `910B`。把示例的 `A100` 换成目标卡型，使用独立工作目录及对应厂商运行环境。打包只复制目标平台所需代码到 `pap_ops/`，不修改作者仓库或已有运行副本。

| 平台 | Faster R-CNN 训练与搜索 |
| --- | --- |
| [昇腾 910B](../../up/platform/ascend_npu/pap_faster.py) | 使用[索引插值](../../up/platform/ascend_npu/pap.py)和 NPU RoIAlign。固定参数复训开启[锚框缓存和向量化 IoU 匹配](../../up/platform/ascend_npu/detection.py)，验证和搜索默认使用原匹配。RPN 默认按 FPN 层分组在 CPU 上做 NMS。 |
| [沐曦 C500](../../up/platform/metax_cuda/pap.py) | 与昇腾共用[分段索引插值](../../up/platform/pap_index.py)。优化器更新后，预留显存达到 28 GiB 或轮次结束时释放空闲缓存。该操作不解决主机锁页内存不足。 |
| [寒武纪 MLU590](../../up/platform/cambricon_mlu/pap.py) | 有数据加载进程时使用 `spawn`，训练时保留工作进程，验证结束后释放。两组四卡通过同一个 PPO 队列并行评估候选，只由 `leader` 更新策略。 |

910B 单项对照：`UP_ASCEND_PAP_LINEAR=index` 或 `where`，`PAP_910B_DETECTION=base`、`cache`、`match` 或 `both`。`PAP_910B_NMS=hybrid` 仅训练时用设备分块 NMS，验证仍按层分组。没有改变通用 UP NMS 的默认设置。

C500 单组四卡搜索可在打包目录中改用 `python -m pap_ops.metax_cuda.pap_search` **替代** `live.py search leader`。每个候选重启一次进程组。所有进程正常退出且日志未报告传输错误后，才向队列发布奖励。队列目录须支持文件锁和硬链接。发生错误时先检查 MACA 日志和容器 `memlock` 限额，修复后使用同一队列重新运行。不要同时启动两个 leader。

固定复训使用作者公开参数，断点读取 `$PAP_SHARE/fixed/latest.pth`。搜索结果在 `$PAP_SHARE/search/round-*/`。并行搜索时保持一个 `leader`，第二组四卡在另一实例准备相同代码和数据，共用支持排他创建文件的 `PAP_SHARE`，运行 `python -m torch.distributed.run --standalone --nproc_per_node=4 live.py search worker2`。不要让不同实验共用同一队列。

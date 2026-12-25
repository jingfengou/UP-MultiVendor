# 框架架构与接口

## UP 如何组织任务

UP 用 YAML 描述任务。`dataset` 选择数据集、变换和采样方式，`net` 按顺序列出模型组件，`trainer` 配置优化器和学习率。组件按注册名构建。UP 将视觉模型拆成特征提取和任务分支，两者通过字典交换数据。例如骨干和特征融合网络输出 `features` 和 `strides`，检测头读取这些字段并写入自己的输出。[UP 配置与注册器](https://github.com/ModelTC/United-Perception/blob/52aaeb9ed27a490820696d7754d19f98cd6ecd11/docs/source/Chinese/tutorials/guide/configs.rst) · [UP 模型组件](https://github.com/ModelTC/United-Perception/blob/52aaeb9ed27a490820696d7754d19f98cd6ecd11/docs/source/Chinese/tutorials/guide/model_flow.rst)

训练时，`BaseRunner` 构建数据加载器、模型和优化器，按批次更新权重。训练内验证使用验证集和当前权重计算指标。单独使用 checkpoint 时，`up inference` 读取图片并可逐图写出预测，`up eval` 读取预测和标注计算指标。[训练入口](../up/commands/train.py) · [推理入口](../up/commands/inference.py) · [评分入口](../up/commands/eval.py)

![UP 任务框架、多平台适配与外围验证](platform/images/up-framework-overview.webp)

## 国产芯片适配改在哪里

训练和推理命令在构建模型前读取 `runtime.platform`。例如，NVIDIA 和沐曦上的张量设备类型都叫 `cuda`，但 `nvidia` 与 `metax_cuda` 各自选择对应的算子实现。同一份任务配方因此可以复用数据、模型和评测组件。[平台选择](../up/runtime/backend.py) · [算子注册](../up/platform/native.py)

| 改动位置 | UP 从这里调用什么 | 平台提供什么 |
| --- | --- | --- |
| 进程与设备 | 启动时用 `set_device(local_rank)` 绑卡，多卡进程组读取 `dist_backend`。训练循环通过 `runtime.amp` 使用混合精度。 | 厂商 PyTorch 的设备、AMP 接口和通信后端。新平台用 `register_backend(...)` 注册。 |
| 模型中的专用算子 | 例如 YOLOX 在 GPU 上分配训练目标时调用 `overlap` 计算框重叠，使用 `+1` 闭区间坐标。检测后处理通过 `nms(boxes, scores, threshold)` 筛框，使用连续坐标。 | 平台通过 `register_native_ops(...)` 绑定原生算子。连续坐标 NMS 有单独的分派入口。普通卷积、张量运算和自动求导由当前环境的 PyTorch 执行。 |

例如沐曦 C500 的 `overlap` 调用用 cuBridge 编译的 UP 扩展，昇腾和寒武纪的同名接口绑定共享 PyTorch 实现。扩展新平台时，设备 API 的差异写在运行时，特定算子的实现写在平台目录。[C500 算子](../up/platform/metax_cuda/native_ops.py) · [NMS 分派](../up/platform/ops.py) · [新平台接入指南](platform/ADDING_VENDOR.md)

## 实验验证

`up-model-verify` 通过 Git 子模块固定 UP 版本，调用训练、推理与评分接口，复核模型精度并记录训练用时。[实验配置与结果](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md)

## 分层接口

![UP-MultiVendor 分层架构与接口：配置与注册、数据、模型、训练与验证、单图推理、独立评分及厂商平台适配](platform/images/up-framework-api.webp)

## 训练框架

| 层级 | 接口 | 输入、输出与扩展位置 |
| --- | --- | --- |
| 配置 | `load_yaml(path, cfg_type="up")`、`merge_opts_into_cfg(opts, cfg)` | YAML 解析为配置字典。启动参数 `--opts` 覆盖指定配置项。数据目录、每卡 batch 和训练轮数属于任务配方。[配置加载](../up/utils/general/yaml_loader.py) |
| 训练准备 | [`python -m up prepare`](../up/commands/prepare.py) | 默认检查或下载模型所需的数据。指定 `--init-weights` 时，在 CPU 上按训练配置构建模型，保存初始参数和缓冲区。[跨平台复用初始权重](platform/DATA.md#跨平台复用初始权重) |
| 注册与构建 | `Registry.register(name)`、`Registry.build(cfg)` | 以 `type` 查找实现，以 `kwargs` 构造实例。新增网络、数据集或指标时，在对应注册表注册，由 YAML 选择。[注册表](../up/utils/general/registry.py) |
| 数据 | `builder.build_dataloader()`、`loader.get_epoch_size()` | 返回可迭代的 loader，每次产生一个批次字典。普通 UP 图像模型读取 `image`，YOLO26 读取 `img`，DETR 读取 `samples` 和 `targets`。数据增强、采样和批次组装由配方选择。[DETR 数据适配](../up/tasks/det/plugins/detr/data/data_builder.py) |
| 模型 | `ModelHelper.forward(batch)` | 按配置顺序调用子模块，把各模块输出合入批次字典。训练读取损失项，预测读取任务输出。例如 DETR 的 `official_predictions` 是按原图尺寸解码的框、分数与类别。[模型组合](../up/models/model_helper.py) |
| 训练调度 | `BaseRunner(config, work_dir="./", training=True)`、`train()`、`evaluate()` | 构建模型、数据和优化器，控制梯度更新、EMA、验证和保存。`evaluate()` 在主进程返回指标，指标的比较键用于选择最佳权重。[Runner](../up/runner/base_runner.py) |
| 设备与通信 | `setup_runtime(config, *, purpose="training")`、`get_runtime()`、`set_device(local_rank)` | 命令入口合并配置并选择平台。单卡复用入口创建的运行时，多卡子进程各自初始化并绑定本地卡。Runner 和推理器通过 `get_runtime()` 读取当前进程的设备、AMP 和通信后端。[运行时](../up/runtime/backend.py) |
| 专用算子 | `register_native_ops(platform, factory, *, extension_loader=None)`、`runtime.native_ops` | 插件登记算子工厂及可选的扩展加载器。`runtime.native_ops` 返回初始化好的算子实例。`overlap(b1, b2, mode="IoU")` 计算框重叠，`nms(boxes, scores, threshold)` 处理连续坐标。[算子接口](../up/platform/native.py) · [平台注册与调用链](platform/ADDING_VENDOR.md#1-注册平台) |

## 图像推理

`python -m up inference` 调用 `load_yaml(..., for_inference=True)`。任务 YAML 可用 `inference` 段复用模型和验证预处理，推理时只展开这一段引用的环境变量。其他配方可继续使用原有的整份配置。

取得 [DETR-R50 权重和示例图片](../README.md#推理) 后，可直接运行单图推理。

```bash
python -m up inference --model detr-r50 --ckpt detr-r50-e632da11.pth \
  --img_path 000000039769.jpg --output predictions.jsonl
```

CLI 的 `--output` 每张图写一条 JSON 记录，`--vis_dir` 指定可视化目录。[Python 推理接口](../up/apis/inference.py) 提供 `predict_image(path)` 和 `predict_batch(paths)`，每批执行一次模型前向。检测返回逐图的 `dt_bboxes`（原图 xyxy、分数、类别），分类返回模型输出字典。

## 训练内验证

`BaseRunner.predict_batches(consume)` 在各进程遍历本地验证数据，每个批次调用一次 `consume(output)`。它使用当前验证权重（含已启用的 EMA），关闭梯度，退出时恢复各子模块原有的训练状态。回调可以读取或保存输出。跨进程汇总由调用者负责。

`evaluate()` 复用这条前向路径。ResNet50、YOLOX-S 等常规数据集经 `dataset.dump(output)` 产生记录，再由 `dataset.evaluate(res_file, res)` 调用注册的评测器。DETR 和 YOLO26 的官方验证器需要逐批更新状态，其数据适配器实现以下接口。

| 调用 | 职责 |
| --- | --- |
| `begin_evaluation(model, device, amp, output_dir)` | 初始化本轮验证器。YOLO26 选择验证 dtype，DETR 绑定本次验证模型的 criterion。 |
| `update_metrics(output)` | DETR 使用目标标注计算验证损失并将预测按 `image_id` 交给 COCO 评测器。YOLO26 更新官方验证损失与检测或分类统计。 |
| `finish_evaluation()` | 各 rank 参加集合通信，汇总本地统计。 |
| `restore_evaluation_dtype()` | 修改过模型精度的适配器在此恢复 dtype。该清理也在批次失败时执行。 |
| `evaluate(res_file, results=None)` | 主进程产生 `Metric`。DETR 的比较键是 `bbox.AP`，YOLO26 使用官方 `fitness`。[DETR 实现](../up/tasks/det/plugins/detr/data/data_builder.py) · [YOLO26 实现](../up/tasks/det/plugins/yolo26/data/data_builder.py) |

## 离线评分

`inference --output` 的 JSONL 每张图一行。目录输入保留相对路径 `file_name`，没有检测框的图片也写一行。评分按文件名与标注配对，检查重复和遗漏。

`python -m up eval --help` 列出已加载的离线评测器。接入新数据集时，可复用格式和指标匹配的评测器。自定义指标在 `EVALUATOR_REGISTRY` 注册类，并实现静态方法 `score_predictions(predictions, annotations)`，返回指标字典。新任务如有不同的预测字段，在对应的推理器中实现 `prediction_records(filenames, output)`。

| 评分 API | 预测字段 | 标注与指标 |
| --- | --- | --- |
| `score_coco(predictions, annotations)` | `detections` 含原图像素 `bbox=[x,y,w,h]`、`score`、`class_id`。`class_id_space` 标明 COCO 类别 ID 或 UP 从 1 开始的前景索引。 | COCO instances JSON，返回 `bbox.AP` 等指标（0–1）。 |
| `score_imagenet(predictions, annotations)` | `topk_idx` 是按分数降序排列的五个类别索引。 | `val.txt` 每行包含相对路径和类别索引，返回 `top1`、`top5`（百分比）。 |

例如，用 [DETR-R50 官方权重](../README.md#推理)对完整的 COCO 验证集推理，再在 CPU 上[计算指标](../up/apis/evaluation.py)。将 `COCO_ROOT` 指向包含 `val2017` 和 `annotations` 的目录。

```bash
export COCO_ROOT=/path/to/coco
python -m up inference --model detr-r50 --ckpt detr-r50-e632da11.pth \
  --img_path "$COCO_ROOT/val2017" --batch-size 8 --output predictions-val.jsonl
python -m up eval coco --predictions predictions-val.jsonl \
  --annotations "$COCO_ROOT/annotations/instances_val2017.json"
```

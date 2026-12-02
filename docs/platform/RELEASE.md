# 五项正式模型的独立推理

训练使用 UP `BaseRunner`，由 YAML 选择厂商与组件。发布者核对归档 checkpoint 的 SHA-256，严格装载评测实际使用的普通或 EMA 权重，并对照原模型。应用只需要可信模型包、图片与匹配的推理环境，不读训练 YAML、数据集或初始化权重。不要加载来源不明的 TorchScript。

交付目录自带 `predict_image.py` 和样图。将下表任一文件名代入 `python predict_image.py 模型文件 000000000139.jpg` 即可在 CPU 上输出 JSON。在源码仓运行时，脚本路径是 `tools/predict_image.py`。`--stdio` 可在同一进程中连续预测。

| 交付文件 | 归档评测口径 | JSON 中 `class_id` 的含义 |
| --- | --- | --- |
| `yolo26s-c500.ts` | RGB，按 stride 补边，端到端头 | COCO80 连续索引，0 起始 |
| `yolo26s-classify-c500.ts` | RGB，中心裁剪 | ImageNet 训练索引 |
| `resnet50-fair-c500.ts` | RGB，双三次缩放后中心裁剪、归一化 | ImageNet 训练索引 |
| `yolox-s-c500.ts` | OpenCV BGR、左上对齐补边到 640、不除以 255、分类别 NMS；归档筛选阈值 0.01 | COCO80 连续索引，0 起始 |
| `detr-r50-c500.ts` | RGB、短边 800、长边上限 1333；`--confidence 0` 保留全部 100 个查询，不做 NMS | `class_id_space=coco_category_id`：91 槽原始 COCO ID，不能再次按 COCO80 重映射 |

发布者在训练环境中运行 `python -m tools.package_detectors ARCHIVE IMAGE OUTPUT.ts`；DETR 加 `--source PINNED_DETR`。该工具只处理已核验的两种归档，拒绝摘要不符或不完整的权重。预测者不需要这个工具。CPU 样例不能证明新镜像可用、全集精度或设备吞吐；部署到厂商 GPU 前须单独验收。

| 谁决定 | 内容 |
|---|---|
| 环境维护者 | 为所选设备安装配套 Torch / TorchVision；推理还需 NumPy、OpenCV、Pillow，不安装训练插件。 |
| 发布者 | 模型包携带计算图、权重、任务格式版本、输入尺寸、类别顺序和检测 stride。版本固定预处理与输出语义，不接受请求覆盖。交付包中的 `label` 是训练配置的索引字符串，不是已核实的自然语言类名。 |
| 应用启动 | 选择模型包和设备（`--device cpu` 或对应运行时的 `cuda:0`）。每个 worker 加载一次。 |
| 单次请求 | 传入图片；检测可覆盖 `confidence`。原图左上角为坐标原点，`xyxy` 为像素，不是 COCO 的 `xywh`。类别采用上表对应的约定。 |

提供[推理镜像构建文件](../../deploy/yolo26/Dockerfile)。使用团队批准且已带匹配 Torch 与 TorchVision 的 Linux 基础镜像；`TORCH_IMAGE` 使用不可变 digest。构建阶段将三项应用依赖安装到 `/opt/up-predict`，不要求运行账户有可写 HOME；最终镜像沿用厂商默认用户和 Torch，不安装 CUDA/MACA、不拉训练代码或模型。镜像构建文件不等于已验收的镜像 digest。

```sh
docker build -f deploy/yolo26/Dockerfile --build-arg TORCH_IMAGE="$TORCH_IMAGE" -t up-yolo26-predict .
docker run --rm -v "$PWD:/inputs:ro" up-yolo26-predict /inputs/yolo26s-c500.ts /inputs/000000000139.jpg
```

CPU 导出检测模型时，网格、锚点及位置编码必须跟随输入张量的设备，不能把示例张量所在的 CPU 固化到图中。早期 v4 检测包在 CPU 可用，但不适用于 GPU；GPU 部署请使用 v4.1 的三份检测包。分类包不变。

C500 容器需要读取设备文件。以下命令保留镜像默认账户，补充宿主机设备所属组。`GPU_ID` 是已获分配的空闲物理卡号，不能占用其他任务的卡。`PREDICT_IMAGE` 指向本机验收过的推理镜像 ID 或不可变 digest。

```sh
docker run --rm --network none --device /dev/dri --device /dev/mxcd \
  --group-add "$(stat -c %g /dev/mxcd)" -e CUDA_VISIBLE_DEVICES="$GPU_ID" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -v "$PWD:/inputs:ro" "$PREDICT_IMAGE" \
  /inputs/yolo26s-c500.ts /inputs/000000000139.jpg --device cuda:0
```

## 一张图与常驻调用

从源码根目录运行，以同目录的交付样图为例：

```sh
python tools/predict_image.py yolo26s-c500.ts 000000000139.jpg > prediction.json
python tools/render_yolo26.py 000000000139.jpg prediction.json marked.jpg
python tools/predict_image.py yolo26s-classify-c500.ts 000000000139.jpg
```

在源码根目录用 `from tools.predict_image import Predictor`，在独立交付目录用 `from predict_image import Predictor`。应用启动时建立 `model = Predictor(package, device="cpu")`，随后逐请求调用 `model.predict(image)`。独立进程可用标准输入输出，不必将 UP 导入调用方：

```sh
python tools/predict_image.py yolo26s-c500.ts --stdio
```

每行一个 JSON：`{"id":"sample-1","image":"000000000139.jpg","confidence":0.25}`；响应为 `{"id":"sample-1","result":{...}}`。分类请求不传 `confidence`。坏图片等请求错误返回 `error`，下一条请求仍可处理。该入口用于共享文件系统的可信本地客户端，不是公网文件服务，也不代表已通过指定工具联调。

## 评分及仓库边界

画图不读取标签。评分不加载模型，先冻结每张图片的预测，再在独立的 `up-model-verify` 仓运行。当前仓库提供的离线 COCO 评分入口是 `verification/score_coco.py`；发布包的完整 ImageNet/COCO 验收流程见 [up-model-verify/verification/README.md](https://github.com/jingfengou/up-model-verify/blob/main/verification/README.md)。

```sh
python verification/score_coco.py \
  --annotations instances_val2017.json \
  --predictions predictions.json
```

该脚本只负责对冻结的 COCO bbox 预测计分；完整验证还应核对图片覆盖、类别映射、预处理、权重 SHA-256 和环境。单图 CPU 回归不能代替完整验证集结果。

主仓的训练与推理分别使用 UP `train` / `inference`；发布使用 `tools/package_yolo26.py`、`tools/package_detectors.py` 和 `tools/package_fair.py`，应用使用单一 `tools/predict_image.py` 与 `tools/render_yolo26.py`。评测脚本独立维护在 `up-model-verify`。不再保留第二套 YOLO26 官方 Trainer 或仅转发到通用发布/推理工具的旧入口；历史运行仍可从其归档源码快照回放。

发布示例：`python tools/package_yolo26.py --task classify --checkpoint ckpt_best.pth --sha256 "$VERIFIED_SHA" --config test-best.yaml --source "$YOLO26_CLASSIFY_SOURCE" --output yolo26s-classify.ts`。检测使用 `--task detect` 和对应的已归档配置、源码与摘要。输入为可信训练归档；命令不会覆盖已有模型包。

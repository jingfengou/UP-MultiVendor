# 模型发布与独立推理

模型包包含计算图、权重和预处理参数。使用时只需要模型包、图片和 PyTorch 推理环境；训练 YAML、训练数据与初始化权重在发布阶段使用。

## 1. 使用模型包

在源码根目录运行：

```bash
python tools/predict_image.py yolo26s-c500.ts 000000000139.jpg > prediction.json
python tools/render_yolo26.py 000000000139.jpg prediction.json marked.jpg
python tools/predict_image.py yolo26s-classify-c500.ts 000000000139.jpg
```

独立交付目录自带 `predict_image.py` 和样图，将脚本路径改为 `python predict_image.py` 即可。默认使用 CPU；在对应厂商环境中，`--device cuda:0` 选择 NVIDIA 或 C500 的第一张可见卡。

| 模型包 | 预处理与输出 | JSON 的 `class_id` |
| --- | --- | --- |
| `yolo26s-c500.ts` | RGB，按 stride 补边，端到端检测头 | COCO80 连续索引，0 起始 |
| `yolo26s-classify-c500.ts` | RGB，中心裁剪 | ImageNet 训练索引 |
| `resnet50-fair-c500.ts` | RGB，双三次缩放、中心裁剪、归一化 | ImageNet 训练索引 |
| `yolox-s-c500.ts` | OpenCV BGR，左上补边到 640，不除以 255，分类别 NMS；归档筛选阈值 0.01 | COCO80 连续索引，0 起始 |
| `detr-r50-c500.ts` | RGB，短边 800、长边上限 1333；`--confidence 0` 保留 100 个查询 | 原始 COCO 类别 ID，`class_id_space=coco_category_id` |

检测框 `xyxy` 使用原图像素坐标。检测可用 `--confidence` 调整输出阈值；类别顺序与预处理由模型包确定。`label` 保存训练配置的类别索引字符串。GPU 推理使用 v4.1 检测包，分类包版本保持原交付设置。

## 2. 常驻调用

Python 应用在启动时加载一次模型：

```python
from tools.predict_image import Predictor

model = Predictor("yolo26s-c500.ts", device="cpu")
result = model.predict("000000000139.jpg")
```

独立交付目录的导入路径为 `from predict_image import Predictor`。也可以通过标准输入输出逐行请求：

```bash
python tools/predict_image.py yolo26s-c500.ts --stdio
```

请求示例：`{"id":"sample-1","image":"000000000139.jpg","confidence":0.25}`。响应包含相同的 `id` 和 `result`；分类请求只传图片。单条请求失败返回 `error`，进程继续处理下一条。

## 3. 推理容器

[Dockerfile](../../deploy/yolo26/Dockerfile)在已有 Torch / TorchVision 的厂商镜像上安装 NumPy、OpenCV 和 Pillow。`TORCH_IMAGE` 填写所用基础镜像的 digest：

```bash
docker build -f deploy/yolo26/Dockerfile \
  --build-arg TORCH_IMAGE="$TORCH_IMAGE" -t up-yolo26-predict .
docker run --rm -v "$PWD:/inputs:ro" up-yolo26-predict \
  /inputs/yolo26s-c500.ts /inputs/000000000139.jpg
```

C500 容器挂载设备节点，`GPU_ID` 指定宿主机物理卡号，`PREDICT_IMAGE` 为上一步构建的镜像：

```bash
docker run --rm --network none --device /dev/dri --device /dev/mxcd \
  --group-add "$(stat -c %g /dev/mxcd)" -e CUDA_VISIBLE_DEVICES="$GPU_ID" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -v "$PWD:/inputs:ro" "$PREDICT_IMAGE" \
  /inputs/yolo26s-c500.ts /inputs/000000000139.jpg --device cuda:0
```

## 4. 导出模型包

在训练环境中，从归档记录取得 checkpoint、有效配置、固定参考源码和 checkpoint SHA-256。打包工具加载评估使用的普通或 EMA 权重，并写入模型 metadata。

YOLO26s 分类：

```bash
python tools/package_yolo26.py \
  --task classify --checkpoint ckpt_best.pth --sha256 "$VERIFIED_SHA" \
  --config test-best.yaml --source "$YOLO26_CLASSIFY_SOURCE" \
  --output yolo26s-classify.ts
```

检测改为 `--task detect`，使用对应检测配置和 `YOLO26_DETECT_SOURCE`。YOLOX-S / DETR 使用已核验的任务归档：

```bash
python -m tools.package_detectors "$ARCHIVE" "$IMAGE" "$OUTPUT_TS"
# DETR 另加 --source "$DETR_SOURCE"
```

ResNet50 使用 `tools/package_fair.py`；运行 `python tools/package_fair.py --help` 查看归档与输出参数。

## 5. 评分

在 [up-model-verify](https://github.com/jingfengou/up-model-verify) 仓库中对冻结预测离线计分。COCO 入口接收标准 bbox JSON 数组：

```bash
python verification/score_coco.py \
  --annotations instances_val2017.json \
  --predictions predictions.json
```

评测范围是标注中的全部 5,000 张图片。权重复验、分类评估和预测格式见[验证说明](https://github.com/jingfengou/up-model-verify/blob/main/verification/README.md)。

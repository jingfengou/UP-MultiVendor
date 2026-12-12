# 数据与权重准备

使用平台指南中的共享 AFS 时，直接[选择模型](../../README.md#选择模型)。自备数据时，在当前环境设置两个目录。

```bash
# DATA_ROOT 存放数据和权重，UP_ROOT 存放个人运行结果。
export DATA_ROOT=/path/to/data
export UP_ROOT=/path/to/work
```

```text
$DATA_ROOT/
├── datasets/
│   ├── imagenet/
│   │   ├── train/  val/
│   │   └── meta/                      # train.txt、val.txt
│   └── coco/
│       ├── annotations/               # instances_train2017.json、instances_val2017.json
│       ├── train2017/  val2017/       # DETR 使用的图像目录
│       ├── images/  labels/           # YOLO26s 使用的图像和标签
│       ├── train2017.txt  val2017.txt
│       └── coco.yaml
├── pretrained/
│   ├── torch/hub/checkpoints/resnet50-0676ba61.pth
│   ├── yolo26-detect/ultralytics/
│   ├── yolo26s-objv1-150.pt
│   └── Arial.ttf
└── checkpoints/
    ├── resnet50.pth
    ├── yolo26s.pth
    └── detr-r50.pth
```

| 模型 | 训练数据 | 初始权重和依赖 |
| --- | --- | --- |
| [ResNet50](../../configs/cls/resnet/res50.yaml) | ImageNet-1K，清单每行写 `相对路径 类别编号` | 随机初始化 |
| [YOLO26s](../../configs/det/yolo26/yolo26s.yaml) | COCO 2017，`coco.yaml` 的 `train` 和 `val` 指向对应清单 | Objects365 权重、与 YAML 中摘要匹配的 Ultralytics 源码、Arial 字体 |
| [DETR R50](../../configs/det/detr/detr_r50.yaml) | COCO 2017，训练使用原始标注 | ImageNet 预训练的 ResNet50 骨干 |

COCO 的 `val2017.txt` 每行写相对 `coco/` 的图片路径，如 `./images/val2017/000000000139.jpg`。`train2017/` 和 `val2017/` 可分别软链接到 `images/` 下的同名目录。

`--split val` 按[模型索引](../../configs/quickstart/models.yaml)读取验证清单。用 `--img_path` 指定图片或目录时可跳过数据集准备。YOLO26s 推理还需要 `pretrained/yolo26-detect/` 下的源码。

<details>
<summary>复用已有的数据目录</summary>

```bash
# 指向包含 imagenet/ 和 coco/ 的目录。
export DATA_DIR=/path/to/datasets
```

两个数据集分开存放时，可分别设置 `UP_IMAGENET_ROOT` 和 `COCO_ROOT`。容器内需要能访问软链接指向的原始目录。

</details>

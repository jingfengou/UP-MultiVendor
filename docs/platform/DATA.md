# 数据与权重准备

`python -m up prepare` 默认检查数据和模型依赖，加 `--download` 可下载支持的公开数据。需要在多台机器上复用同一组起始参数时，使用 [`--init-weights`](#跨平台复用初始权重)。

## 新机器：DETR-R50

在安装 UP 后的工作目录运行，选择能存放至少 50 GB 数据的可写位置。下例下载 [COCO 2017](https://cocodataset.org/#download) 及 [ResNet-50 初始权重](https://download.pytorch.org/models/resnet50-0676ba61.pth)，不下载训练好的检测器。

```bash
export DATA_ROOT="$PWD/up-data"
python -m up prepare --model detr-r50 --root "$DATA_ROOT" --download
cat .up-data-root
python -m up prepare --model detr-r50
```

带 `--download` 的命令准备训练与验证图像、实例标注和骨干权重。压缩包缓存在根目录下的 `.downloads/`，网络中断可重跑同一命令续传。最后一条命令不联网，核对标注列出的 118,287 张训练图像、5,000 张验证图像是否存在且非空，并检查骨干权重的 SHA-256，不逐张解码图像。

数据准备成功后，`prepare` 将绝对路径写入**当前工作目录**的 `.up-data-root`，不会修改系统环境。`train --model` 和 `inference --model` 依次使用显式 `DATA_ROOT`、该文件、当前目录。新终端回到同一工作目录即可。若更换目录或容器挂载点，先更新 `DATA_ROOT`，再用同一路径执行 `prepare`。直接传 `--config` 的用户仍需设置 YAML 所用变量。

[用 PAP 训练 Faster R-CNN](../../README.md#用-pap-训练-faster-r-cnn) 和 [PPO 搜索 PAP 参数](../../README.md#ppo-搜索-pap-参数)共用上述 COCO 2017 和 ResNet-50 骨干。UP 会从数据根目录定位它们，也可分别用 `COCO_ROOT` 和 `RESNET50_PRETRAINED` 指定已有文件的位置。

## 已有数据

在运行 UP 的工作目录检查 `DATA_ROOT`。使用 [C500 或 MLU590 环境镜像](../../README.md#使用环境镜像)时，数据、预训练骨干和推理权重均从服务器只读挂载。推理权重位于 `$CKPT_DIR`，与训练初始化使用的 `pretrained/` 分开。自备数据时将 `DATA_ROOT` 设为包含 `datasets/` 和 `pretrained/` 的目录。

单图推理可跳过数据集检查。YOLO26s 仍依赖指定版本的源码。共享盘已在 `$DATA_ROOT/pretrained/yolo26-detect/` 提供，A100 预装环境也自带该依赖。其他位置请将 `YOLO26_DETECT_SOURCE` 设为包含 `ultralytics/` 的目录。

| 项目环境 | 训练数据根目录 | 运行前检查 |
| --- | --- | --- |
| [A100](NVIDIA.md#复用预装环境) | `/mnt/data/oujingfeng/up` | [检查共享数据](NVIDIA.md#检查共享数据)，确认已挂载 `/mnt/data` 和 `/mnt/aoss` |
| [沐曦 C500](../../README.md#使用环境镜像) | `/data/oujingfeng/up` | 将服务器上的 `/mnt/afs` 只读挂载到容器的 `/data` |
| [寒武纪 MLU590](../../README.md#使用环境镜像) | `/data/oujingfeng/up` | 将服务器上的 `/mnt/afs` 只读挂载到容器的 `/data` |
| [昇腾 910B](ASCEND_910B.md#复用预装环境) | `/data/oujingfeng/up` | 实例已挂载项目共享盘 |

按模型任选一行。检查过程不联网。DETR 和 PAP 共用 COCO 及骨干权重。ResNet50 会逐张检查 ImageNet 清单中的文件，网络盘可能耗时较长。

```bash
python -m up prepare --model detr-r50 --root "$DATA_ROOT"
python -m up prepare --model resnet50 --root "$DATA_ROOT"
python -m up prepare --model yolo26s --root "$DATA_ROOT"
python -m up prepare --model pap --root "$DATA_ROOT"
```

如提示缺少文件，在运行 UP 的同一终端检查 `ls -ld "$DATA_ROOT"/{datasets,pretrained}`。目录不存在时先核对挂载与路径。下面的结构按模型选用。

```text
$DATA_ROOT/
├── datasets/
│   ├── imagenet/
│   │   ├── train/  val/
│   │   └── meta/                      # train.txt、val.txt
│   └── coco/
│       ├── annotations/               # instances_train2017.json、instances_val2017.json
│       ├── train2017/  val2017/       # DETR 和 PAP 共用的图像目录
│       ├── images/  labels/           # YOLO26s 使用的图像和标签
│       ├── train2017.txt  val2017.txt # 仅 YOLO26s 必需
│       └── coco.yaml                  # 仅 YOLO26s 必需
└── pretrained/
    ├── torch/hub/checkpoints/resnet50-0676ba61.pth
    ├── yolo26-detect/ultralytics/
    ├── yolo26s-objv1-150.pt
    └── Arial.ttf
```

| 模型 | 训练数据 | 初始权重和依赖 |
| --- | --- | --- |
| [ResNet50](../../configs/cls/resnet/res50.yaml) | ImageNet-1K，清单每行写 `相对路径 类别编号` | 随机初始化 |
| [YOLO26s](../../configs/det/yolo26/yolo26s.yaml) | COCO 2017，`coco.yaml` 的 `train` 和 `val` 指向对应清单 | Objects365 权重、与 YAML 中摘要匹配的 Ultralytics 源码、Arial 字体 |
| [DETR R50](../../configs/det/detr/detr_r50.yaml) | COCO 2017，训练使用原始标注 | ImageNet 预训练的 ResNet50 骨干 |
| [Faster R-CNN + PAP](../../configs/det/pap/pap_ppo.yaml) | COCO 2017，PPO 试跑从 train2017 划分子集 | 与 DETR R50 共用 ResNet50 骨干 |

**ImageNet-1K**：通过 [ImageNet](https://www.image-net.org/download.php) 申请数据访问，按授权获取训练集和验证集。清单路径分别相对 `train/` 和 `val/`，类别编号使用同一套 0 到 999 的映射，例如 `n01440764/example.JPEG 0`。验证集不要按文件名顺序猜测类别。

**YOLO26s**：参照 [Ultralytics COCO 配置](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/cfg/datasets/coco.yaml) 准备 `images/`、`labels/` 和清单。`val2017.txt` 每行写相对 `coco/` 的图片路径，如 `./images/val2017/000000000139.jpg`。DETR 可用软链接复用 `images/` 下两个同名图像目录。COCO 的 JSON 不能直接代替 YOLO 标签。源码和初始权重还要通过训练配置里的摘要校验。

共享 YOLO26s 标签缓存时，各容器内解析出的图片和标签绝对路径应与生成 `labels/*.cache` 时一致。例如，缓存使用 `/data/coco` 时，可用 `-v /mnt/afs/coco:/data/coco:ro -e COCO_ROOT=/data/coco`，并挂载软链接的目标目录。日志中的 `verified ... labels` 表示缓存通过了版本、图片顺序以及基于文件大小总和与路径的哈希校验。未命中时会走 Ultralytics 原有的检查流程，只读目录无法保存重建的缓存。

`--split val` 按[模型索引](../../configs/quickstart/models.yaml)读取验证清单。标准 COCO 解压后没有 `val2017.txt`，此时 DETR 和 PAP 直接读取 `val2017/`，不必向已有数据盘写入文件。用 `--img_path` 指定图片或目录时可跳过数据集准备。

<details>
<summary>复用已有的数据目录</summary>

```bash
# 指向包含 imagenet/ 和 coco/ 的目录。
export DATA_DIR=/path/to/datasets
```

两个数据集分开存放时，可分别设置 `UP_IMAGENET_ROOT` 和 `COCO_ROOT`。这些变量以及 `DATA_DIR`、`TORCH_HOME` 等单项设置高于根目录推导值，不写入 `.up-data-root`，准备和训练时请保持一致。容器内需要能访问软链接指向的原始目录。`UP_ROOT` 单独控制训练和推理输出，默认使用当前工作目录。

</details>

## 跨平台复用初始权重

要让各平台从相同参数开始训练，在一台机器的 CPU 上生成一次权重，再把权重及其 JSON 记录复制到各平台。以 ResNet50 为例，生成时无需 ImageNet 数据。

```bash
python -m up prepare --model resnet50 --init-weights shared/resnet50.pth
```

在各平台准备好训练数据后，从新的训练目录加载同一份权重。省略 `saver.pretrain_model` 时仍按原配置初始化。

```bash
python -m up train --model resnet50 --ng 1 \
  --opts saver.pretrain_model "$PWD/shared/resnet50.pth" trainer.run_epochs 1
```

- `--init-weights` 只构建模型，不读取训练集，也不修改 `.up-data-root`。DETR-R50 需要已缓存的 ResNet50 骨干，YOLO26s 需要上表中的源码和 Objects365 权重。使用 `--model` 时可通过 `--root` 指定已有资源目录。
- 自定义配方使用 `python -m up prepare --config path/to/train.yaml --output shared/init.pth`。`--output` 是 `--init-weights` 的别名。请先设置 YAML 引用的环境变量，并使用顶层含 `net` 的训练配置。
- 导出的是模型构造完成时的状态。训练器随后才会加载 `saver.pretrain_model`。[用 PAP 训练 Faster R-CNN](../../README.md#用-pap-训练-faster-r-cnn) 时，请保留原配方中的 `RESNET50_PRETRAINED` 骨干权重设置。
- 生成的 `.pth` 只含初始模型参数和缓冲区，`.pth.json` 记录种子、模型配置、PyTorch 版本及权重 SHA-256。任一文件已存在时命令会停止。恢复训练请使用完整检查点。

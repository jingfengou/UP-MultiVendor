# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[新机器快速开始](#quickstart) · [数据与权重](docs/platform/DATA.md) · [各层接口与输入输出](docs/FRAMEWORK.md) · [中文使用指南](https://jingfengou.github.io/UP-MultiVendor/)

## 适配结果

### 验证精度

| 模型 | 验证指标 | NVIDIA 源码 | 沐曦 C500 | 寒武纪 MLU590 | 昇腾 910B2C |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | [75.746%](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73)（A800） | [75.432%](https://github.com/jingfengou/UP-MultiVendor/tree/5326832f9f66b8b94bf1edbabf0d30eb9a6d5e01) | [75.382%](https://github.com/UPC2024ZQ/UP-MultiVendor/tree/7835d4fafdd19a6ce130118ed9ab8a6c101c80db) | 75.524%† |
| YOLO26s | COCO AP | [47.308](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a)（A100） | [47.189](https://github.com/jingfengou/UP-MultiVendor/tree/275e6cb6c90e2b09cb6a4a97378ef90581716dc8) | [47.230](https://github.com/UPC2024ZQ/UP-MultiVendor/tree/6ffb496fdaf6c6d48e399000ea6f89390d519518) | 47.432† |
| DETR-R50 | COCO AP | [39.819](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0)（A800） | [39.628](https://github.com/jingfengou/UP-MultiVendor/tree/d29b41148bd84f356cb792563d35891332221569) | [39.188](https://github.com/UPC2024ZQ/UP-MultiVendor/tree/7835d4fafdd19a6ce130118ed9ab8a6c101c80db) | 39.511† |
| Faster R-CNN R50-FPN + [PAP](#用-pap-训练-faster-r-cnn) | COCO AP | [41.2](https://github.com/fundamentalvision/Parameterized-AP-Loss/tree/e0ab2ff12d1e15809b1f9334e8025cac2d0651a2)（A100） | [40.302](https://github.com/jingfengou/UP-MultiVendor/tree/a05befe1c6b9fe096f95543a7bccc4f0c9263b35) | [40.144](https://github.com/jingfengou/UP-MultiVendor/tree/d0744713e4e7ad9b5ed6ad0f7d545ec7179f16e7) | — |

COCO AP 为 val2017 上的 bbox AP（IoU 0.50–0.95，百分制）。PAP 使用[作者固定参数](configs/det/pap/author_parameters.json)，取第 100 轮在全部 5,000 张图上的结果，未使用 PPO 搜索。

精度链接指向整仓源码。寒武纪前三个模型附[验收源码快照](https://github.com/UPC2024ZQ/UP-MultiVendor/tree/7835d4fafdd19a6ce130118ed9ab8a6c101c80db)，其中 YOLO26s 用第 69 轮权重[独立评测](https://github.com/UPC2024ZQ/UP-MultiVendor/tree/6ffb496fdaf6c6d48e399000ea6f89390d519518)。† 表示历史验证结果，— 表示暂无结果。

### 训练与推理性能

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>指标</th>
      <th align="right">NVIDIA 源码</th>
      <th align="right">沐曦 C500</th>
      <th align="right">寒武纪 MLU590</th>
      <th align="right">昇腾 910B2C</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="rowgroup" rowspan="4" align="center" valign="middle">ResNet50（FAIR）</th>
      <td>训练效率</td>
      <td align="right">100%（A800）</td><td align="right">93.96%</td><td align="right">83.19%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对训练 MFU</td>
      <td align="right">100%（A100）</td><td align="right">92.93%</td><td align="right">80.76%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>推理效率</td>
      <td align="right">100%（A100）</td><td align="right">101.08%</td><td align="right">83.78%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对推理 MFU</td>
      <td align="right">100%（A100）</td><td align="right">101.08%</td><td align="right">83.78%</td><td align="right">—</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="rowgroup" rowspan="4" align="center" valign="middle">YOLO26s</th>
      <td>训练效率</td>
      <td align="right">100%（A800）</td><td align="right">92.28%</td><td align="right">62.48%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对训练 MFU</td>
      <td align="right">100%（A100）</td><td align="right">317.34%</td><td align="right">206.01%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>推理效率</td>
      <td align="right">100%（A100）</td><td align="right">67.88%</td><td align="right">63.34%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对推理 MFU</td>
      <td align="right">100%（A100）</td><td align="right">110.20%</td><td align="right">138.87%</td><td align="right">—</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="rowgroup" rowspan="4" align="center" valign="middle">DETR-R50</th>
      <td>训练效率</td>
      <td align="right">100%（A800）</td><td align="right">95.41%</td><td align="right">62.51%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对训练 MFU</td>
      <td align="right">100%（A100）</td><td align="right">117.69%</td><td align="right">91.68%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>推理效率</td>
      <td align="right">100%（A100）</td><td align="right">117.46%</td><td align="right">85.94%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对推理 MFU</td>
      <td align="right">100%（A100）</td><td align="right">136.29%</td><td align="right">124.29%</td><td align="right">—</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th scope="rowgroup" rowspan="4" align="center" valign="middle">Faster R-CNN <br>R50-FPN + <a href="#用-pap-训练-faster-r-cnn">PAP</a></th>
      <td>训练效率</td>
      <td align="right">100%（A100）</td><td align="right">88.42%</td><td align="right">80.67%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对训练 MFU</td>
      <td align="right">100%（A100）</td><td align="right">93.17%</td><td align="right">90.18%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>推理效率</td>
      <td align="right">100%（A100）</td><td align="right">295.29%</td><td align="right">170.17%</td><td align="right">—</td>
    </tr>
    <tr>
      <td>相对推理 MFU</td>
      <td align="right">100%（A100）</td><td align="right">295.28%</td><td align="right">170.17%</td><td align="right">—</td>
    </tr>
  </tbody>
</table>

每行以同模型的 NVIDIA 源码为 100%。相对 MFU 为本平台与 NVIDIA 的模型算力利用率之比，可超过 100%。

<details>
<summary>测量方法与代码版本</summary>

**实测版本**　沐曦四个模型和寒武纪 PAP 使用 [`733eaf1`](https://github.com/jingfengou/UP-MultiVendor/commit/733eaf127de35023182b60edc09037befcdc8688)，寒武纪 ResNet50、YOLO26s、DETR-R50 使用 [`00f5e12`](https://github.com/jingfengou/UP-MultiVendor/commit/00f5e12b4f03f2550fbc503a2fa42220993819f4)。

**训练**用四卡，每卡从第 1 步测到首轮结束，计入尾批及跳过参数更新的步。

**推理**使用单卡，每批 8 张，预热 10 批后从验证集首批测到末批。寒武纪 ResNet50 和 YOLO26s 在图捕获前后各预热 10 批。

| 模型 | 每卡批量 | 首轮步数 | 推理批数 | 推理设置 |
| --- | ---: | ---: | ---: | --- |
| ResNet50（FAIR） | 64 | 5,005 | 6,250 | 第 90 轮权重，224 中心裁剪，关闭 TF32 |
| YOLO26s | 32 | 925 | 625 | 仅 `one2one` 分支，允许 TF32，计入设备端归一化 |
| DETR-R50 | 8 | 3,696 | 625 | 卷积允许 TF32，矩乘用 FP32，计入检测框后处理 |
| Faster R-CNN R50-FPN + PAP | 16 | 1,833 | 625 | FP32，计入提议框、RoI、解码与 NMS |

- **训练效率**按卡合并重叠的计算内核时间，排除通信、独立拷贝、填充事件和内核间空档。
- **训练 MFU** 在相同训练配置下单独测量，从输入上卡后、前向开始前计至优化器更新及已启用的 EMA 完成，保留区间内的通信、拷贝和等待。
- **推理效率与 MFU** 均从输入上卡后、前向开始前计至模型返回，包含模型内后处理，排除取数、上卡和结果导出。
- **效率**为 NVIDIA 实测用时除以本平台按各计算精度峰值折算的等效用时。训练效率中，前三个模型对照 A800，PAP 对照 A100。推理效率和两项相对 MFU 均对照 A100。**MFU** 为模型算量按各精度峰值换算的理论时间除以实测时间，训练算量只计前向和反向。
- **精度版本**可查阅 [`v0.1.0`](https://github.com/jingfengou/UP-MultiVendor/releases/tag/v0.1.0) 的标签说明和上表中的源码链接。沐曦与寒武纪的 PAP 均从 [`7e5ee21`](https://github.com/jingfengou/UP-MultiVendor/tree/7e5ee21263a6f45f2623bc0ffc766f6b09e96405) 起训，精度链接指向各自的续训版本。A100 复现采用作者的 MMDetection 实现，适配了训练入口、NMS 和 RoIAlign。

</details>

## Quickstart

已有服务器数据和权重时，按下面的步骤启动环境、安装 UP，随后可直接[推理](#推理)或[检查数据并训练](#下载数据与初始权重)。单张图片推理无需下载完整数据集。

### 准备环境

| 平台 | 在新服务器上安装 | 复用已有环境 |
| --- | --- | --- |
| NVIDIA | [CUDA 与 PyTorch](docs/platform/NVIDIA.md) | [A100 预装环境 `nvidia-20261226`](docs/platform/NVIDIA.md#复用预装环境) |
| 沐曦 C500 | [沐曦开发者平台](docs/platform/METAX_C500.md) | [环境镜像 `c500-20261228.1`](#使用环境镜像) |
| 寒武纪 MLU590 | [寒武纪开发者社区](docs/platform/CAMBRICON_MLU590.md) | [环境镜像 `mlu590-20261228.1`](#使用环境镜像) |
| 昇腾 910B | [CANN 与 torch-npu](docs/platform/ASCEND_910B.md) | [预装 Python 环境](docs/platform/ASCEND_910B.md#复用预装环境) |

### 使用环境镜像

C500 和 MLU590 镜像只提供运行、编译和开发环境，包含 PyTorch、平台 SDK、Python 依赖、Vim 和 Git。UP 源码、数据和权重从服务器只读挂载。其他环境直接跳到[安装](#安装)。

**1. 选择设备。** 在装有驱动和 Docker 的服务器上打开 Bash，下面两段只执行对应平台的一段。按实际分配填写物理卡号，后续步骤都在同一终端执行。

**沐曦 C500**

```bash
mx-smi
TARGET=c500
CARDS=0,1,2,3  # 单卡推理可改为 0
DEVICES=(--device=/dev/dri --device=/dev/mxcd --group-add video
         -e CUDA_VISIBLE_DEVICES="$CARDS" --shm-size=16g)
```

**寒武纪 MLU590**

```bash
cnmon
TARGET=mlu590
CARDS=(0 1 2 3)  # 单卡推理可改为 (0)
DEVICES=(--device /dev/cambricon_ctl --shm-size=64g --ulimit nofile=65536:65536)
for i in "${!CARDS[@]}"; do
  physical=${CARDS[$i]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$i"
            --device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$i")
done
```

**2. 导入镜像。** 以下使用项目共享盘上的镜像和 [UP `8309db7`](https://github.com/jingfengou/UP-MultiVendor/tree/8309db798f8adfdea35992c97eba65a590e45d26) 源码。已有同名镜像时可跳过导入。

```bash
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then DOCKER=(sudo docker); fi
PROJECT=/mnt/afs/oujingfeng/up
BUNDLE="$PROJECT/images"
IMAGE="up-runtime:$TARGET-20261228.1"
ARCHIVE="up-runtime-$TARGET-20261228.1.tar.gz"
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$BUNDLE" && sha256sum -c "$ARCHIVE.sha256" && "${DOCKER[@]}" load -i "$ARCHIVE")
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
```

**3. 选择服务器上的文件。** 共享盘已有 COCO、ImageNet、预训练骨干、YOLO26s 依赖和各平台训练的四份权重。数据中有跨目录软链接，所以将 `/mnt/afs` 只读挂载为 `/data`。

```bash
SOURCE="$PROJECT/sources/UP-MultiVendor-8309db7.tar.gz"
HOST_DATA=/mnt/afs
DATA_ROOT=/data/oujingfeng/up
HOST_CKPT="$PROJECT/weights/$TARGET"
(cd "$PROJECT/sources" && sha256sum -c UP-MultiVendor-8309db7.tar.gz.sha256)
(cd "$HOST_CKPT" && sha256sum -c SHA256SUMS)
```

<details>
<summary>使用自己服务器上的源码、数据和权重</summary>

将 `BUNDLE` 改为镜像和校验文件所在目录。用下面的路径替换第 3 步。`HOST_DATA` 直接包含 [`datasets/` 和 `pretrained/`](docs/platform/DATA.md#已有数据)，确保软链接也能在容器里解析。`HOST_CKPT` 放置需要的 `detr-r50.pth`、`resnet50.pth`、`yolo26s.pth` 或 `pap.pth`。只训练时可以挂载空权重目录。

```bash
SOURCE=/path/to/UP-MultiVendor-8309db7.tar.gz
HOST_DATA=/path/to/up-data
DATA_ROOT=/data
HOST_CKPT=/path/to/checkpoints
```

服务器已有 Git 仓库时，可用下面的命令从指定提交导出源码包。也可在联网机器上[下载该提交的源码包](https://github.com/jingfengou/UP-MultiVendor/archive/8309db798f8adfdea35992c97eba65a590e45d26.tar.gz)并传到 `$SOURCE`。

```bash
git -C /path/to/UP-MultiVendor archive --format=tar.gz --prefix=UP-MultiVendor/ \
  -o "$SOURCE" 8309db798f8adfdea35992c97eba65a590e45d26
```

</details>

**4. 启动容器。** 训练日志、检查点和推理结果写入服务器的 `$WORK/runs/`。修改挂载路径后需重新创建容器。全程离线时可在 `run` 后加 `--network=none`。

```bash
WORK="$HOME/up-work-$TARGET"
mkdir -p "$WORK"
"${DOCKER[@]}" run --rm --pull=never -it "${DEVICES[@]}" \
  --mount "type=bind,src=$SOURCE,dst=/src/UP-MultiVendor.tar.gz,readonly" \
  --mount "type=bind,src=$HOST_DATA,dst=/data,readonly" \
  --mount "type=bind,src=$HOST_CKPT,dst=/checkpoints,readonly" \
  --mount "type=bind,src=$WORK,dst=/work" \
  -e DATA_ROOT="$DATA_ROOT" -e CKPT_DIR=/checkpoints \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -w /work "$IMAGE" /bin/bash --norc
```

### 安装

**C500 和 MLU590 环境镜像**在新容器的 `/work` 中离线安装 UP。安装时自动编译本平台的专用扩展。

```bash
python -m pip install --no-index --no-build-isolation /src/UP-MultiVendor.tar.gz
python -m up prepare --help
python -c 'from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform)'
```

应显示 `metax_cuda` 或 `cambricon_mlu`。扩展检查见[沐曦](docs/platform/METAX_C500.md#验证环境)和[寒武纪](docs/platform/CAMBRICON_MLU590.md#验证环境)指南。

<details>
<summary>A100、昇腾和从厂商基础镜像安装</summary>

[A100 预装环境](docs/platform/NVIDIA.md#复用预装环境)已安装 [UP `00f5e12`](https://github.com/jingfengou/UP-MultiVendor/tree/00f5e12b4f03f2550fbc503a2fa42220993819f4)，可直接推理。[昇腾预装环境](docs/platform/ASCEND_910B.md#复用预装环境)先按平台指南更新 UP。

新环境请保留平台指南设置的 `PLATFORM`，在可写工作目录执行，不要进入源码目录。已有 `./UP-MultiVendor/` 时跳过 `git clone`。

```bash
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
python -m pip install 'setuptools>=64,<81' wheel ninja
python -m pip install ./UP-MultiVendor --no-build-isolation
python -m up prepare --help
```

</details>

### 推理

**使用服务器已有的权重和图片。** 环境镜像已将本平台的权重目录挂载为 `/checkpoints`。`MODEL` 可换成 `resnet50`、`yolo26s` 或 `pap`。YOLO26s 还需[指定版本的源码](docs/platform/DATA.md#已有数据)。

```bash
MODEL=detr-r50
python -m up inference --model "$MODEL" \
  --img_path "$DATA_ROOT/datasets/coco/val2017/000000039769.jpg" \
  --ckpt "$CKPT_DIR/$MODEL.pth"
```

**自选图片和权重**时，将下面两处路径换成当前环境能访问的实际路径。`--img_path` 可指定图片或目录。DETR-R50 支持 UP 训练的完整权重（如 `ckpt_best.pth`）和官方 COCO 权重。

```bash
python -m up inference --model detr-r50 \
  --ckpt /path/to/detr-r50.pth \
  --img_path /path/to/image.jpg
```

每次推理在 `./runs/<模型名>/` 下创建独立目录，可用 `UP_ROOT` 修改输出根目录。在终端打印的 `Run directory` 下，`predictions.jsonl` 每行对应一张输入图。`vis/` 保存分类结果图和检测标注 PDF。默认只有存在置信度不低于 0.5 的框时，才会为该图生成 PDF。

<details>
<summary>在终端查看检测框或分类 Top-5</summary>

在推理时的工作目录执行，将 `MODEL` 设为刚运行的模型。示例读取该模型最近一个非空预测文件的第一张图。检测统计置信度达到 0.5 的框，并列出得分最高的 5 个。分类显示 Top-5 类别编号和名称。单图置信度与验证集精度含义不同。

```bash
MODEL=detr-r50
python - "$MODEL" <<'PY'
import json, os, sys
from pathlib import Path
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

root = Path(os.getenv("UP_ROOT", ".")) / "runs" / sys.argv[1]
files = [p for p in root.glob("infer-*/predictions.jsonl") if p.stat().st_size]
if not files:
    raise SystemExit(f"未找到预测文件，请检查模型和目录 {root}")
path = max(files, key=lambda p: p.stat().st_mtime_ns)
with path.open(encoding="utf-8") as f:
    row = json.loads(next(f))
print(path, row["file_name"])
if "topk_idx" in row:
    names = ResNet50_Weights.DEFAULT.meta["categories"]
    for rank, i in enumerate(row["topk_idx"], 1):
        print(f"Top-{rank}  {i}  {names[i]}")
else:
    names = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    if row["class_id_space"] == "foreground_1based":
        names = ["background"] + [n for n in names[1:] if n != "N/A"]
    boxes = [b for b in row["detections"] if b["score"] >= 0.5]
    print(f"{len(boxes)} 个框，坐标为 [x, y, 宽, 高]（像素）")
    for b in sorted(boxes, key=lambda b: -b["score"])[:5]:
        coords = [round(x, 1) for x in b["bbox"]]
        print(names[b["class_id"]], f'{b["score"]:.2%}', coords)
PY
```

</details>

<details>
<summary>下载官方权重和示例图片并推理</summary>

[DETR 官方 COCO 权重](https://github.com/facebookresearch/detr#model-zoo)约 159 MiB。已有同名文件可跳过对应的下载命令。下面的 SHA-256 仅用于校验这份官方权重。

```bash
curl -fL https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth -o detr-r50-e632da11.pth
curl -fL https://s3.amazonaws.com/images.cocodataset.org/val2017/000000039769.jpg -o 000000039769.jpg
echo "e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc  detr-r50-e632da11.pth" | sha256sum -c - &&
python -m up inference --model detr-r50 \
  --ckpt detr-r50-e632da11.pth \
  --img_path 000000039769.jpg
```

</details>

<details>
<summary>用验证集批量推理（四个模型通用）</summary>

先按[数据准备](#下载数据与初始权重)配置验证集。`resnet50` 使用 ImageNet-1K，`yolo26s`、`detr-r50` 和 `pap` 使用 COCO 2017。

下例用挂载的权重推理验证集前 8 张图。切换模型只需修改 `MODEL`。

```bash
MODEL=yolo26s
python -m up inference --model "$MODEL" \
  --ckpt "$CKPT_DIR/$MODEL.pth" \
  --split val --limit 8 --batch-size 8
```

</details>

### 下载数据与初始权重

**服务器已有数据**时，环境镜像已设置 `DATA_ROOT`。其他环境按[平台路径表](docs/platform/DATA.md#已有数据)设置。按需执行对应模型的检查，通过后即可训练。

```bash
python -m up prepare --model detr-r50 --root "$DATA_ROOT"
python -m up prepare --model resnet50 --root "$DATA_ROOT"
python -m up prepare --model yolo26s --root "$DATA_ROOT"
python -m up prepare --model pap --root "$DATA_ROOT"
```

**首次下载 DETR-R50 或 PAP 的训练数据**时，选择可写目录。以下命令下载 COCO 2017 训练集、验证集、实例标注和 ResNet-50 骨干。

```bash
export DATA_ROOT="$PWD/up-data"
python -m up prepare --model detr-r50 --root "$DATA_ROOT" --download
```

### 选择模型

| `--model` | 数据 | 训练初始化 |
| --- | --- | --- |
| `detr-r50` | COCO 2017，支持上面的自动下载 | ResNet-50 ImageNet 权重 |
| `resnet50` | 自备获授权的 ImageNet-1K | 随机初始化 |
| `yolo26s` | 自备 YOLO 格式 COCO 2017 | 指定版本的源码、Objects365 权重和字体 |
| [`pap`](#用-pap-训练-faster-r-cnn) | 与 DETR-R50 共用 COCO 2017 | ResNet-50 ImageNet 权重 |

```bash
MODEL=detr-r50
```

### 训练

#### 先训练一轮

四个模型共用以下命令。将 `MODEL` 设为上表中的模型名。`pap` 默认使用作者参数。`run_epochs 1` 只限制本次运行的轮数，保留完整训练的学习率计划。请确保启动时已分配四张卡。

```bash
python -m up train --model "$MODEL" --ng 4 --opts trainer.run_epochs 1
```

#### DETR-R50、ResNet50 和 YOLO26s

完整训练会新建运行目录。以 `MODEL=detr-r50` 为例，训练 150 轮，每卡 8 张图，四卡全局 batch 为 32。只有一张卡时可将 `--ng 4` 改为 `--ng 1`，全局 batch 变为 8。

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

#### 用 PAP 训练 Faster R-CNN

**使用作者参数**时，UP 直接加载[内置参数](configs/det/pap/author_parameters.json)，跳过搜索。

```bash
python -m up train --model pap --ng 4
```

**使用自己搜索的参数**时，将示例路径替换为 [PPO 搜索](#ppo-搜索-pap-参数)输出的 `final_policy.json`。

```bash
python -m up train --model pap --ng 4 \
  --opts search.kwargs.policy \
    /path/to/final_policy.json
```

### 强化学习

#### PPO 搜索 PAP 参数

PPO 用候选检测器的验证集 bbox AP 作为奖励，搜索 PAP 损失函数的参数。以下命令从 train2017 中抽取 64 张训练图和 32 张验证图，两张卡各训练一个候选，试跑一轮。

```bash
python -m up train --model pap-search --ng 2
```

试跑只导出策略和配置。可在终端打印的 `Run directory` 中找到 `final_policy.json`，再[用搜索结果训练](#用-pap-训练-faster-r-cnn)。完整搜索和断点恢复见 [PPO 指南](docs/FASTER_RCNN.md#完整搜索与复训)。

## 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

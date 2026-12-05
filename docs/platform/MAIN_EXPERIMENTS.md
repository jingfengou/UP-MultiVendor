# 主实验复现指南

| 模型（官方源码） · 训练 YAML | 数据集 / 指标 | 卡数 × 每卡 batch · 训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [`resnet50`](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 75.5% | 75.448%（A800） | 75.432%（−0.021%） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [`yolox-s`](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 40.5 AP | 39.336 AP（A800） | 39.406 AP（+0.177%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [`yolo26-det`](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 | 47.8 AP | 47.310 AP（A100） | 47.037 AP（−0.576%） | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [`yolo26-cls`](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 76.0% | 75.232%（A100） | 75.172%（−0.080%） | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [`detr`](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 39.5 AP | 39.514 AP（A800） | 39.628 AP（+0.288%） | 39.819 AP |

C500 括号内的相对精度差 = `(C500 − 改版 UP NVIDIA) / 改版 UP NVIDIA × 100%`。

## 训练效率

### 表 1　原始实验记录（GPU 卡秒/轮）

每轮累加四张卡的训练计算时间，取前十轮均值。计时排除 CPU 读盘与预处理、卡间通信、独立内存复制、验证和保存。

| 任务 | 数据集 / 输入 | 每卡 batch / 精度 | 步/卡/轮 | UP · A800 | UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | ImageNet-1K，224 | 64 / FP32 | 5,005 | 2,655.6 | 2,360.3 | 3,063.9（A800） |
| YOLOX-S | COCO，UP 448–832，作者 480–800 | 16 / AMP | 1,849 | 584.3 | 903.0 | 571.7（A800） |
| YOLO26s 检测 | COCO，640 | 32 / AMP | 925 | 627.9 | 790.1 | 657.8（A100） |
| YOLO26s 分类 | ImageNet-1K，224 | 64 / AMP | 5,005 | 547.9 | 646.9 | 564.6（A100） |
| DETR R50 | COCO，多尺度 | 8 / FP32 | 3,696 | 5,602.3 | 4,768.1 | 3,307.2（A800） |

### 表 2　不同口径的单卡峰值（TFLOP/s）

| 计算口径 | A100 SXM4 40 GB | A800 SXM4 80 GB | C500 | C500 / A800 |
| --- | ---: | ---: | ---: | ---: |
| FP32 矩阵（严格 FP32） | 19.5 | 19.5 | 30 | 1.538× |
| FP32 矢量 | 19.5 | 19.5 | 15 | 0.769× |
| FP16 矩阵 | 312 | 312 | 240 | 0.769× |
| BF16 矩阵 | 312 | 312 | 240 | 0.769× |
| TF32 矩阵 | 156 | 156 | 120 | 0.769× |
| FP16 通用算术 | 78 | — | — | — |
| BF16 通用算术 | 39 | — | — | — |
| 结构化稀疏矩阵（TF32 / FP16 / BF16） | 312 / 624 / 624 | 312 / 624 / 624 | — | — |

NVIDIA 的 19.5 是 CUDA Core FP32 峰值，严格 FP32 矩阵乘也用这条路径。C500 取正睿整机规格，实测板型的分项峰值待沐曦确认。FP16、BF16、TF32 矩阵按稠密规格比较，正睿未注明稀疏性和累加精度。[A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) · [A800 规格](https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf) · [正睿 C500 规格](https://www.zrway.com/api/product/getFeatureModule/?sku=1004895)

### 表 3　C500 相对 A800 的训练效率（A800 = 100%）

| 任务 | 训练精度 | 速度比 C500/A800 | 按 FP32 矩阵 | 按 FP32 矢量 | 按 FP16 矩阵 |
| --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | FP32 | 1.125× | 73.1% | 146.3% | — |
| YOLOX-S | AMP | 0.647× | 42.1% | 84.1% | 84.1% |
| YOLO26s 检测 | AMP | 0.795× | 51.7% | 103.3% | 103.3% |
| YOLO26s 分类 | AMP | 0.847× | 55.0% | 110.1% | 110.1% |
| DETR R50 | FP32 | 1.175× | 76.4% | 152.7% | — |

速度比 = 表 1 的 UP A800 卡秒 ÷ UP C500 卡秒。相对效率 = 速度比 ÷ 表 2 的同口径峰值比。三项 AMP 的各列共用同一次训练计时。

## 1. 下载仓库，启动容器

```bash
mkdir -p up-reproduction && cd up-reproduction
git clone --branch feat/mlu590-adapter https://github.com/jingfengou/UP-MultiVendor.git
```

**NVIDIA A800 / A100**（宿主机需支持 CUDA 12.6，并安装 NVIDIA Container Toolkit）

```bash
docker run --rm -it --gpus all --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=nvidia -e CUDA_HOME=/usr/local/cuda -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash
```

**沐曦 C500**（宿主机需 MACA 3.8.1 配套驱动；镜像需要授权时先运行 `docker login cr.metax-tech.com`）

```bash
docker run --rm -it --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=metax_cuda -e CUDA_HOME=/opt/maca/tools/cu-bridge -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 bash
```

**其他已接入的显卡**：用厂商镜像和设备参数启动四卡容器，挂载 `-v "$PWD:/work"`，设置 `-w /work/UP-MultiVendor`，用 `-e PLATFORM=平台注册名` 选择后端。[新显卡接入指南](ADDING_VENDOR.md)

## 2. 安装 UP，选择训练 YAML

在仓库根目录执行。NVIDIA 使用对应 CUDA 版本的 Torch，C500 使用镜像自带的 Torch。

```bash
apt-get update && apt-get install -y git curl unzip build-essential libgl1 libglib2.0-0t64 python3.12-dev python3.12-venv ca-certificates
UP_ROOT="$PWD"
BENCH="$UP_ROOT/../up-bench"
mkdir -p "$BENCH"/{data,src,weights,runs}
VENV="$UP_ROOT/.venv-$PLATFORM"
```

| 平台 | 创建并激活环境 |
| --- | --- |
| NVIDIA | `python3.12 -m venv "$VENV" && source "$VENV/bin/activate"`，然后执行 `python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126` |
| C500 | `/opt/conda/bin/python3 -m venv --system-site-packages "$VENV" && source "$VENV/bin/activate"` |
| 其他平台 | 激活装有厂商 Torch、TorchVision 和适配插件的环境。 |

```bash
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
python -m pip install --no-build-isolation --no-deps -e .
# NVIDIA、沐曦和寒武纪编译各自的专用算子
if [[ $PLATFORM == nvidia || $PLATFORM == metax_cuda || $PLATFORM == cambricon_mlu ]]; then
  UP_BUILD_PLATFORM="$PLATFORM" MAX_JOBS=2 python setup.py build_ext --inplace
fi

CONFIG="$UP_ROOT/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml"  # 换成页首表中所选 YAML
RUN=$(mktemp -d "$BENCH/runs/$(basename "$CONFIG" .yaml).XXXXXX")
cd "$RUN"
export UP_FAIR_OUTPUT_ROOT="$RUN/outputs" DEFAULT_TASKS=cls:det
```

## 3. 按所选模型准备输入

### COCO 2017

三个检测模型共用 COCO 图片。将 `COCO_ROOT` 设为包含 `train2017/`、`val2017/` 和 `annotations/` 的目录。[COCO 2017 官方下载页](https://cocodataset.org/#download)

```bash
export COCO_ROOT="$BENCH/data/coco"
ln -s "$COCO_ROOT" "$RUN/coco"  # YOLOX-S 的 YAML 使用相对路径 coco/
```

### ImageNet-1K

ResNet50 和 YOLO26s 分类读取 `train/<类别>/`、`val/<类别>/`。ResNet50 还会读取 `meta/train.txt` 和 `meta/val.txt`。[ImageNet-1K 下载页](https://huggingface.co/datasets/ILSVRC/imagenet-1k)

```bash
export IMAGENET_ROOT="$BENCH/data/imagenet" UP_IMAGENET_ROOT="$BENCH/data/imagenet"
```

首次下载时，使用有 ImageNet-1K 访问权限的 Hugging Face 账号。

```bash
python -m pip install -r "$UP_ROOT/requirements/imagenet-data.txt"
hf auth login
hf download ILSVRC/imagenet-1k --repo-type dataset --revision 49e2ee26f3810fb5a7536bbf732a7b07389a47b5 \
  --include 'data/train-*.parquet' 'data/validation-*.parquet' --local-dir "$BENCH/downloads/ilsvrc"
python "$UP_ROOT/scripts/prepare_imagenet.py" "$BENCH/downloads/ilsvrc/data" "$IMAGENET_ROOT"
```

### DETR 和 YOLO26 的模型源码

训练和推理都要指定所选模型的源码目录。按一行设置 `REPO`、`REV` 和 `SRC`。

| 模型 | Shell 变量 |
| --- | --- |
| DETR R50 | `REPO=facebookresearch/detr REV=29901c51d7fe8712168b8d0d64351170bc0f83e0` · `export DETR_SOURCE="$BENCH/src/detr"; SRC="$DETR_SOURCE"` |
| YOLO26s 检测 | `REPO=ultralytics/ultralytics REV=557e95b99c24c5b0d4eb5973d5d54a20a799566a` · `export YOLO26_DETECT_SOURCE="$BENCH/src/yolo26-det"; SRC="$YOLO26_DETECT_SOURCE"` |
| YOLO26s 分类 | `REPO=ultralytics/ultralytics REV=f2d3aed634a5b0e4828024718d4a61ab2f83fb19` · `export YOLO26_CLASSIFY_SOURCE="$BENCH/src/yolo26-cls"; SRC="$YOLO26_CLASSIFY_SOURCE"` |

首次获取源码时执行以下命令。离线训练机可直接复制同一提交的源码树到 `SRC`。UP 在构建模型时按训练 YAML 校验源码内容。

```bash
git init -q "$SRC"
git -C "$SRC" fetch --depth 1 "https://github.com/$REPO.git" "$REV" &&
  git -C "$SRC" checkout --detach FETCH_HEAD
```

**DETR R50** 训练使用 TorchVision 的 ImageNet-1K V1 骨干初始化。首次运行前可将权重写入 Torch 缓存。

```bash
export TORCH_HOME="$BENCH/torch"
python -c 'from torchvision.models import ResNet50_Weights as W; W.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
```

**两项 YOLO26** 安装所选版本的 Ultralytics。训练时，其 AMP 检查从当前目录读取 `yolo11n.pt`。YOLO26s 分类还需设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 并导出该变量。

```bash
python -c 'from importlib.metadata import version; print("torch=="+version("torch")); print("torchvision=="+version("torchvision"))' > "$VIRTUAL_ENV/vendor-torch.txt"
python -m pip install -c "$VIRTUAL_ENV/vendor-torch.txt" -r "$UP_ROOT/requirements/runtime.txt" -r "$UP_ROOT/requirements/yolo26.txt" -e "$SRC"
export YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$RUN/yolo-settings"
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o "$RUN/yolo11n.pt"
```

**YOLO26s 检测** 还需 YOLO 格式的标签、标注列表、数据 YAML 和 Objects365v1 初始权重。在可写的 COCO 数据目录准备这些文件。已有这些文件时，直接导出 `COCO_YOLO_YAML` 和 `OBJECTS365_WEIGHTS` 指向实际路径。

```bash
export COCO_YOLO_YAML="$COCO_ROOT/coco.yaml" OBJECTS365_WEIGHTS="$BENCH/weights/yolo26s-objv1-150.pt"
mkdir -p "$COCO_ROOT/images" "$BENCH/downloads"
for split in train2017 val2017; do
  [[ -d "$COCO_ROOT/images/$split" ]] || ln -s "../$split" "$COCO_ROOT/images/$split"
done
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-segments.zip -o "$BENCH/downloads/labels.zip"
unzip -nq "$BENCH/downloads/labels.zip" 'coco/labels/*' coco/train2017.txt coco/val2017.txt -d "$BENCH/downloads"
cp -rn "$BENCH/downloads/coco/"{labels,train2017.txt,val2017.txt} "$COCO_ROOT/"
python - <<'PY'
import os
from pathlib import Path
import yaml
src = Path(os.environ["YOLO26_DETECT_SOURCE"]) / "ultralytics/cfg/datasets/coco.yaml"
data = yaml.safe_load(src.read_text())
data["path"] = str(Path(os.environ["COCO_ROOT"]).resolve())
data.pop("download", None)
Path(os.environ["COCO_YOLO_YAML"]).write_text(yaml.safe_dump(data, sort_keys=False))
PY
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-objv1-150.pt -o "$OBJECTS365_WEIGHTS"
echo "9d879c1bf2f79703d0b6175220fb113c6d8b700d61d30fcf4e37a664911933f0  $OBJECTS365_WEIGHTS" | sha256sum -c -
```

## 4. 训练、推理与评分

五项主实验都用四卡训练。每卡 batch、轮数、优化器和学习率由所选 YAML 决定。

```bash
cd "$RUN"
set -o pipefail
python -m up train --config "$CONFIG" --ng 4 --launch pytorch \
  --opts runtime.platform "$PLATFORM" saver.save_dir "$RUN/outputs/checkpoints" \
  saver.results_dir "$RUN/outputs/results" 2>&1 | tee train.log
```

单图推理使用同一份 YAML 的 `inference` 段。将 `IMAGE` 换成实际图片，`CHECKPOINT` 也可直接指向该模型已有的 UP 权重。

```bash
CHECKPOINT="$RUN/outputs/checkpoints/ckpt_best.pth"
IMAGE=/path/to/image.jpg
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$IMAGE" --vis_dir "$RUN/predictions" --opts runtime.platform "$PLATFORM"
```

批量推理时，按任务选择一组图片目录、标注和评测器。YOLO26s 检测使用置信度阈值 0.001 导出用于评分的候选框。

```bash
# 目标检测 / COCO 2017
IMAGES="$COCO_ROOT/val2017"; ANNOTATIONS="$COCO_ROOT/annotations/instances_val2017.json"; EVALUATOR=coco
# 图像分类 / ImageNet-1K
# IMAGES="$IMAGENET_ROOT/val"; ANNOTATIONS="$IMAGENET_ROOT/meta/val.txt"; EVALUATOR=imagenet
opts=(runtime.platform "$PLATFORM")
if [[ $(basename "$CONFIG") == yolo26s_detect.yaml ]]; then opts+=(dataset.recipe.conf 0.001); fi
python -m up inference --config "$CONFIG" --ckpt "$CHECKPOINT" --img_path "$IMAGES" \
  --batch-size 8 --output "$RUN/predictions/val.jsonl" --opts "${opts[@]}"
python -m up eval "$EVALUATOR" --predictions "$RUN/predictions/val.jsonl" --annotations "$ANNOTATIONS"
```

### 效率计时与离线 COCO AP

计时沿用完整训练的学习率和增强计划，只运行前十轮。将 `VERIFY` 指向[计时工具的固定版本](https://github.com/jingfengou/up-model-verify/tree/b056c2a01f0a9a0be87eb46b01dac16a5f6c9e2c)。在新实验目录完成第 2、3 节后，按[四卡十轮配置](../../configs/benchmarks/efficiency.yaml)运行。

```bash
VERIFY="$BENCH/src/up-model-verify"
git init -q "$VERIFY"
git -C "$VERIFY" fetch --depth 1 https://github.com/jingfengou/up-model-verify.git b056c2a01f0a9a0be87eb46b01dac16a5f6c9e2c &&
  git -C "$VERIFY" checkout --detach FETCH_HEAD

(
  set -e
  export PYTHONPATH="$VERIFY/verification${PYTHONPATH:+:$PYTHONPATH}"
  export PLUGINPATH="${PLUGINPATH:+$PLUGINPATH:}experiment_hooks"
  python -m up train --config "$CONFIG" --ng 4 --launch pytorch \
    --opts runtime.platform "$PLATFORM" trainer.run_epochs 10 hooks.verify_kernel_time-type verify_kernel_time
  python - <<'PY'
import json
from pathlib import Path
from summarize_fair_epochs import timing_summary
traces = Path("gpu-timing")
steps = json.loads((traces / "epoch-01-r0.json").read_text())["steps"]
Path("efficiency.json").write_text(json.dumps(timing_summary(traces, steps, 10, 4), indent=2))
PY
)
```

`efficiency.json` 中的 `mean_card_s` 对应表 1，`raw_card_s_by_epoch` 和 `per_rank_s` 分别记录逐轮及逐卡用时。

YOLO26s 检测的 NVIDIA 主表取自原实验归档的 `predictions.json`。在该实验的目录中，用当时的评分工具复核该项结果。

```bash
python "$VERIFY/verification/score_coco.py" --annotations "$COCO_ROOT/annotations/instances_val2017.json" \
  --predictions "$RUN/eval/results/predictions.json" | tee offline-ap.log
```

| 任务 | 文件 | 与主表对照的指标 |
| --- | --- | --- |
| `resnet50` | `outputs/results/metrics.json` | 最大 `top1`（%） |
| `yolox-s` | `outputs/results/metrics.json` | 最大 `bbox.AP` × 100 |
| `yolo26-det` | NVIDIA 用 `offline-ap.log`，C500 用 `eval.log` | NVIDIA 用 `ap`，C500 用 `metrics/mAP50-95(B)` × 100 |
| `yolo26-cls` | `eval.log` | `metrics/accuracy_top1` × 100 |
| `detr` | `eval.log` | `bbox.AP` × 100 |

YOLOX-S 主表取训练期间最佳 EMA 验证成绩。用各平台最佳权重独立复测，A800 为 39.331 AP，C500 为 39.401 AP。

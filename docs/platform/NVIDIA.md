# NVIDIA 环境

NVIDIA GPU 统一设置 `PLATFORM=nvidia`。可在 Linux 服务器上新建 Python 环境。已有 A100 共享环境或离线包时，直接[激活预装环境](#复用预装环境)。

## 准备服务器

需要 NVIDIA 驱动、[CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive)（含 `nvcc`）、Python 3.10+（含 `venv` 和开发头文件）、Git、G++ 和 OpenCV 所需的 `libGL`、GLib。`nvidia-smi` 能看到显卡不代表已安装编译工具。若服务器使用非默认 CUDA 路径，先将 `CUDA_HOME` 设为实际安装目录。

```bash
nvidia-smi
export PLATFORM=nvidia CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MAX_JOBS=4
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
WORK="$HOME/up-work"
mkdir -p "$WORK"
cd "$WORK"
```

## 新建个人环境

以下以 Linux x86_64、Python 3.11 和 CUDA 12.9 为例。其他版本请从 [PyTorch 官方安装表](https://pytorch.org/get-started/previous-versions/) 选择与显卡、驱动及本机 Toolkit 匹配的组合。已有配套的个人环境可直接激活，跳到[安装前检查](#安装前检查)。

```bash
python3.11 -m venv .venv-nvidia
source .venv-nvidia/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu129
```

## 安装前检查

仅在有权使用的设备上训练。调度器已设置 `CUDA_VISIBLE_DEVICES` 时保留原值。不要沿用其他机器的 CUDA 架构设置；在目标机可见 GPU 的环境里编译扩展。

```bash
python - <<'PY'
import torch, torchvision
assert torch.cuda.is_available(), "No CUDA device visible to PyTorch"
print("torch", torch.__version__, "torchvision", torchvision.__version__, "CUDA", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
    assert (torch.ones(1, device=f"cuda:{i}") + 1).item() == 2
PY
```

确认卡型、数量与分配一致，再按 [README 安装 UP](../../README.md#安装)。重新登录后，执行[准备服务器](#准备服务器)中的环境和目录设置，再运行 `source .venv-nvidia/bin/activate`，无需重复安装。

## 复用预装环境

A100 预装环境自带 Python 3.12、PyTorch 2.8.0、TorchVision 0.23.0、CUDA 12.6 运行库、[UP `00f5e12`](https://github.com/jingfengou/UP-MultiVendor/tree/00f5e12b4f03f2550fbc503a2fa42220993819f4) 及其 CUDA 扩展、示例图片和四份 NVIDIA 训练权重。适用 Ubuntu 22.04 和 24.04 x86_64，需有兼容的 NVIDIA 驱动。使用 Bash，保留调度器分配的可见卡号。

**已挂载项目共享目录**时，直接激活环境。

```bash
source /mnt/data/oujingfeng/up/environments/nvidia-20261226/bin/activate
```

<details>
<summary>使用离线包在其他 A100 实例上安装</summary>

将 `nvidia-20261226.tar.gz` 和同名 `.sha256` 文件放在同一目录，进入该目录执行以下命令。首次解压请使用空目录，再次登录时只需执行最后一行。

```bash
sha256sum -c nvidia-20261226.tar.gz.sha256 &&
mkdir -p "$HOME/up-env" &&
tar -xzf nvidia-20261226.tar.gz -C "$HOME/up-env" &&
source "$HOME/up-env/nvidia-20261226/bin/activate"
```

</details>

以上两种方式都会设置 `PLATFORM=nvidia` 和 `UP_ASSETS`。进入可写目录，检查命令行入口和四份权重。

```bash
mkdir -p "$HOME/up-work"
cd "$HOME/up-work"
python -m up prepare --help
python -c 'import json, os; print(json.load(open(os.environ["UP_ASSETS"] + "/manifest.json"))["commit"])'
(cd "$UP_ASSETS" && sha256sum -c SHA256SUMS)
```

已有分配的 A100 时，可直接在预装环境中推理。下面的权重和图片由 A100 预装环境提供。

```bash
export CKPT_DIR="$UP_ASSETS/checkpoints"
MODEL=detr-r50
python -m up inference --model "$MODEL" \
  --ckpt "$CKPT_DIR/$MODEL.pth" --img_path "$UP_ASSETS/example.jpg"
```

[检查共享数据](#检查共享数据)后也可按 [Quickstart](../../README.md#推理) 使用验证集。退出环境执行 `deactivate`。

### 检查共享数据

使用项目共享数据训练或批量推理时，服务器需要同时挂载 `/mnt/data` 和 `/mnt/aoss`。前者提供预装环境，后者存放图片和标注。使用内置权重和示例图片推理时可跳过这一步。

设置数据根目录，检查共享盘和所选模型的路径。

```bash
export DATA_ROOT=/mnt/data/oujingfeng/up
ls -d /mnt/aoss/models_and_datasets
# DETR-R50、PAP
ls -L "$DATA_ROOT"/datasets/coco/annotations/instances_{train,val}2017.json
# YOLO26s
ls -Ld "$DATA_ROOT"/datasets/coco/{images,labels}/{train2017,val2017}
# ResNet50
ls -Ld "$DATA_ROOT"/datasets/imagenet/{train,val}
```

如果 `/mnt/aoss/models_and_datasets` 不存在，数据目录里的软链接就无法访问图片和标注。请切换到已挂载项目共享盘的服务器，或使用本地数据副本。

使用本地副本时，保留 `DATA_ROOT`，按需设置以下变量。将示例路径换成实际目录，在数据检查、训练和推理时保持一致。

```bash
# DETR-R50、YOLO26s、PAP
export COCO_ROOT=/path/to/coco
# ResNet50，目录中需有 train/、val/ 和 meta/
export UP_IMAGENET_ROOT=/path/to/imagenet
```

按[已有数据](DATA.md#已有数据)检查所选模型。对象存储上逐张检查图片可能较慢。

## 验证环境

```bash
python -c 'import up.extensions._C, torch; from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform, torch.cuda.get_device_name(0))'
python -m up prepare --help
```

确认输出 `nvidia`、实际显卡型号和 `prepare` 帮助。尚未准备数据时，继续[下载数据与初始权重](../../README.md#下载数据与初始权重)。

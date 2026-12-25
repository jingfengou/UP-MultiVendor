# NVIDIA 环境

NVIDIA GPU 统一设置 `PLATFORM=nvidia`。可在 Linux 服务器上新建 Python 环境，也可[复用 A100 预装镜像](#复用-a100-预装镜像)或[复用预装环境](#复用预装环境)。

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

## 复用 A100 预装镜像

在有 NVIDIA 驱动、Docker 和 NVIDIA Container Toolkit 的 A100 服务器上，进入项目交付目录。镜像包含 CUDA 12.6、PyTorch 2.8、UP 及四份 NVIDIA 训练权重。把 `device=0` 改成分配给你的物理卡号。

```bash
IMAGE=up-multivendor:a100-20261225.1
ARCHIVE=up-multivendor-a100-20261225.1.tar.gz
WORK="$HOME/up-work"
mkdir -p "$WORK"
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  sha256sum -c "$ARCHIVE.sha256" && docker load -i "$ARCHIVE"
fi
docker run --rm --pull=never -it --gpus device=0 --shm-size=16g \
  --mount "type=bind,src=$WORK,dst=/work" -w /work "$IMAGE" bash
```

进入容器后直接运行[镜像内置权重推理示例](../../README.md#推理)。结果保存在宿主机的 `$HOME/up-work/runs/` 下。

## 复用预装环境

<details>
<summary>可选：在已挂载项目共享目录的兼容实例中激活 NVIDIA 环境</summary>

先按[准备服务器](#准备服务器)设置 CUDA 和工作目录。预装环境使用服务器上的 Python 3.12 和 PyTorch，需挂载项目共享目录并使用兼容的基础环境。

```bash
ENV=/mnt/data/oujingfeng/up/environments/nvidia-20261214
source "$ENV/bin/activate"
export LD_LIBRARY_PATH="$ENV/gl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

环境已包含 UP 和 CUDA 扩展。若同时挂载了项目数据，在工作目录执行以下命令，完成后直接[选择模型](../../README.md#选择模型)。

```bash
python -m up prepare --model detr-r50 --root /mnt/data/oujingfeng/up
```

</details>

## 验证环境

```bash
python -c 'import up.extensions._C, torch; from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform, torch.cuda.get_device_name(0))'
python -m up prepare --help
```

确认输出 `nvidia`、实际显卡型号和 `prepare` 帮助。尚未准备数据时，继续[下载数据与初始权重](../../README.md#下载数据与初始权重)。

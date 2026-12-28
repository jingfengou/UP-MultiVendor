# 寒武纪 MLU590 训练镜像

## 环境要求

需要 Linux、寒武纪驱动和 Docker。已有项目环境镜像时，按[复用预装镜像](#复用预装镜像)操作。从厂商基础镜像安装时，在服务器的同一 Bash 终端执行下方步骤。

## 复用预装镜像

`up-runtime:mlu590-20261228.1` 提供 PyTorch、平台 SDK、Python 依赖、Vim 和 Git。请按 [Quickstart](../../README.md#使用环境镜像) 选择 MLU590，依次导入镜像，挂载服务器上的 UP 源码、数据和权重，启动容器，再[离线安装 UP](../../README.md#安装)。安装后可[检查 9 个扩展](#验证环境)。

共享盘上的本平台权重在 `/mnt/afs/oujingfeng/up/weights/mlu590`，容器内对应 `$CKPT_DIR`。后面的厂商镜像步骤可跳过。

## 设置路径

```bash
cnmon
# 选择本机有足够空间的工作目录，容器内统一使用 /work。
WORK="$HOME/up-work"
mkdir -p "$WORK"
DATA_ARGS=()
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
```

## 厂商基础镜像

1. 确认 `cnmon` 能看到 MLU590。由 [torch_mlu 官方配套表](https://github.com/Cambricon/torch_mlu#版本配套关系) 的「镜像」链接进入[寒武纪开发者社区](https://developer.cambricon.com/)，登录后查找 **PyTorch 训练镜像**，不要选推理镜像。
2. 原实验使用 **v26.06.0、Ubuntu 24.04、Python 3.12、PyTorch 2.11.0、torch_mlu 1.33.1**。若账号下找不到对应版本，向寒武纪技术支持或设备提供方提交上述版本和卡型，索取镜像归档或授权仓库地址。下方 `cambricon-base/...` 是导入后的本地标签，不是公开下载地址。
3. 收到归档后按厂商提供的校验值核对文件，将 `ARCHIVE` 改为实际路径。若收到的是仓库地址，改用厂商提供的登录和拉取命令，设置 `IMAGE` 为实际拉取的完整名称。

```bash
IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312
ARCHIVE=/path/to/cambricon-pytorch-v26.06.0.tar.gz
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  "${DOCKER[@]}" load -i "$ARCHIVE"
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
```

原实验基础镜像 ID 为 `sha256:13220534102365476f79aa447f4bf6d99900b0eb5ecdb93cda56b8e97a0c8e3a`。训练或推理前按需[挂载已有数据和权重](#挂载已有数据)。

## 挂载已有数据

使用厂商基础镜像时，启动容器前设置下面的挂载参数。共享盘含跨目录软链接，请保留 `/mnt/afs` 的目录结构。使用环境镜像时按 [Quickstart](../../README.md#使用环境镜像) 设置即可。

```bash
HOST_CKPT=/mnt/afs/oujingfeng/up/weights/mlu590
DATA_ARGS=(--mount "type=bind,src=/mnt/afs,dst=/data,readonly"
           --mount "type=bind,src=$HOST_CKPT,dst=/checkpoints,readonly"
           -e DATA_ROOT=/data/oujingfeng/up -e CKPT_DIR=/checkpoints)
```

[自备数据](DATA.md#已有数据)时，改用下面的命令。将 `HOST_DATA` 换成包含 `datasets/` 和 `pretrained/` 的目录，`HOST_CKPT` 指向训练好的权重目录。只训练时可以挂载空权重目录。

```bash
HOST_DATA=/path/to/up-data
HOST_CKPT=/path/to/checkpoints
DATA_ARGS=(--mount "type=bind,src=$HOST_DATA,dst=/data,readonly"
           --mount "type=bind,src=$HOST_CKPT,dst=/checkpoints,readonly"
           -e DATA_ROOT=/data -e CKPT_DIR=/checkpoints)
```

## 选卡并启动容器

```bash
CARDS=(0)  # 四卡用 (0 1 2 3)，按实际分配的物理卡号填写
DEVICES=(--device /dev/cambricon_ctl)
for logical in "${!CARDS[@]}"; do
  physical=${CARDS[$logical]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  DEVICES+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done
"${DOCKER[@]}" run --rm --pull=never -it -w /work --shm-size=64g --ulimit nofile=65536:65536 \
  "${DEVICES[@]}" \
  "${DATA_ARGS[@]}" --mount "type=bind,src=$WORK,dst=/work" \
  -e PLATFORM=cambricon_mlu --entrypoint /bin/bash "$IMAGE" --norc
```

进入容器后执行以下命令，再按 [README 的厂商基础镜像步骤安装 UP](../../README.md#安装)。

```bash
# 激活镜像内的 PyTorch 环境。
source /torch/venv3/pytorch/bin/activate
export PLATFORM=cambricon_mlu MPLBACKEND=Agg
python -c 'import torch, torch_mlu; print(torch.__version__, torch_mlu.__version__, torch.mlu.device_count())'
```

## 验证环境

```bash
python -c 'from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform)'
python -m up prepare --help
python - <<'PY'
import torch, torch_mlu
from up.platform.cambricon_mlu import (
    _batch, _bn, _detr, _pap_rank, _resnet, _roi_align, _rpn, _sampling, _yolo,
)
print("已加载 9 个 MLU590 扩展")
PY
```

应显示 `cambricon_mlu`、`prepare` 帮助及 9 个扩展的加载提示。从源码构建时需配套的 `torch_mlu`、cncc、CNNL、CNRT 和 MLU-OPS。SDK 默认目录为 `/usr/local/neuware`，其他位置请设置 `NEUWARE_HOME`。

检查通过后使用[外部权重推理](../../README.md#推理)，或[检查数据](DATA.md#已有数据)并[训练](../../README.md#训练)。

<details>
<summary>可选，用仓库中的 Dockerfile 构建包含 UP 的开发镜像</summary>

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312 \
  --build-arg PLATFORM=cambricon_mlu --build-arg PYTHON_PREFIX=/torch/venv3/pytorch \
  -t up-multivendor:mlu590-local .
```

</details>

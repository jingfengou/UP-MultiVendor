# 寒武纪 MLU590 训练镜像

## 环境要求

需要 Linux、寒武纪驱动和 Docker。默认从寒武纪获取 PyTorch 训练镜像；已取得项目镜像包时，改用[复用预装镜像](#复用预装镜像)。请在服务器的同一个 Bash 终端中导入镜像并启动容器。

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

原实验基础镜像 ID 为 `sha256:13220534102365476f79aa447f4bf6d99900b0eb5ecdb93cda56b8e97a0c8e3a`。确认实际标签和版本后直接[启动容器](#选卡并启动容器)。

## 复用预装镜像

<details>
<summary>可选：导入项目提供的 MLU590 镜像，替代上面的厂商镜像</summary>

项目镜像包含 [UP `00f5e12`](https://github.com/jingfengou/UP-MultiVendor/tree/00f5e12b4f03f2550fbc503a2fa42220993819f4)、9 个 MLU590 专用扩展、YOLO26s 源码、示例图片和四份 MLU590 训练权重。已在该镜像的容器内时，直接[验证环境](#验证环境)。

在装有 Docker 的服务器上先执行[设置路径](#设置路径)。首次导入时，将 `BUNDLE` 设为存放镜像包和同名 `.sha256` 文件的目录。已导入镜像时，下列命令只检查版本。

```bash
BUNDLE=/mnt/afs/oujingfeng/up/images
IMAGE=up-multivendor:mlu590-20261226.1
ARCHIVE=up-multivendor-mlu590-20261226.1.tar.gz
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$BUNDLE" && sha256sum -c "$ARCHIVE.sha256" && "${DOCKER[@]}" load -i "$ARCHIVE")
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}'
```

输出的提交号应为 `00f5e12b4f03f2550fbc503a2fa42220993819f4`。训练或批量推理前先[挂载已有数据](#挂载已有数据)，再[选卡并启动容器](#选卡并启动容器)。单图推理可直接启动容器，运行[内置权重示例](../../README.md#推理)。结果保存在服务器的 `$HOME/up-work/runs/` 下。

</details>

## 挂载已有数据

单图推理可跳过数据集挂载。如需读取共享盘上的图片、权重或训练与验证数据，请在**启动容器前**选择下列一种挂载方式。已启动的容器需要重新创建，先保存容器内未放在 `/work` 下的文件。

已有项目共享盘访问权限时，在服务器上运行以下命令。数据目录包含指向同一共享盘其他目录的软链接，因此把共享盘只读挂到容器的 `/data`。

```bash
DATA_ARGS=(--mount "type=bind,src=/mnt/afs,dst=/data,readonly"
           -e DATA_ROOT=/data/oujingfeng/up)
```

使用[自备数据](DATA.md#已有数据)时，改用下面的命令。将 `HOST_DATA` 换成包含 `datasets/` 和 `pretrained/` 的目录，确保软链接目标也在容器内可读。

```bash
HOST_DATA=/path/to/up-data
DATA_ARGS=(--mount "type=bind,src=$HOST_DATA,dst=/data/up,readonly"
           -e DATA_ROOT=/data/up)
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

进入容器后执行以下命令。使用厂商基础镜像时，再按 [README 安装 UP](../../README.md#安装)。使用项目镜像时直接[验证环境](#验证环境)。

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

使用项目镜像时，在容器内核对权重和示例图片。训练前按[已有数据](DATA.md#已有数据)检查所选模型。

```bash
(cd "$UP_ASSETS" && sha256sum -c SHA256SUMS)
```

<details>
<summary>从源码重建镜像</summary>

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312 \
  --build-arg PLATFORM=cambricon_mlu --build-arg PYTHON_PREFIX=/torch/venv3/pytorch \
  -t up-multivendor:mlu590-local .
```

</details>

# 沐曦 C500 训练镜像

## 环境要求

需要 Linux、沐曦驱动和 Docker。已有项目环境镜像时，按[复用预装镜像](#复用预装镜像)操作。从厂商基础镜像安装时，在服务器的同一 Bash 终端执行下方步骤。

## 复用预装镜像

`up-runtime:c500-20261228.1` 提供 PyTorch、平台 SDK、Python 依赖、Vim 和 Git。请按 [Quickstart](../../README.md#使用环境镜像) 选择 C500，依次导入镜像，挂载服务器上的 UP 源码、数据和权重，启动容器，再[离线安装 UP](../../README.md#安装)。安装后可[检查 4 个扩展](#验证环境)。

共享盘上的本平台权重在 `/mnt/afs/oujingfeng/up/weights/c500`，容器内对应 `$CKPT_DIR`。后面的厂商镜像步骤可跳过。

## 设置路径

```bash
mx-smi
# 选择本机有足够空间的工作目录，容器内统一使用 /work。
WORK="$HOME/up-work"
mkdir -p "$WORK"
DATA_ARGS=()
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
```

## 厂商基础镜像

1. 在 `mx-smi` 中确认 C500。登录[沐曦开发者平台 · C500 镜像下载](https://developer.metax-tech.com/softnova/docker?chip_name=%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=pytorch&frame_version=2.10&python_version=3.12)。若筛选条件未保留，从[软件下载](https://developer.metax-tech.com/softnova)选择「曦云 C500 系列 → AI → Docker → 分层包 → PyTorch 2.10 → Python 3.12」。
2. 找到 `maca-pytorch` 3.8.1.2（Ubuntu 24.04、amd64），获取镜像仓库的登录凭据。在服务器上用同一账号登录并拉取镜像，按提示输入凭据。

```bash
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
"${DOCKER[@]}" login cr.metax-tech.com
"${DOCKER[@]}" pull "$IMAGE"
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{json .RepoDigests}}'
```

原实验的仓库摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。若出现 `pull access denied` 或 `token is expired`，回到下载页更新凭据，再登录拉取。训练或推理前按需[挂载已有数据和权重](#挂载已有数据)。

## 挂载已有数据

使用厂商基础镜像时，启动容器前设置下面的挂载参数。共享盘含跨目录软链接，请保留 `/mnt/afs` 的目录结构。使用环境镜像时按 [Quickstart](../../README.md#使用环境镜像) 设置即可。

```bash
HOST_CKPT=/mnt/afs/oujingfeng/up/weights/c500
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
CARDS=0  # 四卡用 0,1,2,3
"${DOCKER[@]}" run --rm --pull=never -it -w /work --shm-size=16g \
  --device=/dev/dri --device=/dev/mxcd --group-add video -e CUDA_VISIBLE_DEVICES="$CARDS" \
  "${DATA_ARGS[@]}" --mount "type=bind,src=$WORK,dst=/work" \
  -e PLATFORM=metax_cuda --entrypoint /bin/bash "$IMAGE"
```

在容器里执行以下命令，再按 [README 的厂商基础镜像步骤安装 UP](../../README.md#安装)。

```bash
# 安装系统库并启用 MACA 编译工具。
sed -i 's|http://mirrors.aliyun.com|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/ubuntu.sources
apt-get update -o APT::Update::Error-Mode=any
apt-get install -y --no-install-recommends git libgl1
export PLATFORM=metax_cuda CUDA_HOME=/opt/maca/tools/cu-bridge MAX_JOBS=4 MPLBACKEND=Agg
```

## 验证环境

```bash
python -c 'from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform)'
python -m up prepare --help
python -c 'import torch; from up.platform.metax_cuda import _C, _fusion, _fpn, _pap_rank; print(_pap_rank.pap_rank)'
```

应显示 `metax_cuda` 和 `prepare` 帮助，且 4 个扩展均导入成功。从源码构建时需按上文设置 MACA cuBridge 的 `CUDA_HOME`。

检查通过后使用[外部权重推理](../../README.md#推理)，或[检查数据](DATA.md#已有数据)并[训练](../../README.md#训练)。

<details>
<summary>可选，用仓库中的 Dockerfile 构建包含 UP 的开发镜像</summary>

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 \
  --build-arg PLATFORM=metax_cuda --build-arg PYTHON_PREFIX=/opt/conda \
  -t up-multivendor:c500-local .
```

</details>

# 沐曦 C500 训练镜像

## 环境要求

需要 Linux、沐曦驱动和 Docker。默认使用沐曦提供的 PyTorch 基础镜像；已取得项目镜像包时，改用[复用预装镜像](#复用预装镜像)。请在服务器的同一个 Bash 终端中准备并启动镜像。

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

原实验的仓库摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。若出现 `pull access denied` 或 `token is expired`，回到下载页更新凭据，再登录拉取。成功后直接[启动容器](#选卡并启动容器)。

## 复用预装镜像

<details>
<summary>可选：导入项目提供的 C500 镜像，替代上面的厂商拉取步骤</summary>

先执行[设置路径](#设置路径)，再进入项目交付目录。镜像包含 UP、沐曦专用算子和四份 C500 训练权重。已导入镜像时可跳过校验和加载。

```bash
IMAGE=up-multivendor:c500-20261225.1
ARCHIVE=up-multivendor-c500-20261225.1.tar.gz
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  sha256sum -c "$ARCHIVE.sha256" && "${DOCKER[@]}" load -i "$ARCHIVE"
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
```

需要训练数据时先[挂载已有数据](#挂载已有数据)，然后[选卡并启动容器](#选卡并启动容器)。单图推理可直接启动容器，运行[内置权重示例](../../README.md#推理)。结果保存在服务器的 `$HOME/up-work/runs/` 下。

</details>

## 挂载已有数据

只用单张图片和现有权重推理时，可跳过这一步。要训练或使用验证集，在**启动容器前**选择下列一种挂载方式。已启动的容器需要重新创建，先保存容器内未放在 `/work` 下的文件。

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
CARDS=0  # 四卡用 0,1,2,3
"${DOCKER[@]}" run --rm --pull=never -it -w /work --shm-size=16g \
  --device=/dev/dri --device=/dev/mxcd --group-add video -e CUDA_VISIBLE_DEVICES="$CARDS" \
  "${DATA_ARGS[@]}" --mount "type=bind,src=$WORK,dst=/work" \
  -e PLATFORM=metax_cuda --entrypoint /bin/bash "$IMAGE"
```

厂商基础镜像：在容器里执行以下命令，再按 [README 安装 UP](../../README.md#安装)。预装镜像直接[验证环境](#验证环境)。已挂载数据时，在容器内按[已有数据](DATA.md#已有数据)检查所选模型。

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

应显示 `metax_cuda` 和 `prepare` 帮助，且全部扩展导入成功。沐曦构建需要 MACA cuBridge。先设置 `export CUDA_HOME=/opt/maca/tools/cu-bridge MAX_JOBS=4`。使用旧镜像时，如缺少扩展，请按 [README 安装当前源码](../../README.md#安装)，再验证。通过后[准备数据](../../README.md#下载数据与初始权重)。

<details>
<summary>从源码重建镜像</summary>

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 \
  --build-arg PLATFORM=metax_cuda --build-arg PYTHON_PREFIX=/opt/conda \
  -t up-multivendor:c500-local .
```

</details>

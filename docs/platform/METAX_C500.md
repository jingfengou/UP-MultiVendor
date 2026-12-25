# 沐曦 C500 训练镜像

## 环境要求

需要 Linux、沐曦驱动和 Docker。默认使用沐曦提供的 PyTorch 基础镜像；已取得项目镜像包时，改用[复用预装镜像](#复用预装镜像)。请在服务器的同一个 Bash 终端中准备并启动镜像。

## 设置路径

```bash
mx-smi
# 选择本机有足够空间的工作目录，容器内统一使用 /work。
WORK="$HOME/up-work"
mkdir -p "$WORK"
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

先执行[设置路径](#设置路径)。从项目交付目录取得下列归档及同名 `.sha256` 文件。原共享目录为 `/mnt/afs/oujingfeng/up/images`，也可将 `BUNDLE` 改为本地交付目录。已导入镜像时不需要归档。

```bash
BUNDLE=/mnt/afs/oujingfeng/up/images
IMAGE=up-multivendor:c500-20261212.1
ARCHIVE=up-multivendor-c500-20261212.1.tar.gz
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$BUNDLE" && sha256sum -c "$ARCHIVE.sha256" && "${DOCKER[@]}" load -i "$ARCHIVE")
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
```

确认导入成功后，使用下方同一条启动命令。归档标记是项目镜像版本，不是厂商仓库的公开标签。

</details>

## 选卡并启动容器

```bash
CARDS=0  # 四卡用 0,1,2,3
"${DOCKER[@]}" run --rm --pull=never -it -w /work --shm-size=16g \
  --device=/dev/dri --device=/dev/mxcd --group-add video -e CUDA_VISIBLE_DEVICES="$CARDS" \
  --mount "type=bind,src=$WORK,dst=/work" \
  -e PLATFORM=metax_cuda --entrypoint /bin/bash "$IMAGE"
```

厂商基础镜像：在容器里执行以下命令，再按 [README 安装 UP](../../README.md#安装)。预装镜像直接[验证环境](#验证环境)。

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

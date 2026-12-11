# 沐曦 C500 训练镜像

在已安装厂商驱动、挂载共享 AFS 的服务器执行。两种环境选一种。

## 设置路径

```bash
# 指定共享数据目录和自己的运行目录。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"
mkdir -p "$UP_ROOT"
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
```

## 使用已有环境

```bash
# 首次使用时校验并导入镜像。
IMAGE=up-multivendor:c500-20261211.2
ARCHIVE="up-multivendor-c500-20261211.2.tar.gz"
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$DATA_ROOT/images" || exit 1
   sha256sum -c "$ARCHIVE.sha256" || exit 1
   "${DOCKER[@]}" load -i "$ARCHIVE") || exit 1
fi
```

## 创建新环境

```bash
# 获取自带 MACA 和 PyTorch 的厂商基础镜像。
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  "${DOCKER[@]}" pull "$IMAGE" || exit 1
fi
```

## 选卡并启动

```bash
mx-smi
CARDS=0  # 四卡用 0,1,2,3
"${DOCKER[@]}" run --rm --pull=never -it --shm-size=16g \
  --device=/dev/dri --device=/dev/mxcd --group-add video -e CUDA_VISIBLE_DEVICES="$CARDS" \
  --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT,readonly" \
  --mount "type=bind,src=$UP_ROOT,dst=$UP_ROOT" \
  -e DATA_ROOT="$DATA_ROOT" -e UP_ROOT="$UP_ROOT" --entrypoint /bin/bash "$IMAGE"
```

**已有环境**进入容器后执行 Quickstart 的[准备源码和配置](../../README.md#准备源码和配置)，然后直接[选择模型](../../README.md#选择模型)，跳过两处安装。

**新环境**进入容器后先执行以下命令，再从[准备源码和配置](../../README.md#准备源码和配置)开始按顺序安装并运行。

```bash
# 安装系统库并启用 MACA 编译工具。
sed -i 's|http://mirrors.aliyun.com|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/ubuntu.sources
apt-get update -o APT::Update::Error-Mode=any
apt-get install -y --no-install-recommends git libgl1
export PLATFORM=metax_cuda CUDA_HOME=/opt/maca/tools/cu-bridge MPLBACKEND=Agg
```

## 从源码重建镜像

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 \
  --build-arg PLATFORM=metax_cuda --build-arg PYTHON_PREFIX=/opt/conda \
  -t up-multivendor:c500-local .
```

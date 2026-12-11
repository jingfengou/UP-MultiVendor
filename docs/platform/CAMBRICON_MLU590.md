# 寒武纪 MLU590 训练镜像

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
IMAGE=up-multivendor:mlu590-20261211.2
ARCHIVE="up-multivendor-mlu590-20261211.2.tar.gz"
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$DATA_ROOT/images" || exit 1
   sha256sum -c "$ARCHIVE.sha256" || exit 1
   "${DOCKER[@]}" load -i "$ARCHIVE") || exit 1
fi
```

## 创建新环境

```bash
# 使用带 PyTorch 和 torch_mlu 的厂商基础镜像。
IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312
ARCHIVE=cambricon-pytorch-v26.06.0.tar.gz
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$DATA_ROOT/images" || exit 1
   sha256sum -c "$ARCHIVE.sha256" || exit 1
   "${DOCKER[@]}" load -i "$ARCHIVE") || exit 1
fi
```

## 选卡并启动

```bash
cnmon
CARDS=(0)  # 四卡用 (0 1 2 3)，按实际分配的物理卡号填写
DEVICES=(--device /dev/cambricon_ctl)
for logical in "${!CARDS[@]}"; do
  physical=${CARDS[$logical]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  DEVICES+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done
"${DOCKER[@]}" run --rm --pull=never -it --shm-size=64g --ulimit nofile=65536:65536 \
  "${DEVICES[@]}" \
  --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT,readonly" \
  --mount "type=bind,src=$UP_ROOT,dst=$UP_ROOT" \
  -e DATA_ROOT="$DATA_ROOT" -e UP_ROOT="$UP_ROOT" --entrypoint /bin/bash "$IMAGE" --norc
```

**已有环境**进入容器后执行 Quickstart 的[准备源码和配置](../../README.md#准备源码和配置)，然后直接[选择模型](../../README.md#选择模型)，跳过两处安装。

**新环境**进入容器后先执行以下命令，再从[准备源码和配置](../../README.md#准备源码和配置)开始按顺序安装并运行。

```bash
# 激活镜像内的 PyTorch 环境。
source /torch/venv3/pytorch/bin/activate
export PLATFORM=cambricon_mlu MPLBACKEND=Agg
```

## 从源码重建镜像

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312 \
  --build-arg PLATFORM=cambricon_mlu --build-arg PYTHON_PREFIX=/torch/venv3/pytorch \
  -t up-multivendor:mlu590-local .
```

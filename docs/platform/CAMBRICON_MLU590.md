# 寒武纪 MLU590 训练镜像

## 加载镜像

在已安装厂商驱动、挂载共享 AFS 的服务器执行。镜像包含 UP、厂商 PyTorch、系统库和 YOLO26s 依赖。

```bash
# 指定共享数据目录和自己的运行目录。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work-$(id -un)}"
mkdir -p "$UP_ROOT"

# 首次使用时校验并导入镜像。
IMAGE=up-multivendor:mlu590-20261211.2
ARCHIVE="up-multivendor-mlu590-20261211.2.tar.gz"
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$DATA_ROOT/images" && sha256sum -c "$ARCHIVE.sha256" && "${DOCKER[@]}" load -i "$ARCHIVE") || exit 1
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
  -e DATA_ROOT="$DATA_ROOT" -e UP_ROOT="$UP_ROOT" "$IMAGE" bash
```

在容器中继续 [Quickstart · 选择模型](../../README.md#选择模型)。

## 从源码重建镜像

在已有厂商基础镜像的服务器，从仓库根目录执行。

```bash
"${DOCKER[@]}" build -f containers/Dockerfile \
  --build-arg BASE_IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312 \
  --build-arg PLATFORM=cambricon_mlu --build-arg PYTHON_PREFIX=/torch/venv3/pytorch \
  -t up-multivendor:mlu590-local .
```

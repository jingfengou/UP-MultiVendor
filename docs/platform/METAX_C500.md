# 沐曦 C500 安装与运行

以下以 YOLOX-S 和 COCO 2017 为例。四卡训练和验证使用同一份配方，单图推理使用一张卡。

## 1. 在宿主机获取镜像和代码

运行 `mx-smi` 确认宿主机驱动能识别 C500。登录[沐曦开发者平台](https://developer.metax-tech.com/softnova/docker?chip_name=%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=pytorch&frame_version=2.10&python_version=3.12)，选择下方版本并获取拉取凭据。以下 Docker 命令使用同一宿主机账号执行。

```bash
mx-smi
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
sudo docker login cr.metax-tech.com
sudo docker pull "$IMAGE"
sudo docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

实验镜像摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。本机已有该摘要时可直接启动容器。遇到 `pull access denied` 或 `token is expired` 时，使用开发者平台当前提供的凭据重新登录。

从 README 已经克隆项目的用户直接在 `up-work` 目录继续。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

## 2. 启动容器

在宿主机的 `up-work` 目录执行。需要复用文件时先设置 `COCO_HOST` 或 `CKPT_HOST` 为实际绝对路径。COCO 目录应包含 `train2017/`、`val2017/` 和 `annotations/`。checkpoint 使用 UP 训练得到的 `ckpt_best.pth`。

```bash
mkdir -p up-bench/{data/coco,src}
# 可选：按已有文件取消以下对应行的注释
# COCO_HOST=/data/coco
# CKPT_HOST=/models/yolox-s/ckpt_best.pth
mounts=()
if [[ -n ${COCO_HOST:-} ]]; then
  mounts+=(--mount "type=bind,src=$COCO_HOST,dst=/work/up-bench/data/coco,readonly")
fi
if [[ -n ${CKPT_HOST:-} ]]; then
  mounts+=(--mount "type=bind,src=$CKPT_HOST,dst=/models/yolox-s.pth,readonly")
fi

CARDS=0,1,2,3  # 替换成分配给本任务的四张卡
sudo docker run -it --name up-c500 \
  --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  --mount "type=bind,src=$PWD,dst=/work" "${mounts[@]}" \
  -w /work/UP-MultiVendor -e PLATFORM=metax_cuda \
  -e CUDA_HOME=/opt/maca/tools/cu-bridge -e CUDA_VISIBLE_DEVICES="$CARDS" \
  "$IMAGE" bash
```

## 3. 在容器内安装 UP

```bash
apt-get update && apt-get install -y git curl unzip util-linux build-essential \
  libgl1 libglib2.0-0t64 ca-certificates
/opt/conda/bin/python3 -m venv --system-site-packages .venv-metax_cuda
source .venv-metax_cuda/bin/activate
TASK=yolox-s
bash scripts/main_experiment.sh install "$TASK"
python -c 'import torch; from up.platform.metax_cuda import _C; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))'
```

虚拟环境沿用镜像自带的沐曦 PyTorch。安装脚本负责编译 UP 的 C500 算子。退出后，在宿主机用 `sudo docker start -ai up-c500` 回到同一容器，再执行 `cd /work/UP-MultiVendor && source .venv-metax_cuda/bin/activate`。

## 4. 准备 COCO 并训练

**首次下载**。在容器内运行下列命令，脚本获取配套源码、COCO 图片和标注，并解压到 `/work/up-bench/data/coco`。

```bash
bash scripts/main_experiment.sh prepare yolox-s
```

**复用已挂载的 COCO**。跳过 `prepare`，先检查输入文件。

```bash
ls -d /work/up-bench/data/coco/{train2017,val2017}
ls /work/up-bench/data/coco/annotations/instances_{train2017,val2017}.json
```

上述两种方式任选其一，然后从仓库根目录训练。

```bash
ln -sT /work/up-bench/data/coco coco
CONFIG=configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml
bash scripts/train.sh 4 "$CONFIG" --opts runtime.platform "$PLATFORM"
```

最佳权重保存在仓库根目录下的 `outputs/checkpoints/ckpt_best.pth`。其他任务可选 `resnet50`、`detr`、`yolo26-det` 或 `yolo26-cls`。在可写的 `up-bench` 中对所选任务执行 `install` 和 `prepare`，YOLO26 检测还要写入标签和 `coco.yaml`。分类任务下载 ImageNet 前需要在 Hugging Face 获得 ILSVRC/imagenet-1k 访问权限，并在容器内执行 `hf auth login`。[各任务的数据与初始权重](MAIN_EXPERIMENTS.md)

## 5. 用已有权重预测或验证

```bash
CHECKPOINT=outputs/checkpoints/ckpt_best.pth  # 使用挂载的权重时改为 /models/yolox-s.pth
CONFIG=configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml
INPUT=/work/up-bench/data/coco/val2017/000000397133.jpg
bash scripts/inference.sh "$CONFIG" "$CHECKPOINT" "$INPUT" \
  --vis_dir /work/predictions --opts runtime.platform "$PLATFORM"
```

检测结果写到宿主机 `up-work/predictions/000000397133.pdf`。以下命令用同一份权重做四卡全量 COCO 验证。

```bash
bash scripts/main_experiment.sh evaluate yolox-s "$CHECKPOINT"
```

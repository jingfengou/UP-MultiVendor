# 沐曦 C500 安装与运行

从[主实验配置表](MAIN_EXPERIMENTS.md)选择模型对应的 YAML。以下用 YOLOX-S 和 COCO 2017 演示四卡训练、图片推理和评分。

## 1. 下载镜像和代码

运行 `mx-smi` 查看显卡。看到 C500 后，从[沐曦开发者平台](https://developer.metax-tech.com/softnova/docker?chip_name=%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=pytorch&frame_version=2.10&python_version=3.12)获取镜像仓库的登录凭据，然后拉取镜像。

```bash
mx-smi
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
sudo docker login cr.metax-tech.com
sudo docker pull "$IMAGE"
sudo docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

实验镜像摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。本机已有该摘要时可直接启动容器。遇到 `pull access denied` 或 `token is expired` 时，使用开发者平台当前提供的凭据重新登录。

如果已经按 README 克隆了项目，进入 `up-work` 后直接执行第 2 节。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 --branch feat/mlu590-adapter https://github.com/jingfengou/UP-MultiVendor.git
```

## 2. 启动容器

在 `up-work` 目录启动容器。已有 COCO 数据时，把 `COCO_HOST` 设为包含 `train2017/`、`val2017/` 和 `annotations/` 的目录绝对路径。已有 UP 权重时，把 `CKPT_HOST` 设为 `ckpt_best.pth` 的绝对路径。

```bash
mkdir -p up-bench/data/coco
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
apt-get update && apt-get install -y git curl unzip build-essential \
  libgl1 libglib2.0-0t64 ca-certificates
/opt/conda/bin/python3 -m venv --system-site-packages .venv-metax_cuda
source .venv-metax_cuda/bin/activate
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
python -m pip install --no-build-isolation --no-deps -e .
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
python -c 'import torch; from up.platform.metax_cuda import _C; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))'
```

退出容器后，用 `sudo docker start -ai up-c500` 重新进入，再运行 `cd /work/UP-MultiVendor && source .venv-metax_cuda/bin/activate` 激活环境。

## 4. 准备 COCO 2017

下载 2017 年的训练图片、验证图片和实例标注，解压到 `/work/up-bench/data/coco/`。[COCO 官方下载页](https://cocodataset.org/#download)

## 5. 四卡训练

YOLOX-S 的 YAML 从当前目录下的 `coco/` 读取数据，并把权重写入 `outputs/checkpoints/`。在新实验目录中运行，训练轮数、每卡 batch 和混合精度均取自 YAML。

```bash
CONFIG=/work/UP-MultiVendor/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml
mkdir -p /work/up-bench/runs
RUN=$(mktemp -d /work/up-bench/runs/yolox-s.XXXXXX)
cd "$RUN"
ln -s /work/up-bench/data/coco coco
python -m up train --config "$CONFIG" --ng 4 --launch pytorch \
  --opts runtime.platform "$PLATFORM"
```

## 6. 单图推理

用已挂载的 UP checkpoint 可直接运行本节。使用刚训练的权重时，将 `CHECKPOINT` 设为 `"$RUN/outputs/checkpoints/ckpt_best.pth"`。图片可换成自己的文件。

```bash
CHECKPOINT=/models/yolox-s.pth
CONFIG=/work/UP-MultiVendor/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml
INPUT=/work/up-bench/data/coco/val2017/000000397133.jpg
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$INPUT" \
  --output /work/predictions/single.jsonl --vis_dir /work/predictions --opts runtime.platform "$PLATFORM"
```

## 7. 批量推理

```bash
COCO_ROOT=/work/up-bench/data/coco
python -m up inference --config "$CONFIG" --ckpt "$CHECKPOINT" \
  --img_path "$COCO_ROOT/val2017" --batch-size 8 --output /work/predictions/val.jsonl \
  --opts runtime.platform "$PLATFORM"
```

## 8. 计算 COCO AP

```bash
python -m up eval coco --predictions /work/predictions/val.jsonl \
  --annotations "$COCO_ROOT/annotations/instances_val2017.json"
```

# 昇腾 910B 安装与运行

在昇腾 910B 上安装一次 UP，即可通过任务 YAML 选择模型和数据集。下面以目标检测和图像分类为例，使用同一组命令训练、推理和评分。

## 1. 下载镜像和代码

运行 `npu-smi info` 查看显卡和分配的物理卡号，然后拉取官方 CANN 8.5.0 镜像。

```bash
npu-smi info
IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
sudo docker pull "$IMAGE"
sudo docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

实验镜像摘要为 `sha256:3faee0835b3900a2a77dbe02775fd34bc521d12e23eb8603f9c9f16013a9d015`（`linux/amd64` 为 `sha256:2dd3461307d039ccb83c8185ab888f27eefa149171fff02cf704b45088c43b22`）。已有相同摘要的镜像可跳过拉取。

如果已经按 README 克隆了项目，进入 `up-work` 后直接执行第 2 节。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

## 2. 启动容器

在 `up-work` 目录执行。`DATA_DIR` 下可存放多个数据集，`WEIGHTS_DIR` 用于存放已有的 UP 权重。已有目录可直接填绝对路径。

```bash
DATA_DIR="$PWD/data"
WEIGHTS_DIR="$PWD/weights"
NPU_IDS=(0 1 2 3)  # 按实际分配的物理卡号填写
mkdir -p "$DATA_DIR" "$WEIGHTS_DIR"

devices=(--device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc)
for id in "${NPU_IDS[@]}"; do
  devices+=(--device="/dev/davinci$id")
done

sudo docker run -it --name up-910b --shm-size=16g \
  "${devices[@]}" \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  --mount "type=bind,src=$PWD,dst=/work" \
  --mount "type=bind,src=$DATA_DIR,dst=/datasets" \
  --mount "type=bind,src=$WEIGHTS_DIR,dst=/weights,readonly" \
  -w /work/UP-MultiVendor -e PLATFORM=ascend_npu \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 -e HCCL_EXEC_TIMEOUT=1800 \
  -e OMP_NUM_THREADS=1 \
  "$IMAGE" bash
```

若宿主机已配置 Ascend Docker Runtime，可用 `--runtime=ascend -e ASCEND_VISIBLE_DEVICES=0,1,2,3` 替代手动挂载 `/dev/davinci*` 与驱动目录。

## 3. 在容器内安装 UP

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
apt-get update && apt-get install -y git curl unzip build-essential \
  libgl1 libglib2.0-0 ca-certificates
python3.11 -m venv .venv-ascend_npu
source .venv-ascend_npu/bin/activate
python -m pip install --no-deps torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install filelock typing-extensions sympy networkx jinja2 fsspec pillow \
  'numpy==1.26.4' attrs cloudpickle decorator ml-dtypes psutil absl-py tornado \
  torch-npu==2.7.1.post2
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
UP_BUILD_PLATFORM=auto MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

退出容器后，用 `sudo docker start -ai up-910b` 重新进入，再运行 `cd /work/UP-MultiVendor && source /usr/local/Ascend/ascend-toolkit/set_env.sh && source .venv-ascend_npu/bin/activate` 激活环境。

## 4. 选择任务，准备数据

在容器内创建本次实验目录。

```bash
UP_ROOT=/work/UP-MultiVendor
mkdir -p /work/runs
RUN=$(mktemp -d /work/runs/run.XXXXXX)
cd "$RUN"
```

选择一份任务 YAML，按其 `dataset` 配置放置数据和标注。以下两组设置任选一组。

**目标检测示例**　下载 COCO 数据集，放到 `/datasets/coco`。YOLOX-S 与 DETR（`configs/det/detr/detr_r50.yaml`）均通过当前目录下的 `coco/` 读取数据。[COCO 下载页](https://cocodataset.org/#download)

```bash
CONFIG="$UP_ROOT/configs/det/yolox/yolox_small.yaml"
ln -s /datasets/coco "$RUN/coco"
IMAGES=/datasets/coco/val2017
ANNOTATIONS=/datasets/coco/annotations/instances_val2017.json
EVALUATOR=coco
```

**图像分类示例**　将 ImageNet-1K 放到 `/datasets/imagenet`。ResNet50 的配置读取 `train/`、`val/` 和 `meta/` 下的训练、验证列表。每行标注为相对图片路径和类别编号。

```bash
CONFIG="$UP_ROOT/configs/cls/resnet/res50.yaml"
ln -s /datasets/imagenet "$RUN/images"
IMAGES=/datasets/imagenet/val
ANNOTATIONS=/datasets/imagenet/meta/val.txt
EVALUATOR=imagenet
```

使用自己的数据集时，在任务 YAML 中配置读取方式、训练与验证路径、类别数及类别映射。将 `CONFIG` 指向这份 YAML，`IMAGES` 指向验证图片目录，`ANNOTATIONS` 指向与评测器匹配的标注。`python -m up eval --help` 可以查看已注册的评测器。[自定义评测器](../FRAMEWORK.md#离线评分)

## 5. 训练

`NG` 为训练卡数，此处以四卡为例。每卡 batch、轮数和学习率取自所选 YAML。

```bash
NG=4
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch \
  --opts runtime.platform "$PLATFORM" saver.save_dir "$RUN/outputs/checkpoints"
```

## 6. 推理

用训练得到的权重预测整个验证集。已有 UP 权重时，可跳过训练，将 `CHECKPOINT` 指向 `/weights/` 下与模型匹配的文件。

```bash
CHECKPOINT="$RUN/outputs/checkpoints/ckpt_best.pth"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$IMAGES" --batch-size 8 \
  --output "$RUN/val.jsonl" --opts runtime.platform "$PLATFORM"
```

预测单张图片时，将 `--img_path` 换成图片路径，`--output` 换成 `"$RUN/single.jsonl"`。要保存可视化结果，在 `--opts` 前加上 `--vis_dir "$RUN/vis"`。

## 7. 评分

将整个验证集的预测和标注传给所选评测器。上面的检测示例计算 COCO AP，分类示例计算 Top-1 和 Top-5。

```bash
python -m up eval "$EVALUATOR" --predictions "$RUN/val.jsonl" --annotations "$ANNOTATIONS"
```

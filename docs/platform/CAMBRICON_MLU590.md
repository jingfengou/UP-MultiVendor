# 寒武纪 MLU590 安装与运行

下面用 ResNet-50 图像分类和 YOLOX-S 目标检测举例，在 MLU590 上完成四卡训练、推理和全量评测。示例使用 Bash，项目在 `/data1/UP-MultiVendor-main`，数据在 `/root/Datasets`。

## 1. 下载镜像和代码

服务器上需要安装 Docker 和与镜像匹配的寒武纪驱动。先运行 `cnmon` 查看卡的占用。已验证的项目镜像是 `zhangqiao-mlu590-classification:1.0`，包含 Ubuntu 24.04、Python 3.12、PyTorch 2.11.0 和 torch_mlu 1.33.1。

~~~bash
cnmon
IMAGE=zhangqiao-mlu590-classification:1.0

# 新服务器拿到镜像 tar 文件后，执行这一行
# docker load -i zhangqiao-mlu590-classification_1.0.tar

docker image inspect "$IMAGE" --format '{{.Id}}'
~~~

当前镜像 ID 为 `sha256:f9d20efa25abf30816bae8590ea8fd9e4d77d6cb81de0346879539441d4e3a1d`。需要把镜像给同事时，在已有镜像的服务器上执行 `docker save -o zhangqiao-mlu590-classification_1.0.tar "$IMAGE"`。如果公司把镜像放在镜像仓库里，按公司提供的地址执行 `docker pull`。

已有项目代码时，直接用 `/data1/UP-MultiVendor-main`。新服务器可以复制这份代码，也可以从公司提供的 MLU590 适配分支下载。

~~~bash
git clone --branch "${UP_MLU_BRANCH:?请先设置适配分支}" \
  "${UP_MLU_REPO:?请先设置项目仓库地址}" /data1/UP-MultiVendor-main
~~~

## 2. 启动容器

在服务器终端执行。把 `cards` 改成四张空闲卡的编号。例如填 `4 5 6 7`，这四张卡在容器里依次是 `mlu:0` 到 `mlu:3`。容器里的 `/work` 对应服务器上的 `/data1/UP-MultiVendor-runs`，日志、权重和评测结果会留在这里。

~~~bash
UP_SRC=/data1/UP-MultiVendor-main
DATA_DIR=/root/Datasets
RUNS=/data1/UP-MultiVendor-runs
DEPS="$UP_SRC/outputs/resnet50-mlu590/packages"
cards=(0 1 2 3)
mkdir -p "$RUNS"

devices=(--device /dev/cambricon_ctl)
for logical in "${!cards[@]}"; do
  physical=${cards[$logical]}
  devices+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  devices+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done

deps_mount=()
if [ -d "$DEPS" ]; then
  deps_mount+=(--mount "type=bind,src=$DEPS,dst=/up-deps,readonly")
fi

docker run --rm -it --shm-size=64g --ulimit nofile=65536:65536 \
  "${devices[@]}" "${deps_mount[@]}" \
  --mount "type=bind,src=$UP_SRC,dst=/up-src,readonly" \
  --mount "type=bind,src=$DATA_DIR,dst=/datasets,readonly" \
  --mount "type=bind,src=$RUNS,dst=/work" \
  -w /work -e PLATFORM=cambricon_mlu \
  "$IMAGE" bash
~~~

如果需要断开 SSH 后继续训练，先在服务器上打开 `tmux`，再在里面启动容器。

## 3. 在容器里准备 UP 环境

先激活镜像自带的 PyTorch 环境，再把代码和依赖放到 Python 的搜索路径中。有 `/up-deps` 时直接使用其中的包。没有这个目录时，`pip` 会从配置的软件源安装依赖。离线交付时可把项目镜像和 `outputs/resnet50-mlu590/packages/` 一起复制过去。

~~~bash
source /torch/venv3/pytorch/bin/activate
export PYTHONPATH="/up-deps:/up-src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
set -o pipefail

if [ ! -d /up-deps ]; then
  python -m pip install -r /up-src/requirements/runtime.txt
fi

python - <<'PY'
import torch
import torch_mlu

print(torch.__version__, torch_mlu.__version__)
print(torch.mlu.get_device_name(0), torch.mlu.device_count())
assert torch.mlu.device_count() == 4
x = torch.ones(2, device="mlu:0", requires_grad=True)
x.square().sum().backward()
torch.mlu.synchronize()
torch.testing.assert_close(x.grad.cpu(), torch.full((2,), 2.0))
PY
~~~

## 4. 选择任务，准备数据

在容器里设置数据路径，再把 `TASK` 改成要跑的任务。

~~~bash
export UP_BENCH_ROOT=/work
export UP_IMAGENET_ROOT=/datasets/ImageNet2012
export COCO_ROOT=/datasets/COCO2017

TASK=resnet50
# TASK=yolox-s
~~~

| 任务 | 训练配置 | 数据要求 | 训练设置 |
| --- | --- | --- | --- |
| `resnet50` | [resnet50_fair_native.yaml](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K，包含 `train/`、`val/`、`meta/train.txt` 和 `meta/val.txt` | 四卡，每卡 batch 64，FP32，输入 224，90 轮 |
| `yolox-s` | [yolox_s_megvii_aligned.yaml](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017，包含 `train2017/`、`val2017/`、`annotations/instances_train2017.json` 和 `annotations/instances_val2017.json` | 四卡，每卡 batch 16，AMP，多尺度，300 轮 |

ImageNet 的标注文件每行包含一张图的相对路径和类别编号。YOLOX-S 通过运行目录下的 `coco/` 找到图片和标注，训练脚本会自动创建这个链接。

## 5. 训练

~~~bash
bash /up-src/scripts/main_experiment.sh run "$TASK" accuracy
~~~

终端会打印 `Run directory:`，例如 `/work/runs/cambricon_mlu/resnet50-AbCd1234`。目录里有 `train.log` 和本次实际使用的 `recipe-platform.yaml`。训练结束后，脚本会用 `outputs/checkpoints/ckpt_best.pth` 跑一次全量评测，结果写入 `eval.log`。

如果只想确认训练能跑起来，可以等 `train.log` 出现第一条带 `Epoch` 和 `batch_time` 的记录，再结束测试。刚启动时，多卡初始化和读数据可能要几分钟。

## 6. 推理

用新训练的权重时，把 `RUN` 设为第 5 节打印的目录，再设定配置和权重路径。

~~~bash
: "${RUN:?请把 RUN 设为训练时打印的目录}"
CONFIG="$RUN/recipe-platform.yaml"
BEST="$RUN/outputs/checkpoints/ckpt_best.pth"
~~~

已有权重时，可以跳过第 5 节，执行下面这段设置。

~~~bash
case "$TASK" in
  resnet50)
    MODEL_RUN=/up-src/outputs/resnet50-fair-accuracy-mlu590/runs/cambricon_mlu/resnet50-3w2A45yI
    CONFIG="$MODEL_RUN/recipe-platform.yaml"
    BEST="$MODEL_RUN/outputs/checkpoints/ckpt_best.pth"
    ;;
  yolox-s)
    MODEL_RUN=/up-src/outputs/yolox-s-megvii-mlu590/full
    CONFIG="$MODEL_RUN/yolox-s.yaml"
    BEST="$MODEL_RUN/outputs/checkpoints/ckpt_best.pth"
    ;;
esac
~~~

配置好 `CONFIG` 和 `BEST` 后，用容器里的 `mlu:0` 跑单张图片。结果写到 `/work` 下新建的目录。

~~~bash
OUT=$(mktemp -d "$UP_BENCH_ROOT/${TASK}-inference.XXXXXX")
cd "$OUT"
export UP_FAIR_OUTPUT_ROOT="$OUT/outputs"

case "$TASK" in
  resnet50)
    read -r image_rel _ < "$UP_IMAGENET_ROOT/meta/val.txt"
    IMAGE_PATH="$UP_IMAGENET_ROOT/val/$image_rel"
    ;;
  yolox-s)
    ln -s "$COCO_ROOT" "$OUT/coco"
    IMAGE_PATH="$COCO_ROOT/val2017/000000000139.jpg"
    ;;
esac

bash /up-src/scripts/inference.sh "$CONFIG" "$BEST" "$IMAGE_PATH" \
  --vis_dir "$OUT/predictions" \
  --opts runtime.expected_world_size 1 2>&1 | tee "$OUT/inference.log"
~~~

推理图片在 `$OUT/predictions/`。把 `IMAGE_PATH` 换成图片目录即可逐张推理。

## 7. 评测

想对已有权重单独跑一次全量评测时，沿用第 6 节设置的 `BEST`，执行以下命令。

~~~bash
bash /up-src/scripts/main_experiment.sh evaluate "$TASK" "$BEST"
~~~

在终端新打印的运行目录里查看 `eval.log`。ResNet-50 的 `top1` 和 `top5` 已是百分数。YOLOX-S 的 `bbox.AP` 是 COCO AP50:95，填百分数时乘以 100。

其他模型和训练效率实验见 [主实验指南](MAIN_EXPERIMENTS.md)。

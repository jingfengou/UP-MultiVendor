# 昇腾 910B 环境

在 Linux 服务器上直接使用 Python 环境。以下以 x86_64、CANN 8.5.0 和 Python 3.11 为例。服务器需安装配套的昇腾驱动、CANN、Python（含 `venv`）、Git 和 OpenCV 需要的 `libGL`、GLib。未安装 CANN 时，从[昇腾社区下载中心](https://www.hiascend.com/developer/download/community/result?module=cann)获取适配 910B 的 Toolkit 和算子包，或选择已配好 CANN 的实例。

## 加载 CANN

在服务器终端执行。若安装位置不同，按实际路径修改驱动库和 `set_env.sh` 的位置。保留调度器分配的可见设备。

```bash
WORK="$HOME/up-work"
mkdir -p "$WORK"
cd "$WORK"
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg

# 加载 CANN 并检查设备。
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
```

已有项目共享环境访问权限时，可跳到[复用预装环境](#复用预装环境)。

## 新建个人环境

下面使用 CPU 版 PyTorch 配合 `torch-npu`，训练计算由 NPU 执行。重新登录后，先[加载 CANN](#加载-cann)，再运行 `source .venv-910b/bin/activate`，无需重复安装。

```bash
python3.11 -m venv .venv-910b
source .venv-910b/bin/activate
python -m pip install torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy==1.26.4' attrs cloudpickle decorator ml-dtypes psutil \
  absl-py tornado torch-npu==2.7.1.post2
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

按 [README 安装 UP](../../README.md#安装)。已安装[运行依赖](../../requirements/runtime.txt)时，也可以下载源码后用下方离线命令安装。

<details>
<summary>使用本地离线依赖</summary>

```bash
# 在源码目录的上一级执行。
python -m pip install ./UP-MultiVendor --no-build-isolation --no-index \
  --find-links /path/to/pypi-wheels
```

</details>

## 复用预装环境

<details>
<summary>可选：在已挂载项目共享目录的兼容 910B 实例中激活环境</summary>

先按上文[加载 CANN](#加载-cann)。预装环境依赖服务器上的 Python 3.11、PyTorch 和 torch-npu，需挂载项目共享目录及原有的基础 Python 环境。

```bash
ENV=/data/oujingfeng/up/environments/ascend-910b-20261214
source "$ENV/bin/activate"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

预装的 UP 版本较早。在工作目录执行以下命令。已有当前版本的 `./UP-MultiVendor/` 源码时跳过第一行。

```bash
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
python -m pip install ./UP-MultiVendor --no-build-isolation --no-deps \
  --target "$PWD/up-site"
export PYTHONPATH="$PWD/up-site${PYTHONPATH:+:$PYTHONPATH}"
python -m up prepare --help
```

首次安装请使用空的 `up-site/` 目录。再次激活环境后，回到同一工作目录，重新执行上面的 `export PYTHONPATH`。

已挂载项目共享盘时，设置训练数据目录，然后按[已有数据](DATA.md#已有数据)检查所选模型。单图推理可跳过数据集检查。YOLO26s 仍需指定源码路径。

```bash
export DATA_ROOT=/data/oujingfeng/up
```

</details>

## 验证环境

```bash
python -c 'from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform)'
python -m up prepare --help
```

确认输出 `ascend_npu` 和 `prepare` 帮助。尚未准备数据时，继续[下载数据与初始权重](../../README.md#下载数据与初始权重)。

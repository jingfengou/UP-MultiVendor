# 新显卡接入

新平台接入后，训练、验证和推理继续使用 UP 的公共入口，通过 `runtime.platform` 选择设备。适配分为运行时、专用算子和平台注册三部分。

| 位置 | 需要适配的内容 |
| --- | --- |
| [RuntimeBackend](../../up/runtime/backend.py) | 设备、AMP、显存、随机数、计算库选项和 SyncBN |
| [NativeOps](../../up/platform/native.py) | 模型使用的 UP 专用算子 |
| [检测 NMS](../../up/platform/ops.py) | 连续坐标 NMS 的平台路由 |
| 平台插件 | 注册平台名称、设备类型、通信后端和算子实现 |

## 1. 准备厂商环境

安装与驱动匹配的 PyTorch、TorchVision、SDK 和设备插件。厂商 PyTorch 负责 Tensor、卷积、矩阵乘法、autograd 和分布式通信；UP 适配层使用这些能力。没有 PyTorch 设备后端的平台，需要先完成设备注册、存储、拷贝、算子派发、stream 和 autograd 接入。

在厂商环境中安装 UP：

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

专用内核由各平台单独构建。仓库的 `UP_BUILD_PLATFORM` 支持 `nvidia` 和 `metax_cuda`；其他平台的编译器、源码和构建命令放在各自适配包中。

## 2. 实现 RuntimeBackend

继承 [up/runtime/backend.py](../../up/runtime/backend.py) 中的 `RuntimeBackend`。父类按注册信息导入设备插件，取得 `torch.<device_type>`，选择通信后端。API 兼容时可直接继承；有差异时覆盖对应方法。

| 方法 / 属性 | 需要满足的接口 |
| --- | --- |
| `__init__(platform, *, purpose="training")` | 调用父类；需要时将 `module` 换成兼容厂商 SDK 的 adapter；`purpose` 为 `training` 或 `inference` |
| `set_device(local_rank)` | 绑定当前进程可见的逻辑卡，在模型和通信初始化前调用 |
| `device` | 返回当前进程的 `torch.device` |
| `module` | 提供下表中的设备、内存、同步和随机数服务 |
| `amp` | 提供 `autocast(enabled=...)` 和 `GradScaler(enabled=...)` |
| `memory_available(device, needed_memory, reserve_bytes)` | 按总显存、已分配显存和预留量判断容量，返回 `bool`；输入单位为 byte |
| `configure_dnn(options=None, legacy_nocudnn=None)` | 将 `enabled`、`benchmark`、`deterministic`、`allow_tf32` 映射到本平台计算库 |
| `sync_batch_norm(input, weight, bias, mean, variance, eps, momentum, group)` | 返回归一化结果，更新运行统计，保留输入/仿射参数梯度及指定进程组 |

`module` 和 `amp` 需要提供的函数：

| 服务 | 函数 |
| --- | --- |
| 设备 | `is_available()`、`device_count()`、`current_device()`、`set_device(index)`、`get_device_properties(index).total_memory`、`get_device_name(device)` |
| 显存 | `memory_allocated(device=None)`、`max_memory_allocated(device=None)`、`reset_peak_memory_stats()`、`empty_cache()`；显存值单位为 byte |
| 同步 | `synchronize()`，等待当前设备完成执行 |
| 随机数 | `manual_seed(seed)`、`get_rng_state()`、`set_rng_state(state)`；保存和恢复本平台 RNG 状态 |
| AMP | `autocast(enabled=...)`；GradScaler 的 `scale`、`step`、`update`、`state_dict`、`load_state_dict`，包括溢出跳步和恢复状态 |

通信沿用 `torch.distributed`，平台注册时填写厂商已注册的 backend 名称。`RuntimeBackend.native_ops` 的创建和缓存由公共代码完成。

当前父类的显式 DNN 策略实现面向 CUDA 兼容环境。MLU/NPU 使用默认策略时可在 YAML 设 `runtime.dnn: {}`；需要复现带显式 DNN 选项的配方时，在各自 `configure_dnn` 中实现对应策略。现有运行时示例：[MLU](../../up/platform/cambricon_mlu/runtime.py)、[NPU](../../up/platform/ascend_npu/runtime.py)。

## 3. 实现专用算子

继承 [NativeOps](../../up/platform/native.py)，按目标模型需要实现下列方法。父类的 docstring 给出完整签名、输入输出、dtype、坐标、空输入和反向要求；[NVIDIA 实现](../../up/platform/nvidia/native_ops.py)与[原内核](../../up/extensions/csrc/)可作为参考。

| 操作 | 方法 | 主要语义 |
| --- | --- | --- |
| 区域采样与可变形卷积 | `roi_align`、`psroi_align`、`psroi_pool`、`deform_conv` | 区域坐标、采样方式和特征梯度；DCNv1 还包含 offset、weight 梯度 |
| 二维框 | `naive_nms`、`overlap` | 原 UP 的坐标偏移、排序和索引规则；无反向 |
| Focal loss | `sigmoid_focal`、`softmax_focal`、`cross_focal` | 标签编码、归一化、输出及 logits 梯度 |
| 三维框 | `bev_iou`、`iou3d`、`nms3d`、`nms3d_normal` | 旋转框重叠和索引；`iou3d` 保留原有高度、体积梯度 |
| 点云 | `points_in_boxes`、`roiaware`、`roipoint` | 点与框的归属、采样和池化；`roiaware` 提供特征反向 |

可以显式复用 [torch_native.py](../../up/platform/torch_native.py) 中的 `naive_nms`、`overlap`、`sigmoid_focal`，其余方法使用厂商算子或自写内核。未使用的方法继续继承父类；`capabilities()` 可以查看各方法是否已经绑定。

### 连续坐标 NMS

YOLOX、YOLO11 的检测后处理调用 [up.platform.ops.nms](../../up/platform/ops.py)：

```python
nms(boxes, scores, threshold)
```

输入为 `boxes[N, 4]`（xyxy）和同设备的 `scores[N]`，输出为同设备 `int64` 原框索引。按分数降序保留框，IoU 大于阈值时抑制，没有 `+1` 坐标偏移和反向。

新注册的平台默认走共享的 `torch_native.continuous_nms`。需要专用内核时，在平台目录实现 `nms.py`，并在 `up/platform/ops.py::nms` 中接入该平台分支，参考 [C500](../../up/platform/metax_cuda/nms.py) 和 [MLU](../../up/platform/cambricon_mlu/nms.py)。`register_native_ops` 注册的是带 `offset` 参数的 `NativeOps.naive_nms` 等方法，不改变连续坐标 NMS 的路由。

## 4. 注册并加载平台

外部插件可以直接使用现有注册接口。将下面内容保存为 `/opt/up_plugins/acme_backend.py`，把平台名、设备类型、通信 backend 和扩展名替换为厂商实际提供的值：

```python
from up.platform import torch_native
from up.platform.native import NativeOps, register_native_ops
from up.runtime import register_backend
from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    # 设备 API 兼容时直接继承；SDK 差异在此覆盖。
    pass


class VendorOps(NativeOps):
    naive_nms = staticmethod(torch_native.naive_nms)
    overlap = staticmethod(torch_native.overlap)
    sigmoid_focal = staticmethod(torch_native.sigmoid_focal)


register_backend(
    "acme_accel",
    device_type="xpu",
    dist_backend="acme_dist",
    extension="torch_acme",
    backend_class=Backend,
)
register_native_ops("acme_accel", VendorOps)
```

运行前设置插件路径，路径末尾不带 `.py`：

```bash
export PLUGINPATH=/opt/up_plugins/acme_backend
```

UP 在导入时加载插件。两个注册调用发生在 `setup_runtime()` 选择平台之前，随后在配置中填写：

```yaml
runtime:
  platform: acme_accel
```

`platform` 是平台名称，`device_type` 是厂商 PyTorch 注册的 Tensor 设备名；例如沐曦的配置名称是 `metax_cuda`，设备名是 `cuda`。

如果适配代码随 UP 发布，将运行时、专用算子和 NMS 分别放入 `up/platform/<vendor>/runtime.py`、`native_ops.py`、`nms.py`，在 [运行时注册表](../../up/runtime/backend.py) 的 `_PLATFORMS`、`_backend_classes` 和 [算子注册表](../../up/platform/native.py) 的 `_FACTORIES` 添加对应项。平台目录的 README 记录环境和构建方法。

## 5. 验证新平台

先检查设备、梯度、同步和算子绑定：

```bash
export PLATFORM=acme_accel
python - <<'PY'
import os
import torch
from up.runtime import setup_runtime

rt = setup_runtime({"runtime": {"platform": os.environ["PLATFORM"]}})
rt.set_device(0)
x = torch.ones(2, device=rt.device, requires_grad=True)
x.square().sum().backward()
rt.module.synchronize()
torch.testing.assert_close(x.grad.cpu(), torch.full((2,), 2.0))
print(rt.device, rt.dist_backend, torch.__version__)
print(rt.native_ops.capabilities())
PY
```

准备好 [ImageNet / COCO 数据](TRAINING.md#2-数据与源码) 后，使用公共入口验证分类和检测。分类示例读取当前目录的 `images/train`、`images/val` 和 `images/meta/{train,val}.txt`，检测示例读取 `coco/train2017`、`coco/val2017` 和 `coco/annotations`；可以用 `images/`、`coco/` 数据链接指向本机数据目录。

```bash
bash scripts/train.sh 1 configs/cls/resnet/res50.yaml \
  --opts runtime.platform "$PLATFORM"
bash scripts/train.sh 1 configs/det/yolox/yolox_small.yaml \
  --opts runtime.platform "$PLATFORM"
```

这两份配置用于平台测试。检查单卡 FP32 前后向、优化器更新、AMP/GradScaler、算子边界输入和梯度、checkpoint 保存恢复，再用两卡检查 DDP、通信和 SyncBN。最后使用[正式配置](REFERENCE_RECIPES.md)跑完整任务，将源码 commit、环境、配置、权重和指标保存到 [up-model-verify](https://github.com/jingfengou/up-model-verify)。

## 已有平台

| 平台 | 配置名称 | 环境与实现 |
| --- | --- | --- |
| NVIDIA | `nvidia` | [NativeOps](../../up/platform/nvidia/native_ops.py)，CUDA / NCCL |
| 沐曦 C500 | `metax_cuda` | [构建、实现与算子对照](../../up/platform/metax_cuda/README.md)，MACA |
| 寒武纪 MLU590 | `cambricon_mlu` | [MLU 接入](../../up/platform/cambricon_mlu/README.md)，torch_mlu / Neuware / CNCL |
| 昇腾 NPU | `ascend_npu` | [NPU 接入](../../up/platform/ascend_npu/README.md)，torch_npu / CANN / HCCL |

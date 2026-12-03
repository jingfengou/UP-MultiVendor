# 沐曦 C500

`runtime.platform: metax_cuda` 使用 MACA PyTorch 的 `torch.cuda` 兼容 API。标准卷积、BN 和矩阵乘法由 MACA 执行，UP 专用算子使用 cuBridge 编译的独立扩展。

## 环境与构建

已有对照环境为 MACA PyTorch `2.10.0+metax3.8.1.0`、SDK `3.8.1.3`。准备与驱动匹配的 MACA Torch、TorchVision 和 cuBridge，在 UP 仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
```

构建使用 [up/extensions/csrc](../../extensions/csrc/) 的 C++/CUDA 源码，输出 `up.platform.metax_cuda._C`。NVIDIA 构建输出 `up.extensions._C`，两种平台使用各自的对象目录和二进制。`CUDA_HOME/bin/cucc` 应指向当前环境的 cuBridge；普通 Python 安装不编译扩展。

在准备好 COCO 的 `coco/` 数据链接后，可以使用公共训练入口：

```bash
bash scripts/train.sh 1 configs/det/yolox/yolox_small.yaml \
  --opts runtime.platform metax_cuda
```

正式模型、数据和配置见[训练指南](../../../docs/platform/TRAINING.md)。

## 实现位置

| 文件 | 内容 |
| --- | --- |
| [native_ops.py](native_ops.py) | 16 项 `NativeOps` 绑定及扩展完整性检查 |
| [nms.py](nms.py) | YOLOX / YOLO11 使用的连续坐标 NMS |
| [up/extensions/python](../../extensions/python/) | 原 UP 包装，保留参数、反向、保存状态和 ONNX 符号 |
| [up/extensions/ext.py](../../extensions/ext.py) | 按平台加载原生扩展 |
| [setup.py](../../../setup.py) | 厂商选择、编译参数和对象目录 |

首次绑定 C500 设备时检查扩展的全部接口；`box_overlap`、`sigmoid_focal_loss` 兼容入口也调用 C500 原生实现。旧包装中的部分 `_nvidia_*` 函数名沿用原代码，实际加载的二进制由 `ext.py` 选择。

移植保留原内核公式，并处理了以下设备差异：

- PSRoIPool 在输入设备上分配连续 `int32` 工作区。
- RoIAlign 的 FP64 反向使用 256 线程块；FP16/FP32 保持原线程块大小。
- `roi_align/roi_align_kernel.cu` 和 `nms/continuous_nms.cu` 使用 `--fmad=false`，保留 FP16 中间舍入和 NMS 阈值比较的数值行为。其余源文件使用原编译参数。

RoIAlign 的 MAX 分支未导出；RoIPointPool3d 沿用无反向的原实现；旧 `naive_nms` 保留原有的 CPU 位掩码选择步骤。

## 专用算子对照

以下为仓库已有的 A100/C500 对照记录：A100 使用 Torch `2.10.0+cu126`，C500 使用上述 MACA 环境；相同输入与上游梯度覆盖 16 项接口、29 组用例，训练与推理各重复 3 次。浮点容差为 `rtol=1e-4, atol=1e-5`，索引精确比较。

| 操作 | 跨卡最大绝对差：前向 / 梯度 | 结果 |
| --- | --- | --- |
| `roi_align` | FP16：`0` / `4.88e-4`；FP32/FP64：最大 `5.96e-8` / `0` | 前向通过；FP32/FP64 反向通过；FP16 反向超差 |
| `psroi_align` | `2.98e-8` / `0` | 通过 |
| `psroi_pool` | `0` / `0` | 通过 |
| `deform_conv` | `1.91e-6` / `1.91e-6` | 通过 |
| `naive_nms` | 索引一致 / 无反向 | 通过 |
| `sigmoid_focal` | `5.96e-8` / `1.49e-8` | 通过 |
| `softmax_focal` | `1.19e-7` / `0` | 通过 |
| `cross_focal` | `0` / `1.86e-9` | 通过 |
| `overlap` | `0` / 无反向 | 通过 |
| `bev_iou` | `0` / 无反向 | 通过 |
| `iou3d` | `0` / `0` | 通过原有高度、体积梯度 |
| `nms3d` | 索引一致 / 无反向 | 通过 |
| `nms3d_normal` | 索引一致 / 无反向 | 通过 |
| `points_in_boxes` | `0` / 无反向 | 通过 |
| `roiaware` | `0` / `0` | max、avg 通过 |
| `roipoint` | `0` / 无反向 | 通过 |

检查范围还包括连续布局、RoIAlign 与 overlap 空输入、DCN groups=1/2、NMS offset=0/1。完整参数和梯度要求见 [NativeOps 契约](../native.py)。

### RoIAlign 的补充测试

另外检查了 26 组 FP16 输入，包括两种对齐方式、固定/自适应采样、边界、小框及重叠框。使用完整扩展，经 UP 训练和推理入口各重复 3 次，前向均与 A100 相同；8 组 FP32/FP64 控制用例的前向也通过原容差。

FP16 反向使用原生 `atomicAdd` 并行累加。多个线程写入同一像素时，加法顺序和半精度舍入会带来重复运行与跨卡波动；补充用例的跨卡梯度最大差为 `0.01953125`。独立 FP64 参考检查未显示某个平台始终更准确。当前保留原并行反向和原容差；FP32 路径已通过上述对照。

C500 上四种 RoIAlign 工作量的交替计时显示，关闭乘加融合后的前向耗时中位数变化为 `-0.24%` 至 `+1.39%`。DeformConv 的既有重复检查最大波动为 `2.38e-6`，在原容差内。这些数据对应单算子测试。

## 连续坐标 NMS

YOLOX / YOLO11 通过 [up/platform/ops.py](../ops.py) 调用本目录的 [nms.py](nms.py)。当前厂商 Torch 负责排序，[continuous_nms.cu](../../extensions/csrc/nms/continuous_nms.cu) 在设备上计算重叠并完成筛选。

输入为 `boxes[N, 4]` 和同设备、同 dtype 的 `scores[N]`，支持 FP16、FP32、FP64；输出为同设备的 `int64` 原框索引。按分数降序保留框，IoU 大于阈值时抑制，无 `+1` 坐标偏移和反向；同分框沿用当前厂商 Torch 的排序结果。此入口与 `NativeOps.naive_nms` 的 `offset` 语义分别维护。

[通用接入接口](../../../docs/platform/ADDING_VENDOR.md) · [训练与配置](../../../docs/platform/TRAINING.md)

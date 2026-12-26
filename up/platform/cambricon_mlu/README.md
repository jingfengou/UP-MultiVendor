# 寒武纪 MLU 适配

该目录供寒武纪负责人接入和验收。目标环境使用配套的 PyTorch、`torch_mlu`、Neuware/CNNL 和 CNCL，设备名为 `mlu`。专用算子的验收范围见下方记录。

| 修改位置 | 负责的接口 |
| --- | --- |
| [runtime.py](runtime.py) | 继承 `RuntimeBackend`，按需覆盖绑卡、显存/RNG、AMP、CNNL 策略和 SyncBN。默认使用 `torch.mlu`，通信后端为 CNCL。 |
| [native_ops.py](native_ops.py) | 绑定 16 项专用算子。16 项均可选择独立编译的 C++ 原生路径。 |
| [nms.py](nms.py) | YOLOX 等检测模型的连续坐标 NMS。核对阈值边界、同分框、空输入和返回的本卡 int64 索引。 |

```yaml
runtime:
  platform: cambricon_mlu
```

`runtime.platform` 已接入公共训练、验证和推理入口。MLU590 上先跑设备探针和单卡前后向，再验 CNCL 双卡同步及 checkpoint 恢复。若 SDK 缺少已启用的算子，可在本目录绑定兼容接口或添加独立编译的源码，保留公共参数、输出与梯度契约。

[公共接口和验收命令](../../../docs/platform/ADDING_VENDOR.md) · [专用算子契约](../native.py) · [torch_mlu](https://github.com/Cambricon/torch_mlu)

## 专用算子验证

MLU590-M9D 上通过公共 NativeOps 入口复测新增 13 项。验证包括代表性数值、输出设备、索引类型、适用梯度和特定边界用例。RoIPointPool3d 按原接口拒绝反向请求。对照测试记录见项目输出目录下的 mlu-native-ops.dfDgILrR/verify.log。验证范围为算子级用例。

## C++ 与 BANG C 专用算子

MLU590 的 16 项 NativeOps 均提供可选的原生路径。C++ 绑定负责校验、张量分配和当前设备流，数值运算由 BANG C 或寒武纪 C++ SDK 执行。

| 接口 | 原生实现与验证范围 |
| --- | --- |
| overlap、naive_nms、sigmoid_focal | 原有 BANG C 实现。overlap 接受 FP32，坐标使用 UP 的加一规则。偏移坐标 NMS 支持 FP32/FP16 及 offset 0/1，最多 32768 框。 |
| roi_align、deform_conv | 直接调用 CNNL 的正向与反向接口。DeformConv 使用 DCNv1，保留分组、步幅、填充和 dilation。 |
| psroi_align、psroi_pool | BANG C 实现位置敏感的最大采样或平均池化，并提供特征反向。 |
| softmax_focal、cross_focal | BANG C 分块、稳定指数归约和 logits 一阶反向。支持 FP32/FP16 logits，最多 4096 类。Cross Focal 使用本卡 int32 屏蔽表，最多 4096 个元素。 |
| bev_iou、iou3d | MLU-OPS 旋转 BEV 计算。IoU3D 通过 BANG C 组合高度和体积，反向只保留 UP 原有的高度和体积部分梯度。 |
| nms3d、nms3d_normal | CNNL 在设备上排序，MLU-OPS 抑制，BANG C 把保留索引映射回原输入。输出形状所需的计数回传主机。 |
| points_in_boxes、roiaware、roipoint | BANG C 实现 FP32 框归属查询、体素池化和按原序点采样。RoIAware 提供特征反向。RoIPoint 的公共接口无反向。 |

在 MLU590 容器内的 UP 项目根目录构建和验收。编译需要配套 PyTorch、torch_mlu、Neuware、CNNL、MLU-OPS 和 C++ 工具链。

```bash
source /torch/venv3/pytorch/bin/activate
python up/platform/cambricon_mlu/setup_native.py build_ext --inplace

python -m up.platform.cambricon_mlu.verify_native
python -m up.platform.cambricon_mlu.verify_extended
python -m up.platform.cambricon_mlu.benchmark_extended
```

启动模型进程前设置 UP_MLU_CPP_OPS=1 启用全部 16 项。也可用逗号指定接口，例如 UP_MLU_CPP_OPS=overlap,psroi_align。通过 Docker 启动时在 docker run 参数中传入环境变量。未设置时沿用历史实现。显式启用后，缺少扩展或输入不在原生支持范围时会报错。

性能脚本记录同一 MLU590 上现有实现和 C++ 路径的同步算子耗时中位数。启用反向的用例包含前向与反向。结果在项目输出目录 outputs/mlu-native-ops-cpp-extended/benchmark.log。上述范围对应公共 NativeOps 接口，普通检测输出的连续坐标 NMS 仍由 nms.py 管理。

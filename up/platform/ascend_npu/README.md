# 昇腾 NPU 适配

昇腾 NPU 使用配套的 PyTorch、`torch_npu`、CANN 和 HCCL，设备名为 `npu`。已在昇腾 910B 上完成 ResNet50、YOLOX-S、YOLO26s 和 DETR 的训练与推理验收。

| 文件 | 接口 |
| --- | --- |
| [runtime.py](runtime.py) | 继承 `RuntimeBackend`，映射 CANN 精度、确定性与内部格式策略。默认使用 `torch.npu`，通信后端为 HCCL。 |
| [native_ops.py](native_ops.py) | `overlap`、`naive_nms`、`sigmoid_focal` 绑定共享 Torch 实现。全部算子的签名、输入输出和梯度要求见[公共接口](../native.py)。 |
| [nms.py](nms.py) | YOLOX 等检测模型的连续坐标 NMS。核对阈值边界、同分框、空输入和返回的本卡 int64 索引。 |

```yaml
runtime:
  platform: ascend_npu
```

`runtime.platform` 已接入公共训练、验证和推理入口。910B 镜像与运行步骤见[昇腾 910B 安装与运行指南](../../../docs/platform/ASCEND_910B.md)。若 SDK 缺少已启用的算子，可在本目录绑定兼容接口或添加独立编译的源码，保留公共参数、输出与梯度契约。

[昇腾 910B 安装与运行指南](../../../docs/platform/ASCEND_910B.md) · [公共接口和验收命令](../../../docs/platform/ADDING_VENDOR.md) · [专用算子契约](../native.py) · [torch_npu](https://github.com/Ascend/pytorch)

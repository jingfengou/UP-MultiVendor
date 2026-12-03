# 四模型五任务运行入口

ResNet50、YOLOX-S、YOLO26s 检测与分类、DETR R50 使用同一套 UP 训练、验证和推理脚本。环境、数据、完整配置和命令统一维护在[训练与配置](TRAINING.md)。

| 要做的事 | 文档 |
| --- | --- |
| 准备 C500、MLU590 等平台环境 | [环境安装与设备检查](TRAINING.md#1-准备环境) |
| 准备 ImageNet / COCO、固定外部源码和初始化权重 | [数据与源码](TRAINING.md#2-数据与源码) |
| 选择五项任务的正式 YAML、batch 和精度 | [正式实验配置](TRAINING.md#正式实验配置) |
| 训练、恢复、验证、图片推理、ONNX 导出 | [运行命令](TRAINING.md#4-训练验证推理与导出) |
| 接入 MLU/NPU 的 DNN 策略与 YOLO26 AMP | [正式配方的平台设置](TRAINING.md#正式配方的平台设置) |
| 实现运行时、专用算子和平台插件 | [新显卡接入](ADDING_VENDOR.md) |
| 查看精度、效率与实验记录 | [实验设置与结果](BENCHMARK_RESULTS.md) |

正式配方的 `runtime.expected_world_size` 与每卡 batch 共同决定全局 batch；字段位置和改法见[配置字段](TRAINING.md#配置字段)。MLU590、NPU 的设备、梯度、通信及保存恢复检查见[验证新平台](ADDING_VENDOR.md)。

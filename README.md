# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[中文使用指南](https://jingfengou.github.io/UP-MultiVendor/) · [各层接口与输入输出](docs/FRAMEWORK.md)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | 沐曦 C500 精度 | 沐曦 C500 相对效率 | 昇腾 910B 精度 | 昇腾 910B 相对效率 | 寒武纪 MLU590 精度 | 寒武纪 MLU590 相对效率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 84.38% | 75.524%（+0.101%） | 105.65% | 75.414%（−0.045%） | 66.48% |
| YOLO26s | COCO AP | 47.310（A100） | 47.037（−0.576%） | 66.66% | 47.470（+0.338%） | 85.02% | 47.180（−0.275%） | |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 65.23% | | 99.00% | 39.188（−0.825%） | 69.38% |

精度取自完整训练，括号内为相对 NVIDIA 的精度变化。C500 效率按四卡同窗口的设备步时和 FP32 矩阵峰值比 19.5/30 折算。910B 对照 A800 同窗口的前两轮，YOLO26s 关闭确定性算法并按 FP16 矩阵峰值比折算，ResNet50 和 DETR 按 A800 实测的算子耗时占比加权。[具体实验情况](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md) · [910B 测量配置](https://github.com/jingfengou/UP-MultiVendor/pull/9)

## Quickstart

### 安装

按平台指南选卡并进入环境。预装环境可直接[选择模型](#选择模型)。

[沐曦 C500](docs/platform/METAX_C500.md) · [寒武纪 MLU590](docs/platform/CAMBRICON_MLU590.md) · [昇腾 910B](docs/platform/ASCEND_910B.md) · [NVIDIA](docs/platform/NVIDIA.md)

使用基础环境时，在可写目录下执行。镜像连接超时可用下方的 GitHub 直连命令。

```bash
# 从镜像下载源码并安装到当前环境。
git clone --depth 1 https://ghfast.top/https://github.com/jingfengou/UP-MultiVendor.git
python -m pip install ./UP-MultiVendor --no-build-isolation
```

<details>
<summary>从 GitHub 直接下载源码</summary>

```bash
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
python -m pip install ./UP-MultiVendor --no-build-isolation
```

</details>

### 选择模型

平台指南已设置共享数据目录 `DATA_ROOT` 和个人工作目录 `UP_ROOT`。使用自己的数据时，参见[数据与权重准备](docs/platform/DATA.md)。

```bash
# 选择模型和训练卡数。
MODEL=resnet50  # resnet50、yolo26s 或 detr-r50
NG=1            # 四卡用 4，先在平台指南中开放四张卡
```

### 训练

```bash
# 按模型的完整训练配置启动。
python -m up train --model "$MODEL" --ng "$NG"
```

### 推理

```bash
# 用结果表对应的权重，推理验证集的前 8 张图。
python -m up inference --model "$MODEL" \
  --ckpt "$DATA_ROOT/checkpoints/$MODEL.pth" \
  --split val --limit 8 --batch-size 8
```

<details>
<summary>使用自己的图片或目录</summary>

```bash
python -m up inference --model "$MODEL" \
  --ckpt /path/to/checkpoint.pth --img_path /path/to/images
```

</details>

每次运行在 `$UP_ROOT/runs/$MODEL/` 下创建独立目录。训练权重写入 `checkpoints/`，推理结果写入 `predictions.jsonl` 和 `vis/`。

## 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。

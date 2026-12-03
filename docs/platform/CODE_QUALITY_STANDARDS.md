# 开发与验证

提交格式与原子化要求见[贡献指南](../../CONTRIBUTING.md)。本页说明代码放在哪里、改动如何检查、实验结果如何记录。

## 代码组织

| 内容 | 位置 | 约定 |
| --- | --- | --- |
| 训练与验证流程 | `up/commands/`、`up/runner/` | 模型通过注册组件接入公共训练循环 |
| 模型、增强和损失 | `up/tasks/` | 由 YAML 组合；外部模型使用固定源码版本 |
| 设备与计算库 | `up/runtime/` | 设备、AMP、通信、显存、随机状态和 SyncBN 使用统一接口 |
| 专用算子 | `up/platform/`、`up/extensions/` | 按公共契约实现，各厂商分别构建原生内核 |
| 实验配置 | `configs/benchmarks/` | 记录数据、模型、优化器、训练轮数和评估方式 |
| 模型发布与应用 | `tools/package_*.py`、`tools/predict_image.py` | 模型包保存计算图、权重和预处理 metadata，应用共用推理入口 |
| 结果评估 | [up-model-verify](https://github.com/jingfengou/up-model-verify) | 保存评测脚本、结果 JSON 和实验归档索引 |

整体结构见[架构说明](ARCHITECTURE.md)，平台函数契约见[新显卡接入](ADDING_VENDOR.md)。

## 代码检查

在已安装项目依赖的环境中运行：

```bash
python -m pip install pre-commit
pre-commit run --all-files
python -m unittest discover -s tests
```

[pre-commit 配置](../../.pre-commit-config.yaml)检查 Python 格式、YAML/JSON/TOML、空白和冲突标记。[Package and CLI](../../.github/workflows/platform.yml)检查打包、CLI、配置加载、插件注册，以及模型发布和推理接口。PR 的 Checks 显示对应提交的检查结果。

文档改动核对链接、配置路径和命令参数；模型改动检查训练、验证、权重恢复与推理；平台改动检查设备、算子、AMP、多卡通信和完整任务结果。

## 实验记录

| 项目 | 记录内容与入口 |
| --- | --- |
| 数据与配方 | 数据划分、预处理、batch、精度模式、初始化和学习率；见[训练配置](TRAINING.md) |
| 权重与配置 | 实际源码 commit、运行配置、checkpoint、SHA-256、日志；见[归档索引](https://github.com/jingfengou/up-model-verify/blob/main/results/artifacts.md) |
| 精度 | ImageNet-1K val 50,000 张图或 COCO val2017 5,000 张图；见[结果仓库](https://github.com/jingfengou/up-model-verify) |
| 离线评分 | [score_coco.py](https://github.com/jingfengou/up-model-verify/blob/main/verification/score_coco.py)使用标准 COCO bbox JSON，在标注中的全部 5,000 张图上计算 AP |
| 训练效率 | [epoch_kernel_timer.py](https://github.com/jingfengou/up-model-verify/blob/main/verification/epoch_kernel_timer.py)与[训练效率记录](https://github.com/jingfengou/up-model-verify/blob/main/results/epoch-efficiency.md)，包含五项任务的十轮逐卡计算耗时 |

当前公开效率数据对应训练计算内核。记录应用推理效率时，另列设备、输入、精度模式、预热次数、请求数、延迟与吞吐。

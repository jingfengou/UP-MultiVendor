# 文档总览

按“先运行、再理解、最后扩展”的顺序阅读：

| 目标 | 入口 |
|---|---|
| 环境 smoke test | [README](../README.md#32-smoke-test)、[发布与独立推理](platform/RELEASE.md) |
| 正式训练/验证 | [训练与配置](platform/TRAINING.md)、[四模型五任务交接](platform/FOUR_MODEL_RUNBOOK.md) |
| 理解代码入口 | [架构](platform/ARCHITECTURE.md) |
| 接入新的显卡 | [平台接入](platform/ADDING_VENDOR.md) |
| 查 benchmark 配方 | [正式配方](platform/REFERENCE_RECIPES.md) |
| 对照质量标准 | [代码质量与验收](platform/CODE_QUALITY_STANDARDS.md) |

## 仓库职责

- **UP-MultiVendor**：训练、验证、推理、导出，以及 RuntimeBackend、NativeOps、检测 NMS 等设备适配接口。
- **up-model-verify**：跨平台精度表、权重和配置归档、独立复验脚本、离线评分。训练仓库的单图 smoke test 不等于正式精度验收。
- configs/benchmarks/ 是正式对比配方的唯一来源；configs/cls/ 和 configs/det/ 主要用于通用或平台 smoke test。

新增平台时同步更新平台接入指南、up/platform/<vendor>/README.md 和本页；产生正式精度结果后再更新验证仓的 JSON 与归档。

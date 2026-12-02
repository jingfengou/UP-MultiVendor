# 代码质量标准整改与验收

本说明按《代码质量标准.pdf》覆盖三部分：通用标准 5 项、开源规范 3 项、评测精度 4 项。图像分类/检测仓库没有 prompt 推理；对应流程是配置与数据装载、模型推理、任务解码和评分。

## 整改后框架

```text
训练
benchmark YAML
  -> UP train 命令 / yaml_loader / 注册表
  -> 原有 BaseRunner
  -> 模型、数据、增强、loss、optimizer、EMA、hook、evaluator 插件
  -> RuntimeBackend
       -> 标准 Torch 运算交给当前厂商 Torch
       -> 专用操作经 NativeOps 绑定厂商实现
  -> checkpoint / 日志 / 生效配置

发布与应用
可信 checkpoint + SHA256 + 配方 + 固定参考源码
  -> 严格装载 / 导出设备修复 / 输入形状核验
  -> 自包含 TorchScript 包（含 up.json）
  -> tools/predict_image.py 的 Predictor 或 JSONL stdio API
  -> 预处理 -> 模型 -> 解码/NMS -> 结构化 JSON
  -> 独立渲染

评测（独立仓库 up-model-verify）
固定权重与完整验证集 -> 可复现推理脚本 -> 冻结逐图预测
  -> COCO / ImageNet 评分脚本 -> 带配置、环境与 SHA256 的结果记录
```

## 从原版 UP 的修改逻辑

| 保留或增量 | 代码位置 | 处理方式 |
| --- | --- | --- |
| 训练生命周期 | `up/runner/base_runner.py`、`up/commands/train.py` | 保留原有 Runner、优化器更新、验证、保存和恢复流程；没有为 YOLO26 新增 Runner。 |
| YOLO26/DETR 的模型适配 | `up/tasks/det/plugins/yolo26/`、`up/tasks/det/plugins/detr/` | 将参考实现拆成 UP 注册组件，由 benchmark YAML 选择；训练仍由 `BaseRunner` 调度。 |
| 硬件适配 | `up/runtime/backend.py`、`up/platform/native.py`、`up/platform/<vendor>/` | 设备/AMP/通信使用运行时接口；专用算子通过契约绑定。一般 Torch 运算不增加无意义包装。 |
| 训练配方 | `configs/benchmarks/reference_aligned/`、`configs/benchmarks/three_vendor/` | 每个正式任务保留完整、唯一的 benchmark YAML；训练和验证读取同一配置。 |
| 模型发布 | `tools/package_yolo26.py`、`tools/package_detectors.py`、`tools/package_fair.py`、`tools/release_devices.py` | 仅接受摘要核验过的归档；严格加载评测实际使用的权重，发布图和 metadata 自包含。 |
| 应用推理 | `tools/predict_image.py`、`tools/render_yolo26.py` | 一个推理入口覆盖五种格式；渲染不参与预测或评分。Python API 与 JSONL stdio 可供应用适配。 |
| 结果评测 | `up-model-verify/verification/` | 不把 COCO/ImageNet 评分代码塞回训练仓；逐图预测冻结后独立计分。 |

旧的 YOLO26 官方 Trainer 子命令、脚本转发器和检测专用发布/推理转发器已从当前主仓移除。历史运行记录保存在各自归档，旧代码需要回放时使用原始源码快照；新的训练、验证、推理和发布路径不再维护两套入口。

## 标准逐项映射

### 通用标准

| PDF 项目 | 当前实现 | 验收证据 |
| --- | --- | --- |
| 1. 开源逻辑、解决的问题、社区价值 | 根目录 `README.md` 开篇说明跨厂商同配方的目标、与原版 UP 的关系，以及公开固定配方和复现实验的价值。 | 首页同时列正式任务、入口和历史完整评测位置。 |
| 2. 系统性架构 | `docs/platform/ARCHITECTURE.md`、本说明的框架图、`up/commands/`、`up/runner/`、`up/tasks/det/plugins/`。 | 推理与评分分离；图像任务按“装载/预处理/推理/解码”执行；注册组件扩展不复制训练循环。 |
| 2a. 国产适配增量 | `up/runtime/backend.py`、`up/platform/metax_cuda/`、`up/extensions/`；NPU/MLU 接口在相应平台目录。 | 通用 Torch 运算直接走厂商 Torch，专用操作按 NativeOps 契约实现；未真机验证的平台明确标注。 |
| 2b. 中间件路径 | `up/runtime/`、`up/platform/` 和 `docs/platform/ADDING_VENDOR.md`。 | 清楚区分 UP 公共接口、设备后端和厂商专用实现。 |
| 2c. 服务/应用接口 | `tools/predict_image.py::Predictor`、`serve()`、`docs/platform/RELEASE.md`。 | 单图、常驻 Python API、JSONL stdio 和错误后继续服务均有示例及回归测试；它是本项目提供的通用适配协议，不宣称已联调某个未指定的外部系统。 |
| 3. 规范性与配置职责 | `deploy/yolo26/Dockerfile`、`requirements/`、`configs/benchmarks/`、`docs/platform/TRAINING.md`、`docs/platform/RELEASE.md`。 | 环境、训练配置、发布模型 metadata 和请求参数各有唯一归属；正式评测脚本位于独立验证仓。 |
| 3a. 不留临时一键工程 | 当前主仓只保留 UP 公共 `train` / `inference` 与正式模型包工具；移除了旧 YOLO26 官方 Trainer 和重复转发脚本。 | CI 直接检查正式命令，不再依赖旧命令别名。 |
| 4. 简单、可读、少冗余 | `tools/release_devices.py` 集中处理导出图设备修复；通用推理与打包逻辑各只有一个入口。 | pre-commit 对全仓 Ruff、格式、YAML/JSON/TOML、空白和冲突标记运行；CPU 单测覆盖设备、权重、API 和坏请求恢复。 |
| 5. README | 根目录 `README.md` 提供项目目的、模型列表、安装、训练/评测/推理/导出示例和文档导航。 | 命令与当前正式入口一致；README 不用生成式空话替代实际配置和结果。 |

### 开源规范

| PDF 项目 | 当前实现 | 状态 |
| --- | --- | --- |
| 每次代码提交前按通用标准自检 | `.pre-commit-config.yaml`、`ruff.toml`、`.github/workflows/pre-commit.yml`。 | 本地与 CI 共用同一配置；push/PR 对所有跟踪文件运行。 |
| 原子化、独立提交；提交说明写清单一改动 | 清理旧命令与标准对照文档分别提交，不夹带训练配方或实验结果。 | 在 PR 的提交列表中核对每项修改的范围；CI 结果不代替提交审阅。 |
| 提交正式代码而非调试工程 | `.gitignore` 忽略日志、权重、构建产物和本机结果；发布和评测文件有固定职责。 | 全仓 pre-commit、包构建、CLI 和单测构成提交前检查；外部许可证/社区合并审批由仓库维护者确认。 |

### 评测精度标准

| PDF 项目 | 实现位置 | 当前结论 |
| --- | --- | --- |
| 1. 权威、相关数据集及选择理由 | 独立验证仓 `results/recipes.md`、`verification/README.md`。 | 采用各模型作者配方对应的 COCO 2017 val2017（5,000 张）和 ImageNet-1K val（50,000 张）；指标为 bbox AP50:95、Top-1/Top-5。 |
| 2. 完整评测集；子集须说明理由 | `verification/score_coco.py`、`README.md` 的正式结果。 | 评分脚本检查预测覆盖和完整标签数；正式精度表采用完整验证集，不以单图发布回归代替全集结果。 |
| 3. 多平台配置与复现材料对齐 | 各平台 `results.json`、配置与权重 SHA256、`verification/README.md` 的运行命令。 | 数据、预处理、权重和环境均有归档；DETR 改版 UP 每卡验证 batch 为 2、作者源码为 8，尚未满足同配置对照，不能签为完全通过。 |
| 4. 记录服务端评测效率，不能用 Offload 慢作理由 | 当前公开仓库未提供独立的服务端基准脚本；训练效率记录见 [up-model-verify/results/resnet50-fair-efficiency.md](https://github.com/jingfengou/up-model-verify/blob/main/results/resnet50-fair-efficiency.md)，发布包的单图回归入口见 `tools/predict_image.py`。 | 新增性能数据时必须同时提交脚本、输入协议、环境版本、预热/重复次数和原始 JSON。 |

## 验收边界

代码结构和接口由仓库测试验证。合并前，在对应 PR 的 Checks 中核对 `pre-commit` 和 `Package and CLI` 均已通过，且对应当前提交。完整 GPU 结果、外部应用联调、许可证审核及目标分支保护另行验收。

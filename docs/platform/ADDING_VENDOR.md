# 平台接入指南

这份指南描述一套可以复用于任意 PyTorch 加速卡的平台接口。当前仓库内置 NVIDIA、沐曦 C500、昇腾 NPU 和寒武纪 MLU；新平台不应复制 Runner，也不应把厂商判断散落到模型代码中。

## 1. 适配边界

\`\`\`text
UP 模型 / 数据 / Runner
        │
        ├── 标准 Torch 运算 ─────► 厂商 PyTorch 后端
        ├── RuntimeBackend ──────► 设备、AMP、通信、显存与 RNG
        ├── NativeOps ───────────► UP 专用算子
        └── ops.py::nms ─────────► 连续坐标检测 NMS
\`\`\`

能由厂商 PyTorch 正常执行的卷积、矩阵乘法、autograd 和普通张量操作，直接交给厂商后端。只有专用扩展或后处理确实不兼容时才增加适配。

## 2. RuntimeBackend

实现位置：up/platform/<vendor>/runtime.py，继承 up.runtime.backend.RuntimeBackend。

父类已覆盖兼容设备的公共逻辑，只有 API 或语义不同才覆盖：

| 能力 | 契约 |
|---|---|
| 设备 | is_available、device_count、current_device、set_device、get_device_properties().total_memory、get_device_name |
| 显存与同步 | memory_allocated、max_memory_allocated、reset_peak_memory_stats、empty_cache、synchronize；单位为 byte |
| 随机状态 | manual_seed、get_rng_state、set_rng_state；不跨厂商复制 RNG 字节 |
| AMP | autocast(enabled=...)，以及 GradScaler 的 scale/step/update/state_dict/load_state_dict |
| DNN 策略 | configure_dnn(options)；不支持的选项直接报错 |
| 跨卡归一化 | sync_batch_norm(..., group)；保留进程组、统计和梯度 |

设备必须在模型和通信初始化前绑定；local_rank 是当前进程可见设备的逻辑编号。

\`\`\`python
from up.runtime.backend import RuntimeBackend

class Backend(RuntimeBackend):
    pass  # API 兼容时为空；只在 SDK 差异处覆盖
\`\`\`

## 3. NativeOps

实现位置：up/platform/<vendor>/native_ops.py，继承 up.platform.native.NativeOps。父类方法说明输入形状、dtype、空输入、输出设备、索引类型和反向要求。

只实现实际模型会调用的操作。未实现操作保留 NotImplementedError，不能用空覆盖或 CPU 代算伪装成已支持。通用 Torch 实现可显式复用：

\`\`\`python
from up.platform.native import NativeOps as Contract
from up.platform import torch_native

class NativeOps(Contract):
    naive_nms = staticmethod(torch_native.naive_nms)
    overlap = staticmethod(torch_native.overlap)
    sigmoid_focal = staticmethod(torch_native.sigmoid_focal)
\`\`\`

可微操作要核对反向图、保存状态和 AMP dtype；NMS/索引操作要核对排序、阈值边界、空输入和返回索引。

## 4. 检测 NMS 是独立接口

up.platform.ops.nms(boxes, scores, threshold) 与 NativeOps.naive_nms(dets, thresh, offset=...) 不是同一个操作：

- ops.py::nms 输入连续坐标 [x1,y1,x2,y2]，返回同设备 int64 原框索引，无反向。
- NativeOps.naive_nms 保留 UP 原有 offset 语义，参数和排序规则不能擅自替换。

模型会调用连续坐标 NMS 时，在 up/platform/<vendor>/nms.py 提供绑定，并测试空输入、同分框、阈值边界和索引设备。

## 5. 注册新平台

### 5.1 外部插件（推荐）

把下面文件放入例如 /opt/up_plugins/acme_backend.py：

\`\`\`python
from up.runtime import register_backend
from up.runtime.backend import RuntimeBackend
from up.platform.native import NativeOps, register_native_ops

class Backend(RuntimeBackend):
    pass

class NativeOpsImpl(NativeOps):
    pass

register_backend("acme_accel", device_type="xpu",
                dist_backend="acme_dist", extension="torch_acme",
                backend_class=Backend)
register_native_ops("acme_accel", NativeOpsImpl)
\`\`\`

在 setup_runtime 或 python -m up 之前加载：

\`\`\`bash
export PLUGINPATH=/opt/up_plugins/acme_backend
\`\`\`

PLUGINPATH 会在导入 up 时导入插件；两个注册调用必须发生在第一次选择平台之前。YAML 只需写：

\`\`\`yaml
runtime:
  platform: acme_accel
\`\`\`

漏掉 register_native_ops 会在第一次构建 NativeOps 时找不到工厂；只注册 RuntimeBackend 不算完整接入。

### 5.2 内置平台

需要随仓库发布时，将 runtime.py、native_ops.py、nms.py 放入 up/platform/<vendor>/，在平台注册表中添加设备类型、通信 backend 和可选扩展，并建立能力矩阵。原生内核按厂商隔离编译，不能复用另一家设备的二进制。

## 6. 验收顺序

1. 设备探针：可用性、绑卡、设备名、显存、同步和随机状态往返。
2. 单卡 FP32：固定输入前向、反向、优化器更新、保存/加载。
3. AMP：autocast、GradScaler 溢出跳步和 state_dict 恢复。
4. 算子：capabilities、前向/反向、dtype、空输入、边界和索引。
5. 多卡：--ng 2 或目标卡数，检查通信、DDP、SyncBN 和 resume。
6. 端到端：至少一个分类和一个检测 smoke test，再跑目标 benchmark。
7. 归档：设备、驱动、Torch/SDK、源码 commit、配置快照、权重 SHA-256、日志和指标。

最小探针：

\`\`\`bash
PLATFORM=acme_accel
PLUGINPATH=/opt/up_plugins/acme_backend python - <<'PY'
import os
import torch
import up
from up.runtime import setup_runtime

rt = setup_runtime({"runtime": {"platform": os.environ["PLATFORM"]}})
rt.set_device(0)
x = torch.ones(2, device=rt.device, requires_grad=True)
x.square().sum().backward()
rt.module.synchronize()
print(rt.device, rt.dist_backend, torch.__version__)
print(rt.native_ops.capabilities())
PY
\`\`\`

## 7. 当前平台状态

| 平台 | 代码位置 | 状态 |
|---|---|---|
| NVIDIA | up/platform/nvidia/ | 默认参考实现 |
| 沐曦 C500 | up/platform/metax_cuda/ | 需要 MACA/cuBridge 原生扩展；已有主要对照 |
| 昇腾 NPU | up/platform/ascend_npu/ | 接口模板，待真机验收 |
| 寒武纪 MLU | up/platform/cambricon_mlu/ | 接口模板，待真机验收 |

“已绑定”不等于“已真机验收”，最终状态以独立验证记录为准。

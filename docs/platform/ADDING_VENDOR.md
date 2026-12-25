# 新平台接入指南

`RuntimeBackend` 负责设备、混合精度和通信，`NativeOps` 负责模型用到的专用算子。模型和训练配置沿用 UP。

## 1. 注册平台

所有平台通过同一条路径启动训练和推理。首次启动用 `runtime.platform`（可由 `--opts` 指定）或环境变量 `PLATFORM` 选择平台注册名。

| 阶段 | 执行的代码 |
| --- | --- |
| 注册 | 执行 `python -m up train` 或 `python -m up inference` 时，当前进程首次导入 `up.runtime`，加载各内置平台包。每个包调用 `register_backend` 登记设备和通信配置，调用 `register_native_ops` 登记算子工厂和可选的二进制扩展加载器。 |
| 初始化 | [`setup_runtime`](../../up/runtime/backend.py) 创建所选后端，检查设备可用性。[算子注册表](../../up/platform/native.py) 调用该平台登记的扩展加载器，再创建本次训练或推理的算子实例。使用纯 Torch 实现的平台只需提供算子工厂。 |
| 绑定设备 | [启动器](../../up/utils/env/launch.py) 在每个工作进程调用 `runtime.set_device(local_rank)`，多卡时用 `runtime.dist_backend` 创建进程组。 |
| 执行算子 | 模型通过 `runtime.native_ops` 复用已经创建的算子实例。例如检测后处理通过 [`ops.nms`](../../up/platform/ops.py) 访问当前平台的 NMS。 |

通过 Python 直接构建 Runner 或推理器时，先用合并后的配置调用一次 `setup_runtime(config)` 或 `setup_runtime(config, purpose="inference")`。后续用 `get_runtime()` 读取当前进程的运行时。

### 添加平台

内置平台在 [`up/runtime/__init__.py`](../../up/runtime/__init__.py) 的平台包导入列表加入包名。仓库外的插件通过 `PLUGINPATH` 导入。两种形式都在各自的 `__init__.py` 使用相同的注册接口。

```python
from up.platform.native import register_native_ops
from up.runtime import register_backend

from .native_ops import NativeOps
from .runtime import Backend

register_backend(
    "example", device_type="example_device", dist_backend="example_collective",
    device_module="torch_example", backend_class=Backend,
)
register_native_ops("example", NativeOps)
```

把 `example` 换成平台注册名，其余三项分别填 `torch` 设备名、`torch.distributed` 通信后端名和厂商设备模块名。厂商 Torch 已内建设备时可省略 `device_module`。复用 UP 的二进制算子包装时，向 `register_native_ops` 传入 `extension_loader=load_binary`。该无参函数加载本平台的模块，检查必需入口并返回模块。扩展缺失或不兼容时，初始化立即报错。

```bash
# 在仓库根目录执行
export PLATFORM=example PLUGINPATH="$PWD/plugins/example"
python -m pip install -r requirements/runtime.txt
UP_BUILD_PLATFORM=auto MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

安装时，`setup.py` 根据 `PLATFORM` 编译仓库提供的扩展。由厂商 SDK 或插件提供的算子，按该厂商的安装说明准备。

### 运行时适配接口

厂商 SDK 与下表兼容时，直接使用 [RuntimeBackend](../../up/runtime/backend.py)。有差异时，在插件 `runtime.py` 定义 `class Backend(RuntimeBackend)`，在 `__init__.py` 导入 `Backend`，并给 `register_backend` 传入 `backend_class=Backend`。只覆盖有差异的项。

| 后端方法或属性 | 接口约定 |
| --- | --- |
| `set_device(local_rank)` | 按可见逻辑卡号绑定当前进程，在初始化通信前完成。设备不可用或卡号越界时报错。 |
| `device` | 返回当前进程绑定的 `torch.device`，含设备类型和卡号。 |
| `module` | 默认取 `torch.<device_type>`。若 SDK 签名不同，在 `Backend.__init__` 调用 `super().__init__(platform, purpose=purpose)` 后，将 `self.module` 设为提供下表接口的适配器。 |
| `memory_available(device, needed_memory, reserve_bytes=0.5 * 1024**3)` | 返回 `bool`。按字节判断 `needed_memory < 总显存 − 已分配显存 − 预留量`。 |
| `amp` | 提供 `autocast(enabled=...)` 和 `GradScaler(enabled=...)`。scaler 需支持 `scale`、`unscale_`、`step`、`update`、`get_scale`、`state_dict`、`load_state_dict`，保留溢出跳步和状态恢复。 |
| `configure_dnn(options=None, legacy_nocudnn=None)` | 将 `enabled`、`benchmark`、`deterministic` 映射到厂商计算库。`allow_tf32` 设置卷积和矩阵乘的共同策略，`conv_allow_tf32` 可单独覆盖卷积。遇到不支持的显式选项时报错。 |
| `sync_batch_norm(input, weight, bias, mean, variance, eps, momentum, group)` | 在指定进程组同步统计量，更新运行均值和方差。输出与输入同形状、同设备，保留输入及仿射参数的梯度。 |

| `module` 需要提供的函数 | 返回值或行为 |
| --- | --- |
| `is_available()`、`device_count()`、`current_device()`、`set_device(index)` | 依次返回可用性（`bool`）、可见卡数（`int`）、当前卡号（`int`），或绑定指定卡。 |
| `get_device_name(device)`、`get_device_properties(index)` | 返回设备名（`str`）和设备属性对象，其 `total_memory` 以字节计。 |
| `memory_allocated(device=None)`、`max_memory_allocated(device=None)`、`reset_peak_memory_stats()` | 查询当前和峰值已分配字节数，或重置峰值统计。 |
| `empty_cache()`、`synchronize()` | 分别释放闲置缓存、等待设备任务完成。 |
| `manual_seed(seed)`、`get_rng_state()`、`set_rng_state(state)` | 设置设备随机种子，保存和恢复同一厂商的 RNG 状态。 |

## 2. 实现原生专用算子

卷积、矩阵乘等标准操作使用厂商 Torch。以下以 YOLOX-S 的匹配和检测后处理为例。

1. **查接口。** 在插件的 `native_ops.py` 继承 [NativeOps](../../up/platform/native.py)。按目标算子的签名核对形状、dtype、空输入和梯度，找到对应的 [NVIDIA 绑定](../../up/platform/nvidia/native_ops.py)。
2. **移植内核。** 参考 NVIDIA 的 [C++/CUDA 源码](../../up/extensions/csrc/)，用厂商编译器移植设备内核，或绑定等价的厂商优化算子。在插件内构建、安装扩展，由同名 `NativeOps` 方法调用。可微算子按原接口接入反向。共享 Torch 实现可作数值和性能对照。
3. **接入模型调用。** YOLOX-S 匹配用的 `overlap` 按 `+1` 闭区间计算。检测后处理调用连续坐标 `nms(boxes, scores, threshold)`。在本平台的 `NativeOps` 上绑定 `nms`，返回原设备上的 `int64` 框索引。外部插件省略此方法时，公共入口使用 Torch 连续坐标实现。[框匹配入口](../../up/extensions/python/iou_overlap.py) · [NMS 入口](../../up/platform/ops.py)

## 3. 验收

先确认 UP 能选中新设备并完成反向。

```bash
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
print(rt.platform, rt.device, rt.dist_backend)
PY
```

| 验收项 | 在新平台上检查什么 |
| --- | --- |
| 算子正确性 | 与 NVIDIA 使用相同输入和上游梯度，按原容差比对前向与反向。核对索引、空输入和任务使用的精度。 |
| 算子性能 | 用 profiler 确认训练和推理实际调用厂商内核。选模型常用形状，同卡、同精度预热后重复计时，与参考实现比较前向和反向耗时。 |
| 整网训练与推理 | 单卡检查参数更新、保存恢复、验证与推理。多卡检查集合通信，以及配方用到的 SyncBN、AMP 溢出跳步和恢复。 |

按[快速开始](../../README.md#quickstart)选择任务 YAML，设置 `CONFIG` 并准备数据。用同一份配置在新平台训练并对一张图片推理。

```bash
python -m up train --config "$CONFIG" --ng 4 --launch pytorch --opts runtime.platform "$PLATFORM"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch --ckpt "$CHECKPOINT" --img_path "$IMAGE" \
  --vis_dir predictions --opts runtime.platform "$PLATFORM"
```

再用完整验证集测试[批量推理和离线评分](../FRAMEWORK.md#离线评分)，核对预测条数和指标。

测训练效率时，在 `EpochKernelTimer` 接入厂商的设备同步、profiler 活动和内核事件解析。[计时方法与结果字段](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md#训练效率)

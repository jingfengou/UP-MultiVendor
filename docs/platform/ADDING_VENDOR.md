# 新平台接入指南

`RuntimeBackend` 负责设备、混合精度和通信，`NativeOps` 负责模型用到的专用算子。模型和训练配置沿用 UP。

## 1. 注册平台

在目标机器上安装匹配的驱动、SDK、厂商 PyTorch 和 TorchVision，激活环境。在仓库中创建插件包 `plugins/example/`，在 `__init__.py` 注册设备和算子。

```python
from up.platform.native import register_native_ops
from up.runtime import register_backend
from .native_ops import NativeOps

register_backend("example", device_type="example_device",
                 dist_backend="example_collective", extension="torch_example")
register_native_ops("example", NativeOps)
```

把 `example` 换成平台注册名，其余三项分别填 `torch` 设备名、`torch.distributed` 通信后端名和厂商设备模块名。厂商 Torch 已内建设备时可省略 `extension`。

```bash
# 在仓库根目录执行
export PLATFORM=example PLUGINPATH="$PWD/plugins/example"
python -m pip install -r requirements/runtime.txt
python -m pip install --no-build-isolation --no-deps -e .
```

### 运行时适配接口

厂商 SDK 与下表兼容时，直接使用 [RuntimeBackend](../../up/runtime/backend.py)。有差异时，在插件 `runtime.py` 定义 `class Backend(RuntimeBackend)`，在 `__init__.py` 导入 `Backend`，并给 `register_backend` 传入 `backend_class=Backend`。只覆盖有差异的项。

| 后端方法或属性 | 接口约定 |
| --- | --- |
| `set_device(local_rank)` | 按可见逻辑卡号绑定当前进程，在初始化通信前完成。设备不可用或卡号越界时报错。 |
| `device` | 返回当前进程绑定的 `torch.device`，含设备类型和卡号。 |
| `module` | 默认取 `torch.<device_type>`。若 SDK 签名不同，在 `Backend.__init__` 调用 `super().__init__(platform, purpose=purpose)` 后，将 `self.module` 设为提供下表接口的适配器。 |
| `memory_available(device, needed_memory, reserve_bytes=0.5 * 1024**3)` | 返回 `bool`。按字节判断 `needed_memory < 总显存 − 已分配显存 − 预留量`。 |
| `amp` | 提供 `autocast(enabled=...)` 和 `GradScaler(enabled=...)`。scaler 需支持 `scale`、`unscale_`、`step`、`update`、`get_scale`、`state_dict`、`load_state_dict`，保留溢出跳步和状态恢复。 |
| `configure_dnn(options=None, legacy_nocudnn=None)` | 将配方请求的 `enabled`、`benchmark`、`deterministic`、`allow_tf32` 映射到厂商计算库。TF32 涵盖卷积和矩阵乘，遇到不支持的显式选项时报错。 |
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
3. **接入模型调用。** YOLOX-S 匹配用的 `overlap`，从 [Python 包装](../../up/extensions/python/iou_overlap.py) 可追到 [C++ 入口和 CUDA 内核](../../up/extensions/csrc/iou_overlap/)。该算子按 `+1` 闭区间计算。检测后处理另用连续坐标 NMS，需在 [ops.py](../../up/platform/ops.py) 将对应平台分派到新内核，返回原设备上的 `int64` 框索引。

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

从[主实验配置表](MAIN_EXPERIMENTS.md)选择 YAML，按该模型准备数据、源码和实验目录，设置 `CONFIG`。用同一份配置在新平台训练并对一张图片推理。

```bash
python -m up train --config "$CONFIG" --ng 4 --launch pytorch --opts runtime.platform "$PLATFORM"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch --ckpt "$CHECKPOINT" --img_path "$IMAGE" \
  --vis_dir predictions --opts runtime.platform "$PLATFORM"
```

再用验证集目录测试批量推理和离线评分。[检测和分类示例](MAIN_EXPERIMENTS.md#4-训练推理与评分)

测训练效率时，在 `EpochKernelTimer` 接入厂商的设备同步、profiler 活动和内核事件解析。[计时方法与结果字段](MAIN_EXPERIMENTS.md#效率计时与离线-coco-ap)

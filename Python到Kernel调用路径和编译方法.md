# fla-npu：Python 到 Kernel 的调用链与编译方法

本文以 `chunk_local_cumsum` 为例，说明默认 AscendC 路径的 Python 接口、Stable ABI 适配、ACLNN、Host tiling、NPU kernel，以及 wheel 的构建和安装方法。

分析基线为 `066f47e4`，整理日期为 2026-10-15。本文记录源码调用关系与构建方法，不代表本次已完成编译或板端验证。仓内 Triton 算子使用另一条 JIT 编译与执行路径。

## 1. 总体关系

运行时调用链：

```text
Python 公开接口
  → Python 后端解析与参数包装
  → torch.ops.fla_npu_stable.<op>
  → PyTorch dispatcher
  → libfla_npu_stable.so
  → libcust_opapi.so 中的 ACLNN 接口
  → CANN executor / Host tiling / runtime / driver
  → NPU kernel
```

构建时产物链：

```text
Python 源码 ───────────────────────────────────────┐
C++ Stable ABI 适配源码 → libfla_npu_stable.so ─────┤
AscendC 算子源码 → Host 库 + Kernel 二进制 → OPP ──┤
                                                  ▼
                                                wheel
```

Host C++ 动态库与 NPU kernel 使用不同编译链路：普通 C++ 编译器生成 Host `.so`，CANN AscendC 工具链生成目标 SoC 的设备代码。AscendC 路径运行时使用已打包的设备二进制。

## 2. 调用路径与源码文件

下表路径相对于仓库根目录。

| 顺序 | 文件 | 职责 |
| --- | --- | --- |
| 1 | [`ascendc/__init__.py`](../torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py) | 导出公开接口；`_get_direct_op()` 解析并缓存后端 |
| 2 | [`_stable.py`](../torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py) | 加载适配库；整理参数、获取 stream；调用 `torch.ops` |
| 3 | [`stable_ops.cpp`](../torch_custom/fla_npu/csrc/src/stable_ops.cpp) | 注册 schema 与 C++ 实现 |
| 4 | [`boxed.h`](../torch_custom/fla_npu/csrc/include/stable/boxed.h) | 将 dispatcher 参数栈拆成 C++ 参数，并装回返回值 |
| 5 | [`stable_chunk_local_cumsum.cpp`](../torch_custom/fla_npu/csrc/src/stable_chunk_local_cumsum.cpp) | 分配输出；组织本算子的 ACLNN 参数 |
| 6 | [`acl_meta.h`](../torch_custom/fla_npu/csrc/include/stable/acl_meta.h) | 提取 torch tensor 元数据、创建 ACL 描述符 |
| 7 | [`exec.h`](../torch_custom/fla_npu/csrc/include/stable/exec.h) | ACLNN 两阶段调用、workspace 分配与 launch 提交 |
| 8 | [`runtime.cpp`](../torch_custom/fla_npu/csrc/src/runtime.cpp) | 动态库加载、符号查找与缓存、task queue 对接 |
| 9 | [`aclnn_chunk_local_cumsum.cpp`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_host/op_api/aclnn_chunk_local_cumsum.cpp) | `GetWorkspaceSize` 与第二阶段执行接口 |
| 10 | [`op_api/chunk_local_cumsum.cpp`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_host/op_api/chunk_local_cumsum.cpp) | L0 算子封装；将 AICore 算子加入 executor |
| 11 | [`chunk_local_cumsum_tiling.cpp`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_host/chunk_local_cumsum_tiling.cpp) | 校验输入，计算分核、切块和 tiling key |
| 12 | [`op_kernel/chunk_local_cumsum.cpp`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_kernel/chunk_local_cumsum.cpp) | 设备入口、任务调度、数据搬运与累加 |

第 6～8 项为多个算子共用的基础设施，并不是每层都只在进入下一层前调用一次。L0 算子与 tiling、kernel 之间由 CANN 框架衔接。

配套定义：

- [`chunk_local_cumsum_def.cpp`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_host/chunk_local_cumsum_def.cpp)：CANN 算子的输入、输出、属性、dtype 和格式。
- [`chunk_local_cumsum_infershape.cpp`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_host/chunk_local_cumsum_infershape.cpp)：输出 shape / dtype 推导。
- [`chunk_local_cumsum_tiling_data.h`](../fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_local_cumsum/op_kernel/chunk_local_cumsum_tiling_data.h)：Host 与 Device 共享的 tiling 数据结构。

## 3. Python 怎样找到 C++ 实现

### 3.1 公开接口解析后端

```python
from fla_npu.ops.ascendc import chunk_local_cumsum

out = chunk_local_cumsum(g, chunk_size=64)
```

首次调用时，公开 wrapper 通过 `_get_direct_op("npu_chunk_local_cumsum")` 解析实现：

1. `_prepare_direct_runtime()` 准备内嵌 OPP，并加载自定义 op_api 库。
2. `_get_stable_op(name)` 优先获取 Stable ABI 后端函数。
3. Stable 不可用时，查找 ctypes 参考实现；两者都不可用则报错。
4. 记录选中的后端；对修改输入状态的算子，按需补充梯度限制和版本计数处理。
5. 按算子名缓存解析结果。公开 wrapper 还会在首次调用后绑定所选函数。

`_get_direct_op()` 返回 Python 函数，不执行数值计算，也不负责根据 shape 选择设备 kernel。

`FLA_NPU_STABLE_ABI=ctypes` 可显式选择参考后端；`FLA_NPU_STABLE_VALIDATE=1` 对有 ctypes 参考实现的算子走完整 Python 校验路径。仅由 launcher 提供的算子没有同样的回退。后端相关环境变量应在首次解析前设置。

### 3.2 第一次按名字查找：Python 模块属性

`_get_stable_op()` 的核心逻辑为：

```python
from . import _stable

_stable.load()
if not _stable.available():
    return None

return getattr(_stable, name, None)
```

当 `name="npu_chunk_local_cumsum"` 时，`getattr` 返回 `_stable.py` 中定义的 `npu_chunk_local_cumsum` 函数对象。

`available()` 当前检查的是一个代表性算子的注册状态，具体目标 wrapper 则由最后的 `getattr` 查找。

### 3.3 加载共享库，注册算子

`_stable.load()` 调用：

```python
torch.ops.load_library(path_to_libfla_npu_stable_so)
```

默认路径为包根目录的 `libfla_npu_stable.so`，可用 `FLA_NPU_STABLE_LIB` 指定。加载动态库时执行 C++ 静态初始化代码，完成两类注册：

```cpp
STABLE_TORCH_LIBRARY(fla_npu_stable, m) {
  m.def(kSchema_chunk_local_cumsum);
}

STABLE_TORCH_LIBRARY_IMPL(fla_npu_stable, CompositeExplicitAutograd, m) {
  m.impl("npu_chunk_local_cumsum",
         &boxed_adapter<run_npu_chunk_local_cumsum>);
}
```

schema 描述参数和返回值；`m.impl()` 将算子名显式绑定到 C++ 函数指针。宏内部通过 `aoti_torch_library_def`、`aoti_torch_library_impl` 等 C 接口进行注册。

### 3.4 第二次按名字查找：PyTorch 注册算子

Python wrapper 整理参数后，通过 `_op(name)` 获取并缓存：

```python
getattr(torch.ops.fla_npu_stable, name)
```

实际调用等价于：

```python
torch.ops.fla_npu_stable.npu_chunk_local_cumsum(
    g, host_cu_seqlens, host_chunk_indices,
    chunk_size, reverse, scale, head_first,
    output_dtype_code, current_stream_ptr,
)
```

PyTorch dispatcher 随后进入注册的 `boxed_adapter`。适配器从 `StableIValue` 参数栈拆出 tensor、整数、布尔值等参数，调用 `run_npu_chunk_local_cumsum()`，再将返回 tensor 装回栈。

```text
getattr(_stable, name)               → Python wrapper
getattr(torch.ops.fla_npu_stable, name) → 注册算子入口
m.impl(name, function_pointer)       → 对应 C++ 实现
```

## 4. Stable ABI 的含义与边界

API 描述源码怎样调用；ABI 描述编译后的二进制怎样互相调用，包括符号、参数传递和对象布局。Stable ABI 的目标是让约定的二进制接口跨版本保持兼容。

当前适配层使用 `torch::stable::Tensor` 包装、tensor handle 和 `aoti_torch_*` C 接口，减少对 PyTorch C++ 对象布局和 CPython 扩展 ABI 的绑定。它通过 dispatcher 注册，不使用 `PYBIND11_MODULE` 暴露本算子。

当前 [`build_stable.py`](../torch_custom/fla_npu/csrc/build_stable.py) 仍会读取构建环境的 torch 库路径，并链接 `libtorch_cpu`、`c10`、`torch` 和 `dl`。Stable ABI 不等于没有框架依赖，也不代表任意版本组合都兼容；目标环境必须提供所用符号，CPU 架构、系统库、CANN、torch / torch_npu 和 SoC 仍需匹配并验证。

dispatcher 注册本身不自动提供反向公式、FakeTensor 或完整图编译支持。

## 5. C++ 到 ACLNN，再到 Kernel

### 5.1 输出与描述符

`run_npu_chunk_local_cumsum()` 获取输入元数据，使用 PyTorch 分配器在对应设备上分配输出，然后调用 `FLA_STABLE_EXEC`。

```text
torch tensor
  → data pointer / shape / stride / dtype / storage offset / device
  → TensorMeta
  → aclTensor
```

创建 `aclTensor` 描述符本身不复制整块输入数据。后续 ACLNN 的连续化等步骤可能引入额外的数据搬运。

### 5.2 两阶段 ACLNN

公共 `exec()` 解析并缓存 ACLNN 符号，执行：

```text
aclnnChunkLocalCumsumGetWorkspaceSize(...)
  → 返回 workspace 大小和 executor
  → 适配层分配 NPU workspace
aclnnChunkLocalCumsum(workspace, size, executor, stream)
  → CommonOpExecutorRun(...)
```

该算子的第一阶段实现组织 `Contiguous → L0 ChunkLocalCumsum → ViewCopy` 执行计划。L0 包装将可选 `aclIntArray` 转为 tensor，并通过 `ADD_TO_LAUNCHER_LIST_AICORE` 加入算子任务。

当前 launcher 可对接 torch_npu 的 Host task queue；具备可用队列接口时按队列顺序提交，否则走直接提交。stream 的读取方式与提交方式配套，stream 指针逐次获取。

动态库职责：

| 动态库 | 作用 |
| --- | --- |
| `libfla_npu_stable.so` | PyTorch 桥接、参数转换、输出及 workspace 分配 |
| 包内 `libcust_opapi.so` | 本仓自定义算子的 ACLNN 实现 |
| CANN `libopapi.so` | CANN 公共能力与相关符号 |

### 5.3 Host tiling

tiling 校验 shape、dtype、属性及变长索引，读取硬件 AIV 核数与 UB 容量，计算任务数、切块与执行分支，并通过 `SetBlockDim`、`SetTilingKey` 和 tiling 数据结构传递给 Device。

对本算子，FP32 正向优化路径保留原始 `B/H`；通用路径将 `B×H` 合并为独立序列，tiling 的 `h=1`。因此 tiling 字段不能直接当成原始 tensor 维度解释。

定长 FP32 正向优化路径中，`chunk_size=128` 可选择 key 1 特化，其余情况使用 key 0。源码声明的 16 MiB 系统 workspace 与 kernel 的 UB 临时 buffer 是不同层次的存储。

CANN 内部的具体加载、回调和缓存实现需结合目标版本或运行跟踪分析；仓内源码只直接展示接口、注册与 kernel 边界。

### 5.4 Device kernel

设备入口接收 GM 地址和 tiling：

```cpp
void chunk_local_cumsum(
    GM_ADDR g, GM_ADDR cuSeqlens, GM_ADDR chunkIndices,
    GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling);
```

入口根据 tiling key 和 dtype 选择模板实例，执行 `Init()`、`Process()`。普通定长任务按 `GetBlockIdx()` 和 `GetBlockNum()` 分给多个 AIV 核；部分条件下改用连续 chunk 范围均衡负载。

FP32 正向优化路径为：

```text
GM 输入 → MTE2 / DataCopyPad → UB 输入队列
       → Vector CumSum<float> → 可选 scale
       → UB 输出队列 → MTE3 / DataCopyPad → GM 输出
```

多个 chunk 可以合并搬运，但扫描仍按独立 chunk 计算。128 元素特化在满足条件时，先按四段 32 元素扫描，再合并段间 carry。通用路径逐时间位置累加，FP16/BF16 输入先转 FP32，输出时按目标 dtype 转换。队列与事件保证搬运、计算及 buffer 复用的依赖。

返回 Python tensor 与 NPU 完成计算不是同一时刻。设备工作按 stream 顺序异步执行，读取 CPU 结果或显式同步时才等待完成。

## 6. 编译链与交付产物

```text
scripts/build_wheel.py
  → pip wheel --no-build-isolation --no-deps
  → 根 setup.py
      ├─ _build_run_package()
      │   → build.sh → CMake + CANN
      │   → Host 动态库、目标 SoC kernel、配置索引 → OPP .run
      ├─ _stage_run_package() → 暂存内嵌 OPP
      ├─ _build_stable_inplace()
      │   → csrc/build_stable.py → libfla_npu_stable.so
      └─ Python 文件 + Stable 适配库 + OPP → dist/*.whl
```

`.run` 用于安装 OPP；`.whl` 还包含 Python runtime 和 Stable 适配库。OPP 包含 op_api、Host tiling / proto、设备二进制与配置索引。

## 7. 全量编译与安装

在昇腾 Linux 机器、已激活的 conda/venv 环境中，于仓库根目录执行。torch、torch_npu、triton-ascend 需预先按 CANN 和 Python 安装匹配版本，本仓不自动安装。

| 产品 | `FLA_NPU_SOC` / `--soc` | 仓库声明的最低 CANN |
| --- | --- | --- |
| A2 | `ascend910b` | 8.5.2 |
| A3 | `ascend910_93` | 8.5.2 |
| A5 | `ascend950` | 9.0.0 |

以下以 A5 为例，CANN 安装路径按实际环境调整：

```bash
cd /实际路径/flash-linear-attention-npu
source /usr/local/Ascend/ascend-toolkit/set_env.sh

python -m pip install -r requirements.txt
python -m pip install 'setuptools>=70.1' wheel packaging psutil

# 完整预检；无卡纯构建环境可加 --build-only
FLA_NPU_SOC=ascend950 python scripts/check_npu_env.py

# 全量编译，16 路并行
FLA_NPU_SOC=ascend950 \
  python scripts/build_wheel.py --build-args="-j16"

# 使用本轮生成的准确文件名，脚本也会打印安装命令
python -m pip install --force-reinstall --no-cache-dir --no-deps \
  dist/<实际wheel文件名>.whl

python -c "import fla_npu; print('ok')"
python scripts/check_packaged_wheel_api.py
```

`--build-only` 跳过 torch 系与设备相关检查，不代表后续适配库编译不需要 torch。API 检查通过也不等于完整数值精度和性能验证通过。

## 8. 局部构建与更新

### 8.1 指定算子范围的 wheel

```bash
FLA_NPU_SOC=ascend950 \
FLA_NPU_OPS=chunk_local_cumsum,chunk_fwd_o \
  python scripts/build_wheel.py --build-args="-j16"
```

该命令生成指定算子范围的包。一键编包会清理上一轮 `build/`、`build_out/`、`output/` 中间产物，不会自动保留其他算子组成完整增量 wheel。

### 8.2 已安装完整 wheel，只更新 AscendC 实现

```bash
bash build.sh --soc=ascend950 --pkg \
  --vendor_name=fla_npu --ops=chunk_local_cumsum -j16

./build_out/<实际run文件名>.run --install
```

run 安装器将 OPP 合并覆盖到当前 Python 环境的内嵌 OPP。局部包可能整体替换共享 op_api、tiling、proto 库，影响范围不一定局限于 `--ops` 指定算子，需查看安装器状态表。更新后重启 Python 进程以加载新动态库。

若修改 Python wrapper 或新增注册，优先重新构建 wheel，确保 wrapper、Stable 适配库和 OPP 配套。

## 9. 验证顺序与阅读建议

推荐按以下顺序确认：

1. 环境预检：CANN、Python 构建依赖及运行时能力。
2. 构建：确认 wheel / run 正常生成。
3. 安装与 API：确认导入、动态库和公开接口。
4. 单算子设备验证：运行 CPU reference 对比，检查精度结果。
5. 端到端验证：覆盖实际 GDN / KDA 调用链。
6. 性能验证：正确性通过后，在同硬件与相同输入条件下测量。

源码阅读可先沿六个核心文件展开：

```text
_stable.py
  → stable_chunk_local_cumsum.cpp
  → stable/exec.h
  → op_api/aclnn_chunk_local_cumsum.cpp
  → op_host/chunk_local_cumsum_tiling.cpp
  → op_kernel/chunk_local_cumsum.cpp
```

进一步参考：[开发者指南](开发者指南.md)、[离线编译与使用指南](离线编译与使用指南.md)、[解耦架构说明](architecture/torch-npu-decoupled-architecture.md)。实现细节以对应源码为准。

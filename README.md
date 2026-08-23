# LuGuan

**Lightweight Unified GPU Acceleration Network**

> 比 OpenGL 简单、比 Vulkan 轻量的 Python GPU 计算库
> —— 基于 OpenGL 4.3 计算着色器，面向核显（iGPU）优化。

`v0.3.0` · I0L_S™ © 2026 I0L_S

---

## 特性

- **轻量**：只用 OpenGL 4.3 计算着色器（SSBO）做通用计算，不引入 Vulkan 的复杂度
- **核显友好**：启动时自动检测 GPU（Intel UHD/HD、Iris/Xe、AMD Vega），自适应 workgroup 大小与 FP16
- **NumPy 风格**：`Tensor` 运算符重载 + 切片读回，上手零门槛
- **异步流式计算**（v0.3.0）：`Stream` 命令队列，buffer 级算子可在 GPU 上链式执行，中间无 CPU 往返
- **错误处理与调试工具**（v0.3.0）：`ShapeError` / `GLException` 异常层级、严格错误检查上下文、`print_info()` / `debug_buffer()`
- **更全的数学算子**（v0.3.0）：三角函数、双参数反正切、裁剪、取整、归约 min/prod 等
- **性能**：Buffer 池复用、着色器缓存、内置 Profiler 计时报告

## 安装

```bash
pip install numpy PyOpenGL PyOpenGL-accelerate glfw
```

可选（音频可视化示例需要）：

```bash
pip install scipy soundfile sounddevice
```

要求：Python 3.8+，支持 OpenGL 4.3+ 的 GPU（核显即可），Windows / Linux。

## 快速开始

```python
from luguan import Context, Tensor

with Context(debug=False) as ctx:
    a = Tensor(ctx, [1.0, 2.0, 3.0, 4.0])
    b = a * 2 + 1
    print(b.numpy())        # [3. 5. 7. 9.]
    print(a.sum().numpy())  # [10.]
```

GPU 矩阵乘法：

```python
from luguan import Context, matmul
import numpy as np

with Context() as ctx:
    A = np.random.rand(256, 256).astype('float32')
    B = np.random.rand(256, 256).astype('float32')
    C = matmul(ctx, A, B)   # 返回 numpy 结果
    print(C.shape)
```

异步流式计算（Stream，v0.3.0）：

```python
from luguan import Context
import numpy as np

with Context() as ctx:
    s = ctx.create_stream()
    A = np.ones((64, 64), np.float32)

    buf_a = ctx.create_buffer(A)          # 输入 buffer
    buf_c = ctx.empty_buffer((64, 64))    # 输出 buffer
    buf_d = ctx.empty_buffer((64, 64))

    s.matmul(buf_a, buf_a, buf_c)          # 入队：c = A@A
    s.elementwise_add(buf_c, buf_a, buf_d) # 链式：d = c + A，全程 GPU
    s.wait()                               # 一次性等待全部完成
    print(buf_d.read()[0, :3])             # wait 之后才能安全读回
```

## API 一览

### Context

| 方法 | 说明 |
|---|---|
| `Context(backend='auto', debug=False, reuse_context=False, enable_profiler=False)` | 创建上下文；`reuse_context=True` 复用已有 GL 窗口上下文 |
| `create_buffer(data, usage='dynamic')` | 从 ndarray 或字节数创建 GPU Buffer |
| `empty_buffer(shape, dtype)` | 创建形状正确的空 Buffer（常用于 Stream 输出） |
| `create_compute_shader(source)` | 编译自定义计算着色器 |
| `create_stream()` | 创建异步计算流（v0.3.0） |
| `finish()` | 阻塞等待 GPU 完成 |
| `check_gl_errors(strict=False)` | 轮询 GL 错误；`strict=True` 抛 `GLException`（v0.3.0） |
| `with ctx.error_check():` | 严格错误检查上下文（v0.3.0） |
| `print_info()` | 打印 GPU / 缓存 / 池状态摘要（v0.3.0） |
| `debug_buffer(buf)` | 读回并打印 buffer 的 head/tail 数值（v0.3.0） |
| `with Context() as ctx:` | 支持上下文管理器，退出自动清理并打印 Profiler 报告 |

### 数学算子（模块级函数，输入 numpy 输出 numpy）

| 分类 | 函数 |
|---|---|
| 矩阵 | `matmul`、`transpose` |
| 向量 | `vector_add` |
| 逐元素 | `elementwise_add / sub / mul / div / pow / sqrt / exp / log` |
| 三角（v0.3.0） | `elementwise_sin / cos / tan / atan / atan2` |
| 裁剪 / 取整（v0.3.0） | `elementwise_abs / floor / clip` |
| 归约 | `reduce_sum`（支持 axis=-1 与全局）、`reduce_max`、`reduce_mean`、`reduce_min`（v0.3.0）、`reduce_prod`（v0.3.0） |
| 图像 | `image_blur`、`conv2d`、`liquid_glass` |
| 游戏/物理 | `batch_collision_check`（AABB） |
| 通用 | `parallel_for`（用户传入 GLSL main 主体） |

### Tensor

NumPy 风格 GPU 张量：`+ - * @` 运算符重载、`sum/max/min/prod/mean/transpose`、`sqrt/exp/log/pow/sin/cos/tan/atan/atan2/abs/floor/clip`、`tensor.numpy()` 读回、`tensor[i:j]` 切片读回。

### Stream（v0.3.0，异步流式计算）

buffer 级算子，只 dispatch 不读回，可在 GPU 上链式执行：

- `matmul(a, b, c)`（维度自动推导）
- `elementwise_add / sub / mul / div / atan2 / sin / cos / tan / atan / abs / floor / clip`
- `vector_add`、`reduce_sum / reduce_min / reduce_prod`（部分结果写 c，CPU 端 `c.read().sum()/.min()/.prod()` 收尾）
- 同步：`wait()` / `sync()`（glFenceSync + glClientWaitSync）、`is_done()` 非阻塞轮询

### 错误处理（v0.3.0）

```python
from luguan import ShapeError, GLException

# 形状不匹配抛 ShapeError（同时是 ValueError，向后兼容）
try:
    elementwise_add(ctx, np.zeros(4), np.zeros(8))
except ShapeError:
    ...

# 严格 GL 错误检查
with ctx.error_check():
    ...  # 此处 GL 错误会抛 GLException
```

## 性能

`benchmark.py` 对比 LUGUAN vs 纯 OpenGL vs NumPy（Intel UHD 实测，v0.3.0）：

| 操作 | NumPy (CPU) | 纯 OpenGL | LUGUAN |
|---|---|---|---|
| vector_add 1024 | 0.001 ms | 0.590 ms | 0.522 ms |
| matmul 256×256 | 0.172 ms | 14.920 ms | 2.216 ms |
| matmul 1024×1024 | 9.830 ms | 3887.9 ms | 91.194 ms |

> 注：纯 OpenGL 的 matmul 是朴素三重循环实现，与 LUGUAN 的分块共享内存算法不同口径，差值包含算法差距。

## 示例应用

**audio-visualizer** —— GPU 音频可视化播放器（独立示例项目，位于本仓库同级目录 `audio-visualizer/`，依赖本库）：

- `audio_engine`：soundfile 加载 + sounddevice 实时播放 + numpy.fft 实时频谱
- `gpu_visualizer`：luguan 计算着色器（频谱聚合 128 bands + 4096 粒子物理）
- `renderer`：OpenGL 渲染（频谱柱 / 粒子点精灵 / 波形线 / UI）
- 控制：空格播放/暂停、`T` 切换主题（neon/fire/ocean/matrix/rainbow）、`←→` 快退快进、`ESC` 退出、拖拽加载、滚轮音量

> 如需把示例一并放进本仓库，将 `audio-visualizer/` 复制到仓库根目录即可。

## 版本历史

- **v0.3.0**：异步流式计算（`Stream` 命令队列）、错误处理与调试工具（异常层级 / `error_check()` / `print_info()` / `debug_buffer()`）、三角函数 / 裁剪 / 归约 min-prod 算子
- **v0.2.4**：float32 类型安全、Buffer 池真正接入所有 kernel、磁盘着色器缓存、matmul 分块自适应

## 已知限制

- 目前仅实现 OpenGL 后端（Vulkan 规划中）
- 同步算子每帧有一次 CPU↔GPU 全量拷贝（API 设计使然）；追求逐算子零往返请用 `Stream`
- 磁盘着色器缓存依赖驱动对 `glGetProgramBinary` 的支持（Intel Windows 驱动不支持时会自动禁用，不影响功能）

## 许可证

I0L_S™ © 2026 I0L_S。上传 GitHub 时建议补充 LICENSE 文件。

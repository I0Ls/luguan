# luguan/__init__.py
# I0L_S™
# © 2026 I0L_S
"""
LuGuan - Lightweight Unified GPU Acceleration Network
v0.3.0 - 新增：异步流式计算（Stream 命令队列）、错误处理与调试工具、三角函数/裁剪/归约等数学算子
比OpenGL简单、比Vulkan轻量的Python GPU计算库
"""

__version__ = "0.3.0"

from .context import Context
from .buffer import Buffer
from .compute import (
    ComputeShader,
    matmul,
    vector_add,
    image_blur,
    liquid_glass,
    parallel_for,
    batch_collision_check,
    transpose,
    reduce_sum,
    reduce_max,
    reduce_mean,
    reduce_min,
    reduce_prod,
    elementwise_add,
    elementwise_sub,
    elementwise_mul,
    elementwise_div,
    elementwise_pow,
    elementwise_sqrt,
    elementwise_exp,
    elementwise_log,
    elementwise_sin,
    elementwise_cos,
    elementwise_tan,
    elementwise_atan,
    elementwise_atan2,
    elementwise_abs,
    elementwise_floor,
    elementwise_clip,
    conv2d,
    clear_shader_cache,
    clear_buffer_pool,
)
from .tensor import Tensor
from .profiler import Profiler
from .stream import Stream
from .errors import LuguanError, ShapeError, GLException

__all__ = [
    # 核心
    'Context',
    'Buffer',
    'ComputeShader',
    'Tensor',
    'Profiler',
    # 矩阵运算
    'matmul',
    'transpose',
    # 向量运算
    'vector_add',
    # 逐元素操作
    'elementwise_add',
    'elementwise_sub',
    'elementwise_mul',
    'elementwise_div',
    'elementwise_pow',
    'elementwise_sqrt',
    'elementwise_exp',
    'elementwise_log',
    'elementwise_sin',
    'elementwise_cos',
    'elementwise_tan',
    'elementwise_atan',
    'elementwise_atan2',
    'elementwise_abs',
    'elementwise_floor',
    'elementwise_clip',
    # 归约操作
    'reduce_sum',
    'reduce_max',
    'reduce_mean',
    'reduce_min',
    'reduce_prod',
    # 图像处理
    'image_blur',
    'liquid_glass',
    'conv2d',
    # 游戏/物理
    'batch_collision_check',
    # 通用接口
    'parallel_for',
    # 清理工具
    'clear_shader_cache',
    'clear_buffer_pool',
    # 异步流
    'Stream',
    # 异常
    'LuguanError',
    'ShapeError',
    'GLException',
]

# 导入时打印版本信息（Pygame风格）
import os

if not os.environ.get('LUGUAN_SILENT', ''):
    print(f"[LUGUAN] {__version__} - Lightweight Unified GPU Acceleration Network")
    print("[LUGUAN] I0L_S™  |  © 2026 I0L_S")
    print("[LUGUAN] Set LUGUAN_SILENT=1 to suppress this message")

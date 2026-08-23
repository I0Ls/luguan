# luguan/stream.py
# I0L_S™
# © 2026 I0L_S
import time
import numpy as np

from .compute import (
    _get_cached_shader,
    _record_time,
    _matmul_source,
    _elementwise_binary_source,
    _elementwise_unary_source,
    _reduce_global_source,
)
from .errors import ShapeError


def _n_elems(buf) -> int:
    """buffer 的元素个数（size 字节 / dtype itemsize）"""
    itemsize = np.dtype(buf._dtype).itemsize
    return buf.size // itemsize


class Stream:
    """GPU 计算流：命令队列式异步执行（流式计算）

    与同步 kernel（输入 numpy、阻塞读回）不同，Stream 的算子操作的是
    GPU Buffer：只入队 dispatch，不读回、不 glFinish，多个算子可以在
    GPU 上链式执行（中间无 CPU 往返），最后一次性 wait() 同步。

    用法：:

        s = ctx.create_stream()
        a = ctx.create_buffer(np.ones((64, 64), np.float32))
        b = ctx.create_buffer(np.ones((64, 64), np.float32))
        c = ctx.empty_buffer((64, 64))
        s.matmul(a, b, c)
        s.elementwise_add(c, a, d)   # c 的结果直接喂给下一算子，全程在 GPU
        s.wait()                      # 全部完成
        result = c.read()             # wait 之后才能安全读回

    注意：必须 wait()/sync() 之后才能 read() 输出 buffer。
    """

    def __init__(self, ctx):
        self.ctx = ctx
        self._fence = None   # glFenceSync 句柄，指向最近一次入队的同步点
        self._pending = 0

    # ============ 同步原语 ============

    def _update_fence(self):
        """记录当前 GPU 队列的最新同步点"""
        gl = self.ctx._gl
        if self._fence is not None:
            gl.glDeleteSync(self._fence)
        self._fence = gl.glFenceSync(gl.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)

    def wait(self, timeout_ns=None):
        """等待本 stream 所有已入队操作完成"""
        if self._fence is None:
            return
        gl = self.ctx._gl
        start = time.perf_counter()
        if timeout_ns is None:
            gl.glClientWaitSync(self._fence, gl.GL_SYNC_FLUSH_COMMANDS_BIT, gl.GL_TIMEOUT_IGNORED)
        else:
            gl.glClientWaitSync(self._fence, gl.GL_SYNC_FLUSH_COMMANDS_BIT, int(timeout_ns))
        elapsed = (time.perf_counter() - start) * 1000
        _record_time(self.ctx, 'stream_wait', elapsed)
        gl.glDeleteSync(self._fence)
        self._fence = None
        self._pending = 0

    def sync(self):
        """wait() 的别名"""
        self.wait()

    def is_done(self) -> bool:
        """非阻塞轮询：全部入队操作已完成返回 True"""
        if self._fence is None:
            return True
        gl = self.ctx._gl
        status = gl.glClientWaitSync(self._fence, gl.GL_SYNC_FLUSH_COMMANDS_BIT, 0)
        return status in (gl.GL_ALREADY_SIGNALED, gl.GL_CONDITION_SATISFIED)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.wait()

    # ============ 内部 dispatch ============

    def _dispatch(self, kernel_name, shader, bindings, uniforms, x, y=1, z=1):
        """绑定 buffers -> 设置 uniforms -> dispatch（只提交，不读回）"""
        start = time.perf_counter()
        for i, buf in enumerate(bindings):
            buf.bind(i)
        for name, val in uniforms.items():
            shader.uniform(name, val)
        shader.dispatch(x, y, z)
        elapsed = (time.perf_counter() - start) * 1000
        self.ctx.last_time_ms = elapsed
        _record_time(self.ctx, kernel_name, elapsed)
        self._update_fence()
        self._pending += 1

    # ============ buffer 级算子（只 dispatch，不读回） ============

    def matmul(self, a, b, c):
        """GPU 矩阵乘法 c = a @ b（维度从 a/b 的 shape 推导）"""
        m, k = a.shape
        k2, n = b.shape
        if k != k2:
            raise ShapeError(f"Stream.matmul shape mismatch: {a.shape} vs {b.shape}")
        if c.size < m * n * 4:
            raise ShapeError(f"Stream.matmul output buffer too small: need {m * n * 4}B, got {c.size}B")
        wg_size = self.ctx._igpu_config.get('workgroup_size', 256)
        tile_size = min(16, int(np.sqrt(wg_size)))
        cache_key = f"matmul_tiled_{tile_size}"
        shader = _get_cached_shader(self.ctx, cache_key, _matmul_source(tile_size))
        self._dispatch('stream_matmul', shader, [a, b, c], {'M': m, 'N': n, 'K': k},
                       (n + tile_size - 1) // tile_size,
                       (m + tile_size - 1) // tile_size)

    def _elementwise_binary(self, name, expr, a, b, c):
        n = _n_elems(a)
        if c.size < a.size:
            raise ShapeError(f"Stream.{name} output buffer too small")
        wg = min(self.ctx._igpu_config.get('workgroup_size', 128), 256)
        cache_key = f"{name}_{wg}"
        shader = _get_cached_shader(self.ctx, cache_key, _elementwise_binary_source(wg, expr))
        self._dispatch(f"stream_{name}", shader, [a, b, c], {'N': n}, (n + wg - 1) // wg)

    def elementwise_add(self, a, b, c):
        """c = a + b"""
        self._elementwise_binary('elementwise_add', 'a[idx] + b[idx]', a, b, c)

    def elementwise_sub(self, a, b, c):
        """c = a - b"""
        self._elementwise_binary('elementwise_sub', 'a[idx] - b[idx]', a, b, c)

    def elementwise_mul(self, a, b, c):
        """c = a * b"""
        self._elementwise_binary('elementwise_mul', 'a[idx] * b[idx]', a, b, c)

    def elementwise_div(self, a, b, c):
        """c = a / b"""
        self._elementwise_binary('elementwise_div', 'a[idx] / b[idx]', a, b, c)

    def elementwise_atan2(self, a, b, c):
        """c = atan2(a, b)"""
        self._elementwise_binary('elementwise_atan2', 'atan(a[idx], b[idx])', a, b, c)

    def vector_add(self, a, b, c):
        """向量加法（= elementwise_add）"""
        self.elementwise_add(a, b, c)

    def _elementwise_unary(self, name, expr, a, c, uniforms=None):
        n = _n_elems(a)
        if c.size < a.size:
            raise ShapeError(f"Stream.{name} output buffer too small")
        wg = min(self.ctx._igpu_config.get('workgroup_size', 128), 256)
        extra = ''
        if uniforms:
            extra = '\n'.join(f'uniform float {k};' for k in uniforms) + '\n'
        cache_key = f"{name}_{wg}"
        shader = _get_cached_shader(self.ctx, cache_key, _elementwise_unary_source(wg, expr, extra))
        all_uniforms = {'N': n}
        if uniforms:
            all_uniforms.update(uniforms)
        self._dispatch(f"stream_{name}", shader, [a, c], all_uniforms, (n + wg - 1) // wg)

    def elementwise_sin(self, a, c):
        """c = sin(a)"""
        self._elementwise_unary('elementwise_sin', 'sin(a[idx])', a, c)

    def elementwise_cos(self, a, c):
        """c = cos(a)"""
        self._elementwise_unary('elementwise_cos', 'cos(a[idx])', a, c)

    def elementwise_tan(self, a, c):
        """c = tan(a)"""
        self._elementwise_unary('elementwise_tan', 'tan(a[idx])', a, c)

    def elementwise_atan(self, a, c):
        """c = atan(a)"""
        self._elementwise_unary('elementwise_atan', 'atan(a[idx])', a, c)

    def elementwise_abs(self, a, c):
        """c = |a|"""
        self._elementwise_unary('elementwise_abs', 'abs(a[idx])', a, c)

    def elementwise_floor(self, a, c):
        """c = floor(a)"""
        self._elementwise_unary('elementwise_floor', 'floor(a[idx])', a, c)

    def elementwise_clip(self, a, lo, hi, c):
        """c = clamp(a, lo, hi)"""
        self._elementwise_unary('elementwise_clip', 'clamp(a[idx], LO, HI)', a, c,
                                uniforms={'LO': float(lo), 'HI': float(hi)})

    def _reduce_global(self, cache_key, profiler_name, init_val, combine_expr, a, c):
        n = _n_elems(a)
        wg = 256
        num_groups = (n + wg - 1) // wg
        if c.size < num_groups * 4:
            raise ShapeError(f"Stream.{profiler_name} output buffer too small")
        shader = _get_cached_shader(self.ctx, cache_key, _reduce_global_source(wg, init_val, combine_expr))
        self._dispatch(profiler_name, shader, [a, c], {'N': n}, num_groups)

    def reduce_sum(self, a, c):
        """全局求和：各 workgroup 部分和写入 c，CPU 端 c.read().sum() 得结果"""
        self._reduce_global('reduce_sum_global_256', 'stream_reduce_sum', '0.0',
                            'sdata[tid] + sdata[tid + s]', a, c)

    def reduce_min(self, a, c):
        """全局最小值：各 workgroup 部分值写入 c，CPU 端 c.read().min() 得结果"""
        self._reduce_global('reduce_min_256', 'stream_reduce_min', '3.402823466e38',
                            'min(sdata[tid], sdata[tid + s])', a, c)

    def reduce_prod(self, a, c):
        """全局连乘：各 workgroup 部分积写入 c，CPU 端 c.read().prod() 得结果"""
        self._reduce_global('reduce_prod_256', 'stream_reduce_prod', '1.0',
                            'sdata[tid] * sdata[tid + s]', a, c)

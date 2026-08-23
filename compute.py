# luguan/compute.py
# I0L_S™
# © 2026 I0L_S
import numpy as np
import time
import struct
import ctypes
import hashlib
from pathlib import Path
from functools import lru_cache

from .errors import ShapeError

# ============ 着色器缓存（Context实例级）============

class ComputeShader:
    """
    计算着色器封装
    自动编译缓存，支持核显优化
    """
    
    CACHE_DIR = Path.home() / '.luguan' / 'cache'
    
    def __init__(self, context, source: str):
        self.ctx = context
        self.source = source
        self._program = None
        self._compiled = False
        
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._compile()
    
    def _compile(self):
        """编译GLSL计算着色器，优先复用磁盘二进制缓存"""
        gl = self.ctx._gl

        cache_key = hashlib.md5(self.source.encode()).hexdigest()
        cache_file = self.CACHE_DIR / f"{cache_key}.bin"

        # 1) 命中磁盘缓存则直接加载 program binary（仅驱动支持时）
        if (getattr(self.ctx, '_disk_shader_cache', True)
                and cache_file.exists()
                and self._load_from_binary(cache_file)):
            self._compiled = True
            if self.ctx.debug:
                print(f"[LUGUAN] Shader loaded from cache: {self._program}")
            return

        # 2) 从源码编译并链接
        shader = gl.glCreateShader(gl.GL_COMPUTE_SHADER)
        gl.glShaderSource(shader, self.source)
        gl.glCompileShader(shader)

        if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
            error = gl.glGetShaderInfoLog(shader).decode()
            raise RuntimeError(f"Shader compile error:\n{error}")

        self._program = gl.glCreateProgram()
        # 允许之后用 glGetProgramBinary 取出二进制（必须早于链接设置）
        try:
            gl.glProgramParameteri(self._program, gl.GL_PROGRAM_BINARY_RETRIEVABLE_HINT, gl.GL_TRUE)
        except Exception:
            pass  # 驱动不支持则跳过，只失去磁盘缓存能力
        gl.glAttachShader(self._program, shader)
        gl.glLinkProgram(self._program)

        if not gl.glGetProgramiv(self._program, gl.GL_LINK_STATUS):
            error = gl.glGetProgramInfoLog(self._program).decode()
            raise RuntimeError(f"Shader link error:\n{error}")

        gl.glDeleteShader(shader)
        self._compiled = True

        # 3) 写入磁盘缓存（失败静默降级为每次重新编译）
        self._save_to_binary(cache_file)

        if self.ctx.debug:
            print(f"[LUGUAN] Shader compiled: {self._program}")

    def _load_from_binary(self, cache_file) -> bool:
        """从磁盘加载 program binary；任何失败都返回 False"""
        gl = self.ctx._gl
        try:
            data = cache_file.read_bytes()
            if len(data) < 4:
                return False
            fmt = struct.unpack('<I', data[:4])[0]
            binary = data[4:]
            program = gl.glCreateProgram()
            gl.glProgramBinary(program, fmt, binary, len(binary))
            if not gl.glGetProgramiv(program, gl.GL_LINK_STATUS):
                gl.glDeleteProgram(program)
                return False
            self._program = program
            return True
        except Exception as e:
            if self.ctx.debug:
                print(f"[LUGUAN] Shader cache load failed: {e}")
            try:
                cache_file.unlink(missing_ok=True)
            except Exception:
                pass
            return False

    def _save_to_binary(self, cache_file) -> None:
        """保存 program binary 到磁盘；驱动不支持时禁用磁盘缓存"""
        if not getattr(self.ctx, '_disk_shader_cache', True):
            return
        gl = self.ctx._gl
        try:
            buf_size = gl.glGetProgramiv(self._program, gl.GL_PROGRAM_BINARY_LENGTH)
            if buf_size <= 0:
                if self.ctx.debug:
                    print("[LUGUAN] Shader cache: driver returns no program binary (length=0), skipping")
                return
            fmt_arr = (gl.GLenum * 1)()
            len_arr = (gl.GLsizei * 1)()
            buf = ctypes.create_string_buffer(buf_size)
            gl.glGetProgramBinary(self._program, buf_size, len_arr, fmt_arr, buf)
            cache_file.write_bytes(struct.pack('<I', fmt_arr[0]) + buf.raw[:len_arr[0]])
            if self.ctx.debug:
                print(f"[LUGUAN] Shader binary cached: {cache_file.name}")
        except Exception as e:
            if self.ctx.debug:
                print(f"[LUGUAN] Shader cache save failed: {e}")
            # 检索失败说明该驱动实际不支持 program binary，一次性禁用
            self.ctx._disk_shader_cache = False
            print("[LUGUAN] Disk shader cache disabled: program binary unsupported on this driver")
            try:
                if cache_file.exists():
                    cache_file.unlink()
            except Exception:
                pass
    
    def dispatch(self, x: int, y: int = 1, z: int = 1):
        """分发计算任务"""
        gl = self.ctx._gl
        
        gl.glUseProgram(self._program)
        gl.glDispatchCompute(x, y, z)
        gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT)
        gl.glUseProgram(0)
    
    def uniform(self, name: str, value):
        """设置uniform变量"""
        gl = self.ctx._gl
        
        gl.glUseProgram(self._program)
        
        loc = gl.glGetUniformLocation(self._program, name)
        if loc == -1:
            if self.ctx.debug:
                print(f"[LUGUAN] Warning: uniform '{name}' not found or optimized out")
            return
        
        if isinstance(value, (int, np.integer)):
            gl.glUniform1i(loc, int(value))
        elif isinstance(value, float):
            gl.glUniform1f(loc, float(value))
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            gl.glUniform2f(loc, float(value[0]), float(value[1]))
        elif isinstance(value, (tuple, list)) and len(value) == 3:
            gl.glUniform3f(loc, float(value[0]), float(value[1]), float(value[2]))
        elif isinstance(value, (tuple, list)) and len(value) == 4:
            gl.glUniform4f(loc, float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _get_cached_shader(ctx, key: str, source: str):
    """获取Context实例缓存的着色器"""
    if key not in ctx._shader_cache:
        if ctx.debug:
            print(f"[LUGUAN] Compiling shader: {key}")
        ctx._shader_cache[key] = ctx.create_compute_shader(source)
    return ctx._shader_cache[key]


def _get_pooled_buffer(ctx, size: int, usage='dynamic'):
    """从Buffer池获取或创建新Buffer（size 单位：字节）

    pool_key 与 _return_buffer_to_pool 统一按字节数 (buf.size) 索引，
    否则池永远无法命中。
    """
    pool_key = (size, usage)

    if pool_key in ctx._buffer_pool and ctx._buffer_pool[pool_key]:
        buf = ctx._buffer_pool[pool_key].pop()
        if ctx.debug:
            print(f"[LUGUAN] Reusing buffer from pool: {size} bytes")
        return buf

    from .buffer import Buffer
    return Buffer(ctx, size, usage)


def _return_buffer_to_pool(ctx, buf):
    """将buffer返回Context池中"""
    pool_key = (buf.size, buf.usage)
    max_pool = ctx._igpu_config.get('pool_max_size', 8)
    
    if pool_key not in ctx._buffer_pool:
        ctx._buffer_pool[pool_key] = []
    
    if len(ctx._buffer_pool[pool_key]) < max_pool:
        ctx._buffer_pool[pool_key].append(buf)


def _record_time(ctx, name: str, time_ms: float):
    """记录性能数据到profiler"""
    if ctx._profiler:
        ctx._profiler.record(name, time_ms)


def _as_float32(a):
    """确保输入为 C 连续的 float32 ndarray（GLSL 按 float 读取）"""
    if not isinstance(a, np.ndarray):
        a = np.asarray(a, dtype=np.float32)
    elif a.dtype != np.float32:
        a = a.astype(np.float32)
    if not a.flags['C_CONTIGUOUS']:
        a = np.ascontiguousarray(a)
    return a


# ============ 矩阵运算 ============

def _matmul_source(tile_size: int) -> str:
    """matmul 分块共享内存 GLSL"""
    return f"""#version 430
layout(local_size_x = {tile_size}, local_size_y = {tile_size}) in;

layout(std430, binding = 0) readonly buffer MatrixA {{
    float a[];
}};
layout(std430, binding = 1) readonly buffer MatrixB {{
    float b[];
}};
layout(std430, binding = 2) writeonly buffer MatrixC {{
    float c[];
}};

uniform int M;
uniform int N;
uniform int K;

shared float As[{tile_size}][{tile_size}];
shared float Bs[{tile_size}][{tile_size}];

void main() {{
    uint localRow = gl_LocalInvocationID.y;
    uint localCol = gl_LocalInvocationID.x;
    uint globalRow = gl_GlobalInvocationID.y;
    uint globalCol = gl_GlobalInvocationID.x;

    float sum = 0.0;
    uint numTiles = (uint(K) + {tile_size} - 1u) / {tile_size};

    for (uint t = 0u; t < numTiles; t++) {{
        uint tileOffset = t * {tile_size};

        uint aRow = globalRow;
        uint aCol = tileOffset + localCol;
        if (aRow < M && aCol < K) {{
            As[localRow][localCol] = a[aRow * K + aCol];
        }} else {{
            As[localRow][localCol] = 0.0;
        }}

        uint bRow = tileOffset + localRow;
        uint bCol = globalCol;
        if (bRow < K && bCol < N) {{
            Bs[localRow][localCol] = b[bRow * N + bCol];
        }} else {{
            Bs[localRow][localCol] = 0.0;
        }}

        barrier();

        for (uint kk = 0u; kk < {tile_size}; kk++) {{
            sum += As[localRow][kk] * Bs[kk][localCol];
        }}

        barrier();
    }}

    if (globalRow < M && globalCol < N) {{
        c[globalRow * N + globalCol] = sum;
    }}
}}
"""


def matmul(ctx, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """GPU加速矩阵乘法 - 分块优化版"""
    a = _as_float32(a)
    b = _as_float32(b)

    if a.shape[1] != b.shape[0]:
        raise ShapeError("Matrix shape mismatch")

    m, k = a.shape
    k2, n = b.shape
    c = np.empty((m, n), dtype=np.float32)

    # 分块尺寸：取 16 与 workgroup 能容纳的最大边长中较小者，
    # 确保 tile 面积 (tile*tile) 不超过 workgroup 大小
    wg_size = ctx._igpu_config.get('workgroup_size', 256)
    tile_size = min(16, int(np.sqrt(wg_size)))
    
    if ctx.debug:
        print(f"[LUGUAN] matmul: {m}x{k} * {k}x{n}, tile={tile_size}x{tile_size}")
    
    cache_key = f"matmul_tiled_{tile_size}"
    
    shader_source = _matmul_source(tile_size)
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_b = _get_pooled_buffer(ctx, b.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, c.nbytes, 'dynamic')

    buf_a.write(a)
    buf_b.write(b)

    shader.uniform('M', m)
    shader.uniform('N', n)
    shader.uniform('K', k)
    
    buf_a.bind(0)
    buf_b.bind(1)
    buf_c.bind(2)
    
    num_groups_x = (n + tile_size - 1) // tile_size
    num_groups_y = (m + tile_size - 1) // tile_size
    
    start = time.perf_counter()
    shader.dispatch(num_groups_x, num_groups_y, 1)
    ctx.finish()
    result = buf_c.read().reshape(m, n)
    
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'matmul', elapsed)

    buf_a.unbind(0)
    buf_b.unbind(1)
    buf_c.unbind(2)

    # 归还 Buffer 到池中复用
    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_b)
    _return_buffer_to_pool(ctx, buf_c)

    return result


def transpose(ctx, a: np.ndarray, axes=None) -> np.ndarray:
    """GPU矩阵转置"""
    # 当前只支持2D转置
    if a.ndim != 2:
        raise ShapeError("transpose currently supports 2D arrays only")

    a = _as_float32(a)

    m, n = a.shape
    result = np.empty((n, m), dtype=np.float32)
    
    wg = 16
    cache_key = f"transpose_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = {wg}) in;

layout(std430, binding = 0) readonly buffer Input {{
    float a[];
}};
layout(std430, binding = 1) writeonly buffer Output {{
    float b[];
}};

uniform int M;
uniform int N;

void main() {{
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    
    if (x < M && y < N) {{
        b[y * M + x] = a[x * N + y];
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_in.write(a)
    buf_out = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    shader.uniform('M', m)
    shader.uniform('N', n)
    
    buf_in.bind(0)
    buf_out.bind(1)
    
    start = time.perf_counter()
    shader.dispatch((m + wg - 1) // wg, (n + wg - 1) // wg, 1)
    ctx.finish()
    result = buf_out.read().reshape(n, m)
    
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'transpose', elapsed)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)

    return result


# ============ 向量运算 ============

def vector_add(ctx, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """GPU向量加法"""
    a = _as_float32(a)
    b = _as_float32(b)

    if a.shape != b.shape:
        raise ShapeError("Shape mismatch")

    result = np.empty_like(a)
    n = a.size
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    cache_key = f"vec_add_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer A {{ float a[]; }};
layout(std430, binding = 1) readonly buffer B {{ float b[]; }};
layout(std430, binding = 2) writeonly buffer C {{ float c[]; }};

uniform int N;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx < N) {{
        c[idx] = a[idx] + b[idx];
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)
    
    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_b = _get_pooled_buffer(ctx, b.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_a.write(a)
    buf_b.write(b)

    shader.uniform('N', n)
    buf_a.bind(0)
    buf_b.bind(1)
    buf_c.bind(2)
    
    start = time.perf_counter()
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    result = buf_c.read().reshape(a.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'vector_add', elapsed)

    buf_a.unbind(0)
    buf_b.unbind(1)
    buf_c.unbind(2)

    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_b)
    _return_buffer_to_pool(ctx, buf_c)

    return result


# ============ 逐元素操作 ============

def _elementwise_binary_source(wg: int, expr: str) -> str:
    """二元逐元素 GLSL（a, b -> c）；expr 为 GLSL 表达式，引用 a[idx] 与 b[idx]"""
    return f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer A {{ float a[]; }};
layout(std430, binding = 1) readonly buffer B {{ float b[]; }};
layout(std430, binding = 2) writeonly buffer C {{ float c[]; }};

uniform int N;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx < N) {{
        c[idx] = {expr};
    }}
}}
"""


def _elementwise_unary_source(wg: int, expr: str, extra_uniforms: str = '') -> str:
    """一元逐元素 GLSL（a -> c）；expr 引用 a[idx]，extra_uniforms 为额外 uniform 声明"""
    return f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer A {{ float a[]; }};
layout(std430, binding = 1) writeonly buffer C {{ float c[]; }};

uniform int N;
{extra_uniforms}
void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx < N) {{
        c[idx] = {expr};
    }}
}}
"""


def _elementwise_binary(ctx, a: np.ndarray, b: np.ndarray, expr: str, kernel_name: str) -> np.ndarray:
    """通用二元逐元素操作"""
    # 处理标量：转成与 a 同形状的 float32 数组
    a = _as_float32(a)
    if np.isscalar(b):
        b = np.full_like(a, float(b))
    else:
        b = _as_float32(b)

    if a.shape != b.shape:
        raise ShapeError(f"Shape mismatch: {a.shape} vs {b.shape}")

    result = np.empty_like(a)
    n = a.size
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    cache_key = f"{kernel_name}_{wg}"
    
    shader_source = _elementwise_binary_source(wg, expr)
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)
    
    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_b = _get_pooled_buffer(ctx, b.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_a.write(a)
    buf_b.write(b)

    shader.uniform('N', n)
    buf_a.bind(0)
    buf_b.bind(1)
    buf_c.bind(2)
    
    start = time.perf_counter()
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    result = buf_c.read().reshape(a.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, kernel_name, elapsed)

    buf_a.unbind(0)
    buf_b.unbind(1)
    buf_c.unbind(2)

    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_b)
    _return_buffer_to_pool(ctx, buf_c)

    return result


def elementwise_add(ctx, a: np.ndarray, b) -> np.ndarray:
    """逐元素加法"""
    return _elementwise_binary(ctx, a, b, 'a[idx] + b[idx]', 'elementwise_add')


def elementwise_sub(ctx, a: np.ndarray, b) -> np.ndarray:
    """逐元素减法"""
    return _elementwise_binary(ctx, a, b, 'a[idx] - b[idx]', 'elementwise_sub')


def elementwise_mul(ctx, a: np.ndarray, b) -> np.ndarray:
    """逐元素乘法"""
    return _elementwise_binary(ctx, a, b, 'a[idx] * b[idx]', 'elementwise_mul')


def elementwise_div(ctx, a: np.ndarray, b) -> np.ndarray:
    """逐元素除法"""
    return _elementwise_binary(ctx, a, b, 'a[idx] / b[idx]', 'elementwise_div')


def _elementwise_unary(ctx, a: np.ndarray, expr: str, kernel_name: str, uniforms: dict = None) -> np.ndarray:
    """通用一元逐元素操作模板"""
    a = _as_float32(a)
    result = np.empty_like(a)
    n = a.size

    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)

    # 额外 uniform 声明（如 clip 的 LO/HI）
    extra = ''
    if uniforms:
        decls = []
        for name in uniforms:
            decls.append(f'uniform float {name};')
        extra = '\n'.join(decls) + '\n'

    cache_key = f"{kernel_name}_{wg}"
    shader_source = _elementwise_unary_source(wg, expr, extra)

    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_a.write(a)

    shader.uniform('N', n)
    if uniforms:
        for name, val in uniforms.items():
            shader.uniform(name, val)
    buf_a.bind(0)
    buf_c.bind(1)

    start = time.perf_counter()
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()

    result = buf_c.read().reshape(a.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, kernel_name, elapsed)

    buf_a.unbind(0)
    buf_c.unbind(1)

    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_c)

    return result


def elementwise_sin(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素正弦"""
    return _elementwise_unary(ctx, a, 'sin(a[idx])', 'elementwise_sin')


def elementwise_cos(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素余弦"""
    return _elementwise_unary(ctx, a, 'cos(a[idx])', 'elementwise_cos')


def elementwise_tan(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素正切"""
    return _elementwise_unary(ctx, a, 'tan(a[idx])', 'elementwise_tan')


def elementwise_atan(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素反正切"""
    return _elementwise_unary(ctx, a, 'atan(a[idx])', 'elementwise_atan')


def elementwise_atan2(ctx, a: np.ndarray, b) -> np.ndarray:
    """逐元素双参数反正切 atan2(a, b)"""
    return _elementwise_binary(ctx, a, b, 'atan(a[idx], b[idx])', 'elementwise_atan2')


def elementwise_abs(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素绝对值"""
    return _elementwise_unary(ctx, a, 'abs(a[idx])', 'elementwise_abs')


def elementwise_floor(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素向下取整"""
    return _elementwise_unary(ctx, a, 'floor(a[idx])', 'elementwise_floor')


def elementwise_clip(ctx, a: np.ndarray, lo, hi) -> np.ndarray:
    """逐元素裁剪到 [lo, hi]"""
    return _elementwise_unary(ctx, a, 'clamp(a[idx], LO, HI)', 'elementwise_clip',
                              uniforms={'LO': float(lo), 'HI': float(hi)})


def elementwise_pow(ctx, a: np.ndarray, exponent: float) -> np.ndarray:
    """逐元素幂运算"""
    a = _as_float32(a)
    result = np.empty_like(a)
    n = a.size
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    cache_key = f"elementwise_pow_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer A {{ float a[]; }};
layout(std430, binding = 1) writeonly buffer C {{ float c[]; }};

uniform int N;
uniform float E;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx < N) {{
        c[idx] = pow(a[idx], E);
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)
    
    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_a.write(a)

    shader.uniform('N', n)
    shader.uniform('E', float(exponent))
    buf_a.bind(0)
    buf_c.bind(1)
    
    start = time.perf_counter()
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    result = buf_c.read().reshape(a.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'elementwise_pow', elapsed)

    buf_a.unbind(0)
    buf_c.unbind(1)

    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_c)

    return result


def elementwise_sqrt(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素平方根"""
    return elementwise_pow(ctx, a, 0.5)


def elementwise_exp(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素指数"""
    a = _as_float32(a)
    result = np.empty_like(a)
    n = a.size
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    cache_key = f"elementwise_exp_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer A {{ float a[]; }};
layout(std430, binding = 1) writeonly buffer C {{ float c[]; }};

uniform int N;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx < N) {{
        c[idx] = exp(a[idx]);
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)
    
    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_a.write(a)

    shader.uniform('N', n)
    buf_a.bind(0)
    buf_c.bind(1)
    
    start = time.perf_counter()
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    result = buf_c.read().reshape(a.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'elementwise_exp', elapsed)

    buf_a.unbind(0)
    buf_c.unbind(1)

    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_c)

    return result


def elementwise_log(ctx, a: np.ndarray) -> np.ndarray:
    """逐元素对数"""
    a = _as_float32(a)
    result = np.empty_like(a)
    n = a.size
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    cache_key = f"elementwise_log_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer A {{ float a[]; }};
layout(std430, binding = 1) writeonly buffer C {{ float c[]; }};

uniform int N;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx < N) {{
        c[idx] = log(a[idx]);
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)
    
    buf_a = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_c = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_a.write(a)

    shader.uniform('N', n)
    buf_a.bind(0)
    buf_c.bind(1)
    
    start = time.perf_counter()
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    result = buf_c.read().reshape(a.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'elementwise_log', elapsed)

    buf_a.unbind(0)
    buf_c.unbind(1)

    _return_buffer_to_pool(ctx, buf_a)
    _return_buffer_to_pool(ctx, buf_c)

    return result


def _reduce_global_source(wg: int, init_val: str, combine_expr: str) -> str:
    """全局归约 GLSL（写各 workgroup 的部分和到 b[]）；
    init_val 为越界初值（sum:0.0 / min:FLT_MAX / prod:1.0），
    combine_expr 引用 sdata[tid] 与 sdata[tid + s]"""
    return f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer Input {{
    float a[];
}};
layout(std430, binding = 1) writeonly buffer Output {{
    float b[];
}};

uniform int N;

shared float sdata[{wg}];

void main() {{
    uint tid = gl_LocalInvocationID.x;
    uint gid = gl_GlobalInvocationID.x;

    float val = (gid < N) ? a[gid] : {init_val};
    sdata[tid] = val;
    barrier();

    for (uint s = {wg} / 2; s > 0; s >>= 1) {{
        if (tid < s) {{
            sdata[tid] = {combine_expr};
        }}
        barrier();
    }}

    if (tid == 0) {{
        b[gl_WorkGroupID.x] = sdata[0];
    }}
}}
"""


# ============ 归约操作 ============

def reduce_sum(ctx, a: np.ndarray, axis=None) -> np.ndarray:
    """GPU归约求和"""
    a = _as_float32(a)

    if axis is not None:
        # 简化：只支持全局求和或按最后一个轴求和
        if axis != -1 and axis != a.ndim - 1:
            raise ShapeError("reduce_sum currently supports axis=-1 or None")
        
        if axis == -1 or axis == a.ndim - 1:
            # 按最后一轴求和
            outer = int(np.prod(a.shape[:-1]))
            inner = a.shape[-1]
            result = np.empty(outer, dtype=np.float32)
            
            wg = 256
            cache_key = f"reduce_sum_axis_{wg}"
            
            shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer Input {{
    float a[];
}};
layout(std430, binding = 1) writeonly buffer Output {{
    float b[];
}};

uniform int OUTER;
uniform int INNER;

shared float sdata[{wg}];

void main() {{
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= OUTER) return;
    
    float sum = 0.0;
    for (int i = 0; i < INNER; i++) {{
        sum += a[gid * INNER + i];
    }}
    b[gid] = sum;
}}
"""
            
            shader = _get_cached_shader(ctx, cache_key, shader_source)

            buf_in = _get_pooled_buffer(ctx, a.nbytes, 'static')
            buf_in.write(a)
            buf_out = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

            shader.uniform('OUTER', outer)
            shader.uniform('INNER', inner)
            buf_in.bind(0)
            buf_out.bind(1)
            
            start = time.perf_counter()
            shader.dispatch((outer + wg - 1) // wg, 1, 1)
            ctx.finish()
            result = buf_out.read()

            elapsed = (time.perf_counter() - start) * 1000
            ctx.last_time_ms = elapsed
            _record_time(ctx, 'reduce_sum_axis', elapsed)

            buf_in.unbind(0)
            buf_out.unbind(1)

            _return_buffer_to_pool(ctx, buf_in)
            _return_buffer_to_pool(ctx, buf_out)

            # 恢复输入数组的原始维度（a.shape[:-1]），保持与 NumPy 的 reduce 语义一致
            return result.reshape(a.shape[:-1])
    
    # 全局求和
    n = a.size
    result = np.empty(1, dtype=np.float32)
    
    wg = 256
    cache_key = f"reduce_sum_global_{wg}"
    
    shader_source = _reduce_global_source(wg, '0.0', 'sdata[tid] + sdata[tid + s]')
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_in.write(a)
    # 输出大小为workgroup数量
    num_groups = (n + wg - 1) // wg
    partial = np.empty(num_groups, dtype=np.float32)
    buf_out = _get_pooled_buffer(ctx, partial.nbytes, 'dynamic')
    
    shader.uniform('N', n)
    buf_in.bind(0)
    buf_out.bind(1)
    
    start = time.perf_counter()
    shader.dispatch(num_groups, 1, 1)
    ctx.finish()
    partial = buf_out.read()
    
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'reduce_sum', elapsed)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)
    
    # CPU端二次归约
    result[0] = partial.sum()
    return result


def reduce_max(ctx, a: np.ndarray, axis=None) -> np.ndarray:
    """GPU归约最大值"""
    a = _as_float32(a)

    if axis is not None:
        raise ShapeError("reduce_max currently only supports axis=None")
    
    n = a.size
    result = np.empty(1, dtype=np.float32)
    
    wg = 256
    cache_key = f"reduce_max_{wg}"
    
    shader_source = _reduce_global_source(wg, '-1e38', 'max(sdata[tid], sdata[tid + s]')
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_in.write(a)
    num_groups = (n + wg - 1) // wg
    partial = np.empty(num_groups, dtype=np.float32)
    buf_out = _get_pooled_buffer(ctx, partial.nbytes, 'dynamic')
    
    shader.uniform('N', n)
    buf_in.bind(0)
    buf_out.bind(1)
    
    start = time.perf_counter()
    shader.dispatch(num_groups, 1, 1)
    ctx.finish()
    partial = buf_out.read()
    
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'reduce_max', elapsed)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)
    
    result[0] = partial.max()
    return result


def reduce_min(ctx, a: np.ndarray, axis=None) -> np.ndarray:
    """GPU归约最小值（仅支持 axis=None）"""
    a = _as_float32(a)

    if axis is not None:
        raise ShapeError("reduce_min currently only supports axis=None")

    n = a.size
    result = np.empty(1, dtype=np.float32)

    wg = 256
    cache_key = f"reduce_min_{wg}"

    shader_source = _reduce_global_source(wg, '3.402823466e38', 'min(sdata[tid], sdata[tid + s])')

    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_in.write(a)
    num_groups = (n + wg - 1) // wg
    partial = np.empty(num_groups, dtype=np.float32)
    buf_out = _get_pooled_buffer(ctx, partial.nbytes, 'dynamic')

    shader.uniform('N', n)
    buf_in.bind(0)
    buf_out.bind(1)

    start = time.perf_counter()
    shader.dispatch(num_groups, 1, 1)
    ctx.finish()
    partial = buf_out.read()

    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'reduce_min', elapsed)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)

    result[0] = partial.min()
    return result


def reduce_prod(ctx, a: np.ndarray, axis=None) -> np.ndarray:
    """GPU归约连乘（仅支持 axis=None）"""
    a = _as_float32(a)

    if axis is not None:
        raise ShapeError("reduce_prod currently only supports axis=None")

    n = a.size
    result = np.empty(1, dtype=np.float32)

    wg = 256
    cache_key = f"reduce_prod_{wg}"

    shader_source = _reduce_global_source(wg, '1.0', 'sdata[tid] * sdata[tid + s]')

    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, a.nbytes, 'static')
    buf_in.write(a)
    num_groups = (n + wg - 1) // wg
    partial = np.empty(num_groups, dtype=np.float32)
    buf_out = _get_pooled_buffer(ctx, partial.nbytes, 'dynamic')

    shader.uniform('N', n)
    buf_in.bind(0)
    buf_out.bind(1)

    start = time.perf_counter()
    shader.dispatch(num_groups, 1, 1)
    ctx.finish()
    partial = buf_out.read()

    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'reduce_prod', elapsed)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)

    result[0] = partial.prod()
    return result


def reduce_mean(ctx, a: np.ndarray, axis=None) -> np.ndarray:
    """GPU归约均值"""
    s = reduce_sum(ctx, a, axis)
    if axis is None:
        s[0] /= a.size
    else:
        # 按最后一轴求均值：除以该轴长度
        s /= a.shape[-1]
    return s


# ============ 图像处理 ============

def image_blur(ctx, image: np.ndarray, radius: int = 3) -> np.ndarray:
    """简单高斯模糊 - 2D图像处理"""
    h, w = image.shape[:2]
    channels = 1 if len(image.shape) == 2 else image.shape[2]
    
    if image.dtype != np.float32:
        img_f = image.astype('float32')
    else:
        img_f = image
    
    result = np.empty_like(img_f)
    
    cache_key = f"img_blur_16x16"
    
    shader_source = f"""#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly buffer Input {{ float img[]; }};
layout(std430, binding = 1) writeonly buffer Output {{ float out_img[]; }};

uniform int W;
uniform int H;
uniform int R;
uniform int C;

void main() {{
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    
    if (x >= W || y >= H) return;
    
    for (int ch = 0; ch < C; ch++) {{
        float sum = 0.0;
        float weight = 0.0;
        
        for (int dy = -R; dy <= R; dy++) {{
            for (int dx = -R; dx <= R; dx++) {{
                int sx = int(clamp(float(x) + float(dx), 0.0, float(W-1)));
                int sy = int(clamp(float(y) + float(dy), 0.0, float(H-1)));
                
                float w = 1.0 / (1.0 + float(dx*dx + dy*dy));
                sum += img[(sy * W + sx) * C + ch] * w;
                weight += w;
            }}
        }}
        
        out_img[(y * W + x) * C + ch] = sum / weight;
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, img_f.nbytes, 'static')
    buf_in.write(img_f)
    buf_out = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    shader.uniform('W', w)
    shader.uniform('H', h)
    shader.uniform('R', radius)
    shader.uniform('C', channels)
    
    buf_in.bind(0)
    buf_out.bind(1)
    
    start = time.perf_counter()
    shader.dispatch((w + 15) // 16, (h + 15) // 16, 1)
    ctx.finish()
    
    result = buf_out.read().reshape(img_f.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'image_blur', elapsed)

    if image.dtype != np.float32:
        result = result.astype(image.dtype)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)

    return result


def conv2d(ctx, image: np.ndarray, kernel: np.ndarray, padding: int = 0) -> np.ndarray:
    """
    2D卷积
    image: (H, W, C) 或 (H, W)
    kernel: (KH, KW)
    """
    if image.ndim == 2:
        image = image.reshape(image.shape + (1,))
    
    h, w, c = image.shape
    kh, kw = kernel.shape
    
    out_h = h + 2 * padding - kh + 1
    out_w = w + 2 * padding - kw + 1
    
    if out_h <= 0 or out_w <= 0:
        raise ShapeError(f"Kernel too large for image with padding={padding}")
    
    result = np.empty((out_h, out_w, c), dtype=np.float32)
    img_f = image.astype('float32') if image.dtype != np.float32 else image
    ker_f = kernel.astype('float32').flatten()
    
    wg = 16
    cache_key = f"conv2d_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = {wg}) in;

layout(std430, binding = 0) readonly buffer Image {{ float img[]; }};
layout(std430, binding = 1) readonly buffer Kernel {{ float ker[]; }};
layout(std430, binding = 2) writeonly buffer Output {{ float out_img[]; }};

uniform int H;
uniform int W;
uniform int C;
uniform int KH;
uniform int KW;
uniform int OUT_H;
uniform int OUT_W;
uniform int PAD;

void main() {{
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    
    if (x >= OUT_W || y >= OUT_H) return;
    
    for (int ch = 0; ch < C; ch++) {{
        float sum = 0.0;
        
        for (int ky = 0; ky < KH; ky++) {{
            for (int kx = 0; kx < KW; kx++) {{
                int sy = int(y) + ky - PAD;
                int sx = int(x) + kx - PAD;
                
                if (sx >= 0 && sx < W && sy >= 0 && sy < H) {{
                    float img_val = img[(sy * W + sx) * C + ch];
                    float ker_val = ker[ky * KW + kx];
                    sum += img_val * ker_val;
                }}
            }}
        }}
        
        out_img[(y * OUT_W + x) * C + ch] = sum;
    }}
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_img = _get_pooled_buffer(ctx, img_f.nbytes, 'static')
    buf_ker = _get_pooled_buffer(ctx, ker_f.nbytes, 'static')
    buf_out = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_img.write(img_f)
    buf_ker.write(ker_f)

    shader.uniform('H', h)
    shader.uniform('W', w)
    shader.uniform('C', c)
    shader.uniform('KH', kh)
    shader.uniform('KW', kw)
    shader.uniform('OUT_H', out_h)
    shader.uniform('OUT_W', out_w)
    shader.uniform('PAD', padding)
    
    buf_img.bind(0)
    buf_ker.bind(1)
    buf_out.bind(2)
    
    start = time.perf_counter()
    shader.dispatch((out_w + wg - 1) // wg, (out_h + wg - 1) // wg, 1)
    ctx.finish()
    
    result = buf_out.read().reshape(out_h, out_w, c)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'conv2d', elapsed)

    buf_img.unbind(0)
    buf_ker.unbind(1)
    buf_out.unbind(2)

    _return_buffer_to_pool(ctx, buf_img)
    _return_buffer_to_pool(ctx, buf_ker)
    _return_buffer_to_pool(ctx, buf_out)

    return result.squeeze() if c == 1 else result


# ============ 游戏/物理 ============

def batch_collision_check(ctx, dino_rect: tuple, obstacles: list) -> bool:
    """GPU批量AABB碰撞检测"""
    if len(obstacles) == 0:
        return False
    
    n = len(obstacles)
    
    obs_data = np.array([
        [obs[0], obs[1], obs[2], obs[3]] for obs in obstacles
    ], dtype='float32').flatten()
    
    dx, dy, dw, dh = dino_rect
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    cache_key = f"collision_{wg}"
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer Obstacles {{ float obs[]; }};
layout(std430, binding = 1) writeonly buffer Results {{ float hits[]; }};

uniform int N;
uniform vec4 dino;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= N) return;
    
    float ox = obs[idx * 4 + 0];
    float oy = obs[idx * 4 + 1];
    float ow = obs[idx * 4 + 2];
    float oh = obs[idx * 4 + 3];
    
    bool collide = (dino.x < ox + ow) && (dino.x + dino.z > ox) &&
                   (dino.y < oy + oh) && (dino.y + dino.w > oy);
    
    hits[idx] = collide ? 1.0 : 0.0;
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_obs = _get_pooled_buffer(ctx, obs_data.nbytes, 'static')
    buf_obs.write(obs_data)
    buf_hits = _get_pooled_buffer(ctx, n * 4, 'dynamic')

    shader.uniform('N', n)
    shader.uniform('dino', (float(dx), float(dy), float(dw), float(dh)))
    
    buf_obs.bind(0)
    buf_hits.bind(1)
    
    shader.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    hits = buf_hits.read()[:n]
    
    buf_obs.unbind(0)
    buf_hits.unbind(1)

    _return_buffer_to_pool(ctx, buf_obs)
    _return_buffer_to_pool(ctx, buf_hits)

    return np.any(hits > 0.5)


# ============ 图像处理 - 液态玻璃效果 ============

def liquid_glass(ctx, image: np.ndarray, panels: list, time_param: float = 0.0) -> np.ndarray:
    """
    GPU 液态玻璃效果 (Liquid Glass) — 参考 Cocos 论坛实现
    
    核心原理（参考 https://forum.cocos.org/t/topic/171941）：
    1. 从 SDF 计算梯度获取位移向量方向（圆角矩形 SDF 的梯度）
    2. 位移强度：边缘最大，中心为 0（smoothstep 衰减）
    3. 折射：UV 偏移采样预模糊背景
    4. 色散：R 和 B 通道分别向左右偏移，G 通道居中
    5. 轮廓高光：基于位移向量方向，在边缘添加渐变高光
    
    panels: list of dict, 每个面板包含:
        - x, y, w, h: 面板位置和尺寸 (像素坐标)
        - blur_radius: 模糊半径 (0-10, 默认3)
        - distortion: 折射扭曲强度 (0-1, 默认0.3)
        - thickness: 厚度/不透明度 (0-1, 默认0.5)
        - highlight: 高光强度 (0-1, 默认0.6)
        - corner_radius: 圆角半径 (0-50, 默认10)
        - opacity: 整体不透明度 (0-1, 默认0.85)
        - dispersion: 色散强度 (0-1, 默认0.5)
    """
    if image.ndim == 2:
        image = image.reshape(image.shape + (1,))
    
    h, w = image.shape[:2]
    channels = image.shape[2] if len(image.shape) > 2 else 1
    c = channels
    
    # 确保 float32
    if image.dtype != np.float32:
        img_f = image.astype('float32')
    else:
        img_f = image.copy()
    
    # 范围规范化到 [0, 1]
    if img_f.max() > 1.0:
        img_f = img_f / 255.0
    
    # 计算最大模糊半径
    max_blur = 0
    for p in panels:
        max_blur = max(max_blur, int(p.get('blur_radius', 3)))
    
    # 预模糊图像（核心步骤：获取背景模糊效果）
    if max_blur > 0:
        blurred = image_blur(ctx, img_f, radius=max_blur)
    else:
        blurred = img_f.copy()
    
    # 准备面板数据（最多16个面板，每面板13个float）
    max_panels = 16
    panel_data = np.zeros(max_panels * 13, dtype='float32')
    
    for i, p in enumerate(panels[:max_panels]):
        base = i * 13
        panel_data[base + 0] = float(p.get('x', 0))
        panel_data[base + 1] = float(p.get('y', 0))
        panel_data[base + 2] = float(p.get('w', 100))
        panel_data[base + 3] = float(p.get('h', 50))
        panel_data[base + 4] = float(p.get('blur_radius', 3))
        panel_data[base + 5] = float(p.get('distortion', 0.3))
        panel_data[base + 6] = float(p.get('thickness', 0.5))
        panel_data[base + 7] = float(p.get('highlight', 0.6))
        panel_data[base + 8] = float(p.get('corner_radius', 10))
        panel_data[base + 9] = float(p.get('opacity', 0.85))
        panel_data[base + 10] = float(p.get('dispersion', 0.5))
        # base + 11, 12 reserved
    
    result = np.empty_like(img_f)
    
    wg = 16
    cache_key = f"liquid_glass_v2_{wg}"
    panel_count = len(panels[:max_panels])
    
    shader_source = f"""#version 430
layout(local_size_x = {wg}, local_size_y = {wg}) in;

layout(std430, binding = 0) readonly buffer InputImage {{ float img[]; }};
layout(std430, binding = 1) readonly buffer BlurredImage {{ float blur[]; }};
layout(std430, binding = 2) readonly buffer Panels {{ float panels[]; }};
layout(std430, binding = 3) writeonly buffer OutputImage {{ float out_img[]; }};

uniform int W;
uniform int H;
uniform int C;
uniform int PANEL_COUNT;
uniform float TIME;

// 圆角矩形 SDF：内部为负，外部为正
float roundedRectSDF(vec2 p, vec2 center, vec2 half_size, float radius) {{
    vec2 d = abs(p - center) - half_size + vec2(radius);
    return length(max(d, 0.0)) - radius + min(max(d.x, d.y), 0.0);
}}

// 采样模糊图像
vec3 sampleBlur(int x, int y, int C) {{
    x = clamp(x, 0, W - 1);
    y = clamp(y, 0, H - 1);
    int idx = (y * W + x) * C;
    vec3 c = vec3(0.0);
    if (C >= 1) c.r = blur[idx];
    if (C >= 2) c.g = blur[idx + 1];
    if (C >= 3) c.b = blur[idx + 2];
    return c;
}}

void main() {{
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    
    if (x >= W || y >= H) return;
    
    int idx = int((y * W + x) * C);
    
    vec3 original = vec3(0.0);
    if (C >= 1) original.r = img[idx];
    if (C >= 2) original.g = img[idx + 1];
    if (C >= 3) original.b = img[idx + 2];
    
    vec3 result = original;
    
    for (int i = 0; i < PANEL_COUNT; i++) {{
        int base = i * 13;
        float px = panels[base + 0];
        float py = panels[base + 1];
        float pw = panels[base + 2];
        float ph = panels[base + 3];
        float blur_r = panels[base + 4];
        float distortion = panels[base + 5];
        float thickness = panels[base + 6];
        float highlight = panels[base + 7];
        float corner_r = panels[base + 8];
        float opacity = panels[base + 9];
        float dispersion = panels[base + 10];
        
        vec2 p = vec2(float(x), float(y));
        vec2 center = vec2(px + pw * 0.5, py + ph * 0.5);
        vec2 half_size = vec2(pw * 0.5, ph * 0.5);
        
        float dist = roundedRectSDF(p, center, half_size, corner_r);
        
        // 抗锯齿边缘
        float edge_width = 1.5;
        float alpha = 1.0 - smoothstep(0.0, edge_width, dist);
        
        if (alpha > 0.001) {{
            // ===== 计算位移向量（SDF 梯度） =====
            // 数值微分计算 SDF 梯度
            float eps = 1.0;
            float dx = roundedRectSDF(p + vec2(eps, 0.0), center, half_size, corner_r)
                       - roundedRectSDF(p - vec2(eps, 0.0), center, half_size, corner_r);
            float dy = roundedRectSDF(p + vec2(0.0, eps), center, half_size, corner_r)
                       - roundedRectSDF(p - vec2(0.0, eps), center, half_size, corner_r);
            vec2 gradient = vec2(dx, dy);
            float gradLen = length(gradient);
            
            // 归一化位移向量（方向：从中心指向外部法线）
            vec2 offsetNormal = (gradLen > 0.001) ? gradient / gradLen : vec2(0.0);
            
            // ===== 位移强度：边缘最大，中心为 0 =====
            // maxDist: 最大影响距离，根据面板尺寸调整
            float maxDist = min(pw, ph) * 0.35;
            float displacementStrength = 0.0;
            if (dist < 0.0) {{
                // 在玻璃内部，越靠近边缘强度越大
                displacementStrength = 1.0 - smoothstep(0.0, maxDist, -dist);
            }} else {{
                // 在玻璃外部边缘也有微弱影响（菲涅尔区域）
                displacementStrength = smoothstep(0.0, edge_width * 2.0, dist) * 0.0;
            }}
            
            // ===== 折射：UV 偏移 =====
            // 基础偏移量（位移向量 × 强度 × 扭曲参数）
            vec2 offset = offsetNormal * displacementStrength * distortion * 4.0;
            
            // 添加时间动态（微动效果）
            offset += vec2(
                sin(p.y * 0.02 + TIME * 0.4) * 0.3,
                cos(p.x * 0.02 + TIME * 0.3) * 0.3
            ) * displacementStrength * distortion * 0.5;
            
            // ===== 色散：RGB 分别偏移 =====
            // 色散偏移量
            float dispStrength = dispersion * displacementStrength * distortion * 3.0;
            vec2 leftShift = offset * (1.0 - dispStrength * 0.5);  // R 向左
            vec2 rightShift = offset * (1.0 + dispStrength * 0.5); // B 向右
            
            vec3 glassColor;
            if (C >= 3 && dispersion > 0.01) {{
                // 有 RGB 通道，启用色散
                int rx = int(float(x) + leftShift.x);
                int ry = int(float(y) + leftShift.y);
                int gx = int(float(x) + offset.x);
                int gy = int(float(y) + offset.y);
                int bx = int(float(x) + rightShift.x);
                int by = int(float(y) + rightShift.y);
                
                vec3 rColor = sampleBlur(rx, ry, C);
                vec3 gColor = sampleBlur(gx, gy, C);
                vec3 bColor = sampleBlur(bx, by, C);
                
                glassColor = vec3(rColor.r, gColor.g, bColor.b);
            }} else {{
                // 无 RGB 或色散关闭，使用统一偏移
                int sx = int(float(x) + offset.x);
                int sy = int(float(y) + offset.y);
                glassColor = sampleBlur(sx, sy, C);
            }}
            
            // ===== 菲涅尔边缘高光 =====
            float edge_dist = max(dist, 0.0) / (min(pw, ph) * 0.12 + 1.0);
            float fresnel = exp(-edge_dist * 4.0) * highlight * 0.4;
            
            // ===== 轮廓光（基于位移向量方向） =====
            // 轮廓光强度
            float outline = 0.0;
            float edgeMask = smoothstep(0.0, 0.6, displacementStrength);
            
            // 左侧轮廓光（位移向量指向右，在玻璃左边缘）
            if (offsetNormal.x > 0.0 && abs(offsetNormal.x) > abs(offsetNormal.y) * 0.7) {{
                outline = edgeMask * highlight * 0.5;
            }}
            // 右侧轮廓光（位移向量指向左，在玻璃右边缘）
            else if (offsetNormal.x < 0.0 && abs(offsetNormal.x) > abs(offsetNormal.y) * 0.7) {{
                outline = edgeMask * highlight * 0.5;
            }}
            // 上侧轮廓光
            else if (offsetNormal.y < 0.0 && abs(offsetNormal.y) > abs(offsetNormal.x) * 0.7) {{
                outline = edgeMask * highlight * 0.4;
            }}
            // 下侧轮廓光
            else if (offsetNormal.y > 0.0 && abs(offsetNormal.y) > abs(offsetNormal.x) * 0.7) {{
                outline = edgeMask * highlight * 0.3;
            }}
            
            // ===== 厚度/体积感 =====
            // 内部越靠近中心越厚实（越不透明）
            float thicknessFactor = 0.0;
            if (dist < 0.0) {{
                thicknessFactor = (1.0 - smoothstep(0.0, maxDist * 0.6, -dist)) * thickness;
            }}
            
            // ===== 组合颜色 =====
            // 基础：模糊后的背景色
            vec3 finalColor = glassColor;
            
            // 菲涅尔高光（白色边缘）
            finalColor = mix(finalColor, vec3(1.0, 1.0, 1.0), fresnel);
            
            // 轮廓光（方向性）
            finalColor += vec3(outline * 0.9, outline * 0.95, outline);
            
            // 厚度体积感（淡蓝色）
            finalColor = mix(finalColor, vec3(0.92, 0.95, 1.0), thicknessFactor * 0.12);
            
            // 环境反射（微弱动态）
            float envReflect = sin(p.x * 0.05 + p.y * 0.03 + TIME * 0.6) * 0.5 + 0.5;
            envReflect = pow(envReflect, 3.0) * 0.03;
            finalColor += vec3(envReflect);
            
            // 混合到背景
            result = mix(result, finalColor, alpha * opacity);
        }}
    }}
    
    if (C >= 1) out_img[idx] = result.r;
    if (C >= 2) out_img[idx + 1] = result.g;
    if (C >= 3) out_img[idx + 2] = result.b;
    if (C >= 4) out_img[idx + 3] = img[idx + 3];
}}
"""
    
    shader = _get_cached_shader(ctx, cache_key, shader_source)

    buf_in = _get_pooled_buffer(ctx, img_f.nbytes, 'static')
    buf_blur = _get_pooled_buffer(ctx, blurred.nbytes, 'static')
    buf_panels = _get_pooled_buffer(ctx, panel_data.nbytes, 'static')
    buf_out = _get_pooled_buffer(ctx, result.nbytes, 'dynamic')

    buf_in.write(img_f)
    buf_blur.write(blurred)
    buf_panels.write(panel_data)

    shader.uniform('W', w)
    shader.uniform('H', h)
    shader.uniform('C', c)
    shader.uniform('PANEL_COUNT', panel_count)
    shader.uniform('TIME', float(time_param))
    
    buf_in.bind(0)
    buf_blur.bind(1)
    buf_panels.bind(2)
    buf_out.bind(3)
    
    start = time.perf_counter()
    shader.dispatch((w + wg - 1) // wg, (h + wg - 1) // wg, 1)
    ctx.finish()
    
    result = buf_out.read().reshape(img_f.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'liquid_glass', elapsed)

    buf_in.unbind(0)
    buf_blur.unbind(1)
    buf_panels.unbind(2)
    buf_out.unbind(3)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_blur)
    _return_buffer_to_pool(ctx, buf_panels)
    _return_buffer_to_pool(ctx, buf_out)
    
    # 如果输入是 [0, 255] 范围，恢复
    if image.max() > 1.0:
        result = np.clip(result * 255.0, 0, 255)
    
    return result


# ============ 通用并行接口 ============

def parallel_for(ctx, data: np.ndarray, shader_code: str, uniforms: dict = None) -> np.ndarray:
    """通用并行计算接口"""
    data = _as_float32(data)
    n = data.size
    
    wg = ctx._igpu_config.get('workgroup_size', 128)
    wg = min(wg, 256)
    
    code_hash = hashlib.md5(shader_code.encode()).hexdigest()[:16]
    cache_key = f"parallel_{wg}_{code_hash}"
    
    full_shader = f"""#version 430
layout(local_size_x = {wg}, local_size_y = 1) in;

layout(std430, binding = 0) readonly buffer Input {{ float a[]; }};
layout(std430, binding = 1) writeonly buffer Output {{ float c[]; }};

uniform int N;

void main() {{
    {shader_code}
}}
"""
    
    buf_in = _get_pooled_buffer(ctx, data.nbytes, 'static')
    buf_out = _get_pooled_buffer(ctx, data.nbytes, 'dynamic')

    buf_in.write(data)

    prog = _get_cached_shader(ctx, cache_key, full_shader)
    prog.uniform('N', n)
    
    if uniforms:
        for name, val in uniforms.items():
            prog.uniform(name, val)
    
    buf_in.bind(0)
    buf_out.bind(1)
    
    start = time.perf_counter()
    prog.dispatch((n + wg - 1) // wg, 1, 1)
    ctx.finish()
    
    result = buf_out.read().reshape(data.shape)
    elapsed = (time.perf_counter() - start) * 1000
    ctx.last_time_ms = elapsed
    _record_time(ctx, 'parallel_for', elapsed)

    buf_in.unbind(0)
    buf_out.unbind(1)

    _return_buffer_to_pool(ctx, buf_in)
    _return_buffer_to_pool(ctx, buf_out)

    return result


# ============ 清理函数 ============

def clear_shader_cache(ctx=None):
    """清空着色器缓存"""
    if ctx is not None:
        ctx._shader_cache.clear()
        print("[LUGUAN] Context shader cache cleared")
    else:
        print("[LUGUAN] Global shader cache deprecated, use ctx-level cache")


def clear_buffer_pool(ctx=None):
    """清空Buffer池"""
    if ctx is not None:
        ctx._buffer_pool.clear()
        print("[LUGUAN] Context buffer pool cleared")

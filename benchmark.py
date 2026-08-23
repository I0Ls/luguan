# benchmark_luguan_vs_opengl.py
"""
LUGUAN vs 纯OpenGL 性能对比测试
测试封装层开销 vs 手动OpenGL调用
"""

import numpy as np
import time
import sys
import ctypes
from pathlib import Path

# 测试配置
TEST_SIZES = [256, 512, 1024]  # 矩阵/向量大小 
WARMUP_RUNS = 2
TEST_RUNS = 5

print("=" * 70)
print("LUGUAN vs 纯OpenGL 性能对比测试")
print("=" * 70)
print(f"测试尺寸: {TEST_SIZES}")
print(f"预热次数: {WARMUP_RUNS}, 正式测试: {TEST_RUNS}")
print("=" * 70)

# ============ 导入依赖 ============
try:
    from luguan import Context, vector_add, matmul  # 导入独立函数
    print("[✓] LUGUAN 导入成功")
except Exception as e:
    print(f"[✗] LUGUAN 导入失败: {e}")
    sys.exit(1)

try:
    import OpenGL.GL as gl
    import glfw
    print("[✓] PyOpenGL + GLFW 导入成功")
except Exception as e:
    print(f"[✗] PyOpenGL/GLFW 导入失败: {e}")
    print("请安装: pip install PyOpenGL glfw")
    sys.exit(1)

# ============ 纯OpenGL实现 ============

class RawOpenGL:
    """纯OpenGL手动调用，无封装层"""
    
    def __init__(self):
        # 初始化GLFW
        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        
        self.window = glfw.create_window(1, 1, "RawOpenGL", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create OpenGL context")
        
        glfw.make_context_current(self.window)
        
        # 预编译着色器
        self._init_shaders()
        print("[✓] 纯OpenGL上下文初始化完成")
    
    def _init_shaders(self):
        """预编译常用着色器"""
        # 向量加法着色器
        vec_shader = """
        #version 430
        layout(local_size_x = 256, local_size_y = 1) in;
        layout(std430, binding = 0) readonly buffer A { float a[]; };
        layout(std430, binding = 1) readonly buffer B { float b[]; };
        layout(std430, binding = 2) writeonly buffer C { float c[]; };
        uniform int N;
        void main() {
            uint idx = gl_GlobalInvocationID.x;
            if (idx < N) c[idx] = a[idx] + b[idx];
        }
        """
        self.vec_program = self._compile_shader(vec_shader)
        
        # 矩阵乘法着色器（简化版，每行一个线程）
        mat_shader = """
        #version 430
        layout(local_size_x = 32, local_size_y = 1) in;
        layout(std430, binding = 0) readonly buffer MatrixA { float a[]; };
        layout(std430, binding = 1) readonly buffer MatrixB { float b[]; };
        layout(std430, binding = 2) writeonly buffer MatrixC { float c[]; };
        uniform int M;
        uniform int N;
        uniform int K;
        void main() {
            uint row = gl_GlobalInvocationID.x;
            if (row >= M) return;
            for (uint col = 0; col < N; col++) {
                float sum = 0.0;
                for (uint i = 0; i < K; i++) {
                    sum += a[row * K + i] * b[i * N + col];
                }
                c[row * N + col] = sum;
            }
        }
        """
        self.mat_program = self._compile_shader(mat_shader)
    
    def _compile_shader(self, source):
        """编译计算着色器"""
        shader = gl.glCreateShader(gl.GL_COMPUTE_SHADER)
        gl.glShaderSource(shader, source)
        gl.glCompileShader(shader)
        
        if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
            error = gl.glGetShaderInfoLog(shader).decode()
            raise RuntimeError(f"Shader compile error: {error}")
        
        program = gl.glCreateProgram()
        gl.glAttachShader(program, shader)
        gl.glLinkProgram(program)
        
        if not gl.glGetProgramiv(program, gl.GL_LINK_STATUS):
            error = gl.glGetProgramInfoLog(program).decode()
            raise RuntimeError(f"Shader link error: {error}")
        
        gl.glDeleteShader(shader)
        return program
    
    def vector_add(self, a, b):
        """GPU向量加法 - 纯OpenGL"""
        n = a.size
        result = np.empty_like(a)
        
        # 创建缓冲区
        buf_a = gl.glGenBuffers(1)
        buf_b = gl.glGenBuffers(1)
        buf_c = gl.glGenBuffers(1)
        
        # 上传数据
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_a)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, a.nbytes, a, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_b)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, b.nbytes, b, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_c)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, result.nbytes, None, gl.GL_DYNAMIC_DRAW)
        
        # 绑定并执行
        gl.glUseProgram(self.vec_program)
        gl.glUniform1i(gl.glGetUniformLocation(self.vec_program, "N"), n)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 0, buf_a)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 1, buf_b)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 2, buf_c)
        
        gl.glDispatchCompute((n + 255) // 256, 1, 1)
        gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT)
        
        # 读回结果
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_c)
        ptr = gl.glMapBuffer(gl.GL_SHADER_STORAGE_BUFFER, gl.GL_READ_ONLY)
        arr = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)),
            shape=result.shape
        ).copy()
        gl.glUnmapBuffer(gl.GL_SHADER_STORAGE_BUFFER)
        
        # 清理
        gl.glDeleteBuffers(3, [buf_a, buf_b, buf_c])
        
        return arr
    
    def matmul(self, a, b):
        """GPU矩阵乘法 - 纯OpenGL"""
        m, k = a.shape
        k2, n = b.shape
        result = np.empty((m, n), dtype=np.float32)
        
        # 创建缓冲区
        buf_a = gl.glGenBuffers(1)
        buf_b = gl.glGenBuffers(1)
        buf_c = gl.glGenBuffers(1)
        
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_a)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, a.nbytes, a, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_b)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, b.nbytes, b, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_c)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, result.nbytes, None, gl.GL_DYNAMIC_DRAW)
        
        # 执行
        gl.glUseProgram(self.mat_program)
        gl.glUniform1i(gl.glGetUniformLocation(self.mat_program, "M"), m)
        gl.glUniform1i(gl.glGetUniformLocation(self.mat_program, "N"), n)
        gl.glUniform1i(gl.glGetUniformLocation(self.mat_program, "K"), k)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 0, buf_a)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 1, buf_b)
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 2, buf_c)
        
        gl.glDispatchCompute((m + 31) // 32, 1, 1)
        gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT)
        
        # 读回
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, buf_c)
        ptr = gl.glMapBuffer(gl.GL_SHADER_STORAGE_BUFFER, gl.GL_READ_ONLY)
        arr = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)),
            shape=result.shape
        ).copy()
        gl.glUnmapBuffer(gl.GL_SHADER_STORAGE_BUFFER)
        
        gl.glDeleteBuffers(3, [buf_a, buf_b, buf_c])
        
        return arr
    
    def cleanup(self):
        gl.glDeleteProgram(self.vec_program)
        gl.glDeleteProgram(self.mat_program)
        glfw.destroy_window(self.window)
        glfw.terminate()

# ============ 测试函数 ============

def benchmark_vector_add():
    """测试向量加法"""
    print("\n" + "=" * 70)
    print("测试1: 向量加法 (Vector Add)")
    print("=" * 70)
    
    results = []
    
    for size in TEST_SIZES:
        print(f"\n尺寸: {size}")
        a = np.random.randn(size).astype('float32')
        b = np.random.randn(size).astype('float32')
        
        # NumPy基线
        times_numpy = []
        for _ in range(TEST_RUNS):
            start = time.perf_counter()
            _ = a + b
            times_numpy.append((time.perf_counter() - start) * 1000)
        time_numpy = np.median(times_numpy)
        
        # LUGUAN测试 - 使用独立函数
        with Context(debug=False) as ctx:
            # 预热
            for _ in range(WARMUP_RUNS):
                _ = vector_add(ctx, a, b)  # 注意：独立函数，传入ctx
            
            times_luguan = []
            for _ in range(TEST_RUNS):
                start = time.perf_counter()
                _ = vector_add(ctx, a, b)
                times_luguan.append((time.perf_counter() - start) * 1000)
            time_luguan = np.median(times_luguan)
        
        # 纯OpenGL测试
        raw = RawOpenGL()
        try:
            # 预热
            for _ in range(WARMUP_RUNS):
                _ = raw.vector_add(a, b)
            
            times_raw = []
            for _ in range(TEST_RUNS):
                start = time.perf_counter()
                _ = raw.vector_add(a, b)
                times_raw.append((time.perf_counter() - start) * 1000)
            time_raw = np.median(times_raw)
        finally:
            raw.cleanup()
        
        # 计算开销
        overhead_luguan = ((time_luguan - time_raw) / time_raw * 100) if time_raw > 0 else 0
        
        results.append({
            'size': size,
            'numpy': time_numpy,
            'raw_gl': time_raw,
            'luguan': time_luguan,
            'overhead': overhead_luguan
        })
        
        print(f"  NumPy (CPU):  {time_numpy:8.3f} ms")
        print(f"  纯OpenGL:     {time_raw:8.3f} ms")
        print(f"  LUGUAN:       {time_luguan:8.3f} ms")
        print(f"  封装开销:     {overhead_luguan:+.1f}%")
    
    return results

def benchmark_matmul():
    """测试矩阵乘法"""
    print("\n" + "=" * 70)
    print("测试2: 矩阵乘法 (Matrix Multiply)")
    print("=" * 70)
    
    results = []
    
    for size in TEST_SIZES:
        print(f"\n尺寸: {size}x{size}")
        a = np.random.randn(size, size).astype('float32')
        b = np.random.randn(size, size).astype('float32')
        
        # NumPy基线
        times_numpy = []
        for _ in range(TEST_RUNS):
            start = time.perf_counter()
            _ = np.matmul(a, b)
            times_numpy.append((time.perf_counter() - start) * 1000)
        time_numpy = np.median(times_numpy)
        
        # LUGUAN测试 - 使用独立函数
        with Context(debug=False) as ctx:
            # 预热
            for _ in range(WARMUP_RUNS):
                _ = matmul(ctx, a, b)  # 注意：独立函数，传入ctx
            
            times_luguan = []
            for _ in range(TEST_RUNS):
                start = time.perf_counter()
                _ = matmul(ctx, a, b)
                times_luguan.append((time.perf_counter() - start) * 1000)
            time_luguan = np.median(times_luguan)
        
        # 纯OpenGL测试
        raw = RawOpenGL()
        try:
            # 预热
            for _ in range(WARMUP_RUNS):
                _ = raw.matmul(a, b)
            
            times_raw = []
            for _ in range(TEST_RUNS):
                start = time.perf_counter()
                _ = raw.matmul(a, b)
                times_raw.append((time.perf_counter() - start) * 1000)
            time_raw = np.median(times_raw)
        finally:
            raw.cleanup()
        
        overhead_luguan = ((time_luguan - time_raw) / time_raw * 100) if time_raw > 0 else 0
        
        results.append({
            'size': size,
            'numpy': time_numpy,
            'raw_gl': time_raw,
            'luguan': time_luguan,
            'overhead': overhead_luguan
        })
        
        print(f"  NumPy (CPU):  {time_numpy:8.3f} ms")
        print(f"  纯OpenGL:     {time_raw:8.3f} ms")
        print(f"  LUGUAN:       {time_luguan:8.3f} ms")
        print(f"  封装开销:     {overhead_luguan:+.1f}%")
    
    return results

def print_summary(vec_results, mat_results):
    """打印汇总表格"""
    print("\n" + "=" * 70)
    print("汇总结果")
    print("=" * 70)
    
    print("\n【向量加法】")
    print(f"{'尺寸':>8} | {'NumPy(ms)':>12} | {'纯OpenGL(ms)':>14} | {'LUGUAN(ms)':>12} | {'开销':>10}")
    print("-" * 70)
    for r in vec_results:
        print(f"{r['size']:>8} | {r['numpy']:>12.3f} | {r['raw_gl']:>14.3f} | {r['luguan']:>12.3f} | {r['overhead']:>+9.1f}%")
    
    print("\n【矩阵乘法】")
    print(f"{'尺寸':>8} | {'NumPy(ms)':>12} | {'纯OpenGL(ms)':>14} | {'LUGUAN(ms)':>12} | {'开销':>10}")
    print("-" * 70)
    for r in mat_results:
        print(f"{r['size']:>6}x{r['size']:<2} | {r['numpy']:>12.3f} | {r['raw_gl']:>14.3f} | {r['luguan']:>12.3f} | {r['overhead']:>+9.1f}%")
    
    # 平均开销
    avg_overhead_vec = np.mean([r['overhead'] for r in vec_results])
    avg_overhead_mat = np.mean([r['overhead'] for r in mat_results])
    
    print("\n" + "=" * 70)
    print(f"平均封装开销:")
    print(f"  向量加法: {avg_overhead_vec:+.1f}%")
    print(f"  矩阵乘法: {avg_overhead_mat:+.1f}%")
    print("=" * 70)

# ============ 主程序 ============

if __name__ == "__main__":
    try:
        vec_results = benchmark_vector_add()
        mat_results = benchmark_matmul()
        print_summary(vec_results, mat_results)
        
        print("\n测试完成!")
        print("结论:")
        avg_total = np.mean([r['overhead'] for r in vec_results + mat_results])
        if avg_total < 10:
            print(f"  ✓ LUGUAN封装层开销很小 ({avg_total:+.1f}%)，封装效率优秀")
        elif avg_total < 30:
            print(f"  ~ LUGUAN封装层开销中等 ({avg_total:+.1f}%)，在可接受范围")
        else:
            print(f"  ! LUGUAN封装层开销较大 ({avg_total:+.1f}%)，建议优化")
            
    except Exception as e:
        print(f"\n测试出错: {e}")
        import traceback
        traceback.print_exc()

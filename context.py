# luguan/context.py
# I0L_S™
# © 2026 I0L_S
import os
import sys
import numpy as np
from typing import Optional, Literal
import ctypes
from contextlib import contextmanager

class Context:
    """
    LUGUAN核心上下文
    自动检测最佳后端，针对核显优化
    支持异步事件和性能分析
    """
    
    def __init__(
        self,
        backend: Literal['auto', 'opengl', 'vulkan'] = 'auto',
        threads: Optional[int] = None,
        debug: bool = False,
        reuse_context: bool = False,
        enable_profiler: bool = False
    ):
        self.debug = debug
        self.backend_name = backend
        self.threads = threads or os.cpu_count() or 2
        self._enable_profiler = enable_profiler
        
        # 性能统计
        self.last_time_ms = 0.0
        self._frame_count = 0
        
        # 实例级缓存
        self._shader_cache = {}
        self._buffer_pool = {}
        
        # 异步事件队列
        self._events = []
        
        # 复用模式
        if reuse_context:
            self._backend = self._reuse_opengl()
        elif backend == 'opengl':
            self._backend = self._init_opengl()
        elif backend == 'vulkan':
            raise NotImplementedError("Vulkan backend not yet implemented")
        else:
            self._backend = self._auto_select()
        
        # 核显优化配置
        self._igpu_config = self._detect_igpu()

        # 磁盘着色器缓存能力（驱动是否支持 program binary，Intel Windows 驱动通常不支持）
        self._disk_shader_cache = self._check_program_binary_support()

        # 初始化性能分析器
        if enable_profiler:
            from .profiler import Profiler
            self._profiler = Profiler()
        else:
            self._profiler = None
        
        if self.debug:
            print(f"[LUGUAN] Backend: {self.backend_name}")
            print(f"[LUGUAN] Threads: {self.threads}")
            print(f"[LUGUAN] IGPU Config: {self._igpu_config}")
            if enable_profiler:
                print(f"[LUGUAN] Profiler enabled")
    
    def _reuse_opengl(self):
        """复用现有的OpenGL上下文"""
        import OpenGL.GL as gl
        
        self.backend_name = 'opengl'
        self._gl = gl
        self._glfw = None
        self._window = None
        
        try:
            self._gpu_name = gl.glGetString(gl.GL_RENDERER).decode()
            version = gl.glGetString(gl.GL_VERSION).decode()
            if self.debug:
                print(f"[LUGUAN] Reusing OpenGL {version}")
                print(f"[LUGUAN] GPU: {self._gpu_name}")
        except:
            self._gpu_name = "Unknown"
        
        return gl
    
    def _auto_select(self):
        """自动选择最佳后端"""
        try:
            return self._init_opengl()
        except Exception as e:
            if self.debug:
                print(f"[LUGUAN] OpenGL failed: {e}")
            raise RuntimeError("No suitable backend found")
    
    def _init_opengl(self):
        """初始化OpenGL 4.3+计算着色器支持"""
        import OpenGL.GL as gl
        import glfw
        
        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        
        self._window = glfw.create_window(1, 1, "LUGUAN", None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("Failed to create OpenGL context")
        
        glfw.make_context_current(self._window)
        
        version = gl.glGetString(gl.GL_VERSION).decode()
        if self.debug:
            print(f"[LUGUAN] OpenGL Version: {version}")
        
        self._gpu_name = gl.glGetString(gl.GL_RENDERER).decode()
        
        self.backend_name = 'opengl'
        self._gl = gl
        self._glfw = glfw
        
        return gl
    
    def _detect_igpu(self) -> dict:
        """检测核显并返回优化配置"""
        gpu = getattr(self, '_gpu_name', '').lower()
        config = {
            'workgroup_size': 256,
            'max_queues': min(self.threads, 4),
            'prefer_fp16': False,
            'tile_size': 256,
            'enable_buffer_pool': True,
            'pool_max_size': 8,  # 每个池最大保留数
        }
        
        if 'intel' in gpu:
            if 'uhd' in gpu or 'hd' in gpu:
                config['workgroup_size'] = 128
                config['max_queues'] = 2
                config['prefer_fp16'] = True
                if self.debug:
                    print(f"[LUGUAN] Intel iGPU detected: {gpu}")
            elif 'iris' in gpu or 'xe' in gpu:
                config['workgroup_size'] = 256
                config['max_queues'] = 4
        
        elif 'amd' in gpu or 'radeon' in gpu:
            if 'vega' in gpu:
                config['workgroup_size'] = 256
                config['max_queues'] = 4
            else:
                config['workgroup_size'] = 64
                config['max_queues'] = 2
        
        if 'intel' in gpu or 'amd' in gpu:
            config['shared_memory'] = True

        return config

    def _check_program_binary_support(self) -> bool:
        """检测驱动是否支持 program binary（供磁盘着色器缓存使用）"""
        gl = getattr(self, '_gl', None)
        if gl is None:
            return False
        try:
            num_formats = gl.glGetIntegerv(gl.GL_NUM_PROGRAM_BINARY_FORMATS)
            supported = num_formats > 0
            if self.debug:
                if supported:
                    print(f"[LUGUAN] Program binary supported ({num_formats} formats), disk shader cache enabled")
                else:
                    print("[LUGUAN] Program binary not supported, disk shader cache disabled")
            return supported
        except Exception:
            if self.debug:
                print("[LUGUAN] Program binary query failed, disk shader cache disabled")
            return False
    
    def matmul(self, a, b):
        from .compute import matmul
        return matmul(self, a, b)
    
    def create_buffer(self, data, usage='dynamic'):
        from .buffer import Buffer
        return Buffer(self, data, usage)
    
    def create_compute_shader(self, source: str):
        from .compute import ComputeShader
        return ComputeShader(self, source)

    def create_stream(self):
        """创建一个 GPU 计算流（命令队列式异步执行，见 luguan.stream.Stream）"""
        from .stream import Stream
        return Stream(self)

    def empty_buffer(self, shape, dtype=np.float32, usage='dynamic'):
        """创建形状正确、未初始化数据的输出 Buffer（常用于 Stream 输出）"""
        from .buffer import Buffer
        return Buffer(self, np.empty(shape, dtype=dtype), usage)

    def check_gl_errors(self, strict=False):
        """轮询 glGetError；strict=True 时首个错误抛 GLException，否则返回错误码列表"""
        from .errors import GLException
        gl = self._gl
        errors = []
        while True:
            code = gl.glGetError()
            if code == gl.GL_NO_ERROR:
                break
            errors.append(code)
        if strict and errors:
            raise GLException(errors[0], f"GL error(s): {errors}")
        return errors

    @contextmanager
    def error_check(self):
        """严格 GL 错误检查上下文：进入时清空错误队列，退出时若有残留错误抛 GLException"""
        from .errors import GLException
        gl = self._gl
        while gl.glGetError() != gl.GL_NO_ERROR:
            pass
        yield
        errors = self.check_gl_errors()
        if errors:
            raise GLException(errors[0], f"GL error(s) in error_check scope: {errors}")

    def print_info(self):
        """打印上下文与 GPU 状态摘要（调试工具）"""
        print("=" * 52)
        print("LUGUAN Context Info")
        print("=" * 52)
        print(f"Backend          : {self.backend_name}")
        print(f"GPU              : {getattr(self, '_gpu_name', 'Unknown')}")
        try:
            print(f"GL version       : {self._gl.glGetString(self._gl.GL_VERSION).decode()}")
        except Exception:
            pass
        print(f"Threads          : {self.threads}")
        print(f"iGPU config      : {self._igpu_config}")
        print(f"Shader cache     : {len(self._shader_cache)} programs")
        pool_total = sum(len(v) for v in self._buffer_pool.values())
        print(f"Buffer pool      : {pool_total} buffers / {len(self._buffer_pool)} pools")
        print(f"Disk shader cache: {'enabled' if getattr(self, '_disk_shader_cache', True) else 'disabled'}")
        print(f"Profiler         : {'enabled' if self._profiler else 'disabled'}")
        print("=" * 52)

    def debug_buffer(self, buf, limit=16):
        """读回 buffer 并打印 shape/dtype/size + head/tail 数值（调试工具）"""
        data = buf.read()
        flat = data.reshape(-1)
        print(f"[LUGUAN] Buffer shape={data.shape} dtype={data.dtype} size={buf.size}B")
        if data.size <= limit * 2:
            print(f"  {flat}")
        else:
            print(f"  head: {flat[:limit]}")
            print(f"  tail: {flat[-limit:]}")
        return data

    def finish(self):
        if self.backend_name == 'opengl':
            self._gl.glFinish()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.cleanup()
    
    def cleanup(self):
        # 清理缓存的着色器
        self._shader_cache.clear()
        
        # 清理Buffer池
        for key, buffers in self._buffer_pool.items():
            for buf in buffers:
                buf.__del__()
        self._buffer_pool.clear()
        
        if hasattr(self, '_window') and self._window and hasattr(self, '_glfw') and self._glfw:
            try:
                self._glfw.destroy_window(self._window)
                self._glfw.terminate()
            except:
                pass
        
        # 输出性能分析报告
        if self._profiler:
            self._profiler.print_report()

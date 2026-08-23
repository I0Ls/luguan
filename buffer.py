# luguan/buffer.py
# I0L_S™
# © 2026 I0L_S
import numpy as np
import ctypes
from typing import Union, Literal

# numpy dtype -> ctypes 类型映射，read() 按 buffer 实际 dtype 读回
_CTYPE_MAP = {
    np.dtype(np.float32): ctypes.c_float,
    np.dtype(np.float64): ctypes.c_double,
    np.dtype(np.int8): ctypes.c_int8,
    np.dtype(np.uint8): ctypes.c_uint8,
    np.dtype(np.int16): ctypes.c_int16,
    np.dtype(np.uint16): ctypes.c_uint16,
    np.dtype(np.int32): ctypes.c_int32,
    np.dtype(np.uint32): ctypes.c_uint32,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.uint64): ctypes.c_uint64,
}

class Buffer:
    """
    GPU缓冲区管理
    自动处理CPU↔GPU数据传输，支持核显零拷贝优化
    支持Buffer池化复用
    """
    
    def __init__(
        self,
        context,
        data: Union[np.ndarray, int],
        usage: Literal['static', 'dynamic', 'stream'] = 'dynamic',
        from_pool: bool = False
    ):
        self.ctx = context
        self.usage = usage
        self._from_pool = from_pool  # 是否来自池
        self._size = 0
        self._dtype = np.float32
        
        # OpenGL buffer对象
        self._buffer_id = None
        self._has_storage = False
        
        if isinstance(data, np.ndarray):
            self._init_from_array(data)
        elif isinstance(data, int):
            self._init_empty(data)
        else:
            raise TypeError("Buffer data must be ndarray or size int")
    
    def _init_from_array(self, arr: np.ndarray):
        """从numpy数组初始化"""
        gl = self.ctx._gl
        
        # 确保连续内存布局
        if not arr.flags['C_CONTIGUOUS']:
            arr = np.ascontiguousarray(arr)
        
        self._size = arr.nbytes
        self._dtype = arr.dtype
        self._shape = arr.shape
        
        # 创建SSBO
        self._buffer_id = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, self._buffer_id)
        
        usage_map = {
            'static': gl.GL_STATIC_DRAW,
            'dynamic': gl.GL_DYNAMIC_DRAW,
            'stream': gl.GL_STREAM_DRAW
        }
        gl_usage = usage_map.get(self.usage, gl.GL_DYNAMIC_DRAW)
        
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, self._size, arr, gl_usage)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, 0)
        
        if self.ctx.debug:
            print(f"[LUGUAN] Buffer created: {self._size} bytes, shape={self._shape}")
    
    def _init_empty(self, size: int):
        """创建空缓冲区（用于输出）"""
        gl = self.ctx._gl
        
        self._size = size
        # 按当前 dtype 的 itemsize 推导元素个数，避免硬编码 float32
        self._shape = (size // np.dtype(self._dtype).itemsize,)
        
        self._buffer_id = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, self._buffer_id)
        gl.glBufferData(gl.GL_SHADER_STORAGE_BUFFER, size, None, gl.GL_DYNAMIC_DRAW)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, 0)
    
    def bind(self, binding: int = 0):
        """绑定到着色器绑定点"""
        gl = self.ctx._gl
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, binding, self._buffer_id)
    
    def unbind(self, binding: int = 0):
        """解绑着色器绑定点"""
        gl = self.ctx._gl
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, binding, 0)
    
    def read(self) -> np.ndarray:
        """从GPU读回数据"""
        gl = self.ctx._gl
        
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, self._buffer_id)
        ptr = gl.glMapBuffer(gl.GL_SHADER_STORAGE_BUFFER, gl.GL_READ_ONLY)

        # 按 buffer 的 dtype 选择 ctypes 类型，而不是固定 c_float
        ctype = _CTYPE_MAP.get(np.dtype(self._dtype), ctypes.c_float)
        arr = np.ctypeslib.as_array(
            ctypes.cast(ptr, ctypes.POINTER(ctype)),
            shape=self._shape
        ).copy()
        
        gl.glUnmapBuffer(gl.GL_SHADER_STORAGE_BUFFER)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, 0)
        
        return arr
    
    def write(self, data):
        """更新缓冲区数据 - 支持numpy数组和bytes"""
        gl = self.ctx._gl
        
        # 处理 bytes 类型数据
        if isinstance(data, bytes):
            gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, self._buffer_id)
            gl.glBufferSubData(gl.GL_SHADER_STORAGE_BUFFER, 0, len(data), data)
            gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, 0)
            return
        
        # 处理 numpy 数组
        if not isinstance(data, np.ndarray):
            data = np.array(data)

        if not data.flags['C_CONTIGUOUS']:
            data = np.ascontiguousarray(data)

        # 同步记录 dtype/shape（Buffer 池化复用时 shape 会随写入变化）
        self._dtype = data.dtype
        self._shape = data.shape

        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, self._buffer_id)
        gl.glBufferSubData(gl.GL_SHADER_STORAGE_BUFFER, 0, data.nbytes, data)
        gl.glBindBuffer(gl.GL_SHADER_STORAGE_BUFFER, 0)
    
    def __del__(self):
        """自动清理GPU资源 - 安全释放"""
        try:
            if hasattr(self, '_buffer_id') and self._buffer_id is not None:
                gl = getattr(self, 'ctx', None)
                if gl is not None:
                    gl = gl._gl
                    if gl is not None:
                        gl.glDeleteBuffers(1, [self._buffer_id])
                        self._buffer_id = None
        except Exception:
            pass
    
    @property
    def size(self):
        return self._size
    
    @property
    def shape(self):
        return self._shape
    
    def __repr__(self):
        return f"Buffer(shape={self._shape}, size={self._size}, dtype={self._dtype})"

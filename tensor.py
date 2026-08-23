# luguan/tensor.py
# I0L_S™
# © 2026 I0L_S
import numpy as np
from .buffer import Buffer

class Tensor:
    """
    NumPy风格的GPU张量
    封装Buffer + shape，支持运算符重载
    """
    
    def __init__(self, ctx, data, usage='dynamic'):
        self.ctx = ctx
        self._shape = data.shape
        self._dtype = data.dtype
        
        if isinstance(data, Buffer):
            self._buffer = data
        elif isinstance(data, np.ndarray):
            self._buffer = Buffer(ctx, data, usage)
        else:
            arr = np.array(data, dtype=np.float32)
            self._buffer = Buffer(ctx, arr, usage)
            self._shape = arr.shape
            self._dtype = arr.dtype
    
    @property
    def shape(self):
        return self._shape
    
    @property
    def dtype(self):
        return self._dtype
    
    @property
    def size(self):
        return int(np.prod(self._shape))
    
    @property
    def ndim(self):
        return len(self._shape)
    
    def numpy(self) -> np.ndarray:
        """读回CPU为numpy数组"""
        return self._buffer.read().reshape(self._shape)
    
    def bind(self, binding=0):
        self._buffer.bind(binding)
    
    def unbind(self, binding=0):
        self._buffer.unbind(binding)
    
    def __repr__(self):
        return f"Tensor(shape={self._shape}, dtype={self._dtype}, device=gpu)"
    
    def __add__(self, other):
        from .compute import elementwise_add
        if isinstance(other, Tensor):
            return Tensor(self.ctx, elementwise_add(self.ctx, self.numpy(), other.numpy()))
        return Tensor(self.ctx, elementwise_add(self.ctx, self.numpy(), other))
    
    def __sub__(self, other):
        from .compute import elementwise_sub
        if isinstance(other, Tensor):
            return Tensor(self.ctx, elementwise_sub(self.ctx, self.numpy(), other.numpy()))
        return Tensor(self.ctx, elementwise_sub(self.ctx, self.numpy(), other))
    
    def __mul__(self, other):
        from .compute import elementwise_mul
        if isinstance(other, Tensor):
            return Tensor(self.ctx, elementwise_mul(self.ctx, self.numpy(), other.numpy()))
        return Tensor(self.ctx, elementwise_mul(self.ctx, self.numpy(), other))
    
    def __matmul__(self, other):
        from .compute import matmul
        if isinstance(other, Tensor):
            return Tensor(self.ctx, matmul(self.ctx, self.numpy(), other.numpy()))
        return Tensor(self.ctx, matmul(self.ctx, self.numpy(), other))
    
    def sum(self, axis=None):
        from .compute import reduce_sum
        return Tensor(self.ctx, reduce_sum(self.ctx, self.numpy(), axis))
    
    def max(self, axis=None):
        from .compute import reduce_max
        return Tensor(self.ctx, reduce_max(self.ctx, self.numpy(), axis))

    def min(self, axis=None):
        from .compute import reduce_min
        return Tensor(self.ctx, reduce_min(self.ctx, self.numpy(), axis))

    def prod(self, axis=None):
        from .compute import reduce_prod
        return Tensor(self.ctx, reduce_prod(self.ctx, self.numpy(), axis))

    def mean(self, axis=None):
        from .compute import reduce_mean
        return Tensor(self.ctx, reduce_mean(self.ctx, self.numpy(), axis))
    
    def transpose(self, axes=None):
        from .compute import transpose
        return Tensor(self.ctx, transpose(self.ctx, self.numpy(), axes))
    
    def sqrt(self):
        from .compute import elementwise_sqrt
        return Tensor(self.ctx, elementwise_sqrt(self.ctx, self.numpy()))
    
    def exp(self):
        from .compute import elementwise_exp
        return Tensor(self.ctx, elementwise_exp(self.ctx, self.numpy()))
    
    def log(self):
        from .compute import elementwise_log
        return Tensor(self.ctx, elementwise_log(self.ctx, self.numpy()))
    
    def pow(self, exponent):
        from .compute import elementwise_pow
        return Tensor(self.ctx, elementwise_pow(self.ctx, self.numpy(), exponent))

    def sin(self):
        from .compute import elementwise_sin
        return Tensor(self.ctx, elementwise_sin(self.ctx, self.numpy()))

    def cos(self):
        from .compute import elementwise_cos
        return Tensor(self.ctx, elementwise_cos(self.ctx, self.numpy()))

    def tan(self):
        from .compute import elementwise_tan
        return Tensor(self.ctx, elementwise_tan(self.ctx, self.numpy()))

    def atan(self):
        from .compute import elementwise_atan
        return Tensor(self.ctx, elementwise_atan(self.ctx, self.numpy()))

    def atan2(self, other):
        from .compute import elementwise_atan2
        b = other.numpy() if isinstance(other, Tensor) else other
        return Tensor(self.ctx, elementwise_atan2(self.ctx, self.numpy(), b))

    def abs(self):
        from .compute import elementwise_abs
        return Tensor(self.ctx, elementwise_abs(self.ctx, self.numpy()))

    def floor(self):
        from .compute import elementwise_floor
        return Tensor(self.ctx, elementwise_floor(self.ctx, self.numpy()))

    def clip(self, lo, hi):
        from .compute import elementwise_clip
        return Tensor(self.ctx, elementwise_clip(self.ctx, self.numpy(), lo, hi))

    def __getitem__(self, key):
        """支持切片读回"""
        return self.numpy()[key]

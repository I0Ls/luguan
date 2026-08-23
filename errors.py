# luguan/errors.py
# I0L_S™
# © 2026 I0L_S
"""LUGUAN 异常层级与 GL 错误码映射"""


class LuguanError(Exception):
    """LUGUAN 错误基类"""


class ShapeError(LuguanError, ValueError):
    """形状 / dtype 校验错误（继承 ValueError，保持向后兼容）"""


# glGetError 错误码 -> 名称
_GL_ERROR_NAMES = {
    0x0500: 'GL_INVALID_ENUM',
    0x0501: 'GL_INVALID_VALUE',
    0x0502: 'GL_INVALID_OPERATION',
    0x0503: 'GL_STACK_OVERFLOW',
    0x0504: 'GL_STACK_UNDERFLOW',
    0x0505: 'GL_OUT_OF_MEMORY',
    0x0506: 'GL_INVALID_FRAMEBUFFER_OPERATION',
    0x0507: 'GL_CONTEXT_LOST',
}


class GLException(LuguanError):
    """OpenGL 错误（携带 glGetError 错误码）"""

    def __init__(self, code: int, message: str = ""):
        self.code = code
        name = _GL_ERROR_NAMES.get(code, 'GL_UNKNOWN_ERROR')
        if message:
            super().__init__(f"[{name} (0x{code:04x})] {message}")
        else:
            super().__init__(f"[{name} (0x{code:04x})]")

"""可替换的模型后端层（NEXT.md 第三项改进）。

    BackendSpec   统一能力/许可证描述
    registry      配置驱动解析，pipeline 内不写模型分支
    vad/asr/speaker/punctuation  具体适配器
"""

from __future__ import annotations

from .base import BackendSpec, BackendUnavailable, CapabilityError
from .registry import BackendBundle, resolve_backends

__all__ = [
    "BackendSpec", "BackendUnavailable", "CapabilityError",
    "BackendBundle", "resolve_backends",
]

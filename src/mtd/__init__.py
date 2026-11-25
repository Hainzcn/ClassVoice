"""MOSS-Transcribe-Diarize（MTD）端到端分人轨道。

模块分工：

- ``parse``   把模型原始输出解析成段，并做同人相邻段的合并；
- ``backend`` 权重加载与长音频滑窗推理（10 min 窗 + 30 s 重叠）；
- ``merge``   把每窗各自的局部标签（S01/S02/…）归并成全程说话人；
- ``pipeline`` 与主流水线同口径的编排与产物导出。

主流水线通过 ``mtd.enabled: true`` 切换到这个轨道（见 ``src/pipeline.py``
开头），不启用时行为完全不变。
"""

from __future__ import annotations

__all__ = [
    "MTDSegment",
    "MTDTranscriber",
    "parse_mtd_text",
    "merge_adjacent",
    "merge_speaker_labels",
    "run_mtd_pipeline",
]


def __getattr__(name: str):  # pragma: no cover - 惰性导入，避免未装 torch 时失败
    if name in ("MTDSegment", "parse_mtd_text", "merge_adjacent"):
        from . import parse

        return getattr(parse, name)
    if name == "MTDTranscriber":
        from .backend import MTDTranscriber

        return MTDTranscriber
    if name == "merge_speaker_labels":
        from .merge import merge_speaker_labels

        return merge_speaker_labels
    if name == "run_mtd_pipeline":
        from .pipeline import run_mtd_pipeline

        return run_mtd_pipeline
    raise AttributeError(name)

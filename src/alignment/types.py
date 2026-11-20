"""强制对齐层的数据结构。

三个关键约定（NEXT.md 二.1–二.9）：

1. **不改文本**：对齐只产出时间范围，字符序列必须与输入文本逐字一致；
2. **词级与字符级并存**：字幕、跨角色切句用词级，诊断用字符级；
3. **来源可追溯**：每个字符/词都带 ``timestamp_source``、
   ``alignment_confidence``、``alignment_fallback``，报告里能回答
   "这个边界到底是模型给的还是回退的"。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CharSpan:
    """一个字符的时间范围（全局时间轴，秒）。"""

    index: int
    char: str
    start: float
    end: float
    confidence: float = 1.0
    silent: bool = False
    source: str = "acoustic_activity"

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "char": self.char,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "confidence": round(self.confidence, 4),
            "silent": self.silent,
            "timestamp_source": self.source,
        }


@dataclass
class WordSpan:
    """一个词（中文按标点/长度切分的词组）的时间范围。"""

    text: str
    start: float
    end: float
    char_start: int
    char_end: int
    confidence: float = 1.0
    source: str = "acoustic_activity"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "char_start": self.char_start,
            "char_end": self.char_end,
            "confidence": round(self.confidence, 4),
            "timestamp_source": self.source,
        }


@dataclass
class AlignmentResult:
    """一次对齐的完整结果。"""

    characters: list[CharSpan] = field(default_factory=list)
    words: list[WordSpan] = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0
    confidence: float = 0.0
    source: str = "asr_timestamp"
    fallback_reason: str = ""
    backend: str = ""
    n_chars: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def is_fallback(self) -> bool:
        return bool(self.fallback_reason)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "fallback_reason": self.fallback_reason,
            "backend": self.backend,
            "n_chars": self.n_chars or len(self.characters),
            "n_words": len(self.words),
            "characters": [c.to_dict() for c in self.characters],
            "words": [w.to_dict() for w in self.words],
            **({"meta": self.meta} if self.meta else {}),
        }

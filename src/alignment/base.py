"""对齐后端公共部分：协议、基线转换、词组切分。

``ASRTimestampAligner`` 既是 E7 的 baseline，也是所有强制对齐失败时的
回退目标——它只把 Paraformer 的逐字时间戳整理成统一结构，不碰音频。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..asr.postprocess import SILENT_CHARS
from .types import AlignmentResult, CharSpan, WordSpan

MAX_WORD_CHARS = 4
_WORD_BREAK = set("，。？！、；：…—,.?!;:")


def chars_from_words(words: Sequence[dict], *, source: str = "asr_timestamp") -> list[CharSpan]:
    """把 ``[{"text","start","end"}]`` 逐字时间戳转成 CharSpan。"""
    out: list[CharSpan] = []
    for i, w in enumerate(words):
        text = str(w.get("text", ""))
        start, end = float(w.get("start", 0.0)), float(w.get("end", 0.0))
        if end < start:
            end = start
        conf = float(w.get("confidence", w.get("alignment_confidence", 1.0)) or 1.0)
        # 一个 token 可能含多个字符（英文/数字），逐字展开并均分时间
        step = (end - start) / max(1, len(text))
        for k, ch in enumerate(text):
            out.append(
                CharSpan(
                    index=len(out), char=ch,
                    start=start + k * step, end=start + (k + 1) * step,
                    confidence=conf, silent=ch in SILENT_CHARS, source=source,
                )
            )
    return out


def chars_uniform(text: str, start: float, end: float, *,
                  source: str = "uniform", confidence: float = 0.2) -> list[CharSpan]:
    """没有逐字时间戳时的兜底：按字数均分（明确标记低置信度）。"""
    n = max(1, len(text))
    step = max(0.0, end - start) / n
    return [
        CharSpan(index=i, char=ch, start=start + i * step, end=start + (i + 1) * step,
                 confidence=confidence, silent=ch in SILENT_CHARS, source=source)
        for i, ch in enumerate(text)
    ]


def group_words(chars: list[CharSpan], *, max_word_chars: int = MAX_WORD_CHARS) -> list[WordSpan]:
    """把字符聚成"词组"。

    中文没有空格，这里采用两条简单规则（可复现、不引入分词依赖）：

    1. 标点断组，标点并入前一个词组（不单独成词）；
    2. 组内长度超过 ``max_word_chars`` 时按长度切分。

    因此这里的"词"更准确地说是**词组级**单位，用于字幕断行与跨角色切句；
    报告里凡引用"词级边界误差"都注明这一口径。
    """
    if not chars:
        return []
    groups: list[list[CharSpan]] = [[]]
    for span in chars:
        if groups[-1] and span.char in _WORD_BREAK:
            groups[-1].append(span)
            continue
        if len(groups[-1]) >= max_word_chars and span.char not in _WORD_BREAK:
            groups.append([])
        groups[-1].append(span)

    words: list[WordSpan] = []
    for group in groups:
        voiced = [c for c in group if not c.silent]
        if not voiced:
            continue
        words.append(
            WordSpan(
                text="".join(c.char for c in group),
                start=min(c.start for c in group),
                end=max(c.end for c in group),
                char_start=group[0].index,
                char_end=group[-1].index + 1,
                confidence=round(float(np.mean([c.confidence for c in voiced])), 4),
                source=voiced[0].source,
            )
        )
    return words


class ASRTimestampAligner:
    """基线对齐器：直接采用 ASR 时间戳（不读音频）。"""

    name = "asr_timestamp"

    def __init__(self, *, max_word_chars: int = MAX_WORD_CHARS) -> None:
        self.max_word_chars = max_word_chars
        self.spec = None

    def align(
        self,
        audio: np.ndarray | None,
        text: str,
        language: str = "zh",
        initial_timestamps: Sequence[dict] | None = None,
        *,
        interval: tuple[float, float] | None = None,
        sample_rate: int = 16000,
        fallback_reason: str = "",
    ) -> AlignmentResult:
        start, end = interval or (0.0, 0.0)
        chars = chars_from_words(initial_timestamps or []) if initial_timestamps else \
            chars_uniform(text, start, end)
        if not chars:
            chars = chars_uniform(text, start, end)
        # 时间戳必须覆盖整句：个别后端只给标点偏移，这里按首尾对齐
        if chars:
            start = min(start, chars[0].start) if start else chars[0].start
            end = max(end, chars[-1].end)
        return AlignmentResult(
            characters=chars,
            words=group_words(chars, max_word_chars=self.max_word_chars),
            start=start, end=end,
            confidence=round(float(np.mean([c.confidence for c in chars])) if chars else 0.0, 4),
            source="asr_timestamp" if initial_timestamps else "uniform",
            fallback_reason=fallback_reason,
            backend="asr_timestamp",
            n_chars=len(chars),
        )

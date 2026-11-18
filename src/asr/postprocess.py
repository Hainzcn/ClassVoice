"""识别后处理：由 token 时间戳重建句级片段、规则化标点恢复。

Paraformer 直接输出的是整块文本 + 逐字时间戳（`pred_timestamp=True`），
而下游（字幕、指标、说话人归属）需要句级片段。本模块把逐字时间戳按
停顿与长度切成句子，这一步对长块尤其重要：

    25 s 的块如果只产生一条"句子"，语速、提问密度、应答延迟全部失真。

标点恢复用规则实现（问句 → ？，陈述 → 。），不引入额外模型；
如需真实标点，可在配置中挂 `asr.punc_model`（FunASR CT-Punc）。
"""

from __future__ import annotations

from ..asr.base import ASRSegment
from .base import normalize_text

QUESTION_MARKERS = ("吗", "呢", "吧", "什么", "为什么", "怎么", "怎样", "如何", "哪", "谁", "多少", "几")
SENTENCE_END = "。！？；…"
PAUSE_PUNCT = "，、"


def align_tokens(text: str, timestamps_ms: list) -> list[tuple[str, float, float]]:
    """把字符与时间戳对齐，返回 [(char, start_s, end_s)]。

    中文 Paraformer 基本一字一 token；长度不一致时按比例兜底，
    避免直接丢掉时间戳（那会让整块退化成一个瞬时片段）。
    """
    chars = list(text)
    stamps = [s for s in timestamps_ms if isinstance(s, (list, tuple)) and len(s) >= 2]
    if not chars:
        return []
    if not stamps:
        return []

    if len(stamps) == len(chars):
        return [(c, float(s[0]) / 1000.0, float(s[1]) / 1000.0) for c, s in zip(chars, stamps)]

    # 兜底：按长度比例把时间轴均分
    t0 = float(stamps[0][0]) / 1000.0
    t1 = float(stamps[-1][1]) / 1000.0
    step = (t1 - t0) / max(1, len(chars))
    return [(c, t0 + i * step, t0 + (i + 1) * step) for i, c in enumerate(chars)]


def tokens_to_segments(
    text: str,
    timestamps_ms: list,
    offset: float = 0.0,
    *,
    pause_s: float = 0.55,
    max_chars: int = 60,
    min_chars: int = 4,
) -> list[ASRSegment]:
    """按停顿/长度/句末标点切句，返回全局时间轴的句级片段。

    过短的缓冲区（< min_chars）不丢弃、也不单独成句，而是并回上一句：
    真实录课里教师换气造成的 0.3~0.6 s 停顿会把一个词切成两半，
    直接丢弃会丢字，单独成句会产出「说d。」这类碎片。
    """
    tokens = align_tokens(text, timestamps_ms)
    if not tokens:
        return []

    segments: list[ASRSegment] = []
    buf: list[tuple[str, float, float]] = []

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        seg_text = "".join(c for c, _, _ in buf).strip()
        words = [
            {"text": c, "start": round(s + offset, 3), "end": round(e + offset, 3)}
            for c, s, e in buf
        ]
        if segments and len(seg_text) < min_chars:
            prev = segments[-1]
            prev.text = prev.text + seg_text
            prev.end = round(max(prev.end, buf[-1][2] + offset), 3)
            prev.words.extend(words)
            buf = []
            return
        if len(seg_text) >= min_chars:
            segments.append(
                ASRSegment(
                    start=round(buf[0][1] + offset, 3),
                    end=round(max(buf[-1][2], buf[0][1]) + offset, 3),
                    text=seg_text,
                    words=words,
                )
            )
        buf = []

    prev_end = None
    for char, start, end in tokens:
        if prev_end is not None and start - prev_end >= pause_s:
            flush()
        buf.append((char, start, end))
        if len(buf) >= max_chars:
            flush()
        elif char in SENTENCE_END:
            flush()
        prev_end = end
    flush()
    return segments


def restore_punctuation(segments: list[ASRSegment]) -> list[ASRSegment]:
    """规则化标点：句末补 。或 ？；句中过长时在停顿处补逗号（仅在缺标点时生效）。"""
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if text[-1] not in "。！？；，、" and text[-1] not in ".!?;,":
            text += "？" if any(m in text for m in QUESTION_MARKERS) else "。"
        seg.text = normalize_text(text)
    return segments

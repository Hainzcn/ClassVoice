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
# 不发声的字符：挂标点模型时它们由文本后加，没有自己的时间戳
SILENT_CHARS = set("，。？！、；：“”‘’（）《》…—~,.?!;:\"'()<>[]{} \t\n")


def align_tokens(
    text: str, timestamps_ms: list, *, allow_interpolation: bool = True
) -> list[tuple[str, float, float]]:
    """把字符与时间戳对齐，返回 [(char, start_s, end_s)]。

    中文 Paraformer 基本一字一 token。但挂了标点模型（CT-Punc）之后，文本里的
    标点是**后加**的，时间戳只覆盖真正发声的字，两者长度不等。此时若直接按长度
    比例均分，会把整块时长摊到几个字上——实测因此产出过一条
    `794.15-831.58 "是。"` 的 37 s 假语句，直接抬高 DER 的 FA。

    正确的做法是把标点当作"零宽占位"：只让发声的字去认领时间戳，标点跟着前一个
    字的结束时刻走。长度仍然对不上（真丢字）时才退回比例均分。
    """
    chars = list(text)
    stamps = [s for s in timestamps_ms if isinstance(s, (list, tuple)) and len(s) >= 2]
    if not chars:
        return []
    if not stamps:
        return []

    if len(stamps) == len(chars):
        return [(c, float(s[0]) / 1000.0, float(s[1]) / 1000.0) for c, s in zip(chars, stamps)]

    # 标点占位：发声字逐一认领时间戳，标点取零宽
    voiced = [c for c in chars if c not in SILENT_CHARS]
    if len(stamps) == len(voiced):
        out: list[tuple[str, float, float]] = []
        cursor = float(stamps[0][0]) / 1000.0
        k = 0
        for c in chars:
            if c in SILENT_CHARS:
                out.append((c, cursor, cursor))
                continue
            s, e = stamps[k]
            k += 1
            cursor = float(e) / 1000.0
            out.append((c, float(s) / 1000.0, cursor))
        return out

    if not allow_interpolation:
        return []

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
    punct_pause_s: float = 3.0,
) -> list[ASRSegment]:
    """按停顿/长度/句末标点切句，返回全局时间轴的句级片段。

    停顿阈值分两种情形，由文本里**有没有标点**自动判断：

      - 文本自带标点（挂了 CT-Punc）：句界由标点决定，停顿只用来兜住
        "标点漏了的长静音"，阈值取 punct_pause_s（3 s）。
        实测同一节课：0.55 s 切出 301 句（"看，""火，"这类碎片满屏），
        3.0 s 切出 188 句、均值 7.9 s，与人工精校的 190 段基本一致。
      - 文本没有标点（规则化标点路径）：只能靠停顿切，阈值回到 pause_s（0.55）。

    过短的缓冲区照常输出，**不在这里并回上一句**：切句发生在说话人日志之前，
    此刻还不知道上一句是谁说的，此时合并会把学生的短应答（"没有""高潮"）
    吞进教师的句子里。合并交给 `metrics.teaching.merge_short_segments`，
    它拿到回合标签后按"同一人才并"处理；单向讲授素材上两者效果等价。

    代价是这一层会短暂产出「说d。」这类碎片，但它们是可逆的中间态；
    而错误的合并是不可逆的信息丢失。
    """
    tokens = align_tokens(text, timestamps_ms)
    if not tokens:
        return []

    has_punct = any(c in SENTENCE_END or c in PAUSE_PUNCT for c in text)
    cut_pause = punct_pause_s if has_punct else pause_s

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
        if seg_text:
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
        if prev_end is not None and start - prev_end >= cut_pause:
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
            punct = "？" if any(m in text for m in QUESTION_MARKERS) else "。"
            text += punct
            if seg.words:
                end = float(seg.words[-1]["end"])
                seg.words.append({"text": punct, "start": end, "end": end})
        seg.text = normalize_text(text)
    return segments

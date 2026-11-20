"""M4 识别层的数据结构与后端抽象。

统一约定：任何后端都返回全局时间轴上的句级片段（ASRSegment），
使得上层（指标、导出、可视化）与具体模型解耦。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict, field
from typing import Protocol, Sequence

import numpy as np


@dataclass
class ASRSegment:
    """识别出的一句话。"""

    start: float                       # 全局时间轴（秒）
    end: float
    text: str
    confidence: float = 1.0
    speaker: str | None = None
    words: list[dict] = field(default_factory=list)   # [{"text","start","end"}]
    # 强制对齐层写入的溯源字段（见 src/alignment）
    word_spans: list[dict] = field(default_factory=list)  # 词组级时间戳
    timestamp_source: str = ""          # asr_timestamp / acoustic_activity / ctc_wav2vec2
    alignment_confidence: float | None = None
    alignment_fallback: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)


class ASRBackend(Protocol):
    """识别后端协议。"""

    name: str

    def transcribe(
        self,
        audio: np.ndarray | str,
        sample_rate: int,
        offset: float = 0.0,
    ) -> list[ASRSegment]:
        """识别一段音频，返回全局时间轴上的句级片段。"""
        ...


def normalize_text(text: str) -> str:
    """统一空格与全角标点，供下游一致处理。

    Paraformer 的原始输出是逐 token 以空格分隔（"欢 迎 大 家"），
    这里去掉与汉字相邻的空格，同时保留英文词间空格。
    """
    if not text:
        return ""
    table = {
        ",": "，", "?": "？", "!": "！", ";": "；", ":": "：",
        "(": "（", ")": "）",
    }
    out = "".join(table.get(ch, ch) for ch in text)
    out = re.sub(r"(?<=[\u4e00-\u9fff])[ \t]+", "", out)
    out = re.sub(r"[ \t]+(?=[\u4e00-\u9fff])", "", out)
    return " ".join(out.split())


def merge_segments(segments: Sequence[ASRSegment], max_gap_s: float = 0.25) -> list[ASRSegment]:
    """合并同一说话人、时间相邻的碎片，减少字幕条数。"""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: s.start)
    out: list[ASRSegment] = [ordered[0]]
    for seg in ordered[1:]:
        last = out[-1]
        if (
            last.speaker == seg.speaker
            and seg.start - last.end <= max_gap_s
            and not last.text.endswith(("。", "？", "！"))
        ):
            joiner = "" if not last.text or not seg.text else ""
            last.text = f"{last.text}{joiner}{seg.text}"
            last.end = max(last.end, seg.end)
            last.confidence = min(last.confidence, seg.confidence)
            last.words.extend(seg.words)
        else:
            out.append(seg)
    return out

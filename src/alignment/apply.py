"""把对齐结果写回识别片段，并处理回退。

硬约束：

    * 文本一个字都不改（只改 start/end/words 的时间字段）；
    * 任一句对齐失败或置信度低于 ``alignment.min_confidence`` 时，按
      ``alignment.fallback_to_asr_timestamp`` 决定是否保留 Paraformer 时间戳；
    * 回退必须留痕：句级 ``alignment_fallback=true``，词级同样带该字段，
      统计结果写进 ``alignment.json`` 与 ``metrics.json``。
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any, Sequence

import numpy as np

from ..asr.base import ASRSegment


def _seg_key(seg: ASRSegment, backend: str, sample_rate: int) -> str:
    initial = [(word.get("text"), word.get("start"), word.get("end")) for word in seg.words]
    raw = f"preserve_gaps_v2|{backend}|{sample_rate}|{seg.start:.3f}|{seg.end:.3f}|{seg.text}|{initial!r}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def align_segments(
    segments: Sequence[ASRSegment],
    audio: np.ndarray | None,
    sample_rate: int,
    aligner: Any,
    *,
    min_confidence: float = 0.25,
    fallback_to_asr: bool = True,
    cache: Any | None = None,
) -> tuple[list[ASRSegment], dict]:
    """逐句对齐，返回 (新片段列表, 统计)。

    片段对象是原地修改的（与主链路其它阶段的风格一致），返回的列表用于
    明确"顺序未变"。
    """
    stats = {
        "n_segments": len(segments),
        "n_aligned": 0,
        "n_fallback": 0,
        "mean_confidence": 0.0,
        "mean_start_shift_ms": 0.0,
        "mean_end_shift_ms": 0.0,
        "fallback_reasons": {},
        "backend": getattr(aligner, "name", "none"),
    }
    if not segments:
        return [], stats

    confidences: list[float] = []
    start_shifts: list[float] = []
    end_shifts: list[float] = []
    reasons: Counter[str] = Counter()
    aligned = 0
    fallback = 0

    for seg in segments:
        orig_start, orig_end = float(seg.start), float(seg.end)
        reason = ""
        result = None
        cache_key = None
        if cache is not None:
            cache_key = _seg_key(seg, stats["backend"], sample_rate)
            cached = cache.get("alignment", cache_key)
            if cached:
                result = cached

        if result is None:
            try:
                result = aligner.align(
                    audio, seg.text, "zh", initial_timestamps=seg.words or None,
                    interval=(orig_start, orig_end), sample_rate=sample_rate,
                ).to_dict()
            except Exception as exc:  # 真实对齐失败 -> 记录原因并回退
                reason = f"{type(exc).__name__}: {exc}"[:200]
                result = None
            else:
                if cache is not None and cache_key is not None and not reason:
                    cache.put("alignment", cache_key, result)

        if result is not None and result.get("confidence", 0.0) < min_confidence:
            reason = f"置信度 {result.get('confidence')} < min_confidence {min_confidence}"
            result = None

        if result is None:
            if not fallback_to_asr:
                raise RuntimeError(f"对齐失败且禁止回退: {reason}")
            fallback += 1
            reasons[reason.split(":")[0]] += 1
            seg.timestamp_source = "asr_timestamp"
            seg.alignment_confidence = 0.0
            seg.alignment_fallback = True
            for w in seg.words:
                w["timestamp_source"] = "asr_timestamp"
                w["alignment_confidence"] = 0.0
                w["alignment_fallback"] = True
            if seg.word_spans:
                for w in seg.word_spans:
                    w["timestamp_source"] = "asr_timestamp"
                    w["alignment_confidence"] = 0.0
                    w["alignment_fallback"] = True
            continue

        # 对齐成功：只改时间，不改文本
        new_start = float(result["start"])
        new_end = float(result["end"])
        if new_end <= new_start:
            new_end = new_start + 0.05
        seg.start = round(new_start, 3)
        seg.end = round(new_end, 3)
        conf = float(result.get("confidence", 0.0))
        source = str(result.get("source", "unknown"))
        seg.timestamp_source = source
        seg.alignment_confidence = round(conf, 4)
        seg.alignment_fallback = False

        chars = result.get("characters") or []
        if chars:
            # 字符级 words 保持与文本严格一一对应；数量不符时保留原 words
            rebuilt = [c.get("char", "") for c in chars]
            if "".join(rebuilt) == seg.text:
                seg.words = [
                    {
                        "text": c["char"],
                        "start": round(float(c["start"]), 3),
                        "end": round(float(c["end"]), 3),
                        "confidence": round(float(c.get("confidence", 1.0)), 4),
                        "timestamp_source": source,
                        "alignment_confidence": round(float(c.get("confidence", 1.0)), 4),
                        "alignment_fallback": False,
                    }
                    for c in chars
                ]
        seg.word_spans = [
            {
                "text": w.get("text", ""),
                "start": round(float(w.get("start", 0.0)), 3),
                "end": round(float(w.get("end", 0.0)), 3),
                "confidence": round(float(w.get("confidence", 1.0)), 4),
                "timestamp_source": source,
                "alignment_confidence": round(float(w.get("confidence", 1.0)), 4),
                "alignment_fallback": False,
            }
            for w in (result.get("words") or [])
        ]

        aligned += 1
        confidences.append(conf)
        start_shifts.append(abs(seg.start - orig_start) * 1000.0)
        end_shifts.append(abs(seg.end - orig_end) * 1000.0)

    stats.update({
        "n_aligned": aligned,
        "n_fallback": fallback,
        "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
        "mean_start_shift_ms": round(float(np.mean(start_shifts)), 1) if start_shifts else 0.0,
        "mean_end_shift_ms": round(float(np.mean(end_shifts)), 1) if end_shifts else 0.0,
        "fallback_reasons": dict(reasons),
    })
    return list(segments), stats

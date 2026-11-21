"""M5 导出层：SRT / JSON / CSV / 纯文本 / 时间轴 JSON。

所有导出都从同一份 Utterance 列表生成，保证不同格式的内容一致。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import fmt_srt_time, write_json
from .teaching import Utterance


def _split_cues(utt: Utterance, max_chars: int) -> list[tuple[float, float, str]]:
    """拆分显示字幕，优先用词元时间戳、标点和停顿。"""
    text = utt.text.strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return [(utt.start, utt.end, text)]

    words = utt.words
    if words and "".join(w["text"] for w in words) == text:
        timed = []
        first = 0
        start = utt.start
        while first < len(words):
            size = 0
            stop = first
            candidates = []
            while stop < len(words):
                word = words[stop]
                if stop > first and size + len(word["text"]) > max_chars:
                    break
                size += len(word["text"])
                stop += 1
                if stop == len(words) or size < max_chars * 0.6:
                    continue
                next_word = words[stop]
                if next_word["text"][:1] in "，。！？；、,.!?;":
                    continue
                gap = float(next_word["start"]) - float(word["end"])
                if word["text"][-1:] in "，。！？；、,.!?;" or gap >= 0.18:
                    candidates.append((gap, stop))
            if stop < len(words) and candidates:
                _, stop = max(candidates)
            # Keep punctuation with its preceding token, even at the display limit.
            while stop < len(words) and words[stop]["text"][:1] in "，。！？；、,.!?;":
                stop += 1
            last_end = float(words[stop - 1]["end"])
            end = utt.end if stop == len(words) else min(last_end, utt.end)
            if end <= start:
                break
            timed.append((start, end, "".join(w["text"] for w in words[first:stop])))
            first = stop
            if first < len(words):
                start = max(end, float(words[first]["start"]))
        if first == len(words):
            return timed

    pieces: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in "，。！？；、,.!?;" and len(buf) >= max_chars * 0.6:
            pieces.append(buf)
            buf = ""
        elif len(buf) >= max_chars:
            pieces.append(buf)
            buf = ""
    if buf:
        pieces.append(buf)

    total_chars = sum(len(p) for p in pieces) or 1
    out: list[tuple[float, float, str]] = []
    cursor = utt.start
    span = max(0.2, utt.end - utt.start)
    for piece in pieces:
        seg_dur = span * len(piece) / total_chars
        out.append((cursor, min(utt.end, cursor + seg_dur), piece))
        cursor += seg_dur
    return out


def write_srt(path: str | Path, utterances: list[Utterance], max_chars: int = 32) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    idx = 1
    for utt in sorted(utterances, key=lambda u: u.start):
        for start, end, text in _split_cues(utt, max_chars):
            if not text:
                continue
            lines.append(str(idx))
            lines.append(f"{fmt_srt_time(start)} --> {fmt_srt_time(end)}")
            lines.append(f"[{utt.display_speaker}] {text}")
            lines.append("")
            idx += 1
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_plain_text(path: str | Path, utterances: list[Utterance], with_time: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for utt in sorted(utterances, key=lambda u: u.start):
        stamp = f"[{fmt_srt_time(utt.start)}] " if with_time else ""
        lines.append(f"{stamp}{utt.speaker}: {utt.text}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_transcript_json(
    path: str | Path,
    utterances: list[Utterance],
    meta: dict | None = None,
) -> Path:
    payload = {
        "meta": meta or {},
        "utterances": [u.to_dict() for u in sorted(utterances, key=lambda x: x.start)],
    }
    return write_json(path, payload)


def write_csv(path: str | Path, utterances: list[Utterance]) -> Path:
    """逐句 CSV，便于在 Excel/SPSS 中做二次统计。

    语义校正列（decision_source / needs_review / semantic_action / original）
    只在真正跑过校正时出现，关闭时表头与旧版逐字一致。
    """
    import csv

    semantic_cols = any(u.decision_source or u.original for u in utterances)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        header = ["index", "start_s", "end_s", "duration_s", "speaker", "n_chars",
                  "confidence", "is_question", "attribution_confidence",
                  "overlap_unresolved", "timestamp_source", "text"]
        if semantic_cols:
            header += ["decision_source", "needs_review", "semantic_action", "original"]
        writer.writerow(header)
        for u in sorted(utterances, key=lambda x: x.start):
            row = [
                u.index,
                f"{u.start:.3f}",
                f"{u.end:.3f}",
                f"{u.duration:.3f}",
                u.display_speaker,
                u.n_chars,
                f"{u.confidence:.4f}",
                int(u.is_question),
                "" if u.attribution_confidence is None else f"{u.attribution_confidence:.4f}",
                int(u.overlap_unresolved),
                u.timestamp_source or "asr_timestamp",
                u.text,
            ]
            if semantic_cols:
                row += [
                    u.decision_source or "acoustic",
                    int(bool(u.needs_review)),
                    u.semantic_action,
                    u.original,
                ]
            writer.writerow(row)
    return path


def write_speaker_csv(path: str | Path, metrics: dict) -> Path:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = metrics.get("per_speaker", {})
    fields = [
        "duration_s", "ratio_of_speech", "ratio_of_total", "n_turns", "n_utterances",
        "n_chars", "speaking_rate_cpm", "n_questions", "questions_per_min",
        "mean_utterance_s", "longest_monologue_s", "mean_confidence",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker"] + fields)
        for spk, stats in rows.items():
            writer.writerow([spk] + [stats.get(k, "") for k in fields])
    return path


def export_all(
    out_dir: str | Path,
    utterances: list[Utterance],
    metrics: dict,
    meta: dict,
    timeline: dict | None = None,
    max_chars: int = 32,
    variant: str = "",
) -> dict:
    """一次性导出全部产物，返回路径字典。

    ``variant`` 用于保留同一运行的多个文本版本，例如
    ``variant="optimized"`` 会生成 ``transcript_optimized.*``，不会覆盖
    默认的原始转写产物。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{variant}" if variant else ""
    paths = {
        "srt": str(write_srt(out_dir / f"transcript{suffix}.srt", utterances, max_chars)),
        "json": str(write_transcript_json(out_dir / f"transcript{suffix}.json", utterances, meta)),
        "csv": str(write_csv(out_dir / f"utterances{suffix}.csv", utterances)),
        "txt": str(write_plain_text(out_dir / f"transcript{suffix}.txt", utterances)),
        "speaker_csv": str(write_speaker_csv(out_dir / f"speakers{suffix}.csv", metrics)),
        "metrics": str(write_json(out_dir / f"metrics{suffix}.json", {**metrics, "meta": meta})),
    }
    if timeline is not None:
        paths["timeline"] = str(write_json(out_dir / f"timeline{suffix}.json", timeline))
    return paths

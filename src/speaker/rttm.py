"""说话人时间轴：Turn 数据结构与 RTTM 读写。

RTTM 是 diarization 评测的事实标准格式，本模块同时用于：
    - 输出本系统的说话人时间轴（hyp）；
    - 读取人工标注真值（ref），供 src/evaluate 计算 DER。

此外提供"文本写入 RTTM"的旁路格式扩展（转录 RTTM，附加转写文本列），
便于把带说话人的转写整体交付。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPS = 1e-9


@dataclass
class Turn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_rttm(self, file_id: str, is_text: bool = False, text: str = "") -> str:
        fields = [
            "SPEAKER", file_id, "1", f"{self.start:.3f}", f"{self.duration:.3f}",
            "<NA>", "<NA>", self.speaker, "<NA>", "<NA>",
        ]
        line = " ".join(fields)
        return f"{line} {text}" if is_text else line


def units_to_turns(
    units,
    labels: np.ndarray,
    *,
    max_gap_s: float = 0.35,
    min_turn_s: float = 0.15,
    include_unknown: bool = False,
) -> list[Turn]:
    """把带说话人标签的分块单元合并成连续回合。

    相邻单元同标签且间隔不超过 max_gap_s 时合并；短于 min_turn_s 的回合丢弃
    （通常是被切碎的语气词，保留会抬高虚警）。
    """
    turns: list[Turn] = []
    cur: Turn | None = None
    for unit, label in zip(units, labels):
        label = int(label)
        if label < 0 and not include_unknown:
            if cur is not None:
                turns.append(cur)
                cur = None
            continue
        name = f"spk{label + 1}" if label >= 0 else "unknown"
        if cur is not None and cur.speaker == name and unit.start - cur.end <= max_gap_s:
            cur.end = max(cur.end, unit.end)
        else:
            if cur is not None:
                turns.append(cur)
            cur = Turn(start=unit.start, end=unit.end, speaker=name)
    if cur is not None:
        turns.append(cur)
    return [t for t in turns if t.duration >= min_turn_s]


def write_rttm(
    path: str | Path,
    turns: list[Turn],
    file_id: str = "audio",
    texts: dict[int, str] | None = None,
) -> Path:
    """写 RTTM；texts 给定时输出带文本扩展列（第 11 列）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, turn in enumerate(sorted(turns, key=lambda t: t.start)):
            text = (texts or {}).get(i, "")
            f.write(turn.to_rttm(file_id, is_text=bool(texts), text=text.replace("\n", " ")) + "\n")
    return path


def read_rttm(path: str | Path) -> list[Turn]:
    """读 RTTM，忽略注释行与非 SPEAKER 行。"""
    turns: list[Turn] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";;"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0].upper() != "SPEAKER":
                continue
            start = float(parts[3])
            dur = float(parts[4])
            speaker = parts[7]
            if dur <= 0:
                continue
            turns.append(Turn(start=start, end=start + dur, speaker=speaker))
    return sorted(turns, key=lambda t: t.start)


def turns_to_records(turns: list[Turn], texts: list[str] | None = None) -> list[dict]:
    out = []
    for i, turn in enumerate(turns):
        rec = {
            "index": i,
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "duration": round(turn.duration, 3),
            "speaker": turn.speaker,
        }
        if texts is not None and i < len(texts):
            rec["text"] = texts[i]
        out.append(rec)
    return out


def speaker_summary(turns: list[Turn], total_s: float) -> dict:
    """按说话人汇总时长与占比。"""
    totals: dict[str, float] = {}
    for turn in turns:
        totals[turn.speaker] = totals.get(turn.speaker, 0.0) + turn.duration
    total_speech = sum(totals.values()) + EPS
    return {
        "per_speaker": {
            spk: {
                "duration_s": round(dur, 3),
                "ratio_of_speech": round(dur / total_speech, 4),
                "ratio_of_total": round(dur / max(total_s, EPS), 4),
                "n_turns": sum(1 for t in turns if t.speaker == spk),
            }
            for spk, dur in sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
        },
        "total_speech_s": round(total_speech, 3),
        "total_s": round(total_s, 3),
    }

"""M2 分块层（改进点 A）：受说话人切换点约束的自适应分块，及固定窗基线。

固定时长滑窗会在说话人切换频繁的课堂录音中把句子切断，造成识别截断错误
与说话人归属错乱。本模块以 VAD 语音区间为基本单元：

1. 长区间沿内部能量局部极小点再切为 2–10 s 的子单元（保证切点落在低能量处）；
2. 贪心合并子单元，单块时长约束在 [min_chunk_s, max_chunk_s]；
3. 在满足时长下界后，优先在说话人切换点或长停顿处结束当前块。

因此每个块边界都落在静音或换人处，不会落在词中间。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..preprocess.audio import frame_energy_db
from .vad import SpeechRegion

EPS = 1e-12


@dataclass
class Unit:
    """分块的最小单元（VAD 区间，或长区间的低能量切分子段）。"""

    index: int
    start: float
    end: float
    mean_energy_db: float = 0.0
    region_id: int = 0
    speaker: int = -1

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "mean_energy_db": round(self.mean_energy_db, 2),
            "region_id": self.region_id,
            "speaker": self.speaker,
        }


@dataclass
class Chunk:
    """送入识别层的一个音频块。"""

    index: int
    start: float
    end: float
    unit_indices: list[int] = field(default_factory=list)
    reason: str = "start"        # start | switch | long_pause | max_len | window
    speakers: list[int] = field(default_factory=list)
    lead_s: float = 0.0          # 左上下文：切点落在语音内部时向前多取的秒数

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def audio_start(self) -> float:
        """送入识别层的音频起点（含左上下文）。时间轴仍以 ``start`` 为准。"""
        return max(0.0, self.start - self.lead_s)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "reason": self.reason,
            "units": list(self.unit_indices),
            "speakers": sorted(set(self.speakers)),
            "lead_s": round(self.lead_s, 3),
        }


# --------------------------------------------------------------------------- #
# 单元构建
# --------------------------------------------------------------------------- #
def _split_long_region(
    audio: np.ndarray,
    sample_rate: int,
    region: SpeechRegion,
    max_subunit_s: float,
    min_subunit_s: float = 2.0,
    search_pad_s: float = 2.0,
    hop_ms: float = 10.0,
    frame_ms: float = 25.0,
) -> list[tuple[float, float, float]]:
    """把一个长语音区间沿能量局部极小点切为若干子段。

    Returns:
        [(start, end, mean_energy_db), ...]
    """
    if region.duration <= max_subunit_s:
        return [(region.start, region.end, region.mean_energy_db)]

    hop_len = max(1, int(sample_rate * hop_ms / 1000))
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    lo = int(region.start * sample_rate)
    hi = int(region.end * sample_rate)
    seg = audio[lo:hi]
    energy = frame_energy_db(seg, frame_len, hop_len)
    hop_s = hop_len / float(sample_rate)

    pieces: list[tuple[float, float, float]] = []
    cursor = 0.0
    total = region.duration
    while total - cursor > max_subunit_s:
        target = cursor + max_subunit_s
        left = max(cursor + min_subunit_s, target - search_pad_s)
        right = min(total - min_subunit_s, target + search_pad_s)
        if right <= left:
            cut = target
        else:
            lo_f = int(left / hop_s)
            hi_f = min(energy.size, int(right / hop_s) + 1)
            if hi_f - lo_f < 2:
                cut = target
            else:
                local = energy[lo_f:hi_f]
                cut = (lo_f + int(np.argmin(local))) * hop_s
        cut = float(np.clip(cut, cursor + min_subunit_s, total - min_subunit_s))
        if cut <= cursor + 1e-6:
            break
        e_lo_f = int(cursor / hop_s)
        e_hi_f = max(e_lo_f + 1, int(cut / hop_s))
        pieces.append(
            (
                region.start + cursor,
                region.start + cut,
                float(np.mean(energy[e_lo_f:e_hi_f])),
            )
        )
        cursor = cut

    if total - cursor > 1e-3:
        e_lo_f = int(cursor / hop_s)
        pieces.append(
            (region.start + cursor, region.end, float(np.mean(energy[e_lo_f:]))
             if e_lo_f < energy.size else region.mean_energy_db)
        )
    return pieces


def build_units(
    audio: np.ndarray,
    sample_rate: int,
    regions: list[SpeechRegion],
    max_subunit_s: float = 10.0,
) -> list[Unit]:
    """VAD 区间 -> 最小分块单元。"""
    units: list[Unit] = []
    for region_idx, region in enumerate(regions):
        pieces = _split_long_region(audio, sample_rate, region, max_subunit_s)
        for start, end, mean_e in pieces:
            if end - start <= 1e-3:
                continue
            units.append(
                Unit(
                    index=len(units),
                    start=float(start),
                    end=float(end),
                    mean_energy_db=float(mean_e),
                    region_id=region_idx,
                )
            )
    return units


# --------------------------------------------------------------------------- #
# 自适应分块（改进点 A）
# --------------------------------------------------------------------------- #
def adaptive_chunks(
    units: list[Unit],
    *,
    min_chunk_s: float = 15.0,
    max_chunk_s: float = 40.0,
    min_boundary_silence_s: float = 0.15,
    long_pause_s: float = 1.0,
    overlap_s: float = 0.0,
    regions: list[SpeechRegion] | None = None,
) -> list[Chunk]:
    """贪心合并单元，产生受时长与说话人切换约束的块。

    决策顺序：
        1. 下一单元塞不进 max_chunk_s -> 在当前块结束（max_len）；
        2. 当前块已达 min_chunk_s 且相邻单元说话人不同、间隔不小于
           min_boundary_silence_s -> 在换人处结束（switch，优先级最高）；
        3. 当前块已达 mid 目标且出现 >= long_pause_s 的停顿 -> 结束（long_pause）；
        4. 否则并入。
    """
    if not units:
        return []

    mid_target = 0.5 * (min_chunk_s + max_chunk_s)
    chunks: list[Chunk] = []
    current: list[Unit] = [units[0]]

    def close(reason: str) -> None:
        nonlocal current
        chunks.append(
            Chunk(
                index=len(chunks),
                start=current[0].start,
                end=current[-1].end,
                unit_indices=[u.index for u in current],
                reason=reason,
                speakers=[u.speaker for u in current],
            )
        )
        current = []

    for unit in units[1:]:
        head = current[0]
        cur_dur = current[-1].end - head.start
        gap = unit.start - current[-1].end

        if unit.duration > 1e-6 and cur_dur + unit.duration > max_chunk_s and cur_dur > 0:
            close("max_len")
        else:
            prev_speaker = current[-1].speaker
            switched = (
                unit.speaker >= 0
                and prev_speaker >= 0
                and unit.speaker != prev_speaker
                and gap >= min_boundary_silence_s
            )
            if cur_dur >= min_chunk_s and switched:
                close("switch")
            elif cur_dur >= mid_target and gap >= long_pause_s:
                close("long_pause")
        current.append(unit)

    if current:
        close("end")

    # 块内可能出现尾块短于下界（总时长不足或单元过大），保持原样但标注原因
    for chunk in chunks:
        if chunk.duration < min_chunk_s and chunk.reason != "max_len":
            chunk.reason = f"short_{chunk.reason}"
    if overlap_s > 0 and regions:
        apply_boundary_overlap(chunks, regions, overlap_s)
    return chunks


# --------------------------------------------------------------------------- #
# 接缝左上下文
# --------------------------------------------------------------------------- #
def apply_boundary_overlap(
    chunks: list[Chunk],
    regions: list[SpeechRegion],
    overlap_s: float,
) -> list[Chunk]:
    """给切点落在语音内部的块补一点左上下文。

    长段连续讲授时很多切点找不到静音，硬切会落在词中间。向前多取
    ``overlap_s`` 秒让后一块完整听到被切断的词，接缝处再由
    ``src.asr.seam.stitch_seam`` 做文本去重。切点本就落在静音里的块不需要
    左上下文，保持零开销。
    """
    if overlap_s <= 0 or not chunks:
        return chunks

    def inside_speech(t: float) -> bool:
        return any(r.start + 0.02 < t < r.end - 0.02 for r in regions)

    for i, chunk in enumerate(chunks):
        if i == 0 or chunk.start <= 1e-6:
            continue
        if not inside_speech(chunk.start):
            continue
        prev = chunks[i - 1]
        # 左上下文不得越过前一块的起点，也避免把整段前块吞进来
        room = chunk.start - prev.start
        chunk.lead_s = round(min(overlap_s, max(0.0, room)), 3)
    return chunks


# --------------------------------------------------------------------------- #
# 固定窗基线
# --------------------------------------------------------------------------- #
def fixed_window_chunks(
    total_s: float,
    window_s: float = 30.0,
    hop_s: float | None = None,
) -> list[Chunk]:
    """固定时长滑窗基线；hop == window 时为不重叠切分。"""
    hop_s = window_s if hop_s is None or hop_s <= 0 else hop_s
    chunks: list[Chunk] = []
    start = 0.0
    while start < total_s - 1e-3:
        end = min(total_s, start + window_s)
        if end - start < 1e-3:
            break
        chunks.append(
            Chunk(index=len(chunks), start=start, end=end, unit_indices=[], reason="window")
        )
        start += hop_s
    return chunks


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def make_chunks(
    audio: np.ndarray,
    sample_rate: int,
    units: list[Unit],
    cfg,
    regions: list[SpeechRegion] | None = None,
) -> list[Chunk]:
    """按配置产出分块。"""
    strategy = cfg.get_path("chunking.strategy", "adaptive")
    if strategy == "fixed":
        total = len(audio) / float(sample_rate)
        return fixed_window_chunks(
            total,
            window_s=float(cfg.get_path("chunking.fixed_window_s", 30.0)),
            hop_s=float(cfg.get_path("chunking.fixed_hop_s", 30.0)),
        )
    return adaptive_chunks(
        units,
        min_chunk_s=float(cfg.get_path("chunking.min_chunk_s", 15.0)),
        max_chunk_s=float(cfg.get_path("chunking.max_chunk_s", 40.0)),
        min_boundary_silence_s=float(cfg.get_path("chunking.min_boundary_silence_s", 0.15)),
        long_pause_s=float(cfg.get_path("chunking.long_pause_s", 1.0)),
        overlap_s=float(cfg.get_path("chunking.boundary_overlap_s", 0.0)),
        regions=regions,
    )


def chunk_quality(chunks: list[Chunk], regions: list[SpeechRegion]) -> dict:
    """统计分块边界的质量：落在语音内部的边界视为“切断”风险。"""
    if not chunks:
        return {"n_chunks": 0, "boundaries": 0, "inside_speech": 0, "inside_speech_ratio": 0.0}
    boundaries = [c.start for c in chunks[1:]] + [c.end for c in chunks[:-1]]
    inside = 0
    for t in boundaries:
        for region in regions:
            if region.start + 0.02 < t < region.end - 0.02:
                inside += 1
                break
    total = max(1, len(boundaries))
    return {
        "n_chunks": len(chunks),
        "boundaries": len(boundaries),
        "inside_speech": inside,
        "inside_speech_ratio": round(inside / total, 4),
        "mean_duration_s": round(float(np.mean([c.duration for c in chunks])), 3),
    }

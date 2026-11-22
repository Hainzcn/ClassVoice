"""重叠语音检测（NEXT.md 第三项改进）。

四个后端：

    disabled  关闭（默认）。此时所有重叠指标输出 null + 原因，而不是 0；
    heuristic 双基频 + 谱平坦度证据，无需任何权重；
    nemotron  Nemotron-3-Diarization 的 10 ms 帧级分人，**先分人再判重叠**
              （需要 turns 做通道映射；本课实测 0.007%，24 秒一遍）；
    pyannote  pyannote.audio overlapped-speech-detection 适配器
              （需 pip install pyannote.audio 与模型权重，缺失即报错）。

为什么默认关闭：重叠检测的精度高度依赖模型，而"错误的 overlap 掩码"会把
正常语音从 DER 分母里挪走，读数会变好看但结论是错的。因此默认不启用，
E8 的三组对照（关 / 开 / 开+多说话人归属）才是它的验收方式。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..preprocess.audio import frame_signal
from ..segment.vad import SpeechRegion, merge_regions
from .rttm import Turn

EPS = 1e-9


@dataclass
class OverlapRegion:
    """一段重叠语音：同一时刻有两个及以上说话人。"""

    start: float
    end: float
    confidence: float = 1.0
    speakers: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "confidence": round(self.confidence, 4),
            "speakers": list(self.speakers),
        }


def merge_overlap_regions(regions: Sequence[OverlapRegion], min_gap_s: float = 0.2,
                          min_duration_s: float = 0.2) -> list[OverlapRegion]:
    """合并相邻重叠区、丢掉过短碎片。"""
    if not regions:
        return []
    ordered = sorted(regions, key=lambda r: r.start)
    merged: list[OverlapRegion] = [OverlapRegion(ordered[0].start, ordered[0].end,
                                                 ordered[0].confidence, list(ordered[0].speakers))]
    for region in ordered[1:]:
        last = merged[-1]
        if region.start - last.end <= min_gap_s:
            last.end = max(last.end, region.end)
            last.confidence = max(last.confidence, region.confidence)
            last.speakers = sorted(set(last.speakers) | set(region.speakers))
        else:
            merged.append(OverlapRegion(region.start, region.end,
                                        region.confidence, list(region.speakers)))
    return [r for r in merged if r.duration >= min_duration_s]


# --------------------------------------------------------------------------- #
# 关闭
# --------------------------------------------------------------------------- #
class DisabledOverlapDetector:
    name = "disabled"

    def __init__(self) -> None:
        from ..backends.base import BackendSpec

        self.spec = BackendSpec(
            kind="overlap", name="disabled", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=False, license="N/A",
            model="none", notes="未启用重叠检测：重叠指标 unavailable，不假装为 0",
        )

    def detect(self, audio, sample_rate: int, *, regions=None, turns=None) -> list[OverlapRegion]:
        return []


# --------------------------------------------------------------------------- #
# 免模型启发式
# --------------------------------------------------------------------------- #
class HeuristicOverlapDetector:
    """帧级"两个不谐和基频"证据 + 声纹回合交叠证据。

    判据（每 20 ms 帧，40 ms 窗）：

        1. 帧能量高于局部噪声底（否则是静音里的伪峰）；
        2. 归一化自相关有两个峰 r1、r2 >= min_peak，且两者的延迟比
           不是 1/2、1/3、2、3 这类谐波关系（谐波是同一个人的泛音）；
        3. 谱平坦度低于 flatness_max（清音/噪声不算重叠）；
        4. 连续满足 >= min_duration_s 才输出一段重叠。
    """

    name = "heuristic"

    def __init__(self, *, hop_ms: float = 20.0, win_ms: float = 40.0,
                 min_peak: float = 0.30, flatness_max: float = 0.35,
                 min_duration_s: float = 0.25, merge_gap_s: float = 0.2,
                 f0_min_hz: float = 70.0, f0_max_hz: float = 400.0) -> None:
        from ..backends.base import BackendSpec

        self.hop_ms = hop_ms
        self.win_ms = win_ms
        self.min_peak = min_peak
        self.flatness_max = flatness_max
        self.min_duration_s = min_duration_s
        self.merge_gap_s = merge_gap_s
        self.f0_min_hz = f0_min_hz
        self.f0_max_hz = f0_max_hz
        self.spec = BackendSpec(
            kind="overlap", name="heuristic", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=True, license="MIT（本项目自实现）",
            model="dual-peak-autocorrelation",
            notes="零权重启发式，召回偏低；适合作为「有没有重叠」的下界证据",
        )

    def detect(self, audio, sample_rate: int, *, regions=None,
               turns: Sequence[Turn] | None = None) -> list[OverlapRegion]:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return []
        win = max(64, int(sample_rate * self.win_ms / 1000))
        hop = max(1, int(sample_rate * self.hop_ms / 1000))
        frames = frame_signal(audio, win, hop)
        if frames.shape[0] == 0:
            return []
        hop_s = hop / float(sample_rate)

        # 只在前景语音帧上判断，静音里的自相关峰不可信
        energy = 10 * np.log10(np.mean(frames ** 2, axis=1) + EPS)
        floor = float(np.percentile(energy, 15.0))
        active = energy > floor + 6.0
        if regions:
            mask = np.zeros(frames.shape[0], dtype=bool)
            for r in regions:
                lo = max(0, int(r.start / hop_s))
                hi = min(frames.shape[0], int(np.ceil(r.end / hop_s)))
                mask[lo:hi] = True
            active &= mask
        if not active.any():
            return []

        spectrum = np.abs(np.fft.rfft(frames * np.hanning(win), n=512, axis=1))
        power = spectrum ** 2
        flatness = np.exp(np.mean(np.log(power + EPS), axis=1)) / (np.mean(power, axis=1) + EPS)

        lag_min = max(2, int(sample_rate / self.f0_max_hz))
        lag_max = min(win - 2, int(sample_rate / self.f0_min_hz))

        flagged = np.zeros(frames.shape[0], dtype=bool)
        confs = np.zeros(frames.shape[0], dtype=np.float32)
        idx = np.flatnonzero(active)
        for i in idx:
            frame = frames[i] - float(np.mean(frames[i]))
            denom = float(np.dot(frame, frame))
            if denom <= EPS:
                continue
            ac = np.correlate(frame, frame, mode="full")[win - 1:]
            ac = ac / (denom + EPS)
            seg = ac[lag_min:lag_max + 1]
            if seg.size < 4:
                continue
            # 找两个不谐和的显著峰
            peaks: list[tuple[float, int]] = []
            for k in range(1, seg.size - 1):
                if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1] and seg[k] >= self.min_peak:
                    peaks.append((float(seg[k]), k + lag_min))
            if len(peaks) < 2:
                continue
            peaks.sort(reverse=True)
            (r1, l1), (r2, l2) = peaks[0], peaks[1]
            ratio = max(l1, l2) / max(1, min(l1, l2))
            if any(abs(ratio - h) < 0.12 for h in (2.0, 3.0)) or ratio < 1.25:
                continue
            if float(flatness[i]) > self.flatness_max:
                continue
            flagged[i] = True
            confs[i] = float(min(1.0, 0.5 * (r1 + r2)))

        regions_out: list[OverlapRegion] = []
        start: int | None = None
        for i, flag in enumerate(flagged):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                conf = float(np.mean(confs[start:i])) if i > start else 0.3
                regions_out.append(OverlapRegion(start * hop_s, i * hop_s, conf))
                start = None
        if start is not None:
            regions_out.append(OverlapRegion(start * hop_s,
                                             min(len(audio) / sample_rate, len(flagged) * hop_s),
                                             float(np.mean(confs[start:]))))

        regions_out = merge_overlap_regions(regions_out, self.merge_gap_s, self.min_duration_s)
        if turns:
            regions_out = self._attach_speakers(regions_out, turns)
        return regions_out

    @staticmethod
    def _attach_speakers(regions: list[OverlapRegion],
                         turns: Sequence[Turn]) -> list[OverlapRegion]:
        for region in regions:
            hits = sorted({t.speaker for t in turns
                           if min(region.end, t.end) - max(region.start, t.start) > 0.05})
            region.speakers = hits
        return regions


# --------------------------------------------------------------------------- #
# pyannote 适配
# --------------------------------------------------------------------------- #
class PyannoteOverlapDetector:
    """pyannote.audio 重叠语音检测适配器。"""

    name = "pyannote"

    def __init__(self, model_id: str = "pyannote/overlapped-speech-detection",
                 device: str = "auto",
                 min_duration_s: float = 0.2, merge_gap_s: float = 0.15) -> None:
        from ..backends.base import BackendSpec
        from ..backends.device import resolve_device

        self.model_id = model_id
        self.device = resolve_device(device)
        self.min_duration_s = min_duration_s
        self.merge_gap_s = merge_gap_s
        self._pipeline = None
        self.spec = BackendSpec(
            kind="overlap", name="pyannote", version="pyannote.audio",
            device=self.device, supported_sample_rates=(16000,),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=True, license="MIT 代码；权重许可需在 HuggingFace 上逐模型确认",
            model=model_id,
            notes="overlapped-speech-detection pipeline；需要 HF token 与网络",
        )

    def _ensure(self):
        if self._pipeline is not None:
            return
        try:
            from pyannote.audio import Pipeline
        except ImportError as exc:  # pragma: no cover
            from ..backends.base import BackendUnavailable

            raise BackendUnavailable(
                "overlap", "pyannote", f"需要 pyannote.audio: {exc}",
                "pip install pyannote.audio；并确认 HF_TOKEN 有该模型访问权限",
            ) from exc
        try:
            self._pipeline = Pipeline.from_pretrained(self.model_id)
            if self.device.startswith("cuda"):
                import torch

                self._pipeline.to(torch.device(self.device))
        except Exception as exc:  # pragma: no cover
            from ..backends.base import BackendUnavailable

            raise BackendUnavailable(
                "overlap", "pyannote", f"加载权重失败: {exc}",
                "在 huggingface.co 接受 pyannote/overlapped-speech-detection 条款并设置 HF_TOKEN",
            ) from exc

    def detect(self, audio, sample_rate: int, *, regions=None,
               turns=None) -> list[OverlapRegion]:
        from ..backends.base import CapabilityError

        if sample_rate != 16000:
            raise CapabilityError("pyannote 重叠检测要求 16 kHz")
        self._ensure()
        from ..preprocess.audio import write_wav
        import tempfile, os

        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            write_wav(path, np.asarray(audio, dtype=np.float32), sample_rate)
            annotation = self._pipeline(path)
        finally:
            Path(path).unlink(missing_ok=True)

        out = [
            OverlapRegion(float(seg.start), float(seg.end), 1.0)
            for seg in annotation.itersegments()
        ]
        out = merge_overlap_regions(out, self.merge_gap_s, self.min_duration_s)
        return HeuristicOverlapDetector._attach_speakers(out, turns) if turns else out


class NemotronOverlapDetector:
    """Nemotron-3-Diarization 的 10 ms 帧级分人 + 同时发声检测。

    与 pyannote/heuristic 两个后端的本质差别：它**先分人再判重叠**——两路概率
    同时过阈值才算重叠，因此不会把"一个人音量大"误判成两人。代价是需要 `turns`
    做通道映射（slot 编号跨窗会漂），没有 turns 直接返回空。

    实测（L6，2333 s）：重叠 0.06 s / 占语音 0.007%，模型 24 秒一遍。
    见 `reports/mtd_p3_诊断.md`。
    """

    name = "nemotron"

    def __init__(self, model_dir: str | Path | None = None, device: str = "auto",
                 win_s: float = 300.0, hop_s: float = 290.0, thresh: float = 0.5,
                 min_duration_s: float = 0.1, merge_gap_s: float = 0.2) -> None:
        from ..backends.base import BackendSpec

        self._inner = None
        self._kwargs = dict(
            model_dir=model_dir or Path(__file__).resolve().parents[2]
            / "models" / "hf" / "Nemotron-3-Diarization",
            device=device, win_s=win_s, hop_s=hop_s, thresh=thresh,
            min_duration_s=min_duration_s, merge_gap_s=merge_gap_s,
        )
        self.spec = BackendSpec(
            kind="overlap", name="nemotron", version="transformers>=5.18",
            device=device, supported_sample_rates=(16000,),
            supports_word_timestamps=True, supports_streaming=False,
            supports_batching=True, license="openmdw-1.1（允许商用）",
            model=str(self._kwargs["model_dir"]),
            notes="nvidia/Nemotron-3-Diarization，10 ms 帧、8 人；需要 turns 做通道映射",
        )

    def _ensure(self):
        if self._inner is None:
            from .nemotron import NemotronDiarizer

            self._inner = NemotronDiarizer(**self._kwargs)
        return self._inner

    @property
    def last_frame_stats(self) -> dict | None:
        """最近一次 detect 的帧级统计（未经最小时长过滤）。"""
        return self._inner.last_frame_stats if self._inner is not None else None

    def detect(self, audio, sample_rate: int, *, regions=None,
               turns=None, teacher: str | None = None) -> list[OverlapRegion]:
        return self._ensure().detect(audio, sample_rate, turns=turns, teacher=teacher)


def build_overlap(cfg):
    """按配置构造重叠检测器。"""
    from ..backends.base import BackendUnavailable

    name = str(cfg.get_path("overlap.name", cfg.get_path("overlap.backend", "disabled"))
               or "disabled")
    if name in ("disabled", "none", None, ""):
        return DisabledOverlapDetector()
    if name == "heuristic":
        return HeuristicOverlapDetector(
            hop_ms=float(cfg.get_path("overlap.hop_ms", 20.0)),
            win_ms=float(cfg.get_path("overlap.win_ms", 40.0)),
            min_peak=float(cfg.get_path("overlap.min_peak", 0.30)),
            flatness_max=float(cfg.get_path("overlap.flatness_max", 0.35)),
            min_duration_s=float(cfg.get_path("overlap.min_duration_s", 0.25)),
            merge_gap_s=float(cfg.get_path("overlap.merge_gap_s", 0.2)),
            f0_min_hz=float(cfg.get_path("overlap.f0_min_hz", 70.0)),
            f0_max_hz=float(cfg.get_path("overlap.f0_max_hz", 400.0)),
        )
    if name == "nemotron":
        return NemotronOverlapDetector(
            # 本地权重目录。刻意不用 overlap.model——那个键在 base.yaml 里是
            # pyannote 的 HF id，直接拿来当路径会找错目录。
            model_dir=cfg.get_path("overlap.model_dir", None),
            device=str(cfg.get_path("overlap.device", "auto")),
            win_s=float(cfg.get_path("overlap.win_s", 300.0)),
            hop_s=float(cfg.get_path("overlap.hop_s", 290.0)),
            thresh=float(cfg.get_path("overlap.thresh", 0.5)),
            min_duration_s=float(cfg.get_path("overlap.min_duration_s", 0.1)),
            merge_gap_s=float(cfg.get_path("overlap.merge_gap_s", 0.2)),
        )
    if name == "pyannote":
        return PyannoteOverlapDetector(
            model_id=str(cfg.get_path("overlap.model", "pyannote/overlapped-speech-detection")),
            device=str(cfg.get_path("overlap.device", "auto")),
            min_duration_s=float(cfg.get_path("overlap.min_duration_s", 0.2)),
            merge_gap_s=float(cfg.get_path("overlap.merge_gap_s", 0.15)),
        )
    raise BackendUnavailable(
        "overlap", name, "未注册的重叠检测后端",
        "可选: disabled / heuristic / nemotron / pyannote",
    )


def overlap_mask(regions: Sequence[OverlapRegion], n_frames: int, hop_s: float) -> np.ndarray:
    """重叠区 -> 帧级掩码。"""
    mask = np.zeros(n_frames, dtype=bool)
    for r in regions:
        lo = max(0, int(round(r.start / hop_s)))
        hi = min(n_frames, int(round(r.end / hop_s)))
        if hi > lo:
            mask[lo:hi] = True
    return mask


def exclusive_durations(turns: Sequence[Turn], overlap_regions: Sequence[OverlapRegion],
                        total_s: float, hop_s: float = 0.01) -> dict:
    """按"独占/重叠/无法唯一归属"拆分语音时长（教学指标口径）。"""
    n = max(1, int(round(total_s / hop_s)))
    speech = np.zeros(n, dtype=bool)
    per_speaker: dict[str, np.ndarray] = {}
    for turn in turns:
        lo = max(0, int(round(turn.start / hop_s)))
        hi = min(n, int(round(turn.end / hop_s)))
        if hi <= lo:
            continue
        speech[lo:hi] = True
        arr = per_speaker.setdefault(turn.speaker, np.zeros(n, dtype=bool))
        arr[lo:hi] = True
    ov = overlap_mask(overlap_regions, n, hop_s) & speech
    unknown = per_speaker.pop("unknown", None)
    unattributable = ov | unknown if unknown is not None else ov
    total_speech = float(speech.sum() * hop_s)
    out = {
        "speech_s": round(total_speech, 2),
        "overlap_s": round(float(ov.sum() * hop_s), 2),
        "exclusive_s": round(float((speech & ~unattributable).sum() * hop_s), 2),
        "per_speaker_exclusive_s": {
            spk: round(float((arr & ~unattributable).sum() * hop_s), 2)
            for spk, arr in sorted(per_speaker.items())
        },
        "unattributable_s": round(float(unattributable.sum() * hop_s), 2),
    }
    out["overlap_ratio_of_speech"] = round(out["overlap_s"] / max(EPS, total_speech), 4)
    return out

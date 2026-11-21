"""强制对齐后端实现。

三个后端：

    asr_timestamp  直接采用识别器时间戳（基线，见 base.py）
    acoustic       不需要任何权重的音频接地对齐：语音活动累积分配 +
                   局部能量谷吸附 + 相对 ASR 时间戳限幅（默认后端）
    ctc_wav2vec2   真正的 CTC 强制对齐（torchaudio ``forced_align``），
                   需要自备中文 CTC 权重与字表；缺失时抛 BackendUnavailable

为什么默认用 acoustic 而不是硬上 wav2vec2：中文课堂里可用的字符级 CTC 权重
体积大、许可证各异，而且 Paraformer 的逐字时间戳已经把全局坐标锚住了，
剩下要修的是 ±200 ms 级的局部边界——这部分用帧级语音活动就能做得很好，
且零额外显存。CTC 后端保留为可替换接口，配置齐全即自动升级。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..asr.postprocess import SILENT_CHARS
from ..preprocess.audio import frame_energy_db
from .base import ASRTimestampAligner, chars_from_words, chars_uniform, group_words
from .types import AlignmentResult, CharSpan


# --------------------------------------------------------------------------- #
# 无模型：语音活动 + 能量谷吸附
# --------------------------------------------------------------------------- #
class AcousticAligner:
    """音频接地的轻量对齐器（不需要权重）。

    流程：

        1. 帧级能量 -> 软语音活动权重 w(f)（sigmoid，噪声底取低分位）；
        2. 初始位置：优先用 ASR 逐字时间戳，缺失时按 w 的累积分布分配；
        3. 每个内部边界在 ±search_ms 内吸附到 w 的局部极小点（换气/停顿）；
        4. 相对 ASR 时间戳做 ±max_shift_s 限幅，保证不脱离全局坐标；
        5. 句首/句尾吸附到首个/末个活动帧（修掉"整块时长被摊给一句话"）；
        6. 逐字置信度 = 边界处的低活动程度 + 字内活动覆盖率。
    """

    name = "acoustic"

    def __init__(
        self,
        *,
        frame_ms: float = 25.0,
        hop_ms: float = 10.0,
        max_shift_s: float = 0.8,
        search_ms: float = 120.0,
        edge_search_s: float = 0.35,
        activity_threshold_db: float = 5.0,
        max_word_chars: int = 4,
    ) -> None:
        self.frame_ms = frame_ms
        self.hop_ms = hop_ms
        self.max_shift_s = max_shift_s
        self.search_ms = search_ms
        self.edge_search_s = edge_search_s
        self.activity_threshold_db = activity_threshold_db
        self.max_word_chars = max_word_chars
        self._fallback = ASRTimestampAligner(max_word_chars=max_word_chars)

    # -- 主入口 ----------------------------------------------------------- #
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
        if audio is None or not text:
            return self._fallback.align(
                None, text, language, initial_timestamps, interval=interval,
                sample_rate=sample_rate, fallback_reason=fallback_reason or "缺少音频或文本",
            )

        t_lo, t_hi = interval if interval else (0.0, len(audio) / float(sample_rate))
        lo = max(0, int(round(t_lo * sample_rate)))
        hi = min(len(audio), int(round(t_hi * sample_rate)))
        if hi - lo < int(0.08 * sample_rate):
            return self._fallback.align(
                None, text, language, initial_timestamps, interval=interval,
                sample_rate=sample_rate, fallback_reason="音频片段过短（<80 ms）",
            )

        seg = np.asarray(audio[lo:hi], dtype=np.float32)
        hop_s = self.hop_ms / 1000.0
        frame_len = max(1, int(sample_rate * self.frame_ms / 1000))
        hop_len = max(1, int(sample_rate * hop_s))
        energy = frame_energy_db(seg, frame_len, hop_len)
        n_frames = energy.size
        if n_frames < 4:
            return self._fallback.align(
                None, text, language, initial_timestamps, interval=interval,
                sample_rate=sample_rate, fallback_reason="帧数不足",
            )

        weight = self._activity(energy)

        chars = chars_from_words(initial_timestamps or []) if initial_timestamps else []
        if "".join(c.char for c in chars) != text:
            # 时间戳与文本长度不一致（丢了字/带标点）时退回按活动分配
            chars = []
        asr_bounds = None
        if chars:
            asr_bounds = [max(0.0, c.start - t_lo) for c in chars] + [
                max(0.0, chars[-1].end - t_lo)
            ]

        bounds = self._initial_bounds(chars, text, weight, hop_s,
                                      duration=(hi - lo) / sample_rate,
                                      asr_bounds=asr_bounds)
        bounds = self._snap_bounds(bounds, weight, hop_s, n_frames, asr_bounds)
        start_t, end_t = self._snap_edges(bounds, weight, hop_s, n_frames)

        spans = self._spans(text, bounds, weight, hop_s, t_lo, chars)
        voiced = [s for s in spans if not s.silent]
        confidence = float(np.mean([s.confidence for s in voiced])) if voiced else 0.0

        return AlignmentResult(
            characters=spans,
            words=group_words(spans, max_word_chars=self.max_word_chars),
            start=round(t_lo + start_t, 3),
            end=round(t_lo + end_t, 3),
            confidence=round(confidence, 4),
            source="acoustic_activity",
            fallback_reason=fallback_reason,
            backend=self.name,
            n_chars=len(spans),
            meta={
                "n_frames": int(n_frames),
                "snapped_edges": self._edge_shift,
                "mean_boundary_shift_s": round(self._mean_shift, 3),
            },
        )

    # -- 内部工具 --------------------------------------------------------- #
    def _activity(self, energy: np.ndarray) -> np.ndarray:
        """软语音活动权重 ∈ (0,1)，门限随噪声底浮动。"""
        floor = float(np.percentile(energy, 15.0))
        z = (energy - (floor + self.activity_threshold_db)) / 2.5
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def _initial_bounds(self, chars: list[CharSpan], text: str, weight: np.ndarray,
                        hop_s: float, *, duration: float,
                        asr_bounds: list[float] | None) -> np.ndarray:
        """给出 len(voiced)+1 个边界（秒，片段内相对时间）。"""
        voiced_chars = [c for c in text if c not in SILENT_CHARS]
        n = len(voiced_chars)
        if n == 0:
            return np.array([0.0, duration])

        if asr_bounds is not None:
            # 用 ASR 时间戳作为初值：按发声字取样，标点跳过
            idx = [i for i, ch in enumerate(text) if ch not in SILENT_CHARS]
            bounds = np.array([asr_bounds[i] for i in idx] + [asr_bounds[-1]], dtype=np.float64)
        else:
            cum = np.cumsum(weight)
            total = float(cum[-1]) if cum.size else 0.0
            if total <= 0:
                return np.linspace(0.0, duration, n + 1)
            targets = np.linspace(0.0, total, n + 1)
            bounds = np.interp(targets, cum, (np.arange(len(cum)) + 1) * hop_s)

        bounds = np.clip(bounds, 0.0, duration)
        # 强制单调、每字至少 40 ms
        min_dur = 0.04
        bounds[0] = 0.0
        for i in range(1, len(bounds)):
            bounds[i] = max(bounds[i], bounds[i - 1] + min_dur)
        bounds[-1] = max(bounds[-1], min(duration, bounds[-2] + min_dur))
        return bounds

    def _snap_bounds(self, bounds: np.ndarray, weight: np.ndarray, hop_s: float,
                     n_frames: int, asr_bounds: list[float] | None) -> np.ndarray:
        """把内部边界吸附到局部活动极小点，并相对 ASR 时间戳限幅。"""
        search = int(round(self.search_ms / 1000.0 / hop_s))
        shifts: list[float] = []
        out = bounds.copy()
        for i in range(1, len(bounds) - 1):
            center = int(round(bounds[i] / hop_s))
            lo = max(1, center - search)
            hi = min(n_frames - 2, center + search)
            if hi <= lo:
                continue
            window = weight[lo:hi + 1]
            local = int(np.argmin(window)) + lo
            candidate = local * hop_s
            if asr_bounds is not None and i < len(asr_bounds) - 1:
                ref = asr_bounds[i]
                candidate = float(np.clip(candidate, ref - self.max_shift_s, ref + self.max_shift_s))
            # 保持与前一个边界的单调性
            candidate = max(candidate, out[i - 1] + 0.04)
            candidate = min(candidate, bounds[-1] - 0.04 * (len(bounds) - 1 - i))
            shifts.append(abs(candidate - bounds[i]))
            out[i] = candidate
        self._mean_shift = float(np.mean(shifts)) if shifts else 0.0
        return out

    _mean_shift: float = 0.0

    def _snap_edges(self, bounds: np.ndarray, weight: np.ndarray, hop_s: float,
                    n_frames: int) -> tuple[float, float]:
        """句首/句尾吸附到活动区间，修掉"整块时长摊给一句话"。"""
        span = int(round(self.edge_search_s / hop_s))
        active = weight > 0.5
        if not active.any():
            self._edge_shift = 0
            return 0.0, float(n_frames * hop_s)

        idx = np.flatnonzero(active)
        start = idx[0] * hop_s
        end = min(n_frames * hop_s, (idx[-1] + 1) * hop_s)
        self._edge_shift = int(
            abs(start - bounds[0]) > 0.02 or abs(end - bounds[-1]) > 0.02
        )
        # 只允许在 edge_search_s 内修正，避免把真实的弱起音切掉
        start = float(np.clip(start, max(0.0, bounds[0] - self.edge_search_s),
                              bounds[0] + self.edge_search_s))
        end = float(np.clip(end, max(0.0, bounds[-1] - self.edge_search_s),
                            bounds[-1] + self.edge_search_s))
        return start, max(end, start + 0.04)

    _edge_shift: int = 0

    def _spans(self, text: str, bounds: np.ndarray, weight: np.ndarray,
               hop_s: float, offset: float, initial: list[CharSpan]) -> list[CharSpan]:
        """展开为逐字时间；标点零宽（与前一个字共享端点）。"""
        voiced = [i for i, ch in enumerate(text) if ch not in SILENT_CHARS]
        # 长停顿两侧有各自的字边界，能量吸附时也要保留空档。
        gap_edges = {}
        if initial:
            for k, (left, right) in enumerate(zip(voiced, voiced[1:])):
                end = initial[left].end - offset
                start = initial[right].start - offset
                if start - end >= max(self.search_ms / 1000.0 * 2, 0.25):
                    gap_edges[k + 1] = (end, start)
        spans: list[CharSpan] = []
        k = 0
        for i, ch in enumerate(text):
            if ch in SILENT_CHARS:
                anchor = spans[-1].end - offset if spans else bounds[0]
                spans.append(CharSpan(index=i, char=ch, start=offset + anchor,
                                      end=offset + anchor, confidence=1.0,
                                      silent=True, source="acoustic_activity"))
                continue
            lo, hi = float(bounds[k]), float(bounds[k + 1])
            if k in gap_edges:
                lo = max(lo, gap_edges[k][1])
            if k + 1 in gap_edges:
                hi = min(hi, gap_edges[k + 1][0])
            if spans:
                lo = max(lo, spans[-1].end - offset)
            if hi <= lo:
                hi = lo + hop_s
            lo_f = int(round(lo / hop_s))
            hi_f = int(round(hi / hop_s))
            seg_w = weight[max(0, lo_f): max(lo_f + 1, hi_f)]
            coverage = float(np.mean(seg_w > 0.5)) if seg_w.size else 0.0
            gap_quality = 1.0 - float(weight[min(len(weight) - 1, hi_f)]) if len(weight) else 0.0
            conf = float(np.clip(0.45 * coverage + 0.55 * gap_quality, 0.0, 1.0))
            spans.append(CharSpan(index=i, char=ch, start=offset + lo, end=offset + hi,
                                  confidence=round(conf, 4), silent=False,
                                  source="acoustic_activity"))
            k += 1
        return spans


# --------------------------------------------------------------------------- #
# 真 CTC 强制对齐（可替换接口）
# --------------------------------------------------------------------------- #
class CTCAligner:
    """基于 torchaudio ``forced_align`` 的字符级 CTC 对齐。

    需要三样东西（任一缺失即报错，不做静默降级）：

        alignment.model   torchaudio bundle 名（如 WAV2VEC2_ASR_BASE_960H）
                          或本地 bundle 目录
        alignment.vocab   字符 -> 类别索引的 JSON（中文必须是字符级 CTC）
        alignment.device  cuda:0 / cpu

    说明：官方 wav2vec2 bundle 是英文 29 字母表，套中文只能得到空对齐；
    因此中文场景请提供字符级 CTC 权重（例如自训练的 char-CTC），
    否则请使用 acoustic 后端。
    """

    name = "ctc_wav2vec2"

    def __init__(self, model_id: str, vocab_path: str = "", device: str = "auto",
                 max_word_chars: int = 4) -> None:
        self.model_id = model_id
        self.vocab_path = vocab_path
        self.device = device
        self.max_word_chars = max_word_chars
        self._bundle = None
        self._vocab: dict[str, int] = {}
        self._fallback = ASRTimestampAligner(max_word_chars=max_word_chars)

    def _ensure(self):
        if self._bundle is not None:
            return
        try:
            import torch  # noqa: F401
            import torchaudio
        except Exception as exc:  # pragma: no cover
            from ..backends.base import BackendUnavailable

            raise BackendUnavailable(
                "alignment", "ctc_wav2vec2", f"需要 torchaudio: {exc}",
                "pip install torchaudio（与 torch 同版本）",
            ) from exc

        if not self.vocab_path or not Path(self.vocab_path).exists():
            from ..backends.base import BackendUnavailable

            raise BackendUnavailable(
                "alignment", "ctc_wav2vec2", "缺少 alignment.vocab（字符->索引 JSON）",
                "提供字符级 CTC 字表；中文课堂建议直接用 alignment.backend=acoustic",
            )
        self._vocab = json.loads(Path(self.vocab_path).read_text(encoding="utf-8"))
        if hasattr(torchaudio.pipelines, self.model_id):
            self._bundle = getattr(torchaudio.pipelines, self.model_id).get_model()
        else:
            self._bundle = torchaudio.models.wav2vec2_model(
                **json.loads((Path(self.model_id) / "config.json").read_text(encoding="utf-8"))
            )
            self._bundle.load_state_dict(
                __import__("torch").load(Path(self.model_id) / "model.pt", map_location="cpu")
            )
        self._bundle.eval()

    def align(self, audio, text, language="zh", initial_timestamps=None, *,
              interval=None, sample_rate=16000, fallback_reason="") -> AlignmentResult:
        """CTC 对齐。失败时抛异常，由上层决定是否回退到 ASR 时间戳。"""
        self._ensure()
        import torch
        import torchaudio
        from ..backends.base import CapabilityError

        if sample_rate != 16000:
            raise CapabilityError("CTC 对齐器要求 16 kHz 输入")
        if audio is None:
            raise CapabilityError("CTC 对齐器需要音频")

        t_lo, t_hi = interval if interval else (0.0, len(audio) / sample_rate)
        seg = audio[int(t_lo * sample_rate):int(t_hi * sample_rate)]
        wave = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            emissions, _lengths = self._bundle(wave)
            log_probs = torch.log_softmax(emissions, dim=-1)[0]

        voiced = [(i, ch) for i, ch in enumerate(text) if ch not in SILENT_CHARS]
        unknown = [ch for _, ch in voiced if ch not in self._vocab]
        if unknown:
            raise CapabilityError(f"字表缺少 {len(unknown)} 个字符，如 {unknown[:5]}")
        targets = torch.tensor([self._vocab[ch] for _, ch in voiced], dtype=torch.int32)
        blank = 0
        aligned, scores = torchaudio.functional.forced_align(
            log_probs.unsqueeze(0), targets.unsqueeze(0), blank=blank
        )
        spans = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp())
        hop_s = 320.0 / sample_rate  # wav2vec2 卷积下采样 320 倍
        chars: list[CharSpan] = []
        k = 0
        for i, ch in enumerate(text):
            if ch in SILENT_CHARS:
                anchor = t_lo + (spans[min(k, len(spans) - 1)].start * hop_s if spans else 0.0)
                chars.append(CharSpan(index=i, char=ch, start=anchor, end=anchor,
                                      silent=True, source="ctc_wav2vec2"))
                continue
            span = spans[k] if k < len(spans) else None
            k += 1
            if span is None:
                chars.append(CharSpan(index=i, char=ch, start=t_lo, end=t_lo + hop_s,
                                      confidence=0.0, source="ctc_wav2vec2"))
                continue
            chars.append(CharSpan(
                index=i, char=ch,
                start=t_lo + span.start * hop_s, end=t_lo + span.end * hop_s,
                confidence=float(span.score), source="ctc_wav2vec2",
            ))
        voiced_conf = [c.confidence for c in chars if not c.silent]
        return AlignmentResult(
            characters=chars,
            words=group_words(chars, max_word_chars=self.max_word_chars),
            start=chars[0].start if chars else t_lo,
            end=chars[-1].end if chars else t_hi,
            confidence=round(float(np.mean(voiced_conf)) if voiced_conf else 0.0, 4),
            source="ctc_wav2vec2", fallback_reason=fallback_reason,
            backend=self.name, n_chars=len(chars),
            meta={"n_emission_frames": int(log_probs.shape[0])},
        )

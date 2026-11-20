"""强制对齐层（NEXT.md 第二项改进）。

对外只有一个入口 :func:`build_aligner`，返回的对象满足：

    align(audio, text, language, initial_timestamps=None, *,
          interval=None, sample_rate=16000) -> AlignmentResult

后端：
    asr_timestamp  基线 / 回退目标
    acoustic       音频接地的轻量对齐（默认，无需权重）
    ctc_wav2vec2   真 CTC 强制对齐（需自备字符级 CTC 权重与字表）
"""

from __future__ import annotations

from .apply import align_segments
from .base import ASRTimestampAligner, chars_from_words, chars_uniform, group_words
from .backends import AcousticAligner, CTCAligner
from .types import AlignmentResult, CharSpan, WordSpan

__all__ = [
    "AlignmentResult", "CharSpan", "WordSpan",
    "ASRTimestampAligner", "AcousticAligner", "CTCAligner",
    "build_aligner", "align_segments", "group_words", "chars_from_words",
]


def build_aligner(cfg):
    """按配置构造对齐器；``alignment.enabled: false`` 时返回 None。"""
    if not bool(cfg.get_path("alignment.enabled", False)):
        return None
    backend = str(cfg.get_path("alignment.backend", "acoustic") or "acoustic")
    if backend in ("none", "disabled"):
        return None

    from ..backends.base import BackendSpec, BackendUnavailable

    max_word_chars = int(cfg.get_path("alignment.max_word_chars", 4))
    if backend == "asr_timestamp":
        aligner = ASRTimestampAligner(max_word_chars=max_word_chars)
        aligner.spec = BackendSpec(
            kind="alignment", name="asr_timestamp", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=True, supports_streaming=True,
            supports_batching=True, license="N/A（基线）",
            model="paraformer-token-timestamps",
            notes="不对齐，直接采用识别器逐字时间戳；E7 的 baseline",
        )
        return aligner
    if backend == "acoustic":
        aligner = AcousticAligner(
            frame_ms=float(cfg.get_path("alignment.frame_ms", 25.0)),
            hop_ms=float(cfg.get_path("alignment.hop_ms", 10.0)),
            max_shift_s=float(cfg.get_path("alignment.max_shift_s", 0.8)),
            search_ms=float(cfg.get_path("alignment.search_ms", 120.0)),
            edge_search_s=float(cfg.get_path("alignment.edge_search_s", 0.35)),
            activity_threshold_db=float(cfg.get_path("alignment.activity_threshold_db", 5.0)),
            max_word_chars=max_word_chars,
        )
        aligner.spec = BackendSpec(
            kind="alignment", name="acoustic", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=True, supports_streaming=True,
            supports_batching=True, license="MIT（本项目自实现）",
            model="speech-activity + energy-valley snapping",
            notes="零权重；相对 ASR 时间戳限幅 ±max_shift_s，不脱离全局坐标",
        )
        return aligner
    if backend == "ctc_wav2vec2":
        model_id = str(cfg.get_path("alignment.model", "") or "")
        if not model_id:
            raise BackendUnavailable(
                "alignment", "ctc_wav2vec2", "未配置 alignment.model",
                "设 alignment.model=<torchaudio bundle 名或本地目录>，"
                "并提供 alignment.vocab（字符->索引 JSON）；"
                "中文课堂若没有字符级 CTC 权重，用 alignment.backend=acoustic",
            )
        aligner = CTCAligner(
            model_id,
            vocab_path=str(cfg.get_path("alignment.vocab", "") or ""),
            device=str(cfg.get_path("alignment.device", "auto")),
            max_word_chars=max_word_chars,
        )
        aligner.spec = BackendSpec(
            kind="alignment", name="ctc_wav2vec2", version="torchaudio-forced-align",
            device=str(cfg.get_path("alignment.device", "auto")),
            supported_sample_rates=(16000,),
            supports_word_timestamps=True, supports_streaming=False,
            supports_batching=False, license="视所用权重而定（需逐模型登记）",
            model=model_id,
            notes="torchaudio.functional.forced_align；需要字符级 CTC 权重",
        )
        return aligner
    raise BackendUnavailable(
        "alignment", backend, "未注册的对齐后端",
        "可选: asr_timestamp / acoustic / ctc_wav2vec2",
    )

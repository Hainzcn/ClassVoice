"""标点后端：规则化 / CT-Punc。

两者接口一致：``apply(segments) -> segments``，只允许改标点，不允许改字。

CT-Punc 有两种生效位置，需要如实记录（否则"挂了标点模型"会变成一句空话）：

    in_asr      由 Paraformer 的 ``punc_model`` 在识别时一并给出 sentence_info，
                本层是 no-op；
    post_asr    识别器不产标点（如 faster-whisper）时，本层单独跑 CT-Punc 补标点。
"""

from __future__ import annotations

from typing import Sequence

from ..asr.base import ASRSegment
from ..asr.postprocess import restore_punctuation
from .base import BackendSpec, BackendUnavailable
from .device import pkg_version, resolve_device

_SENT_END = "。！？；，、.!?;,"


class PunctuationBackend:
    spec: BackendSpec

    def apply(self, segments: list[ASRSegment]) -> list[ASRSegment]:
        return segments


class RulePunctuationBackend(PunctuationBackend):
    """规则化标点：问句补 ？，其余补 。（只在缺标点时生效）。"""

    def __init__(self) -> None:
        self.spec = BackendSpec(
            kind="punctuation", name="rule", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=True,
            supports_batching=True, license="MIT (本项目自实现)",
            model="rule-question-markers",
            notes="零依赖、零延迟；句界仍由停顿决定，长句内无逗号",
        )

    def apply(self, segments: list[ASRSegment]) -> list[ASRSegment]:
        return restore_punctuation(segments)


class CTPuncBackend(PunctuationBackend):
    """CT-Punc：``in_asr`` 时是 no-op，``post_asr`` 时调 FunASR 单独补标点。"""

    def __init__(self, model_id: str, *, in_model: bool, device: str = "auto") -> None:
        self.model_id = model_id
        self.in_model = bool(in_model)
        self.device = resolve_device(device)
        self._model = None
        self.spec = BackendSpec(
            kind="punctuation", name="ct_punc",
            version=f"funasr-{pkg_version('funasr')}", device=self.device,
            supported_sample_rates=(16000,),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=True,
            license="Apache-2.0 (FunASR)；CT-Punc 权重为 ModelScope 模型许可",
            model=model_id,
            notes="按语义给句界与标点；代价是 RTF 约 2.7 倍、显存 +1.1 GB（实测 10 min 片）",
            extra={"mode": "in_asr" if in_model else "post_asr"},
        )

    def _ensure_model(self):
        if self._model is None:
            try:
                from funasr import AutoModel
            except ImportError as exc:  # pragma: no cover
                raise BackendUnavailable(
                    "punctuation", "ct_punc", f"需要 funasr: {exc}",
                    "pip install funasr modelscope torch",
                ) from exc
            self._model = AutoModel(
                model=self.model_id, device=self.device,
                disable_update=True, disable_pbar=True, disable_log=True,
            )
        return self._model

    def apply(self, segments: list[ASRSegment]) -> list[ASRSegment]:
        if self.in_model or not segments:
            return segments
        model = self._ensure_model()
        out: list[ASRSegment] = []
        for seg in segments:
            text = seg.text.strip()
            if not text or text[-1] in _SENT_END:
                out.append(seg)
                continue
            try:
                result = model.generate(input=text)
                item = result[0] if isinstance(result, (list, tuple)) else result
                punctuated = str(item.get("text", text)) if isinstance(item, dict) else str(item)
            except Exception:  # pragma: no cover - 权重异常时不阻断主链路
                punctuated = text
            seg.text = punctuated or text
            out.append(seg)
        return out


def build_punctuation(cfg, asr_spec) -> PunctuationBackend:
    """解析标点后端：显式配置优先，否则按 ASR 是否内挂标点模型推断。"""
    explicit = cfg.get_path("punctuation.name")
    punc_model = cfg.get_path("punctuation.model") or cfg.get_path("asr.punc_model", "") or ""
    in_model = bool(getattr(asr_spec, "extra", {}).get("punc_model"))

    name = explicit or ("ct_punc" if punc_model else "rule")
    if name == "ct_punc":
        if not punc_model:
            raise BackendUnavailable(
                "punctuation", "ct_punc", "未配置 punctuation.model / asr.punc_model",
                "在 configs 里设 punctuation.model=iic/punc_ct-transformer_cn-en-common-vocab471067-large",
            )
        return CTPuncBackend(
            punc_model, in_model=in_model,
            device=cfg.get_path("punctuation.device", cfg.get_path("asr.device", "auto")),
        )
    if name == "rule":
        return RulePunctuationBackend()
    raise BackendUnavailable(
        "punctuation", name, "未注册的标点后端", "可选: rule / ct_punc",
    )

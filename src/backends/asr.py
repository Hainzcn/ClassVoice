"""ASR 后端适配：把已有实现包装成带能力描述的统一后端。

除了 ``BackendSpec``，这里补上三件 NEXT.md 第四项要求的东西：

1. **批量推理**：Paraformer 走 FunASR 的列表输入（一次 generate 处理多块），
   其余后端退化为逐块调用（``supports_batching`` 如实标 False/True）；
2. **精度**：``fp16`` 用 ``torch.autocast``（CUDA）；faster-whisper 通过
   ``compute_type`` 支持 fp16 / int8 / int8_float16；Paraformer 的 int8 需要
   量化权重，本仓库未提供，因此显式报错而不是假装成功；
3. **不静默 mock**：``mock`` 只在 ``asr.allow_mock: true`` 时允许构造。
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..asr.backends import MockASR, ParaformerASR, Qwen3ASRBackend, SenseVoiceASR, WhisperASR
from ..asr.base import ASRSegment
from .base import BackendSpec, BackendUnavailable, CapabilityError
from .device import is_cuda, pkg_version, resolve_device

SUPPORTED_PRECISIONS = ("fp32", "fp16", "int8", "int8_float16")


class ASRBackendAdapter:
    """给任意 ASR 实现加上 ``spec`` / 批处理 / 精度控制。"""

    def __init__(self, inner: Any, spec: BackendSpec, *,
                 batch_size: int = 4, precision: str = "fp32") -> None:
        if precision not in SUPPORTED_PRECISIONS:
            raise CapabilityError(f"未知精度 {precision}，可选 {SUPPORTED_PRECISIONS}")
        self.inner = inner
        self.spec = spec
        self.batch_size = max(1, int(batch_size))
        self.precision = precision

    def require_precision_support(self) -> None:
        """精度能力检查：子类按自己真实支持的范围实现，不支持就显式报错。

        NEXT.md 硬约束要求"能力不足显式下传"，所以这里**不能**静默降级成
        fp32——否则实验表里会出现两行数字完全相同的"int8 组"，看起来像跑过
        量化，实际是 fp32 在跑。
        """
        return None

    # -- 兼容旧代码：pipeline / 脚本用 backend.name 判断 simulated -- #
    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def supports_batching(self) -> bool:
        return self.spec.supports_batching

    def _autocast(self):
        if (self.precision == "fp16" and is_cuda(self.spec.device)
                and getattr(self, "_autocast_ok", True)):
            try:
                import torch

                return torch.autocast("cuda", dtype=torch.float16)
            except Exception:  # pragma: no cover
                return contextlib.nullcontext()
        return contextlib.nullcontext()

    def transcribe(self, audio: np.ndarray | str, sample_rate: int,
                   offset: float = 0.0) -> list[ASRSegment]:
        with self._autocast():
            return self.inner.transcribe(audio, sample_rate, offset=offset)

    def transcribe_batch(self, items: Sequence[tuple[np.ndarray, float]],
                         sample_rate: int) -> list[list[ASRSegment]]:
        """默认实现：逐块调用（保序）。子类可覆盖为真批量。"""
        return [self.transcribe(audio, sample_rate, offset=offset) for audio, offset in items]


class ParaformerBackend(ASRBackendAdapter):
    """Paraformer 适配，含 FunASR 列表输入批量推理。"""

    def require_precision_support(self) -> None:
        """Paraformer 只支持 fp32——这是实测结论，不是没做。

        两条路都试过并留了证据（2026-11-20，L5 300–330 s 片段）：

        1. ``torch.autocast("cuda", float16)``：前处理 fbank 仍是 fp32，进入
           SANM 后解码退化，最终报 ``attempt to get argmax of an empty sequence``；
        2. ``model.half()`` + forward_pre_hook 把输入转半精度：第一层
           ``LayerNorm`` 直接 ``expected scalar type Float but found Half``，
           因为 funasr 的 fbank 前端与模型 dtype 不联动。

        所以这里显式报错。静默降级成 fp32 才是更坏的选择：实验表会出现两行
        一模一样的"fp16 组"，看起来跑过量化的，实际是 fp32。
        """
        if self.precision in ("int8", "int8_float16"):
            raise BackendUnavailable(
                "asr", f"paraformer-{self.precision}",
                "Paraformer 官方权重没有 INT8 量化版本，funasr 1.4.27 也不接受 int8 开关",
                "改用 asr.precision=fp32（默认）；要做 INT8 需先自行量化"
                "（如 onnxruntime/optimum）并注册成新后端",
            )
        if self.precision == "fp16":
            raise BackendUnavailable(
                "asr", "paraformer-fp16",
                "funasr 1.4.27 的 Paraformer 不支持半精度：autocast 下解码退化为空序列，"
                "model.half() 下 fbank(fp32) 与模型(half) 的 dtype 不匹配",
                "用 asr.precision=fp32 并配合 runtime.asr_batch / runtime.cache 降本；"
                "需要原生 fp16/int8 时改用 asr.backend=whisper（faster-whisper 支持）",
            )

    def transcribe_batch(self, items: Sequence[tuple[np.ndarray, float]],
                         sample_rate: int) -> list[list[ASRSegment]]:
        if len(items) <= 1:
            return super().transcribe_batch(items, sample_rate)

        from ..preprocess.audio import write_wav

        model = self.inner._ensure_model()
        tmp_paths: list[str] = []
        try:
            for audio, _offset in items:
                fd, path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                write_wav(path, audio, sample_rate)
                tmp_paths.append(path)
            kwargs: dict[str, Any] = dict(
                input=tmp_paths,
                batch_size_s=self.inner.batch_size_s,
                pred_timestamp=True,
            )
            if self.inner.hotword:
                kwargs["hotword"] = self.inner.hotword
            with self._autocast():
                result = model.generate(**kwargs)
            if not isinstance(result, (list, tuple)):
                result = [result]
            out: list[list[ASRSegment]] = []
            for item, (_audio, offset) in zip(result, items):
                out.append(self.inner._parse_item(item, offset))
            # 结果缺失时补空，保证长度与输入对齐
            while len(out) < len(items):
                out.append([])
            return out
        finally:
            for path in tmp_paths:
                Path(path).unlink(missing_ok=True)


def build_asr(cfg, script: Sequence[dict] | None = None) -> ASRBackendAdapter:
    """按配置构造 ASR 后端，缺模型/依赖时给出可执行提示。"""
    name = cfg.get_path("asr.backend", "mock")
    device = resolve_device(cfg.get_path("asr.device", cfg.get_path("project.device", "auto")))
    precision = str(cfg.get_path("asr.precision", "fp32"))
    batch_size = int(cfg.get_path("runtime.asr_batch.size", 4))

    if name == "paraformer":
        inner = ParaformerASR(
            model_id=cfg.get_path("asr.paraformer_model"),
            device=device,
            batch_size_s=float(cfg.get_path("asr.batch_size_s", 60.0)),
            hotword=cfg.get_path("asr.hotword", "") or "",
            punctuation=bool(cfg.get_path("asr.punctuation", True)),
            punc_model=cfg.get_path("asr.punc_model", "") or "",
            sentence_pause_s=float(cfg.get_path("asr.sentence_pause_s", 0.35)),
            punct_pause_s=float(cfg.get_path("asr.punct_pause_s", 3.0)),
            max_sentence_chars=int(cfg.get_path("asr.max_sentence_chars", 60)),
        )
        spec = BackendSpec(
            kind="asr", name="paraformer",
            version=f"funasr-{pkg_version('funasr')}", device=device,
            supported_sample_rates=(16000,),
            supports_word_timestamps=True, supports_streaming=False,
            supports_batching=True,
            license="Apache-2.0 (FunASR)；权重为 ModelScope 模型许可，商用需自行确认",
            model=str(cfg.get_path("asr.paraformer_model")),
            notes="中文课堂主识别器；pred_timestamp=True 提供逐字时间戳",
            extra={"precision": precision, "punc_model": cfg.get_path("asr.punc_model", "")},
        )
        backend = ParaformerBackend(inner, spec, batch_size=batch_size, precision=precision)
        backend.require_precision_support()
        return backend

    if name == "whisper":
        compute = None
        if precision == "int8":
            compute = "int8"
        elif precision == "int8_float16":
            compute = "int8_float16"
        elif precision == "fp16":
            compute = "float16"
        elif precision == "fp32":
            compute = "float32"
        try:
            inner = WhisperASR(
                model_size=cfg.get_path("asr.whisper_model", "small"),
                device=device,
                compute_type=compute,
            )
            inner._ensure_model()  # 提前暴露权重/设备问题，并确定真实 device
        except BackendUnavailable:
            raise
        spec_device = inner.device_used or device
        notes = "多语言兜底；中文标点与术语弱于 Paraformer，E5 已实测 CER 更高"
        if inner.device_note:
            notes += f"；{inner.device_note}"
        spec = BackendSpec(
            kind="asr", name="whisper",
            version=f"faster-whisper-{pkg_version('faster-whisper')}", device=spec_device,
            supported_sample_rates=(16000,),
            supports_word_timestamps=True, supports_streaming=False,
            supports_batching=True,
            license="MIT (faster-whisper) / MIT (Whisper 权重)",
            model=f"whisper-{cfg.get_path('asr.whisper_model', 'small')}",
            notes=notes,
            extra={"precision": compute or precision},
        )
        return ASRBackendAdapter(inner, spec, batch_size=batch_size, precision="fp32")

    if name == "sensevoice":
        inner = SenseVoiceASR(
            model_id=cfg.get_path("asr.sensevoice_model", "iic/SenseVoiceSmall"),
            device=device,
            punctuation=bool(cfg.get_path("asr.punctuation", True)),
        )
        spec = BackendSpec(
            kind="asr", name="sensevoice",
            version=f"funasr-{pkg_version('funasr')}", device=device,
            supported_sample_rates=(16000,),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=False,
            license="Apache-2.0 (FunASR)；权重为 ModelScope 模型许可",
            model=str(cfg.get_path("asr.sensevoice_model", "iic/SenseVoiceSmall")),
            notes="无词级时间戳：下游必须关闭跨角色精细切句（能力不足显式下传）",
            extra={"precision": precision},
        )
        return ASRBackendAdapter(inner, spec, batch_size=batch_size, precision="fp32")

    if name == "qwen3_asr":
        inner = Qwen3ASRBackend(
            model_id=str(cfg.get_path("asr.qwen3_model", "")),
            device=device,
            max_window_s=float(cfg.get_path("asr.qwen3_max_window_s", 45.0)),
            max_new_tokens=int(cfg.get_path("asr.qwen3_max_new_tokens", 1024)),
            language=str(cfg.get_path("asr.qwen3_language", "Chinese")),
            dtype=str(cfg.get_path("asr.qwen3_dtype", "bfloat16")),
            context=str(cfg.get_path("asr.qwen3_context", "") or ""),
            max_sentence_chars=int(cfg.get_path("asr.max_sentence_chars", 60)),
            aligner_dir=str(cfg.get_path("asr.qwen3_aligner", "") or ""),
        )
        spec = BackendSpec(
            kind="asr", name="qwen3_asr",
            version=f"transformers-{pkg_version('transformers')}", device=device,
            supported_sample_rates=(16000,),
            supports_word_timestamps=bool(inner.aligner_dir), supports_streaming=False,
            supports_batching=False,
            license="Apache-2.0（Qwen3-ASR 权重与代码）",
            model=str(cfg.get_path("asr.qwen3_model", "")),
            notes="P2 主选：只出字，句界靠自带标点；字级时间由 acoustic 对齐补，"
                  "显式挂 qwen3_aligner 才用 ForcedAligner",
            extra={"precision": str(cfg.get_path("asr.qwen3_dtype", "bfloat16"))},
        )
        return ASRBackendAdapter(inner, spec, batch_size=1, precision="fp32")

    if name == "mock":
        allow = bool(cfg.get_path("asr.allow_mock", False))
        if not allow:
            raise BackendUnavailable(
                "asr", "mock",
                "配置选择了模拟后端，但 asr.allow_mock=false（禁止 mock 进入实验）",
                "真实实验请设 asr.backend=paraformer；仅联通脚本时显式加 "
                "--set asr.allow_mock=true",
            )
        inner = MockASR(script=script, seed=int(cfg.get_path("project.seed", 0)))
        spec = BackendSpec(
            kind="asr", name="mock", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=False, license="N/A（模拟后端，仅供联调）",
            model="script-driven-simulator", simulated=True,
            notes="输出由台词脚本 + 受控错误注入生成，数值不得写入报告",
        )
        return ASRBackendAdapter(inner, spec, batch_size=1)

    raise BackendUnavailable(
        "asr", name, "未注册的 ASR 后端",
        "可选: paraformer / qwen3_asr / whisper / sensevoice / mock",
    )

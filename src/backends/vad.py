"""VAD 后端：energy / fsmn / silero。

三者对外接口一致：``detect(audio, sample_rate) -> list[SpeechRegion]``，
并且都遵守同一条后处理约定（补白 + 合并），保证换后端不改变下游对
"区间互不重叠、按时间升序"的假设。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..segment.vad import SpeechRegion, energy_vad, fsmn_vad, merge_regions
from .base import BackendSpec, BackendUnavailable
from .device import pkg_version, resolve_device, torch_version


class _VADBase:
    """统一补白与合并，避免不同后端的边界口径不一致。"""

    spec: BackendSpec

    def __init__(self, *, pad_ms: float = 80.0, min_gap_ms: float = 400.0) -> None:
        self.pad_ms = float(pad_ms)
        self.min_gap_ms = float(min_gap_ms)

    def _postprocess(self, regions: list[SpeechRegion], total_s: float) -> list[SpeechRegion]:
        pad = self.pad_ms / 1000.0
        padded = [
            SpeechRegion(max(0.0, r.start - pad), min(total_s, r.end + pad), r.mean_energy_db)
            for r in regions
        ]
        return merge_regions(padded, self.min_gap_ms / 1000.0)

    def detect(self, audio: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        raise NotImplementedError


class EnergyVADBackend(_VADBase):
    """自适应噪声底的能量/ZCR 检测，零依赖基线。"""

    name = "energy"

    def __init__(self, params: dict[str, Any], *, pad_ms: float, min_gap_ms: float) -> None:
        super().__init__(pad_ms=pad_ms, min_gap_ms=min_gap_ms)
        self.params = dict(params)
        self.spec = BackendSpec(
            kind="vad", name="energy", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=False, license="MIT (本项目自实现)",
            model="numpy-energy-zcr",
            notes="帧能量 + 过零率，门限随局部噪声底自适应；无需任何权重",
        )

    def detect(self, audio: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        regions = energy_vad(audio, sample_rate, **self.params)
        return self._postprocess(regions, len(audio) / float(sample_rate))


class FSMNVADBackend(_VADBase):
    """FSMN-VAD（FunASR / ModelScope 权重）。"""

    name = "fsmn"

    def __init__(self, model_id: str, *, pad_ms: float, min_gap_ms: float,
                 device: str = "auto") -> None:
        super().__init__(pad_ms=pad_ms, min_gap_ms=min_gap_ms)
        self.model_id = model_id
        self.device = resolve_device(device)
        self.spec = BackendSpec(
            kind="vad", name="fsmn", version=f"funasr-{pkg_version('funasr')}",
            device=self.device, supported_sample_rates=(16000,),
            supports_word_timestamps=False, supports_streaming=True,
            supports_batching=False, license="Apache-2.0 (FunASR / ModelScope 权重)",
            model=model_id,
            notes="中文课堂默认 VAD；流式能力存在但本流水线按整段调用",
        )

    def detect(self, audio: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        self.spec.require_sample_rate(sample_rate)
        try:
            regions = fsmn_vad(audio, sample_rate, self.model_id)
        except RuntimeError as exc:  # 依赖缺失时给出明确指引
            raise BackendUnavailable(
                "vad", "fsmn", str(exc),
                "conda activate torch && pip install funasr modelscope torch；"
                "并确认 MODELSCOPE_CACHE 指向项目内 models/modelscope",
            ) from exc
        return self._postprocess(regions, len(audio) / float(sample_rate))


class SileroVADBackend(_VADBase):
    """Silero VAD（ONNX 或 torch.hub jit）。

    两条加载路径，任一可用即可：
        - 配置 ``vad.silero_model`` 指向本地 ``.onnx``，走 onnxruntime（CPU 友好）；
        - 安装了 ``silero-vad`` 包则用 ``load_silero_vad()`` 走 torch。
    两者都不可用时抛 :class:`BackendUnavailable`，不做静默降级。
    """

    name = "silero"

    def __init__(self, model_path: str, *, pad_ms: float, min_gap_ms: float,
                 device: str = "auto", threshold: float = 0.5,
                 min_speech_ms: float = 250.0, min_silence_ms: float = 100.0) -> None:
        super().__init__(pad_ms=pad_ms, min_gap_ms=min_gap_ms)
        self.model_path = model_path
        self.device = resolve_device(device)
        self.threshold = float(threshold)
        self.min_speech_ms = float(min_speech_ms)
        self.min_silence_ms = float(min_silence_ms)
        self._model = None
        self._onnx = None
        self._mode = ""
        self.spec = BackendSpec(
            kind="vad", name="silero",
            version=f"silero-vad-{pkg_version('silero-vad', 'onnx')}",
            device="cpu" if model_path else self.device,
            supported_sample_rates=(8000, 16000),
            supports_word_timestamps=False, supports_streaming=True,
            supports_batching=True, license="MIT (snakers4/silero-vad)",
            model=model_path or "snakers4/silero-vad",
            notes="轻量、可 CPU/ONNX 部署；16 kHz 中文课堂按官方推荐直接使用",
        )

    # -- 加载 ------------------------------------------------------------- #
    def _load(self):
        if self._model is not None or self._onnx is not None:
            return
        if self.model_path and Path(self.model_path).exists():
            try:
                import onnxruntime  # type: ignore

                self._onnx = onnxruntime.InferenceSession(
                    self.model_path, providers=["CPUExecutionProvider"]
                )
                self._mode = "onnx"
                return
            except Exception as exc:  # pragma: no cover - 依赖缺失
                raise BackendUnavailable(
                    "vad", "silero", f"加载 ONNX 失败: {exc}",
                    "pip install onnxruntime，或改用 vad.backend=fsmn",
                ) from exc
        try:
            from silero_vad import load_silero_vad  # type: ignore

            self._model = load_silero_vad()
            self._mode = "torch"
        except Exception as exc:  # pragma: no cover - 依赖缺失
            raise BackendUnavailable(
                "vad", "silero",
                f"既没有本地 ONNX 权重也没有 silero-vad 包: {exc}",
                "pip install silero-vad，或下载 silero_vad.onnx 并在 "
                "configs 里设 vad.silero_model=<path>",
            ) from exc

    # -- 推理 ------------------------------------------------------------- #
    def detect(self, audio: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        self.spec.require_sample_rate(sample_rate)
        self._load()
        if self._mode == "torch":
            return self._detect_torch(audio, sample_rate)
        return self._detect_onnx(audio, sample_rate)

    def _detect_torch(self, audio: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        import torch
        from silero_vad import get_speech_timestamps  # type: ignore

        ts = get_speech_timestamps(
            torch.from_numpy(np.ascontiguousarray(audio)),
            self._model,
            sampling_rate=sample_rate,
            threshold=self.threshold,
            min_speech_duration_ms=int(self.min_speech_ms),
            min_silence_duration_ms=int(self.min_silence_ms),
            return_seconds=False,
        )
        regions = [
            SpeechRegion(t["start"] / sample_rate, t["end"] / sample_rate)
            for t in ts if t["end"] > t["start"]
        ]
        return self._postprocess(regions, len(audio) / float(sample_rate))

    def _detect_onnx(self, audio: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        """按 Silero v5 ONNX 签名逐窗推理（512 样本/窗 @16k）。"""
        win = 512 if sample_rate == 16000 else 256
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr_arr = np.array(sample_rate, dtype=np.int64)
        speech_frames: list[bool] = []
        n = len(audio)
        padded = np.pad(audio, (0, (-n) % win))
        for lo in range(0, len(padded), win):
            chunk = padded[lo:lo + win].astype(np.float32).reshape(1, -1)
            try:
                out = self._onnx.run(
                    None, {"input": chunk, "state": state, "sr": sr_arr}
                )
            except Exception as exc:  # pragma: no cover - 签名不匹配
                raise BackendUnavailable(
                    "vad", "silero", f"ONNX 推理失败（签名不兼容）: {exc}",
                    "换用官方 silero_vad.onnx（v5，输入 input/state/sr）",
                ) from exc
            prob = float(np.ravel(out[0])[0])
            state = out[1]
            speech_frames.append(prob >= self.threshold)

        hop_s = win / float(sample_rate)
        regions: list[SpeechRegion] = []
        start: float | None = None
        for i, active in enumerate(speech_frames):
            t = i * hop_s
            if active and start is None:
                start = t
            elif not active and start is not None:
                regions.append(SpeechRegion(start, t))
                start = None
        if start is not None:
            regions.append(SpeechRegion(start, min(len(audio) / sample_rate, len(padded) / sample_rate)))
        regions = [r for r in regions if r.duration >= self.min_speech_ms / 1000.0]
        return self._postprocess(regions, len(audio) / float(sample_rate))

    def describe_runtime(self) -> dict:
        return {"mode": self._mode or "unloaded", "torch": torch_version()}


def build_vad(name: str, cfg) -> Any:
    """按名字构造 VAD 后端（注册表内部使用）。"""
    pad = float(cfg.get_path("vad.pad_ms", 80))
    gap = float(cfg.get_path("vad.min_gap_ms", 400))
    if name == "energy":
        params = dict(
            frame_ms=float(cfg.get_path("vad.frame_ms", 25.0)),
            hop_ms=float(cfg.get_path("vad.hop_ms", 10.0)),
            energy_threshold_db=float(cfg.get_path("vad.energy_threshold_db", 8.0)),
            noise_block_s=float(cfg.get_path("vad.noise_block_s", 2.0)),
            noise_percentile=float(cfg.get_path("vad.noise_percentile", 10.0)),
            floor_cap_db=float(cfg.get_path("vad.floor_cap_db", 3.0)),
            zcr_max=float(cfg.get_path("vad.zcr_max", 0.35)),
            strong_energy_margin_db=float(cfg.get_path("vad.strong_energy_margin_db", 6.0)),
            min_speech_ms=float(cfg.get_path("vad.min_speech_ms", 150.0)),
            min_gap_ms=float(cfg.get_path("vad.min_gap_ms", 400.0)),
            pad_ms=0.0,
        )
        return EnergyVADBackend(params, pad_ms=pad, min_gap_ms=gap)
    if name == "fsmn":
        return FSMNVADBackend(
            cfg.get_path("vad.fsmn_model"),
            pad_ms=pad, min_gap_ms=gap,
            device=cfg.get_path("vad.device", cfg.get_path("project.device", "auto")),
        )
    if name == "silero":
        return SileroVADBackend(
            str(cfg.get_path("vad.silero_model", "") or ""),
            pad_ms=pad, min_gap_ms=gap,
            device=cfg.get_path("vad.device", cfg.get_path("project.device", "auto")),
            threshold=float(cfg.get_path("vad.silero_threshold", 0.5)),
            min_speech_ms=float(cfg.get_path("vad.silero_min_speech_ms", 250.0)),
            min_silence_ms=float(cfg.get_path("vad.silero_min_silence_ms", 100.0)),
        )
    raise BackendUnavailable("vad", name, "未注册的 VAD 后端", "可选: energy, fsmn, silero")

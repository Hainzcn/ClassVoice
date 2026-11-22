"""M4 识别后端实现：Paraformer / Whisper / 联调用模拟后端。

重要约定：
    `mock` 后端不进行真实语音识别，它的输出由台词脚本 + 受控错误注入生成，
    仅用于在模型尚未下载时联调全链路与验证评测代码，不得作为实验结果。
    由 `MockASR.name == "mock"` 在指标文件中显式标记（simulated: true）。
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from .base import ASRSegment, normalize_text


def _add_torch_dll_dir() -> None:
    """把 torch 自带 CUDA 运行库加入 DLL 搜索路径。

    ctranslate2（faster-whisper 的推理引擎）在 Windows 上找不到 cuBLAS 时会报
    ``unsupported device cuda:0``，但 torch 的 wheel 里其实带着 cublas/cudnn，
    只是不在 PATH 上。补上 torch/lib 后即可正常用 GPU（2026-11-20 实测有效）。
    """
    try:
        import torch

        lib = Path(torch.__file__).resolve().parent / "lib"
        if not lib.is_dir():
            return
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
        add_dll = getattr(os, "add_dll_directory", None)
        if add_dll is not None:  # pragma: no cover - 仅 Windows
            try:
                add_dll(str(lib))
            except OSError:
                pass
    except Exception:  # pragma: no cover - 没有 torch 时静默跳过
        return

EPS = 1e-9

# 模拟后端的填充语料（无脚本时使用）
_FILLER_SENTENCES = [
    "我们上节课讲了语音信号的短时分析",
    "大家看这个语谱图横轴是时间纵轴是频率",
    "这里需要注意的是窗长的选择会影响时间分辨率",
    "有没有同学能说一下你为什么这样理解",
    "对就是这样我们继续往下看",
    "这个公式推导中间用到了傅里叶变换的性质",
    "下周三之前把实验报告交到学习通上",
    "大家在课后把这段代码跑一遍看看结果",
]

_CONFUSION_CHARS = "的了是在和有我你他这那个上下来去说时要会对能"


# --------------------------------------------------------------------------- #
# 模拟后端
# --------------------------------------------------------------------------- #
class MockASR:
    """台词脚本驱动的模拟识别器。

    Args:
        script: [{"start","end","text","speaker"?}] 全局时间轴的参考台词；
            为 None 时按填充语料生成与时长匹配的文本。
        error_rate: 字符替换率，用于制造可控的 CER。
        seed: 错误注入的随机种子。
        snr_aware: 置信度是否随输入信噪比变化（用于验证改进点 C 的门控回退逻辑）。
    """

    name = "mock"

    def __init__(
        self,
        script: Sequence[dict] | None = None,
        error_rate: float = 0.04,
        seed: int = 20261118,
        snr_aware: bool = True,
    ) -> None:
        self.script = list(script) if script else None
        self.error_rate = float(error_rate)
        self.seed = int(seed)
        self.snr_aware = snr_aware

    # -- 内部工具 --------------------------------------------------------- #
    def _corrupt(self, text: str, key: str) -> str:
        if not text or self.error_rate <= 0:
            return text
        chars = list(text)
        for i, ch in enumerate(chars):
            if ch in "，。？！、 ":
                continue
            h = hashlib.md5(f"{self.seed}|{key}|{i}".encode()).digest()
            if h[0] / 255.0 < self.error_rate:
                chars[i] = _CONFUSION_CHARS[h[1] % len(_CONFUSION_CHARS)]
        return "".join(chars)

    def _confidence(self, audio: np.ndarray, sample_rate: int) -> float:
        base = max(0.35, 0.97 - self.error_rate)
        if not self.snr_aware:
            return base
        from ..enhance.gate import estimate_snr_db

        snr = estimate_snr_db(audio, sample_rate)
        factor = 1.0 / (1.0 + np.exp(-(snr - 6.0) / 6.0))   # 6 dB 附近快速上升
        return float(np.clip(base * (0.55 + 0.45 * factor), 0.05, 0.999))

    @staticmethod
    def _charslice(text: str, lo_ratio: float, hi_ratio: float) -> str:
        """按比例截取字符，模拟块边界造成的截断。"""
        n = len(text)
        if n == 0:
            return ""
        lo = int(np.floor(lo_ratio * n))
        hi = int(np.ceil(hi_ratio * n))
        return text[max(0, lo): max(0, min(n, hi))]

    # -- 接口 ------------------------------------------------------------- #
    def transcribe(
        self,
        audio: np.ndarray | str,
        sample_rate: int,
        offset: float = 0.0,
    ) -> list[ASRSegment]:
        if isinstance(audio, str):
            from ..preprocess.audio import read_wav

            audio, sample_rate = read_wav(audio)
        duration = len(audio) / float(sample_rate)
        conf = self._confidence(audio, sample_rate)
        window = (offset, offset + duration)

        if self.script is None:
            return self._filler(duration, offset, conf)

        out: list[ASRSegment] = []
        for i, item in enumerate(self.script):
            u_start = float(item["start"])
            u_end = float(item["end"])
            if u_end <= window[0] + 1e-3 or u_start >= window[1] - 1e-3:
                continue
            span = max(EPS, u_end - u_start)
            lo = max(u_start, window[0])
            hi = min(u_end, window[1])
            text = self._charslice(item["text"], (lo - u_start) / span, (hi - u_start) / span)
            text = normalize_text(text)
            if not text:
                continue
            text = self._corrupt(text, key=f"{i}")
            out.append(
                ASRSegment(
                    start=round(lo, 3),
                    end=round(hi, 3),
                    text=text,
                    confidence=round(conf, 4),
                )
            )
        return out

    def _filler(self, duration: float, offset: float, conf: float) -> list[ASRSegment]:
        out: list[ASRSegment] = []
        t = 0.0
        i = 0
        chars_per_s = 4.2
        while t < duration - 0.3:
            seg_dur = min(duration - t, 3.0 + (i % 3))
            n_chars = max(4, int(seg_dur * chars_per_s))
            base = _FILLER_SENTENCES[i % len(_FILLER_SENTENCES)]
            text = (base * (n_chars // len(base) + 1))[:n_chars]
            out.append(
                ASRSegment(
                    start=round(offset + t, 3),
                    end=round(offset + t + seg_dur, 3),
                    text=self._corrupt(text, key=f"f{i}"),
                    confidence=round(conf, 4),
                )
            )
            t += seg_dur + 0.25
            i += 1
        return out


# --------------------------------------------------------------------------- #
# Paraformer（ModelScope / FunASR）
# --------------------------------------------------------------------------- #
class ParaformerASR:
    """Paraformer-large 中文识别，带逐字时间戳。

    依赖：`pip install funasr modelscope torch`（权重首次运行自动下载）。

    时间戳口径（实测 funasr 1.4.27 + iic/speech_paraformer-large…）：
        请求 `sentence_timestamp=True` 时返回体只有 {key, text}，没有时间信息；
        请求 `pred_timestamp=True` 才会返回逐字 `timestamp`（ms，[start, end] 列表）。
    因此本类改用 pred_timestamp，再由 `postprocess.tokens_to_segments` 聚成句。
    """

    name = "paraformer"

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        batch_size_s: float = 60.0,
        hotword: str = "",
        punctuation: bool = True,
        punc_model: str = "",
        sentence_pause_s: float = 0.35,
        punct_pause_s: float = 3.0,
        max_sentence_chars: int = 60,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size_s = batch_size_s
        self.hotword = hotword
        self.punctuation = punctuation
        self.punc_model = punc_model
        self.sentence_pause_s = sentence_pause_s
        self.punct_pause_s = punct_pause_s
        self.max_sentence_chars = max_sentence_chars
        self._model = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_model(self):
        if self._model is None:
            try:
                from funasr import AutoModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "paraformer 后端需要 funasr：pip install funasr modelscope torch"
                ) from exc
            kwargs = dict(
                model=self.model_id,
                device=self._resolve_device(),
                disable_update=True,
                disable_pbar=True,
                disable_log=True,
            )
            if self.punc_model:
                kwargs["punc_model"] = self.punc_model
            self._model = AutoModel(**kwargs)
        return self._model

    def transcribe(
        self,
        audio: np.ndarray | str,
        sample_rate: int,
        offset: float = 0.0,
    ) -> list[ASRSegment]:
        model = self._ensure_model()
        tmp_path: str | None = None
        if isinstance(audio, np.ndarray):
            # FunASR 对内存数组的采样率与 dtype 假设较隐晦，落临时 wav 最稳
            from ..preprocess.audio import write_wav

            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            write_wav(tmp_path, audio, sample_rate)
            payload = tmp_path
        else:
            payload = str(audio)

        try:
            return self._generate(model, payload, offset)
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    def _generate(self, model, payload: str, offset: float) -> list[ASRSegment]:
        from .postprocess import align_tokens, restore_punctuation, tokens_to_segments

        kwargs = dict(input=payload, batch_size_s=self.batch_size_s, pred_timestamp=True)
        if self.hotword:
            kwargs["hotword"] = self.hotword
        result = model.generate(**kwargs)
        if not result:
            return []

        item = result[0] if isinstance(result, (list, tuple)) else result
        return self._parse_item(item, offset)

    def _parse_item(self, item: dict, offset: float) -> list[ASRSegment]:
        """把 FunASR 单条返回体解析为句级片段（批推理时逐项复用）。"""
        from .postprocess import align_tokens, restore_punctuation, tokens_to_segments

        # 情形一：挂了标点模型，funasr 会直接给出句级 sentence_info
        sentences = item.get("sentence_info") or []
        if sentences:
            segments: list[ASRSegment] = []
            for sent in sentences:
                text = normalize_text(str(sent.get("text", "")))
                if not text:
                    continue
                start_ms = float(sent.get("start", 0))
                end_ms = float(sent.get("end", 0))
                start = start_ms / 1000.0 + offset
                end = end_ms / 1000.0 + offset
                stamps = sent.get("timestamp") or [
                    stamp for stamp in (item.get("timestamp") or [])
                    if isinstance(stamp, (list, tuple)) and len(stamp) >= 2
                    and start_ms <= float(stamp[0]) <= float(stamp[1]) <= end_ms
                ]
                tokens = align_tokens(text, stamps, allow_interpolation=False)
                words = [
                    {"text": char, "start": round(lo + offset, 3), "end": round(hi + offset, 3)}
                    for char, lo, hi in tokens
                ]
                segments.append(ASRSegment(
                    start=start, end=max(end, start + 0.05), text=text, words=words,
                    timestamp_source="asr_timestamp" if words else "",
                ))
            return segments

        # 情形二：只有整块文本 + 逐字时间戳，按停顿切句
        text = normalize_text(str(item.get("text", "")))
        if not text:
            return []
        stamps = item.get("timestamp") or []
        segments = tokens_to_segments(
            text,
            stamps,
            offset=offset,
            pause_s=self.sentence_pause_s,
            max_chars=self.max_sentence_chars,
            punct_pause_s=self.punct_pause_s,
        )
        if not segments:
            # 无时间戳（某些导出不带 predictor）时退化为单片段，时长按音频长度
            segments = [ASRSegment(start=offset, end=offset + 0.05, text=text)]
        if self.punctuation:
            segments = restore_punctuation(segments)
        return segments



# --------------------------------------------------------------------------- #
# SenseVoice（FunASR 多语言识别，E5 的第二个对比模型）
# --------------------------------------------------------------------------- #
_SENSE_TAG = re.compile(r"<\|[^|]*\|>")


class SenseVoiceASR:
    """FunASR SenseVoiceSmall 后端。

    常规 `transcribe` 使用无时间戳的路径。因此每块只给出一条
    覆盖整块时长的片段，句子粒度退化为分块粒度。CER 仍然可比（整篇拼接后
    与粒度无关），但断句、话轮、跨角色句这类指标不能与 Paraformer 直接比，
    E5 的结论只落在 CER 上。
    """

    name = "sensevoice"

    def __init__(self, model_id: str = "iic/SenseVoiceSmall", device: str = "auto",
                 punctuation: bool = True) -> None:
        self.model_id = model_id
        self.device = device
        self.punctuation = punctuation
        self._model = None

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_model(self):
        if self._model is None:
            try:
                from funasr import AutoModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "sensevoice 后端需要 funasr：pip install funasr modelscope torch"
                ) from exc
            self._model = AutoModel(
                model=self.model_id,
                device=self._resolve_device(),
                disable_update=True,
                disable_pbar=True,
                disable_log=True,
            )
        return self._model

    def transcribe(self, audio, sample_rate: int, offset: float = 0.0) -> list[ASRSegment]:
        from ..preprocess.audio import temp_wav

        model = self._ensure_model()
        if isinstance(audio, str):
            payload, duration = audio, 0.0
        else:
            duration = len(audio) / float(sample_rate)
            with temp_wav(audio, sample_rate) as path:
                result = model.generate(input=path, language="zh", use_itn=False)
            return self._segments(result, offset, duration)

        result = model.generate(input=payload, language="zh", use_itn=False)
        return self._segments(result, offset, duration)

    def transcribe_timed(self, audio: np.ndarray, sample_rate: int, offset: float) -> list[ASRSegment]:
        """Use FunASR's CTC timestamps for a local alignment cross-check."""
        result = self._ensure_model().generate(
            input=audio, fs=sample_rate, language="zh", use_itn=False, output_timestamp=True,
        )
        item = result[0] if result else {}
        tokens, times = item.get("words") or [], item.get("timestamp") or []
        if not tokens or len(tokens) != len(times):
            return []
        words = [{"text": str(token), "start": round(offset + start / 1000, 3),
                  "end": round(offset + end / 1000, 3)}
                 for token, (start, end) in zip(tokens, times)]
        return [ASRSegment(
            words[0]["start"], words[-1]["end"], "".join(w["text"] for w in words),
            words=words, timestamp_source="sensevoice_ctc",
        )]

    def _segments(self, result, offset: float, duration: float) -> list[ASRSegment]:
        from .postprocess import restore_punctuation

        if not result:
            return []
        item = result[0] if isinstance(result, (list, tuple)) else result
        raw = str(item.get("text", "")) if isinstance(item, dict) else str(item)
        text = normalize_text(_SENSE_TAG.sub("", raw))
        if not text:
            return []
        # 无词级时间戳：整块给一条片段，时长取音频实际长度（至少 0.05 s）
        span = max(0.05, duration)
        segments = [ASRSegment(start=offset, end=offset + span, text=text, speaker=None)]
        if self.punctuation:
            segments = restore_punctuation(segments)
        return segments


# --------------------------------------------------------------------------- #
# Whisper（faster-whisper）
# --------------------------------------------------------------------------- #
class WhisperASR:
    """faster-whisper 后端，用于 E5 的模型对比。"""

    name = "whisper"

    def __init__(self, model_size: str = "small", device: str = "auto", language: str = "zh",
                 compute_type: str | None = None) -> None:
        self.model_size = model_size
        self.device = device
        self.language = language
        self.compute_type = compute_type
        self._model = None
        self.device_used: str | None = None
        self.device_note: str = ""

    def _ensure_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "whisper 后端需要 faster-whisper：pip install faster-whisper"
                ) from exc
            device = self.device
            if device == "auto":
                try:
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
            compute = self.compute_type or ("float16" if device == "cuda" else "int8")
            if str(device).startswith("cuda"):
                _add_torch_dll_dir()
            try:
                self._model = WhisperModel(self.model_size, device=device,
                                           compute_type=compute)
            except Exception as exc:
                if not str(device).startswith("cuda"):
                    raise
                # ctranslate2 的 CUDA 需要 cuBLAS/cuDNN。torch 的 wheel 里自带这些
                # DLL，但不在 PATH 上，报错是 "unsupported device cuda:0"。
                # 先补 torch/lib 再试一次（实测有效），仍失败才退 CPU 并记录原因。
                _add_torch_dll_dir()
                try:
                    self._model = WhisperModel(self.model_size, device="cuda",
                                               compute_type=compute)
                except Exception:
                    self.device_note = (
                        f"CUDA 不可用（{exc}）；已补 torch/lib 重试仍失败，"
                        "whisper 退回 CPU/int8（速度慢，仅保证可跑）"
                    )
                    self._model = WhisperModel(self.model_size, device="cpu",
                                               compute_type="int8")
                    device = "cpu"
            self.device_used = device
        return self._model

    def transcribe(
        self,
        audio: np.ndarray | str,
        sample_rate: int,
        offset: float = 0.0,
    ) -> list[ASRSegment]:
        model = self._ensure_model()
        tmp_path = None
        if isinstance(audio, np.ndarray):
            from ..preprocess.audio import write_wav

            fd, tmp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            write_wav(tmp_path, audio, sample_rate)
            source = tmp_path
        else:
            source = str(audio)

        try:
            segments, _info = model.transcribe(
                source,
                language=self.language,
                vad_filter=False,
                word_timestamps=True,
                beam_size=5,
            )
            out: list[ASRSegment] = []
            for seg in segments:
                text = normalize_text(seg.text)
                if not text:
                    continue
                out.append(
                    ASRSegment(
                        start=float(seg.start) + offset,
                        end=float(seg.end) + offset,
                        text=text,
                        confidence=float(np.exp(seg.avg_logprob)) if seg.avg_logprob is not None else 1.0,
                    )
                )
            return out
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Qwen3-ASR（transformers 原生 Qwen3ASRForConditionalGeneration）
# --------------------------------------------------------------------------- #
# 句末标点：中文 + ASCII（模型输出可能混用）
_SENT_END_RE = re.compile(r"(?<=[。！？!?；;…])")
# 分句时允许再切的次级标点（长句兜底）
_CLAUSE_END_RE = re.compile(r"(?<=[，,、：:])")


def _voiced_len(text: str) -> int:
    """统计"要发声的字"数：去掉标点与空白（口径与对齐层一致）。"""
    from .postprocess import SILENT_CHARS

    return sum(1 for ch in text if ch not in SILENT_CHARS)


class Qwen3ASRBackend:
    """Qwen3-ASR 识别后端（0.6B / 1.7B 同构）。

    与 Paraformer 的差别（P2 实测口径，2026-11-22）：

    * **只出字，不出时间戳**。Qwen3-ASR 的 generate 只返回文本，
      词级时间要另挂 `Qwen3-ForcedAligner-0.6B`。本类默认不挂：
      主链 `alignment.backend=acoustic` 会用能量活动把字落到时间轴上，
      与 P1c 最终 words 的来源（`timestamp_source=acoustic_activity`）一致。
      设 `aligner_dir` 后才走真实强制对齐。
    * **句界来自标点**。模型自带标点，按 `。！？；` 切句；没有标点时整窗一句，
      由下游 `punctuation` 补标点。
    * **必须分窗**。第三方实测整段喂长音频会退化，这里按 `max_window_s`
      在能量最低点切开，不重叠（文本去重比时间戳去重更容易出错）。

    显存（RTX 4060 8 GB 实测见 reports/mtd_p2_评审.md）：
    0.6B bf16 权重 ~1.2 GB，30 s 窗峰值远低于 8 GB。
    """

    name = "qwen3_asr"

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        *,
        max_window_s: float = 45.0,
        max_new_tokens: int = 1024,
        language: str = "Chinese",
        dtype: str = "bfloat16",
        context: str = "",
        max_sentence_chars: int = 60,
        aligner_dir: str = "",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_window_s = float(max_window_s)
        self.max_new_tokens = int(max_new_tokens)
        self.language = language
        self.dtype = dtype
        self.context = context or ""
        self.max_sentence_chars = int(max_sentence_chars)
        self.aligner_dir = aligner_dir or ""
        self._model = None
        self._processor = None
        self._aligner = None
        self.peak_vram_mb = 0.0
        self.n_windows = 0

    # -- 装载 ------------------------------------------------------------- #
    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _torch_dtype(self):
        import torch

        table = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        return table.get(str(self.dtype).lower(), torch.bfloat16)

    def _ensure_model(self):
        if self._model is not None:
            return self._model, self._processor
        try:
            from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "qwen3_asr 后端需要 transformers>=5.20（原生 Qwen3ASR）："
                "pip install -U transformers"
            ) from exc
        device = self._resolve_device()
        torch_dtype = self._torch_dtype() if device != "cpu" else None
        kwargs = dict(dtype=torch_dtype) if torch_dtype is not None else {}
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = Qwen3ASRForConditionalGeneration.from_pretrained(
            self.model_id, **kwargs,
        ).to(device).eval()
        self.device_used = device
        return self._model, self._processor

    def unload(self) -> None:
        """放掉权重（8 GB 卡上留给别的模型用）。"""
        import gc

        self._model = None
        self._processor = None
        self._aligner = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass

    def _note_vram(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                mb = torch.cuda.max_memory_allocated() / 1024 ** 2
                self.peak_vram_mb = max(self.peak_vram_mb, float(mb))
        except Exception:  # pragma: no cover
            pass

    # -- 主入口 ----------------------------------------------------------- #
    def transcribe(
        self,
        audio: np.ndarray | str,
        sample_rate: int,
        offset: float = 0.0,
    ) -> list[ASRSegment]:
        arr = self._as_array(audio, sample_rate)
        if arr.size == 0:
            return []
        windows = self._windows(arr, sample_rate)
        self.n_windows += len(windows)
        out: list[ASRSegment] = []
        for lo, hi in windows:
            clip = arr[int(round(lo * sample_rate)):int(round(hi * sample_rate))]
            if clip.size < int(0.05 * sample_rate):
                continue
            text = self._recognize(clip, sample_rate)
            if not text:
                continue
            pieces = self._sentences(text)
            if not pieces:
                continue
            words = self._align(pieces, clip, sample_rate, lo + offset) if self.aligner_dir else None
            out.extend(self._pack(pieces, lo + offset, hi + offset, words))
        return out

    # -- 内部：输入整理 --------------------------------------------------- #
    @staticmethod
    def _as_array(audio: np.ndarray | str, sample_rate: int) -> np.ndarray:
        if isinstance(audio, str):
            from ..preprocess.audio import decode

            return decode(audio, sample_rate).astype(np.float32)
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sample_rate != 16000 and arr.size:
            # Qwen3-ASR 的特征提取器只吃 16 kHz；非 16 k 时线性重采样（非默认路径）
            n = int(round(arr.size * 16000 / float(sample_rate)))
            arr = np.interp(
                np.linspace(0, arr.size - 1, n, dtype=np.float64),
                np.arange(arr.size, dtype=np.float64), arr,
            ).astype(np.float32)
        return arr

    def _windows(self, arr: np.ndarray, sample_rate: int) -> list[tuple[float, float]]:
        """按 max_window_s 切窗，边界落在能量最低的帧（不重叠）。"""
        dur = arr.size / float(sample_rate)
        if dur <= self.max_window_s:
            return [(0.0, dur)]
        from ..preprocess.audio import frame_energy_db

        hop = 0.02
        energy = frame_energy_db(arr, int(0.025 * sample_rate), int(hop * sample_rate))
        bounds = [0.0]
        target = self.max_window_s
        while target < dur - 1.0:
            center = int(target / hop)
            half = int(2.0 / hop)          # ±2 s 搜索静音点
            lo = max(1, center - half)
            hi = min(energy.size - 1, center + half)
            idx = int(np.argmin(energy[lo:hi + 1])) + lo if hi > lo else center
            cut = float(idx) * hop
            if cut <= bounds[-1] + 1.0:
                cut = float(target)
            bounds.append(min(cut, dur))
            target = bounds[-1] + self.max_window_s
        bounds.append(dur)
        return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    # -- 内部：识别 ------------------------------------------------------- #
    def _build_inputs(self, clip: np.ndarray, sample_rate: int):
        """优先用官方封装（可强制语言），模板不支持 assistant 预填时退回手工模板。"""
        model, processor = self._ensure_model()
        kwargs = {"audio": clip, "sampling_rate": sample_rate}
        if self.context:
            kwargs["prompt"] = self.context
        if self.language:
            kwargs["language"] = self.language
        try:
            return processor.apply_transcription_request(**kwargs)
        except Exception as exc:  # 部分权重的 chat_template 不渲染 assistant 预填
            import logging

            logging.getLogger(__name__).info(
                "apply_transcription_request 不可用（%s），改用手工 chat 模板（语言交给模型自检）",
                type(exc).__name__,
            )
            content = [{"type": "audio", "audio": clip}]
            messages = []
            if self.context:
                messages.append({"role": "system", "content": [{"type": "text", "text": self.context}]})
            messages.append({"role": "user", "content": content})
            return processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            )

    def _recognize(self, clip: np.ndarray, sample_rate: int) -> str:
        model, processor = self._ensure_model()
        import torch

        inputs = self._build_inputs(clip, sample_rate)
        device = self.device_used
        inputs = {
            key: (val.to(device, dtype=model.dtype) if torch.is_floating_point(val) else val.to(device))
            for key, val in inputs.items()
        }
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        self._note_vram()
        text = processor.decode(out, return_format="transcription_only")
        if isinstance(text, (list, tuple)):
            text = text[0] if text else ""
        return normalize_text(str(text or ""))

    # -- 内部：分句与时间分配 --------------------------------------------- #
    def _sentences(self, text: str) -> list[str]:
        """按句末标点切句，过短碎片并入相邻句，超长句在逗号处再切。"""
        raw = [p.strip() for p in _SENT_END_RE.split(text) if p and p.strip()]
        pieces: list[str] = []
        for part in raw:
            prev = pieces[-1] if pieces else ""
            # "对。""好。" 这类应答不并回上一句：上一句是问句时，下一条大概率是
            # 学生的短答，并进去会让后面的字级时间被摊薄，角色也跟着错。
            if prev and _voiced_len(part) <= 2 and prev[-1] not in "？！?!" \
                    and _voiced_len(prev) + _voiced_len(part) <= self.max_sentence_chars:
                pieces[-1] += part
            else:
                pieces.append(part)
        out: list[str] = []
        for part in pieces:
            if _voiced_len(part) <= self.max_sentence_chars:
                out.append(part)
                continue
            buf = ""
            for clause in _CLAUSE_END_RE.split(part):
                if not clause:
                    continue
                if buf and _voiced_len(buf) + _voiced_len(clause) > self.max_sentence_chars:
                    out.append(buf)
                    buf = clause
                else:
                    buf += clause
            if buf:
                out.append(buf)
        return out

    def _pack(self, pieces: list[str], lo: float, hi: float,
              words: list[dict] | None = None) -> list[ASRSegment]:
        """把句子铺到 [lo, hi]。

        有字级时间戳（ForcedAligner）时按"每个句子的发声字数"顺序取字并**用字的时间
        定句界**——比例摊派在 35 s 的分块里能把一句话的边界推偏好几秒，而 MTD 的
        字归属只容忍 2.5 s。没有字级时间戳时才退回按字数的比例摊派。
        """
        total = sum(max(1, _voiced_len(p)) for p in pieces)
        span = max(0.05, hi - lo)
        out: list[ASRSegment] = []
        acc = 0
        cursor = 0
        for piece in pieces:
            n = max(1, _voiced_len(piece))
            start = lo + span * acc / total
            acc += n
            end = lo + span * acc / total
            seg = ASRSegment(
                start=round(start, 3),
                end=round(max(end, start + 0.05), 3),
                text=piece,
                timestamp_source="",
            )
            if words:
                bucket = words[cursor:cursor + n]
                cursor += n
                if bucket:
                    seg.words = bucket
                    seg.start = round(min(w["start"] for w in bucket), 3)
                    seg.end = round(max(w["end"] for w in bucket), 3)
                    seg.timestamp_source = "forced_aligner"
            out.append(seg)
        if out and not words:
            out[-1].end = round(max(out[-1].start + 0.05, hi), 3)
        return out

    # -- 可选：Qwen3-ForcedAligner 真实字级时间戳 -------------------------- #
    def _align(self, pieces: list[str], clip: np.ndarray, sample_rate: int,
               offset: float) -> list[dict] | None:
        try:
            from transformers import AutoProcessor, Qwen3ASRForTokenClassification
        except ImportError:  # pragma: no cover
            return None
        if self._aligner is None:
            processor = AutoProcessor.from_pretrained(self.aligner_dir)
            model = Qwen3ASRForTokenClassification.from_pretrained(
                self.aligner_dir, dtype=self._torch_dtype() if self.device_used != "cpu" else None,
            ).to(self.device_used).eval()
            self._aligner = (model, processor)
        model, processor = self._aligner
        import torch

        transcript = "".join(pieces)
        inputs, word_lists = processor.prepare_forced_aligner_inputs(
            audio=clip, transcript=transcript, language=self.language, sampling_rate=sample_rate,
        )
        inputs = {
            key: (val.to(self.device_used, dtype=model.dtype) if torch.is_floating_point(val)
                  else val.to(self.device_used))
            for key, val in inputs.items()
        }
        with torch.inference_mode():
            out = model(**inputs)
        stamps = processor.decode_forced_alignment(
            out.logits, inputs["input_ids"], word_lists=word_lists,
            timestamp_token_id=int(getattr(model.config, "timestamp_token_id")),
        )
        self._note_vram()
        first = stamps[0] if isinstance(stamps, (list, tuple)) and stamps else stamps
        words: list[dict] = []
        for item in first or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "")
            start = float(item.get("start_time", 0.0))
            end = float(item.get("end_time", 0.0))
            if text:
                words.append({"text": text, "start": offset + start, "end": offset + end})
        return words or None


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def get_backend(cfg, script: Sequence[dict] | None = None):
    """按配置构造识别后端。"""
    backend = cfg.get_path("asr.backend", "mock")
    if backend == "paraformer":
        return ParaformerASR(
            model_id=cfg.get_path("asr.paraformer_model"),
            device=cfg.get_path("asr.device", "auto"),
            batch_size_s=float(cfg.get_path("asr.batch_size_s", 60.0)),
            hotword=cfg.get_path("asr.hotword", "") or "",
            punctuation=bool(cfg.get_path("asr.punctuation", True)),
            punc_model=cfg.get_path("asr.punc_model", "") or "",
            sentence_pause_s=float(cfg.get_path("asr.sentence_pause_s", 0.35)),
            punct_pause_s=float(cfg.get_path("asr.punct_pause_s", 3.0)),
            max_sentence_chars=int(cfg.get_path("asr.max_sentence_chars", 60)),
        )
    if backend == "sensevoice":
        return SenseVoiceASR(
            model_id=cfg.get_path("asr.sensevoice_model", "iic/SenseVoiceSmall"),
            device=cfg.get_path("asr.device", "auto"),
            punctuation=bool(cfg.get_path("asr.punctuation", True)),
        )
    if backend == "whisper":
        return WhisperASR(
            model_size=cfg.get_path("asr.whisper_model", "small"),
            device=cfg.get_path("asr.device", "auto"),
        )
    return MockASR(
        script=script,
        seed=int(cfg.get_path("project.seed", 0)),
    )

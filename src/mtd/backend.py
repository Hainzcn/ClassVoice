"""MTD 权重加载与长音频滑窗推理。

为什么必须滑窗：模型单次能吃 10 分钟，但整课 42 分钟一次性喂会 (a) 显存和
KV cache 都撑不住，(b) 输出被 ``max_new_tokens`` 截断。滑窗参数默认
10 min + 30 s 重叠——重叠是为了让窗口边界落在句子中间时不丢字，靠"丢弃
本窗前 30 s 内的段"去重（上一窗已经给过）。

依赖全部惰性导入：没装 torch / transformers 时，只有真正调用本模块才会报错，
其余 177 个测试与日常 import 不受影响。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .parse import MTDSegment, parse_mtd_text

DEFAULT_MODEL = "models/modelscope/models/OpenMOSS--MOSS-Transcribe-Diarize"
DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
    "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


def _as_path(model: str) -> str:
    """本地目录直接用；否则交给 from_pretrained 按仓库名解析。"""
    p = Path(model)
    return str(p) if p.exists() else model


class MTDTranscriber:
    """端到端「转写 + 说话人」后端。

    只做三件事：加载、切窗推理、把每窗结果拼成全程时间轴。标签归并交给
    :mod:`src.mtd.merge`，本类不做任何"猜角色"的判断。
    """

    _cache: dict[tuple[str, str, str], "MTDTranscriber"] = {}

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        device: str = "auto",
        dtype: str = "auto",
        window_s: float = 300.0,
        overlap_s: float = 30.0,
        max_new_tokens: int = 4096,
        hotwords: str = "",
        prompt: str = DEFAULT_PROMPT,
        attn: str = "sdpa",
    ) -> None:
        self.model_path = _as_path(model)
        self.device_pref = device
        self.dtype_pref = dtype
        self.window_s = float(window_s)
        self.overlap_s = float(min(overlap_s, max(0.0, window_s / 3)))
        self.max_new_tokens = int(max_new_tokens)
        self.hotwords = hotwords or ""
        self.prompt = prompt
        self.attn = attn
        self._model = None
        self._processor = None
        self._device = "cpu"
        self._dtype = None
        self.peak_vram_mb = 0.0
        self.gen_seconds = 0.0
        self.n_windows = 0
        self.n_splits = 0

    # -- 加载 ------------------------------------------------------------- #
    _shared_key: tuple[str, str, str] | None = None

    @classmethod
    def load(cls, model: str = DEFAULT_MODEL, **kw) -> "MTDTranscriber":
        """按 (模型路径, device, dtype) 复用同一个实例，避免重复进显存。"""
        inst = cls(model, **kw)
        key = (inst.model_path, inst.device_pref, inst.dtype_pref)
        cached = cls._cache.get(key)
        if cached is not None and cached._model is not None:
            # 复用权重，但不能复用上一请求的窗口、热词与解码设置。
            for setting in ("window_s", "overlap_s", "max_new_tokens", "hotwords", "prompt", "attn"):
                setattr(cached, setting, getattr(inst, setting))
            cached.gen_seconds = 0.0
            cached.n_splits = 0
            cached.n_windows = 0
            return cached
        cls._cache[key] = inst
        return inst

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        if self.device_pref in ("auto", ""):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device_pref
        dtype_name = self.dtype_pref
        if dtype_name in ("auto", ""):
            dtype_name = "bfloat16" if device == "cuda" else "float32"
        dtype = getattr(torch, dtype_name, torch.float32)

        self._model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_path, trust_remote_code=True, dtype="auto",
                attn_implementation=self.attn,
            )
            .to(dtype=dtype)
            .to(device)
            .eval()
        )
        self._processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        self._device = device
        self._dtype = dtype

    def unload(self) -> None:
        """显存紧张时主动回收（8 GB 卡上要和别的模型串行）。"""
        import torch

        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- 推理 ------------------------------------------------------------- #
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        offset: float = 0.0,
        duration: float | None = None,
        progress=None,
    ) -> list[MTDSegment]:
        """整段音频 → 段列表（时间为整课绝对时间）。

        ``offset`` / ``duration`` 用于只跑片段（冒烟、调试），切出来的时间戳
        仍然回到整课坐标系，方便和现链输出直接对比。
        """
        import torch

        self._ensure()
        audio = np.asarray(audio, dtype=np.float32)
        if sample_rate != 16000:
            raise ValueError(f"MTD 只接受 16 kHz 输入，实际 {sample_rate}")
        if duration is not None:
            audio = audio[: int(round(duration * sample_rate))]
        total = len(audio) / sample_rate
        if total <= 0:
            return []

        win = self.window_s
        hop = max(1.0, win - self.overlap_s)
        starts = [0.0]
        while starts[-1] + win < total:
            starts.append(starts[-1] + hop)

        out: list[MTDSegment] = []
        self.n_windows = len(starts)
        for i, s in enumerate(starts):
            e = min(total, s + win)
            t0 = time.time()
            segs = self._span(audio, sample_rate, s, e, window=i, offset=offset, depth=0)
            # 去重：本窗前 overlap_s 内的段上一窗已给过
            keep_from = offset + s + (self.overlap_s if i > 0 else 0.0)
            segs = [x for x in segs if x.midpoint >= keep_from or x.start >= keep_from]
            out.extend(segs)
            self.gen_seconds += time.time() - t0
            if progress is not None:
                progress(i + 1, len(starts), len(out))

        if torch.cuda.is_available():
            self.peak_vram_mb = max(
                self.peak_vram_mb, torch.cuda.max_memory_allocated() / 1024**2
            )
        return self._dedupe(out)

    def _span(self, audio: np.ndarray, sample_rate: int, lo: float, hi: float,
              *, window: int, offset: float, depth: int) -> list[MTDSegment]:
        """跑一个时间片；若输出退化成复读，对半切再跑（最多两级）。

        实测：5 min 窗口稳定（RTF 0.35），10 min 窗口在个别段落会陷入复读并
        一直生成到 ``max_new_tokens``——20 分钟才吐一个窗口，比切碎了重跑更贵。
        复读检测放在**生成后**而不是靠惩罚项，是因为这节课本身有大量合法重复
        （"有再来的时候 / 有再青的时候"），加 ``no_repeat_ngram`` 会误伤内容。
        """
        clip = audio[int(round(lo * sample_rate)): int(round(hi * sample_rate))]
        if len(clip) < sample_rate * 0.2:
            return []
        raw, hit_limit = self._generate(clip)
        if self._degenerate(raw, hit_limit):
            if depth < 2 and (hi - lo) >= 100.0:
                mid = 0.5 * (lo + hi)
                self.n_splits += 1
                left = self._span(audio, sample_rate, lo, mid, window=window,
                                  offset=offset, depth=depth + 1)
                right = self._span(audio, sample_rate, mid, hi, window=window,
                                   offset=offset, depth=depth + 1)
                return left + right
            raw = _cut_loop(raw)
        return parse_mtd_text(raw, window=window, offset=offset + lo)

    @staticmethod
    def _degenerate(raw: str, hit_limit: bool) -> bool:
        """长输出 + 尾部同一 20-gram 反复出现 → 判为复读。"""
        if len(raw) < 1200:
            return hit_limit and len(raw) > 600
        tail = raw[-3000:]
        grams = [tail[i:i + 20] for i in range(0, max(1, len(tail) - 20), 7)]
        if not grams:
            return False
        top = max(grams.count(g) for g in grams)
        return bool(hit_limit) or top >= 4

    def _generate(self, clip: np.ndarray) -> tuple[str, bool]:
        import torch

        prompt = self.prompt + (f"热词提示：{self.hotwords}" if self.hotwords else "")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": clip},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=text, audio=[clip])
        inputs = {k: (v.to(self._device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        gen = out[:, inputs["input_ids"].shape[1]:]
        hit_limit = int(gen.shape[1]) >= self.max_new_tokens - 2
        raw = self._processor.tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
        return raw, hit_limit

    @staticmethod
    def _dedupe(segs: list[MTDSegment]) -> list[MTDSegment]:
        """同一时间段只留一条（重叠区偶发双份）。"""
        out: list[MTDSegment] = []
        for s in sorted(segs, key=lambda x: (x.start, x.end)):
            if out:
                cur = out[-1]
                iou_start = max(cur.start, s.start)
                iou_end = min(cur.end, s.end)
                inter = max(0.0, iou_end - iou_start)
                union = max(cur.end, s.end) - min(cur.start, s.start)
                if union > 0 and inter / union > 0.8 and cur.text == s.text:
                    continue
            out.append(s)
        return out


def _cut_loop(raw: str) -> str:
    """在复读开始处截断：找到最短的"被重复的后缀"起点，保留其前的内容。"""
    n = len(raw)
    for size in range(20, 400, 10):
        if n < 3 * size:
            continue
        tail = raw[-size:]
        cnt = raw.count(tail)
        if cnt >= 3:
            first = raw.find(tail)
            return raw[: first + size]
    return raw[: max(400, int(n * 0.5))]

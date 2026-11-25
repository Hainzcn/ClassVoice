"""Nemotron-3-Diarization 适配器：10 ms 帧级分人 + 同时发声区。

为什么选它（2026-11-22 在 HuggingFace 上核对）：24.2 万下载 / 847 收藏 / 非 gated /
许可允许商用，训练集含 AISHELL-4 与 AliMeeting（普通话会议）。本机
`transformers 5.20.2` 已注册 `nemotron3_diarization`，**不需要任何新依赖**——
之前为 pyannote 建的隔离 venv 因此删掉了。

三条实测行为，决定了这里的所有实现细节（见 `reports/mtd_p3_诊断.md`）：

1. **每帧最多一个人**。8 路是 softmax 式的，两路同时 ≥0.5 在本课上只有 6 帧
   （0.007%）。所以"重叠"只能按两路同时过阈值算，且必须先把通道映射到角色。
2. **slot 编号跨窗会漂**。同一节课里窗 4/5 是 `teacher=slot1`，窗 6 又回到
   `teacher=slot0`，所以映射必须**逐窗**做，不能全局做一次。
3. **空闲 slot 常驻 0.4 上下**（slot 0/1 各有 ~20% 的帧 >0.4）。用"任意两路 ≥0.4"
   统计重叠会得到 14%，虚高 100 倍。必须先按已知角色区间做 8×8 指派。

没有 `turns` 时无法映射，这里**返回空并显式说明**，而不是拿"任意两路"凑一个数——
错误的 overlap 掩码会把正常语音从 DER 分母里挪走，读数好看但结论是错的。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from .rttm import Turn

log = logging.getLogger(__name__)

FRAME_STEP = 0.01          # 10 ms
DEFAULT_MODEL = Path("models/hf/Nemotron-3-Diarization")
EPS = 1e-9


# --------------------------------------------------------------------------- #
# 窗口
# --------------------------------------------------------------------------- #
def windows(n_samples: int, sample_rate: int, win_s: float, hop_s: float) -> list[tuple[int, int]]:
    """起点均匀铺满：窗数 = ceil((n-win)/hop)+1，最大重叠不超过 win-hop，保证无空档。"""
    win, hop = int(win_s * sample_rate), int(hop_s * sample_rate)
    if n_samples <= win:
        return [(0, n_samples)]
    span = n_samples - win
    k = max(1, int(np.ceil(span / hop)))
    return [(int(round(i * span / k)), int(round(i * span / k)) + win) for i in range(k + 1)]


# --------------------------------------------------------------------------- #
# 通道 → 角色指派
# --------------------------------------------------------------------------- #
def assign_slots(probs: np.ndarray, teacher: np.ndarray, student: np.ndarray) -> tuple[int, int, float]:
    """在 8 路 slot 里挑一对 (teacher, student)，最大化两个角色区间内的均值差。

    返回 ``(-1, -1, 0.0)`` 表示证据不足（某角色区间太短，或所有组合都没有正 margin），
    调用方应沿用上一个窗口的映射。
    """
    if teacher.sum() < 30 or student.sum() < 10:   # <0.3 s 老师 / <0.1 s 学生
        return -1, -1, 0.0
    mt = probs[teacher].mean(0)
    ms = probs[student].mean(0)
    best: tuple[float, int, int] = (-1e9, -1, -1)
    for i in range(probs.shape[1]):
        for j in range(probs.shape[1]):
            if i == j:
                continue
            score = float(mt[i] + ms[j] - mt[j] - ms[i])
            if score > best[0]:
                best = (score, i, j)
    if best[0] <= 0:
        return -1, -1, 0.0
    return best[1], best[2], best[0]


def role_masks(turns: Sequence[Turn], n_frames: int, teacher: str | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """把 turns 展开成 teacher / student 的逐帧布尔掩码。"""
    t_mask = np.zeros(n_frames, bool)
    s_mask = np.zeros(n_frames, bool)
    if not turns:
        return t_mask, s_mask
    if teacher is None:
        # 没有显式指定时取总时长最长的说话人
        durs: dict[str, float] = {}
        for t in turns:
            durs[t.speaker] = durs.get(t.speaker, 0.0) + t.duration
        teacher = max(durs, key=durs.get) if durs else None
    for t in turns:
        lo = max(0, int(round(t.start / FRAME_STEP)))
        hi = min(n_frames, int(round(t.end / FRAME_STEP)))
        if hi <= lo:
            continue
        if t.speaker == teacher:
            t_mask[lo:hi] = True
        else:
            s_mask[lo:hi] = True
    return t_mask, s_mask


# --------------------------------------------------------------------------- #
# 主类
# --------------------------------------------------------------------------- #
class NemotronDiarizer:
    """帧级分人。``frame_probs`` 出 8 路原始概率，``map_to_roles`` 映射成两路。"""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL, device: str = "auto",
                 win_s: float = 300.0, hop_s: float = 290.0, thresh: float = 0.5,
                 min_duration_s: float = 0.1, merge_gap_s: float = 0.2) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.win_s = win_s
        self.hop_s = hop_s
        self.thresh = thresh
        self.min_duration_s = min_duration_s
        self.merge_gap_s = merge_gap_s
        self._proc = None
        self._model = None
        self._dev = None
        # 最近一次 detect 的帧级原始统计（未经最小时长过滤）。
        # metrics 里 "0 段重叠" 容易被读成"完全没重叠"，这里给出真实帧数。
        self.last_frame_stats: dict | None = None
        # frame_probs 结果缓存（键 = 音频样本数 + 采样率）：MTD 轨道里边界复核
        # 与重叠统计对同一份音频各要一遍 8 路概率，缓存后 24 s 推理只跑一次。
        self._prob_cache: tuple | None = None

    # ---------------- 加载 ---------------- #
    def _ensure(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForAudioFrameClassification, AutoProcessor
        except ImportError as exc:  # pragma: no cover
            from ..backends.base import BackendUnavailable

            raise BackendUnavailable(
                "overlap", "nemotron", f"需要 transformers>=5.18: {exc}",
                "pip install -U transformers（5.20.2 已注册 nemotron3_diarization）",
            ) from exc
        if not self.model_dir.exists():
            from ..backends.base import BackendUnavailable

            raise BackendUnavailable(
                "overlap", "nemotron", f"权重目录不存在: {self.model_dir}",
                "hf download nvidia/Nemotron-3-Diarization --local-dir "
                f"{self.model_dir} --include '*.json' '*.safetensors'",
            )
        import torch

        self._proc = AutoProcessor.from_pretrained(str(self.model_dir))
        self._model = AutoModelForAudioFrameClassification.from_pretrained(str(self.model_dir))
        self._model.eval()
        if self.device == "auto":
            self._dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._dev = self.device
        self._model.to(self._dev)

    @property
    def sample_rate(self) -> int:
        self._ensure()
        return int(self._proc.feature_extractor.sampling_rate)

    # ---------------- 推理 ---------------- #
    def frame_probs(self, audio: np.ndarray, sample_rate: int
                    ) -> tuple[np.ndarray, list[tuple[int, int, np.ndarray]]]:
        """整课 8 路概率 ``(T, 8)``（重叠区两窗平均）+ 逐窗原始结果（带缓存）。"""
        import torch

        cache_key = (int(len(audio)), int(sample_rate))
        if self._prob_cache is not None and self._prob_cache[0] == cache_key:
            return self._prob_cache[1], self._prob_cache[2]
        self._ensure()
        audio = np.asarray(audio, dtype=np.float32)
        n_frames = len(audio) // int(sample_rate * FRAME_STEP)
        total = np.zeros((n_frames + 2, 8), np.float32)
        weight = np.zeros(n_frames + 2, np.float32)
        raws: list[tuple[int, int, np.ndarray]] = []
        for a, b in windows(len(audio), sample_rate, self.win_s, self.hop_s):
            x = audio[a:b]
            inputs = self._proc(x, sampling_rate=sample_rate, return_tensors="pt")
            inputs = {k: (v.to(self._dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self._model(**inputs).logits
            p = torch.sigmoid(logits.float())[0].cpu().numpy()
            f0 = a // int(sample_rate * FRAME_STEP)
            n = min(p.shape[0], (b - a) // int(sample_rate * FRAME_STEP), len(total) - f0)
            if n <= 0:
                continue
            p = p[:n].astype(np.float32)
            total[f0:f0 + n] += p
            weight[f0:f0 + n] += 1.0
            raws.append((f0, f0 + n, p))
        weight[weight == 0] = 1.0
        probs_out = total[:n_frames] / weight[:n_frames, None]
        self._prob_cache = (cache_key, probs_out, raws)
        return probs_out, raws

    def map_to_roles(self, raws: list[tuple[int, int, np.ndarray]], turns: Sequence[Turn],
                     n_frames: int, teacher: str | None = None,
                     trace: list | None = None) -> np.ndarray:
        """逐窗指派 slot → (teacher, student)，还原整课两路概率 ``(T, 2)``。

        ``trace`` 传入列表时，逐窗追加 ``(窗号, teacher_slot, student_slot, margin)``，
        便于脚本打印诊断（slot 编号跨窗会漂，这是唯一能看见它漂移的地方）。
        """
        t_mask, s_mask = role_masks(turns, n_frames, teacher)
        total = np.zeros((n_frames, 2), np.float32)
        weight = np.zeros(n_frames, np.float32)
        prev: tuple[int, int] | None = None
        for wi, (f0, f1, p) in enumerate(raws):
            i, j, margin = assign_slots(p, t_mask[f0:f1], s_mask[f0:f1])
            carried = i < 0
            if carried:
                if prev is None:
                    log.warning("窗 %d 角色证据不足且无前窗映射，跳过", wi)
                    if trace is not None:
                        trace.append((wi, -1, -1, 0.0))
                    continue
                i, j = prev
            else:
                prev = (i, j)
                log.debug("窗 %d: teacher=slot%d student=slot%d margin %+.2f", wi, i, j, margin)
            if trace is not None:
                trace.append((wi, i, j, margin, carried))
            n = min(f1 - f0, p.shape[0], n_frames - f0)
            if n <= 0:
                continue
            total[f0:f0 + n] += p[:n][:, [i, j]]
            weight[f0:f0 + n] += 1.0
        weight[weight == 0] = 1.0
        return total / weight[:, None]

    # ---------------- 重叠区 ---------------- #
    def detect(self, audio: np.ndarray, sample_rate: int, *, turns: Sequence[Turn] | None = None,
               teacher: str | None = None) -> list:
        """两路同时过阈值的连续帧 → ``OverlapRegion`` 列表。

        没有 ``turns`` 就无法把 slot 映射到角色，直接返回空（见模块 docstring 第 3 条）。
        """
        from .overlap import OverlapRegion, merge_overlap_regions

        if sample_rate != 16000:
            from ..backends.base import CapabilityError

            raise CapabilityError("Nemotron 分人要求 16 kHz")
        if not turns:
            log.warning("没有 turns，无法把 slot 映射到角色，跳过重叠检测")
            return []
        audio = np.asarray(audio, dtype=np.float32)
        n_frames = len(audio) // int(sample_rate * FRAME_STEP)
        probs8, raws = self.frame_probs(audio, sample_rate)
        probs = self.map_to_roles(raws, turns, n_frames, teacher)
        active = probs >= self.thresh
        both = active.all(1)
        speech = int(active.any(1).sum())
        self.last_frame_stats = {
            "frames": int(len(both)),
            "speech_frames": speech,
            "both_frames": int(both.sum()),
            "both_seconds": round(float(both.sum()) * FRAME_STEP, 3),
            "ratio_of_speech": round(float(both.sum()) / max(1, speech), 5),
            "teacher_frames": int(active[:, 0].sum()),
            "student_frames": int(active[:, 1].sum()),
        }
        return self.regions_from(probs, turns, teacher)

    def regions_from(self, probs: np.ndarray, turns: Sequence[Turn] | None = None,
                     teacher: str | None = None) -> list:
        """从两路概率切连续重叠区（与推理解耦，便于单测）。"""
        from .overlap import OverlapRegion, merge_overlap_regions

        both = (probs >= self.thresh).all(1)
        out: list[OverlapRegion] = []
        start = None
        # 留 1e-6 容差：10 帧 × 0.01 s 在浮点下是 0.09999999999999999，
        # 严格 >= 0.1 会漏掉"恰好 0.1 s"的段（项目里踩过一次同类坑）。
        floor = self.min_duration_s - 1e-6
        for k, v in enumerate(both):
            if v and start is None:
                start = k
            elif not v and start is not None:
                if (k - start) * FRAME_STEP >= floor:
                    out.append(OverlapRegion(start * FRAME_STEP, k * FRAME_STEP))
                start = None
        if start is not None and (len(both) - start) * FRAME_STEP >= floor:
            out.append(OverlapRegion(start * FRAME_STEP, len(both) * FRAME_STEP))
        out = merge_overlap_regions(out, self.merge_gap_s, floor)
        if turns:
            from .overlap import HeuristicOverlapDetector

            return HeuristicOverlapDetector._attach_speakers(out, turns)
        return out

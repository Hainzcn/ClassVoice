"""M2 端点检测：自适应噪声门限的能量/ZCR 检测，以及 FSMN-VAD 适配器。

能量法作为零依赖基线，其门限随局部噪声底自适应，避免固定阈值在
不同教室声学条件下的失配；FSMN-VAD 在配置中切换启用。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.ndimage import median_filter

from ..preprocess.audio import frame_energy_db, frame_signal, zero_crossing_rate

EPS = 1e-12


@dataclass
class SpeechRegion:
    """一段连续语音。"""

    start: float
    end: float
    mean_energy_db: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def merge_regions(regions: list[SpeechRegion], min_gap_s: float = 0.0) -> list[SpeechRegion]:
    """按时间排序并合并间隔小于 min_gap_s 的区间。"""
    if not regions:
        return []
    ordered = sorted(regions, key=lambda r: r.start)
    merged = [SpeechRegion(ordered[0].start, ordered[0].end, ordered[0].mean_energy_db)]
    for region in ordered[1:]:
        last = merged[-1]
        if region.start - last.end <= min_gap_s:
            last.end = max(last.end, region.end)
            last.mean_energy_db = (last.mean_energy_db + region.mean_energy_db) / 2.0
        else:
            merged.append(SpeechRegion(region.start, region.end, region.mean_energy_db))
    return merged


def regions_to_mask(regions: list[SpeechRegion], n_frames: int, hop_s: float) -> np.ndarray:
    """把区间转为帧级布尔掩码。"""
    mask = np.zeros(n_frames, dtype=bool)
    for region in regions:
        lo = max(0, int(round(region.start / hop_s)))
        hi = min(n_frames, int(round(region.end / hop_s)))
        if hi > lo:
            mask[lo:hi] = True
    return mask


def speech_coverage(regions: list[SpeechRegion], total_s: float) -> float:
    if total_s <= 0:
        return 0.0
    return float(sum(r.duration for r in merge_regions(regions)) / total_s)


def _runs_to_regions(mask: np.ndarray, hop_s: float, energy_db: np.ndarray) -> list[SpeechRegion]:
    """布尔掩码 -> 区间列表。"""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    regions: list[SpeechRegion] = []
    for s, e in zip(starts, ends):
        lo = max(0, s)
        hi = min(len(energy_db), e)
        mean_e = float(np.mean(energy_db[lo:hi])) if hi > lo else 0.0
        regions.append(SpeechRegion(s * hop_s, e * hop_s, mean_e))
    return regions


# --------------------------------------------------------------------------- #
# 能量 / ZCR 检测
# --------------------------------------------------------------------------- #
def energy_vad(
    audio: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    energy_threshold_db: float = 8.0,
    noise_block_s: float = 2.0,
    noise_percentile: float = 10.0,
    floor_cap_db: float = 3.0,
    zcr_max: float = 0.35,
    strong_energy_margin_db: float = 6.0,
    min_speech_ms: float = 150.0,
    min_gap_ms: float = 250.0,
    pad_ms: float = 100.0,
) -> list[SpeechRegion]:
    """自适应门限的能量 VAD。

    步骤：
        1. 25 ms / 10 ms 分帧，计算帧能量（dB）与过零率；
        2. 按 noise_block_s 分块取分位数作为局部噪声底，块间线性插值；
        3. 判决：能量 > 噪声底 + thr 且（ZCR 不超标 或 能量显著高于门限）；
        4. 中值滤波平滑、填补短间隙、剔除过短区间、两端补白。
    """
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    hop_len = max(1, int(sample_rate * hop_ms / 1000))
    hop_s = hop_len / float(sample_rate)

    energy_db = frame_energy_db(audio, frame_len, hop_len)
    n_frames = energy_db.size
    if n_frames == 0:
        return []

    # --- 局部噪声底 ---
    # 关键点：若按分块分位数估计，全语音的块会把语音能量误当噪声底，
    # 导致门限被抬到语音电平之上、语音被切碎。因此这里取
    #   floor = min(块内分位数, 全局低分位数 + 上限偏移)
    # 即局部估计只允许"更安静"，不允许显著高于录音整体的安静水平。
    block_frames = max(1, int(round(noise_block_s / hop_s)))
    centers: list[float] = []
    floors: list[float] = []
    for lo in range(0, n_frames, block_frames):
        hi = min(n_frames, lo + block_frames)
        centers.append(0.5 * (lo + hi - 1))
        floors.append(float(np.percentile(energy_db[lo:hi], noise_percentile)))
    global_low = float(np.percentile(energy_db, max(2.0, noise_percentile / 2.0)))
    cap = global_low + floor_cap_db
    floors = [min(f, cap) for f in floors]
    if len(centers) > 1:
        noise_floor = np.interp(np.arange(n_frames), centers, floors)
    else:
        noise_floor = np.full(n_frames, floors[0], dtype=np.float64)

    # --- 判决 ---
    threshold = noise_floor + energy_threshold_db
    frames = frame_signal(audio, frame_len, hop_len)
    zcr = zero_crossing_rate(frames)
    strong = energy_db > threshold + strong_energy_margin_db
    speech = (energy_db > threshold) & ((zcr <= zcr_max) | strong)

    # 中值滤波抑制孤立帧抖动（5 帧 = 50 ms）
    speech = median_filter(speech.astype(np.uint8), size=5).astype(bool)
    if not speech.any():
        return []

    regions = _runs_to_regions(speech, hop_s, energy_db)

    # --- 后处理：先按间隙合并，再剔除过短区间，最后两端补白 ---
    # 顺序很重要：若先剔除短区间，原本桥接两个语音段的短促成分被删掉后，
    # 间隙变长、合并失效，反而把连续语音切成碎片。
    regions = merge_regions(regions, min_gap_ms / 1000.0)
    min_speech = min_speech_ms / 1000.0
    regions = [r for r in regions if r.duration >= min_speech]

    pad = pad_ms / 1000.0
    total = len(audio) / float(sample_rate)
    padded = [
        SpeechRegion(max(0.0, r.start - pad), min(total, r.end + pad), r.mean_energy_db)
        for r in regions
    ]
    return merge_regions(padded, 0.0)


# --------------------------------------------------------------------------- #
# FSMN-VAD（FunASR）
# --------------------------------------------------------------------------- #
_FSMN_CACHE: dict[str, object] = {}


def _get_fsmn(model_id: str):
    """按模型 ID 缓存 AutoModel 实例，避免每段音频重复加载。"""
    if model_id in _FSMN_CACHE:
        return _FSMN_CACHE[model_id]
    try:
        from funasr import AutoModel
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
        raise RuntimeError(
            f"fsmn 后端初始化失败（需要 funasr/torch）：{exc}"
        ) from exc
    _FSMN_CACHE[model_id] = AutoModel(
        model=model_id, device="cpu" if not _cuda_available() else "cuda:0",
        disable_update=True, disable_pbar=True, disable_log=True,
    )
    return _FSMN_CACHE[model_id]


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def fsmn_vad(audio: np.ndarray, sample_rate: int, model_id: str) -> list[SpeechRegion]:
    """调用 FSMN-VAD（经 FunASR 加载 ModelScope 权重）。

    返回格式（实测 funasr 1.4.27）：
        [{'key': ..., 'value': [[start_ms, end_ms], ...]}]
    """
    if sample_rate != 16000:
        raise RuntimeError("FSMN-VAD 仅支持 16 kHz 输入")

    from ..preprocess.audio import temp_wav

    model = _get_fsmn(model_id)
    with temp_wav(audio, sample_rate) as wav_path:
        result = model.generate(input=wav_path)

    if not result:
        return []
    item = result[0] if isinstance(result, (list, tuple)) else result
    raw = item.get("value") if isinstance(item, dict) else None
    if raw is None:
        raw = item.get("text") if isinstance(item, dict) else None
    if not raw:
        return []

    regions: list[SpeechRegion] = []
    for pair in raw:
        start = float(pair[0]) / 1000.0
        end = float(pair[1]) / 1000.0
        if end > start:
            regions.append(SpeechRegion(start, end, 0.0))
    return merge_regions(regions, 0.0)


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def detect_speech(
    audio: np.ndarray,
    sample_rate: int,
    cfg,
    backend: str | None = None,
) -> list[SpeechRegion]:
    """按配置选择 VAD 后端。"""
    backend = backend or cfg.get_path("vad.backend", "energy")
    if backend == "fsmn":
        regions = fsmn_vad(audio, sample_rate, cfg.get_path("vad.fsmn_model"))
        # FSMN 结果为语音块边界，仍需按统一规则补白与合并
        pad = float(cfg.get_path("vad.pad_ms", 100)) / 1000.0
        total = len(audio) / float(sample_rate)
        regions = merge_regions(
            [SpeechRegion(max(0.0, r.start - pad), min(total, r.end + pad)) for r in regions],
            float(cfg.get_path("vad.min_gap_ms", 250)) / 1000.0,
        )
        return regions

    return energy_vad(
        audio,
        sample_rate,
        frame_ms=float(cfg.get_path("vad.frame_ms", 25.0)),
        hop_ms=float(cfg.get_path("vad.hop_ms", 10.0)),
        energy_threshold_db=float(cfg.get_path("vad.energy_threshold_db", 8.0)),
        noise_block_s=float(cfg.get_path("vad.noise_block_s", 2.0)),
        noise_percentile=float(cfg.get_path("vad.noise_percentile", 10.0)),
        zcr_max=float(cfg.get_path("vad.zcr_max", 0.35)),
        strong_energy_margin_db=float(cfg.get_path("vad.strong_energy_margin_db", 6.0)),
        min_speech_ms=float(cfg.get_path("vad.min_speech_ms", 150.0)),
        min_gap_ms=float(cfg.get_path("vad.min_gap_ms", 250.0)),
        pad_ms=float(cfg.get_path("vad.pad_ms", 100.0)),
    )

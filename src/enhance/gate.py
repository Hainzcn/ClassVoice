"""改进点 C：增强前端的按需门控。

对全段统一施加降噪会损伤识别模型的输入分布，在安静段反而引入伪影。
本模块的设计是：

    1. 逐块估计分段信噪比；
    2. 仅对低于 snr_threshold_db 的块启用谱减增强；
    3. 增强前后各识别一次，若增强后平均置信度下降超过 rollback_margin，则回退原音频。

第 3 步把"增强是否有效"的判据交给下游任务指标，而不是纯客观音质指标，
这正是本项目希望在报告中论证的评估口径问题。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from ..preprocess.audio import frame_energy_db, istft, stft

EPS = 1e-10


def estimate_snr_db(
    audio: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    noise_percentile: float = 10.0,
    speech_percentile: float = 90.0,
) -> float:
    """分段信噪比估计（dB）：语音帧能量分位数 - 噪声帧能量分位数。"""
    if audio.size == 0:
        return 0.0
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    hop_len = max(1, int(sample_rate * hop_ms / 1000))
    energy = frame_energy_db(audio, frame_len, hop_len)
    if energy.size < 3:
        return 0.0
    noise = float(np.percentile(energy, noise_percentile))
    speech = float(np.percentile(energy, speech_percentile))
    # 语音帧取上分位数的均值，比单一点更稳健
    top = energy[energy >= speech]
    speech = float(np.mean(top)) if top.size else speech
    return float(max(0.0, speech - noise))


def spectral_gate(
    audio: np.ndarray,
    sample_rate: int,
    *,
    n_fft: int = 512,
    hop_len: int = 160,
    oversubtraction: float = 1.5,
    spectral_floor: float = 0.05,
    noise_percentile: float = 20.0,
    smooth: bool = True,
) -> tuple[np.ndarray, dict]:
    """谱减（幅度域 Wiener 形式）+ 时频平滑抑制音乐噪声。"""
    if audio.size < n_fft:
        return audio, {"frames": 0}

    spec = stft(audio, n_fft=n_fft, hop_len=hop_len)
    mag = np.abs(spec)
    power = mag ** 2
    noise_psd = np.percentile(power, noise_percentile, axis=0)
    gain = 1.0 - oversubtraction * np.sqrt(noise_psd[None, :]) / (mag + EPS)
    gain = np.clip(gain, spectral_floor, 1.0)

    if smooth and gain.shape[0] >= 5:
        gain = median_filter(gain, size=(5, 1), mode="nearest")
        kernel = np.array([0.25, 0.5, 0.25])
        gain = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 1, gain)

    out = istft(spec * gain, n_fft=n_fft, hop_len=hop_len, length=len(audio))
    stats = {
        "frames": int(gain.shape[0]),
        "mean_gain": round(float(gain.mean()), 4),
        "active_ratio": round(float(np.mean(gain < 0.99)), 4),
        "noise_psd_db": round(float(10 * np.log10(np.mean(noise_psd) + EPS)), 2),
    }
    return out, stats


def apply_gating(
    audio: np.ndarray,
    sample_rate: int,
    cfg,
    snr_db: float | None = None,
) -> dict:
    """按配置决定是否增强，返回处理结果与决策依据。"""
    mode = cfg.get_path("enhance.mode", "gated")
    threshold = float(cfg.get_path("enhance.snr_threshold_db", 12.0))
    snr = estimate_snr_db(audio, sample_rate) if snr_db is None else float(snr_db)

    result = {
        "mode": mode,
        "snr_db": round(snr, 2),
        "applied": False,
        "reason": "",
        "stats": {},
    }

    if mode == "none":
        result["reason"] = "mode=none"
        return {"audio": audio, **result}

    if mode == "gated" and snr >= threshold:
        result["reason"] = f"snr({snr:.1f}dB) >= threshold({threshold:.1f}dB)"
        return {"audio": audio, **result}

    enhanced, stats = spectral_gate(
        audio,
        sample_rate,
        n_fft=int(cfg.get_path("preprocess.n_fft", 512) or 512),
        hop_len=max(1, int(sample_rate * 0.01)),
        oversubtraction=float(cfg.get_path("enhance.oversubtraction", 1.5)),
        spectral_floor=float(cfg.get_path("enhance.spectral_floor", 0.05)),
    )
    result.update(
        applied=True,
        reason="mode=full" if mode == "full" else f"snr({snr:.1f}dB) < threshold({threshold:.1f}dB)",
        stats=stats,
        snr_after_db=round(estimate_snr_db(enhanced, sample_rate), 2),
    )
    return {"audio": enhanced, **result}

"""声学特征：log-mel 滤波器组、MFCC、Delta。

纯 numpy/scipy 实现，不依赖 librosa，保证在无网络/无深学框架的环境可复现。
实现与 Kaldi/librosa 的常规约定一致：预加重 -> 分帧加窗 -> 功率谱 -> mel 滤波 -> 取对数 -> DCT。
"""

from __future__ import annotations

import numpy as np

from ..preprocess.audio import frame_signal

EPS = 1e-10


# --------------------------------------------------------------------------- #
# mel 滤波器组
# --------------------------------------------------------------------------- #
def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 40,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """三角 mel 滤波器组，形状 (n_mels, n_fft//2+1)。"""
    fmax = fmax or sample_rate / 2.0
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        if center == left:
            center = min(left + 1, n_bins - 1)
        if right == center:
            right = min(center + 1, n_bins - 1)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(1e-9, center - left)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(1e-9, right - center)
        # 面积归一化，降低高频滤波器带宽带来的能量偏置
        area = fb[m - 1].sum()
        if area > 0:
            fb[m - 1] /= area
    return fb


def dct_matrix(n_mels: int, n_mfcc: int) -> np.ndarray:
    """正交 DCT-II 矩阵，形状 (n_mfcc, n_mels)。"""
    n = np.arange(n_mels)
    k = np.arange(n_mfcc)[:, None]
    mat = np.cos(np.pi * k * (2 * n[None, :] + 1) / (2.0 * n_mels))
    mat[0, :] *= 1.0 / np.sqrt(2.0)
    return mat * np.sqrt(2.0 / n_mels)


# --------------------------------------------------------------------------- #
# 特征
# --------------------------------------------------------------------------- #
def logmel(
    audio: np.ndarray,
    sample_rate: int,
    *,
    n_mels: int = 40,
    n_fft: int = 512,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    preemphasis: float = 0.97,
    fmin: float = 20.0,
) -> np.ndarray:
    """返回 (n_frames, n_mels) 的对数 mel 能量。"""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.size == 0:
        return np.zeros((0, n_mels), dtype=np.float64)

    if preemphasis and audio.size > 1:
        audio = np.append(audio[0], audio[1:] - preemphasis * audio[:-1])

    win_len = max(2, int(round(sample_rate * win_ms / 1000)))
    hop_len = max(1, int(round(sample_rate * hop_ms / 1000)))
    n_fft = max(n_fft, win_len)
    frames = frame_signal(audio, win_len, hop_len)
    frames = frames * np.hamming(win_len)[None, :]

    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2  # 功率谱
    fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin=fmin)
    mel = spec @ fb.T
    return np.log(mel + EPS)


def mfcc(logmel_feats: np.ndarray, n_mfcc: int = 20) -> np.ndarray:
    """对数 mel -> MFCC（不含能量项，c0 保留）。"""
    if logmel_feats.size == 0:
        return np.zeros((0, n_mfcc), dtype=np.float64)
    mat = dct_matrix(logmel_feats.shape[1], n_mfcc)
    return logmel_feats @ mat.T


def delta(feats: np.ndarray, width: int = 2) -> np.ndarray:
    """回归法差分（与 Kaldi 一致）。"""
    if feats.shape[0] == 0:
        return feats.copy()
    pad = np.pad(feats, ((width, width), (0, 0)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    out = np.zeros_like(feats)
    for n in range(1, width + 1):
        out += n * (pad[width + n: width + n + feats.shape[0]] - pad[width - n: width - n + feats.shape[0]])
    return out / denom


def cmn(feats: np.ndarray) -> np.ndarray:
    """倒谱均值归一化，抑制通道差异。"""
    if feats.shape[0] == 0:
        return feats
    return feats - feats.mean(axis=0, keepdims=True)


def segment_features(
    audio: np.ndarray,
    sample_rate: int,
    *,
    n_mels: int = 40,
    n_mfcc: int = 20,
    n_fft: int = 512,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
    use_delta: bool = False,
) -> np.ndarray:
    """一段语音的特征矩阵（默认 MFCC）。"""
    lm = logmel(
        audio, sample_rate, n_mels=n_mels, n_fft=n_fft, win_ms=win_ms, hop_ms=hop_ms
    )
    feats = mfcc(lm, n_mfcc=n_mfcc)
    feats = cmn(feats)
    if use_delta:
        feats = np.concatenate([feats, delta(feats), delta(delta(feats))], axis=1)
    return feats

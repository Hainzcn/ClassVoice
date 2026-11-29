"""M1 预处理层：解码、重采样、响度归一化、静音裁边。

只依赖 ffmpeg 命令行与 numpy/scipy：不引入 soundfile/libsndfile，
从而对 mp3 / m4a / wav / flac / mp4 等容器保持一致行为（PLAN 4.2 M1 选型理由）。
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.io import wavfile

EPS = 1e-12


class AudioError(RuntimeError):
    """音频解码或格式相关的错误。"""


@dataclass
class AudioInfo:
    path: str
    sample_rate: int
    duration_s: float
    channels: int
    codec: str
    bit_rate: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# ffmpeg / ffprobe
# --------------------------------------------------------------------------- #
def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioError("未找到 ffmpeg，请安装并加入 PATH")
    return exe


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise AudioError("未找到 ffprobe，请安装并加入 PATH")
    return exe


def probe(path: str | Path) -> AudioInfo:
    """读取容器信息。"""
    path = Path(path)
    if not path.exists():
        raise AudioError(f"音频文件不存在: {path}")
    if path.suffix.lower() == ".wav" and shutil.which("ffprobe") is None:
        # PCM/浮点 WAV 可直接读头与采样；无 FFmpeg 的机器也能跑合成集成测试。
        try:
            rate, samples = wavfile.read(str(path), mmap=False)
            return AudioInfo(str(path), int(rate), len(samples) / float(rate),
                             1 if samples.ndim == 1 else int(samples.shape[1]),
                             "wav", int(rate * samples.dtype.itemsize * 8 * (1 if samples.ndim == 1 else samples.shape[1])))
        except (ValueError, OSError) as exc:
            raise AudioError(f"WAV 读取失败: {path}") from exc
    cmd = [
        _ffprobe(), "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels,codec_name,bit_rate:format=duration",
        "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise AudioError(f"ffprobe 失败: {out.stderr.strip()[:300]}")
    payload = json.loads(out.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise AudioError(f"文件中没有音频流: {path}")
    stream = streams[0]
    duration = float(payload.get("format", {}).get("duration") or 0.0)
    return AudioInfo(
        path=str(path),
        sample_rate=int(stream.get("sample_rate") or 0),
        duration_s=duration,
        channels=int(stream.get("channels") or 1),
        codec=str(stream.get("codec_name") or "unknown"),
        bit_rate=int(stream["bit_rate"]) if stream.get("bit_rate") else None,
    )


def decode(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """解码为 float32 单通道 [-1, 1]，长度 = duration * sample_rate。"""
    if Path(path).suffix.lower() == ".wav" and shutil.which("ffmpeg") is None:
        import math
        from scipy.signal import resample_poly
        audio, rate = read_wav(path)
        if rate != sample_rate:
            factor = math.gcd(rate, sample_rate)
            audio = resample_poly(audio, sample_rate // factor, rate // factor)
        if not audio.size:
            raise AudioError(f"解码结果为空: {path}")
        return np.clip(audio, -1., 1.).astype(np.float32)
    cmd = [
        _ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(int(sample_rate)), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg 解码失败: {proc.stderr.decode('utf-8', 'ignore')[:300]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise AudioError(f"解码结果为空: {path}")
    return np.clip(audio, -1.0, 1.0)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """写 16 bit PCM wav，用于中间产物与人工试听。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0)
    wavfile.write(path, int(sample_rate), (pcm * 32767.0).astype(np.int16))
    return path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, int(sr)


@contextlib.contextmanager
def temp_wav(audio: np.ndarray, sample_rate: int) -> Iterator[str]:
    """把内存音频写成临时 wav，供只接受文件路径的第三方模型使用。

    用法：with temp_wav(audio, sr) as path: model(input=path)
    """
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        write_wav(path, audio, sample_rate)
        yield path
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# 基础测量
# --------------------------------------------------------------------------- #
def duration_s(audio: np.ndarray, sample_rate: int) -> float:
    return float(len(audio)) / float(sample_rate)


def rms_db(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -120.0
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(audio, dtype=np.float64))) + EPS))


def peak_db(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -120.0
    return float(20.0 * np.log10(float(np.max(np.abs(audio))) + EPS))


def frame_signal(audio: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """分帧，返回 (n_frames, frame_len)；不足一帧的尾部丢弃。"""
    frame_len = int(frame_len)
    hop_len = int(hop_len)
    if audio.size < frame_len:
        return audio[np.newaxis, :].astype(np.float64)
    n_frames = 1 + (audio.size - frame_len) // hop_len
    idx = np.arange(frame_len)[np.newaxis, :] + hop_len * np.arange(n_frames)[:, np.newaxis]
    return audio[idx].astype(np.float64)


def frame_energy_db(audio: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    frames = frame_signal(audio, frame_len, hop_len)
    energy = np.mean(np.square(frames), axis=1)
    return 10.0 * np.log10(energy + EPS)


def zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    signs = np.sign(frames)
    diff = np.abs(np.diff(signs, axis=1))
    return np.mean(diff > 0, axis=1)


# --------------------------------------------------------------------------- #
# 响度归一化与静音裁边
# --------------------------------------------------------------------------- #
def normalize_loudness(
    audio: np.ndarray,
    target_db: float = -23.0,
    peak_limit_db: float = -1.0,
) -> np.ndarray:
    """RMS 目标响度归一化，并按峰值上限限幅。

    课堂录音的录音电平差异极大（手机贴讲台 vs 教室后方），
    统一到同一 RMS 目标可让后续 VAD 的绝对门限具备可比性。
    """
    current = rms_db(audio)
    if current <= -100:  # 全静音，不做增益
        return audio
    gain_db = target_db - current
    gain = 10.0 ** (gain_db / 20.0)
    out = audio * gain
    peak = peak_db(out)
    if peak > peak_limit_db:
        out = out * (10.0 ** ((peak_limit_db - peak) / 20.0))
    return out.astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -45.0,
    tail_s: float = 0.3,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> tuple[np.ndarray, float]:
    """裁掉首尾低于门限的部分。

    Returns:
        (裁剪后的音频, 起始偏移秒数)
    """
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    hop_len = max(1, int(sample_rate * hop_ms / 1000))
    energy = frame_energy_db(audio, frame_len, hop_len)
    active = np.flatnonzero(energy > threshold_db)
    if active.size == 0:
        return audio, 0.0
    tail = int(tail_s * sample_rate)
    start = max(0, active[0] * hop_len - tail)
    end = min(audio.size, active[-1] * hop_len + frame_len + tail)
    return audio[start:end], start / float(sample_rate)


def preprocess(
    path: str | Path,
    sample_rate: int = 16000,
    *,
    target_loudness_db: float = -23.0,
    peak_limit_db: float = -1.0,
    trim: bool = True,
    trim_threshold_db: float = -45.0,
    trim_tail_s: float = 0.3,
    cache_dir: str | Path | None = None,
) -> dict:
    """完整预处理：解码 -> 响度归一化 -> 静音裁边（可选）。

    Returns:
        dict: audio / sample_rate / offset_s / info / stats
    """
    info = probe(path)
    audio = decode(path, sample_rate)
    audio = normalize_loudness(audio, target_loudness_db, peak_limit_db)

    offset = 0.0
    if trim:
        audio, offset = trim_silence(
            audio, sample_rate, trim_threshold_db, trim_tail_s
        )

    if cache_dir is not None:
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_path = out_dir / (Path(path).stem + f"_{sample_rate}.wav")
        write_wav(wav_path, audio, sample_rate)
    else:
        wav_path = None

    return {
        "audio": audio,
        "sample_rate": sample_rate,
        "offset_s": offset,
        "info": info.to_dict(),
        "stats": {
            "duration_s": duration_s(audio, sample_rate),
            "rms_db": rms_db(audio),
            "peak_db": peak_db(audio),
        },
        "wav_path": str(wav_path) if wav_path else None,
    }


# --------------------------------------------------------------------------- #
# STFT（供改进点 C 的谱减增强复用）
# --------------------------------------------------------------------------- #
def _analysis_window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft).astype(np.float64)


def stft(audio: np.ndarray, n_fft: int = 512, hop_len: int = 160) -> np.ndarray:
    """短时傅里叶变换，返回复数谱 [n_frames, n_fft//2+1]（居中补零）。"""
    window = _analysis_window(n_fft)
    pad = n_fft // 2
    padded = np.concatenate([np.zeros(pad), audio.astype(np.float64), np.zeros(pad + n_fft)])
    n_frames = 1 + (len(padded) - n_fft) // hop_len
    idx = np.arange(n_fft)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return np.fft.rfft(padded[idx] * window[None, :], n=n_fft, axis=1)


def istft(
    spec: np.ndarray,
    n_fft: int = 512,
    hop_len: int = 160,
    length: int | None = None,
) -> np.ndarray:
    """OLA 重建；按窗平方和归一化，实现 stft 的近似逆变换。"""
    window = _analysis_window(n_fft)
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * window[None, :]
    total = hop_len * (spec.shape[0] - 1) + n_fft
    out = np.zeros(total, dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    for i in range(spec.shape[0]):
        start = i * hop_len
        out[start:start + n_fft] += frames[i]
        norm[start:start + n_fft] += window ** 2
    norm[norm < 1e-8] = 1.0
    out = out / norm
    out = out[n_fft // 2:]
    if length is not None:
        out = out[:length]
    return out.astype(np.float32)

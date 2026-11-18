"""为 E4 噪声鲁棒性实验生成不同信噪比的音频变体。

噪声来源优先使用 `--noise-dir`（建议 ESC-50 或自采教室底噪），
缺省时使用合成底噪（空调嗡声 + 宽带噪声 + 50 Hz 工频），保证流程可先跑通。

时间轴不变，因此参考 RTTM / 台词脚本 / VAD 区间直接复制，
文件名追加 `_snr{N}` 后缀，供 run_experiments.py --exp E4 分组。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.signal import iirpeak, lfilter, resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess.audio import read_wav, rms_db, write_wav  # noqa: E402


def synthetic_noise(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / sr
    white = rng.standard_normal(n)
    b, a = iirpeak(120 / (sr / 2), Q=0.6)
    low = lfilter(b, a, white)
    low = low / (np.max(np.abs(low)) or 1.0)
    mains = 0.2 * np.sin(2 * np.pi * 50 * t) + 0.08 * np.sin(2 * np.pi * 150 * t)
    noise = 0.7 * low + 0.3 * white / (np.std(white) or 1.0) + mains
    return noise / (np.sqrt(np.mean(noise ** 2)) or 1.0)


def load_noise_bank(noise_dir: Path, sr: int) -> list[np.ndarray]:
    clips: list[np.ndarray] = []
    for path in sorted(noise_dir.rglob("*.wav")):
        audio, clip_sr = read_wav(path)
        if clip_sr != sr:
            audio = resample_poly(audio, sr, clip_sr).astype(np.float32)
        if audio.size > sr // 2:
            clips.append(audio)
    return clips


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """按语音有效功率对齐噪声电平后叠加。"""
    speech_power = np.mean(speech ** 2) + 1e-12
    noise_power = np.mean(noise ** 2) + 1e-12
    target = speech_power / (10 ** (snr_db / 10.0))
    scaled = noise * np.sqrt(target / noise_power)
    mixed = speech + scaled
    peak = float(np.max(np.abs(mixed))) or 1.0
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    return mixed.astype(np.float32)


def build(in_dir: Path, out_dir: Path, snrs: list[float], noise_dir: Path | None, seed: int = 0) -> list[Path]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = load_noise_bank(noise_dir, 16000) if noise_dir else []
    written: list[Path] = []

    for wav in sorted(in_dir.glob("*.wav")):
        speech, sr = read_wav(wav)
        for snr in snrs:
            if bank:
                clip = bank[int(rng.integers(len(bank)))]
                reps = int(np.ceil(len(speech) / len(clip)))
                noise = np.tile(clip, reps)[: len(speech)]
            else:
                noise = synthetic_noise(len(speech), sr, rng)
            mixed = mix_at_snr(speech, noise, snr)
            target = out_dir / f"{wav.stem}_snr{int(snr):02d}.wav"
            write_wav(target, mixed, sr)
            for suffix in (".rttm", ".script.json", ".vad.json"):
                src = wav.with_suffix(suffix)
                if src.exists():
                    shutil.copyfile(src, target.with_suffix(suffix))
            written.append(target)
            print(f"{wav.name} -> {target.name} (SNR {snr} dB, 原始 {rms_db(speech):.1f} dBFS)")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="生成不同信噪比的加噪音频（E4 用）")
    parser.add_argument("--in", dest="in_dir", default="data/real", help="原始音频目录")
    parser.add_argument("--out", default="data/noisy", help="输出目录")
    parser.add_argument("--snr", default="0,5,10,15", help="逗号分隔的信噪比列表")
    parser.add_argument("--noise-dir", default=None, help="噪声素材目录（ESC-50 等）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    snrs = [float(x) for x in args.snr.split(",") if x.strip()]
    build(Path(args.in_dir), Path(args.out), snrs,
          Path(args.noise_dir) if args.noise_dir else None, args.seed)


if __name__ == "__main__":
    main()

"""生成合成课堂录音，用于流水线联调、单元测试与演示。

为什么需要它：真实课堂录音涉及教师授权与隐私（PLAN 风险 P1），在拿到授权
之前，工程联调必须有一条确定性强、可复现的输入。合成器按课堂节奏构造
教师讲授（8–25 s）、学生应答（1.5–6 s）、停顿与底噪，并同时输出
参考 RTTM、参考 VAD 区间与台词脚本，使评测代码可以先于真实数据完成验证。

注意：合成音频只用于验证工程与评测流程，其绝对指标不代表真实场景性能。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import iirpeak, lfilter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess.audio import write_wav  # noqa: E402
from src.speaker.rttm import Turn, write_rttm  # noqa: E402

SR = 16000

# 教师与学生的“音色”参数：(基频, 三个共振峰, 语速音节/秒)
VOICES = [
    (108.0, (720, 1220, 2560), 4.6),   # 教师：低沉、语速稳
    (196.0, (450, 1900, 2700), 5.2),   # 学生A
    (232.0, (620, 2100, 2900), 5.6),   # 学生B
    (168.0, (520, 1650, 2450), 5.0),   # 学生C
]

TEACHER_LINES = [
    "我们上节课讨论了短时傅里叶变换的基本性质",
    "大家注意这个窗长的选择会直接影响时间分辨率和频率分辨率",
    "如果窗太长频率分辨率高但是时间定位会变模糊",
    "所以实际系统里一般取二十到三十毫秒作为分析窗",
    "接下来我们看语音端点检测在课堂录音里的作用",
    "这段录音里教师讲授占了大部分时间学生的应答比较短",
    "我们先把语音区间找出来再按说话人切换点切开",
    "切分点一定要落在静音处否则识别结果会出现截断",
    "这个思路和自适应分块的做法是一致的",
    "下面请大家看屏幕上的这段波形",
]
STUDENT_LINES = [
    "老师我觉得这里应该是频率分辨率更高",
    "是不是因为窗函数主瓣变窄了",
    "我理解的是短窗能看到更快的音强变化",
    "那如果噪声很大的时候端点检测会不会失效",
    "老师这个公式里的参数是怎么确定的",
    "我觉得可以先用长窗再做平滑处理",
]
QUESTION_LINES = [
    "有没有同学能说一下为什么窗长会影响时间分辨率",
    "大家想一想如果信噪比很低端点检测会出现什么问题",
    "这里为什么要把切分点放在能量极小值处呢",
    "谁能解释一下倒谱均值归一化的作用是什么",
]


def _syllable_envelope(n: int, sr: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """按音节构造幅度包络：每个音节 cos² 起落，随机强弱与短间隙。"""
    env = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        syl = max(1, int(sr * (1.0 / rate) * rng.uniform(0.75, 1.25)))
        end = min(n, pos + syl)
        seg = np.linspace(0, np.pi, end - pos)
        amp = rng.uniform(0.55, 1.0)
        # 保留 30% 的音节间能量底：真实语音短时能量在音节间下跌约 10 dB，不归零
        env[pos:end] = amp * (0.30 + 0.70 * np.sin(seg) ** 2)
        pos = end
        if rng.random() < 0.10:            # 音节点间偶发短间隙
            gap = int(sr * rng.uniform(0.02, 0.04))
            pos = min(n, pos + gap)
    return env


def synth_speech(
    duration: float,
    voice_idx: int,
    rng: np.random.Generator,
    sr: int = SR,
) -> np.ndarray:
    """合成一段类语音信号：谐波源 + 三项共振峰滤波 + 音节包络。"""
    f0, formants, rate = VOICES[voice_idx % len(VOICES)]
    n = int(duration * sr)
    t = np.arange(n) / sr

    # 基频缓慢起伏，避免完全平稳的谐波造成不自然
    f0_track = f0 * (1.0 + 0.06 * np.sin(2 * np.pi * 0.7 * rng.random() * t + rng.uniform(0, 6.28)))
    phase = 2 * np.pi * np.cumsum(f0_track) / sr
    source = np.zeros(n)
    for k in range(1, 13):
        if f0 * k > sr / 2 * 0.9:
            break
        source += (1.0 / k) * np.sin(k * phase)

    # 谐波叠加后加一点气声成分，模拟辅音
    source += 0.03 * rng.standard_normal(n)

    out = source.copy()
    for i, fc in enumerate(formants):
        b, a = iirpeak(fc / (sr / 2), Q=7.0 - i * 1.5)
        out += (0.9 - 0.2 * i) * lfilter(b, a, source)

    env = _syllable_envelope(n, sr, rate, rng)
    out *= env
    peak = np.max(np.abs(out)) or 1.0
    return (out / peak * 0.7).astype(np.float32)


def make_script(
    duration: float,
    n_speakers: int,
    rng: np.random.Generator,
) -> list[dict]:
    """按课堂节奏生成台词脚本（时间轴 + 文本 + 说话人）。"""
    script: list[dict] = []
    t = rng.uniform(0.6, 1.4)
    speaker_cycle = list(range(1, n_speakers))
    cycle_pos = 0
    while t < duration - 2.0:
        # 教师讲授段
        is_question = rng.random() < 0.22
        if is_question:
            text = QUESTION_LINES[int(rng.integers(len(QUESTION_LINES)))]
            teacher_dur = 2.0 + len(text) / 4.5
        else:
            text = TEACHER_LINES[int(rng.integers(len(TEACHER_LINES)))]
            teacher_dur = 5.0 + rng.uniform(0, 10.0)
            teacher_dur = min(teacher_dur, duration - t - 1.0)
            if teacher_dur < 2.5:
                break
        teacher_dur = min(teacher_dur, duration - t - 0.5)
        if teacher_dur <= 0.5:
            break
        script.append({
            "start": round(t, 3), "end": round(t + teacher_dur, 3),
            "speaker": "spk1", "text": text, "is_question": is_question,
        })
        t += teacher_dur + rng.uniform(0.35, 1.1)

        # 学生应答（仅在提问后更可能出现长应答）
        if n_speakers > 1 and rng.random() < (0.85 if is_question else 0.5):
            if t >= duration - 1.5:
                break
            spk = speaker_cycle[cycle_pos % len(speaker_cycle)]
            cycle_pos += 1
            text = STUDENT_LINES[int(rng.integers(len(STUDENT_LINES)))]
            ans_dur = min(1.5 + len(text) / 5.0 + rng.uniform(0, 2.0), duration - t - 0.6)
            if ans_dur > 0.6:
                script.append({
                    "start": round(t, 3), "end": round(t + ans_dur, 3),
                    "speaker": f"spk{spk}", "text": text, "is_question": False,
                })
                t += ans_dur + rng.uniform(0.4, 1.6)
    return script


def add_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """叠加教室底噪：低频空调嗡声 + 宽带噪声 + 50 Hz 工频。"""
    n = len(audio)
    t = np.arange(n) / sr
    white = rng.standard_normal(n)
    # 一阶低通模拟空调/投影风扇的频谱倾斜
    b, a = iirpeak(120 / (sr / 2), Q=0.6)
    hum = lfilter(b, a, white)
    hum = hum / (np.max(np.abs(hum)) or 1.0)
    mains = 0.15 * np.sin(2 * np.pi * 50 * t) + 0.06 * np.sin(2 * np.pi * 150 * t)

    speech_power = np.mean(audio ** 2) or 1e-8
    noise = 0.7 * hum + 0.3 * white / (np.std(white) or 1.0) + mains
    noise = noise / (np.sqrt(np.mean(noise ** 2)) or 1.0)
    target_noise_power = speech_power / (10 ** (snr_db / 10.0))
    noise = noise * np.sqrt(target_noise_power)
    mixed = audio + noise.astype(np.float32)
    peak = np.max(np.abs(mixed)) or 1.0
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    return mixed.astype(np.float32)


def build(
    out_dir: str | Path,
    duration: float = 180.0,
    n_speakers: int = 3,
    snr_db: float = 18.0,
    seed: int = 1,
    name: str = "classroom",
) -> dict:
    """生成一段合成课堂录音及全部参考文件。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    script = make_script(duration, n_speakers, rng)
    n = int(duration * SR)
    audio = np.zeros(n, dtype=np.float32)

    for item in script:
        spk_idx = int(item["speaker"].replace("spk", "")) - 1
        seg = synth_speech(item["end"] - item["start"], spk_idx, rng)
        lo = int(item["start"] * SR)
        hi = min(n, lo + len(seg))
        audio[lo:hi] += seg[: hi - lo]

    audio = add_noise(audio, snr_db, rng)
    wav_path = write_wav(out_dir / f"{name}.wav", audio, SR)

    turns = [Turn(start=float(i["start"]), end=float(i["end"]), speaker=i["speaker"]) for i in script]
    rttm_path = write_rttm(out_dir / f"{name}.rttm", turns, file_id=name)

    script_path = out_dir / f"{name}.script.json"
    script_path.write_text(
        json.dumps({"audio": str(wav_path), "snr_db": snr_db, "utterances": script},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    vad_path = out_dir / f"{name}.vad.json"
    vad_path.write_text(
        json.dumps({"regions": [{"start": i["start"], "end": i["end"]} for i in script]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    meta = {
        "wav": str(wav_path),
        "rttm": str(rttm_path),
        "script": str(script_path),
        "vad": str(vad_path),
        "duration_s": duration,
        "n_speakers": n_speakers,
        "snr_db": snr_db,
        "n_utterances": len(script),
    }
    (out_dir / f"{name}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成课堂录音")
    parser.add_argument("--out", default="data/synthetic", help="输出目录")
    parser.add_argument("--name", default="classroom", help="文件基名")
    parser.add_argument("--duration", type=float, default=180.0, help="总时长（秒）")
    parser.add_argument("--speakers", type=int, default=3, help="说话人数（含教师）")
    parser.add_argument("--snr", type=float, default=18.0, help="信噪比（dB）")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    meta = build(args.out, args.duration, args.speakers, args.snr, args.seed, args.name)
    for key, value in meta.items():
        print(f"{key:>14}: {value}")


if __name__ == "__main__":
    main()

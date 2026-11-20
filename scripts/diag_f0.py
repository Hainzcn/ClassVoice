"""诊断：逐簇估计基频中位数，看说话人划分有没有把同一个人劈成几簇。

不依赖真源。用法：

    python scripts/diag_f0.py --audio work/L6_congcong/L6_congcong_16000.wav \
        --transcript outputs/L6_reseg/transcript.json

判读：
  - 两簇 f0 中位数差 < 20 Hz 且都在同一性别区间 → 很可能是同一个人被劈开；
  - 某一簇的 f0 分布很宽（p10–p90 超过 80 Hz）→ 簇内混了不止一个人；
  - 只有 f0 不足以定案（同性别的不同人也会有相近基频），要配合声纹自洽性
    （`scripts/diag_speakers.py`）与逐句文本一起看。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess.audio import read_wav  # noqa: E402


def median_f0(x: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 400.0,
              win_ms: float = 40.0, hop_ms: float = 10.0) -> float | None:
    win = int(sr * win_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    lo, hi = int(sr / fmax), int(sr / fmin)
    vals: list[float] = []
    hann = np.hanning(win)
    for i in range(0, max(0, len(x) - win), hop):
        frame = x[i:i + win] * hann
        if float(np.sqrt((frame ** 2).mean())) < 1e-3:
            continue
        frame = frame - frame.mean()
        ac = np.correlate(frame, frame, "full")[win - 1:]
        if hi >= len(ac):
            continue
        seg = ac[lo:hi]
        j = int(np.argmax(seg))
        if seg[j] <= 0.3 * ac[0]:
            continue
        vals.append(sr / (lo + j))
    return float(np.median(vals)) if len(vals) > 3 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--min-dur", type=float, default=0.8, help="短于此的句子不参与统计")
    ap.add_argument("--max-dur", type=float, default=10.0, help="超长句只取前 N 秒")
    args = ap.parse_args()

    audio, sr = read_wav(args.audio)
    data = json.loads(Path(args.transcript).read_text(encoding="utf-8", errors="ignore"))
    utts = data["utterances"] if isinstance(data, dict) else data

    per: dict[str, list[float]] = {}
    for u in utts:
        s, e = float(u["start"]), float(u["end"])
        if e - s < args.min_dur:
            continue
        e = min(e, s + args.max_dur)
        f0 = median_f0(audio[int(s * sr):int(e * sr)], sr)
        if f0:
            per.setdefault(str(u.get("speaker") or "?"), []).append(f0)

    print(f"{'簇':6} {'句数':>4} {'f0中位':>7} {'p10':>6} {'p90':>6}  解释")
    meds = {}
    for spk, vals in sorted(per.items()):
        v = np.asarray(vals)
        med = float(np.median(v))
        meds[spk] = med
        span = float(np.percentile(v, 90) - np.percentile(v, 10))
        note = "簇内基频跨度大，可能混了不止一个人" if span > 80 else ""
        print(f"{spk:6} {len(v):>4} {med:>7.0f} {np.percentile(v, 10):>6.0f} "
              f"{np.percentile(v, 90):>6.0f}  {note}")

    ks = list(meds)
    if len(ks) > 1:
        lo, hi = min(meds.values()), max(meds.values())
        near = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:]
                if abs(meds[a] - meds[b]) < 20]
        print()
        if len(near) == len(ks) * (len(ks) - 1) // 2:
            print(f"所有簇的 f0 中位都落在 {lo:.0f}–{hi:.0f} Hz（同一性别区间），"
                  f"基频分不开它们——这一项只能用来判性别，判人要靠声纹与文本。")
        else:
            for a, b in near:
                print(f"提示：{a} 与 {b} 的 f0 中位仅差 {abs(meds[a] - meds[b]):.0f} Hz，"
                      f"不排除是同一个人被劈成两簇")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

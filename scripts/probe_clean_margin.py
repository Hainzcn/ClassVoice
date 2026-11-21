"""切干净以后，声纹还分得开吗？

动机：旧链的段落里常有两把嗓子（一句两人），此时 CAM++ 的整句嵌入是两人的均值，
margin 只有 0.012。MTD 的段落是单人的，如果"切干净就能分开"，那 P1 的路线成立；
如果切干净仍然分不开，才需要 P4 的域内微调。

用法（conda activate torch）：

    python scripts/probe_clean_margin.py --audio data/lecture/L6_congcong.mp3 \
        --start 1020 --dur 300 --mtd reports/mtd_smoke_L6_1020.md

输出：两两余弦的簇内/簇间统计、二聚类 margin、与"时长最大标签"的一致性。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

MTD_ROW = re.compile(
    r"\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]*)\s*\|\s*(S\d+)\s*\|\s*(.+?)\s*\|$"
)


def extract(audio: Path, start: float, dur: float) -> tuple[np.ndarray, int]:
    import soundfile as sf

    tmp = Path(tempfile.mkdtemp(prefix="probe_")) / "clip.wav"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(audio),
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp)],
        check=True,
    )
    audio_arr, sr = sf.read(str(tmp), dtype="float32", always_2d=False)
    return np.asarray(audio_arr, dtype=np.float32), int(sr)


def mtd_spans(md: Path, min_s: float) -> list[tuple[float, float, str]]:
    out = []
    for line in md.read_text(encoding="utf-8").splitlines():
        m = MTD_ROW.match(line)
        if not m:
            continue
        a, b, spk = float(m.group(2)), float(m.group(3) or 0), m.group(4)
        if b - a >= min_s:
            out.append((a, b, spk))
    return out


def chain_spans(run: Path, start: float, dur: float, min_s: float) -> list[tuple[float, float, str]]:
    data = json.loads((run / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    return [
        (u["start"] - start, u["end"] - start, u["speaker"])
        for u in data
        if u["start"] >= start and u["end"] <= start + dur and u["end"] - u["start"] >= min_s
    ]


def cluster2(x: np.ndarray) -> np.ndarray:
    """余弦空间二聚类：取最远的两点做种子，两轮重分配（确定、无随机）。"""
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    sim = x @ x.T
    i, j = np.unravel_index(np.argmin(sim), sim.shape)
    seeds = np.stack([x[i], x[j]])
    for _ in range(5):
        s = x @ seeds.T
        lab = (s[:, 1] > s[:, 0]).astype(int)
        if lab.min() == lab.max():
            break
        seeds = np.stack([x[lab == 0].mean(0), x[lab == 1].mean(0)])
        seeds /= np.linalg.norm(seeds, axis=1, keepdims=True) + 1e-9
    return lab


def report(name: str, embs: np.ndarray, spans: list[tuple[float, float, str]]) -> None:
    from collections import Counter

    x = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
    lab = cluster2(embs)
    sim = x @ x.T
    idx = [(a, b) for a in range(len(lab)) for b in range(a + 1, len(lab))]
    cross = np.array([sim[a, b] for a, b in idx if lab[a] != lab[b]])
    same = np.array([sim[a, b] for a, b in idx if lab[a] == lab[b]])
    c0, c1 = x[lab == 0].mean(0), x[lab == 1].mean(0)
    cos_c = float(c0 @ c1 / (np.linalg.norm(c0) * np.linalg.norm(c1) + 1e-9))
    margin = float(same.mean() - cross.mean()) if len(same) and len(cross) else float("nan")

    dur = Counter()
    for a, b, s in spans:
        dur[s] += b - a
    teacher = max(dur, key=dur.get)
    want_teacher = np.array([s == teacher for _, _, s in spans])
    agree = max(int((lab == 0).__eq__(want_teacher).sum()), int((lab == 1).__eq__(want_teacher).sum()))

    print(f"\n== {name}")
    print(f"段数 {len(lab)}（簇0 {int((lab == 0).sum())} / 簇1 {int((lab == 1).sum())}；"
          f"原始标签 {len(dur)} 个）")
    print(f"簇心余弦 {cos_c:.4f}  簇内均值 {same.mean():.4f}  簇间均值 {cross.mean():.4f}  "
          f"间隔 {margin:+.4f}")
    # 与旧记录"整句级 margin ≈0.012"同口径：每段到两簇心的最优减次优
    sc = x @ np.stack([c0 / np.linalg.norm(c0), c1 / np.linalg.norm(c1)]).T
    per = np.abs(sc[:, 0] - sc[:, 1])
    print(f"每段 |s1-s2|：均值 {per.mean():.4f}  中位 {np.median(per):.4f}  "
          f"最小 {per.min():.4f}  P10 {np.percentile(per, 10):.4f}")
    print(f"与「时长最大标签=老师」一致 {agree}/{len(lab)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--dur", type=float, default=300.0)
    ap.add_argument("--mtd", required=True)
    ap.add_argument("--run", default="outputs/l6_cur_default")
    ap.add_argument("--min-seg", type=float, default=0.8)
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.backends.speaker import build_speaker
    from src.config import load_config

    audio, sr = extract(Path(args.audio), args.start, args.dur)
    cfg = load_config(overrides=["speaker.backend=campplus"])
    embedder = build_speaker(cfg, sr)

    for name, spans in (
        ("MTD 单人段", mtd_spans(Path(args.mtd), args.min_seg)),
        ("现链段落（含并句）", chain_spans(Path(args.run), args.start, args.dur, args.min_seg)),
    ):
        if len(spans) < 4:
            continue
        embs = embedder.embed(audio, sr, [(a, b) for a, b, _ in spans])
        report(name, np.asarray(embs, dtype=np.float64), spans)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

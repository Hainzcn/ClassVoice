# -*- coding: utf-8 -*-
"""P3 第一步：用 Nemotron-3-Diarization 给全课出 10 ms 帧级概率 + 同时发声区表。

三个用途，一次推理全拿到：

1. **重叠区表**（``--regions-out``）：交给 ``scripts/p3_overlap_probe.py`` 算
   「串位字里有多少落在真同时发声区」——这是 P3 的天花板，也是诊断。
2. **帧级概率**（``.npz``）：后面逐字投票的原料。
3. **抢话率**：``backends.overlap`` 一直是 disabled、统计一直 null，这里用真模型补上。

模型行为（实测，见 work/diag/p3_nemotron_sanity.py）：

- 输出 8 路 slot × 10 ms 帧，单窗外人少时**总用 slot 0**（solo1/solo2 都是通道 0），
  所以 slot 编号**不是**角色，跨窗还会漂。这里每窗用已知角色的句区间做 2×2 指派，
  窗内某角色证据不足时沿用上一窗映射。
- 单人零误报、人为叠加 49% 帧判双人 —— 判据成立。

用法::

    conda run -n torch python scripts/p3_diarize.py \
        --run outputs/l6_mtd_p1c --out outputs/p3_diar/l6_mtd_p1c \
        --regions-out reports/p3_osd_regions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess.audio import decode  # noqa: E402

MODEL = ROOT / "models" / "hf" / "Nemotron-3-Diarization"
EPS = 1e-9
CUT_END = 2333.0          # 与评测窗口一致：录音尾部有无关旁白
THRESH = 0.5


# --------------------------------------------------------------------------- #
# 已知角色区间（映射的证据）
# --------------------------------------------------------------------------- #
def role_intervals(run_dir: Path, sr: int, n_samples: int) -> dict[str, np.ndarray]:
    """把 run 的 utterances 展开成 teacher / student 的布尔掩码（10 ms 帧）。"""
    utts = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    n_frames = n_samples // (sr // 100)
    mask = {"teacher": np.zeros(n_frames, bool), "student": np.zeros(n_frames, bool)}
    for u in utts:
        role = "teacher" if u.get("speaker") == "spk1" else "student"
        lo = max(0, int(float(u["start"]) / 0.01))
        hi = min(n_frames, int(float(u["end"]) / 0.01) + 1)
        if hi > lo:
            mask[role][lo:hi] = True
    return mask


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #
def load_model():
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    proc = AutoProcessor.from_pretrained(str(MODEL))
    model = AutoModelForAudioFrameClassification.from_pretrained(str(MODEL))
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    return proc, model, dev


def windows(n_samples: int, sr: int, win_s: float, hop_s: float):
    """起点均匀铺满：窗数 = ceil((n-win)/hop)+1，最大重叠不超过 win-hop，保证无空档。"""
    win, hop = int(win_s * sr), int(hop_s * sr)
    if n_samples <= win:
        yield 0, n_samples
        return
    span = n_samples - win
    k = max(1, int(np.ceil(span / hop)))
    for i in range(k + 1):
        a = int(round(i * span / k))
        yield a, a + win


def infer(proc, model, dev, audio: np.ndarray, sr: int, win_s: float, hop_s: float,
          log=print):
    """逐窗推理 → (T, 8) 概率，重叠区两窗平均。"""
    total = np.zeros((len(audio) // (sr // 100) + 2, 8), np.float32)
    weight = np.zeros(len(total), np.float32)
    raw_windows = []
    for wi, (a, b) in enumerate(windows(len(audio), sr, win_s, hop_s)):
        x = audio[a:b].astype(np.float32)
        inputs = proc(x, sampling_rate=sr, return_tensors="pt")
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        p = torch.sigmoid(logits.float())[0].cpu().numpy()
        f0 = a // (sr // 100)
        n = min(p.shape[0], (b - a) // (sr // 100), len(total) - f0)
        if n <= 0:
            continue
        p = p[:n]
        f1 = f0 + n
        total[f0:f1] += p
        weight[f0:f1] += 1.0
        raw_windows.append((f0, f1, p))
        log(f"  窗 {wi}: {a / sr:7.1f}-{b / sr:7.1f}s  {p.shape[0]} 帧  "
            f"活跃通道 {int((p >= THRESH).sum(0).argmax())}")
    weight[weight == 0] = 1.0
    return total / weight[:, None], raw_windows


# --------------------------------------------------------------------------- #
# 通道 → 角色映射
# --------------------------------------------------------------------------- #
def assign(probs: np.ndarray, mask: dict[str, np.ndarray]) -> tuple[int, int, float]:
    """在 8 路 slot 里挑一对 (teacher, student)，最大化角色区间内的均值差。"""
    t = mask["teacher"][: probs.shape[0]]
    s = mask["student"][: probs.shape[0]]
    if t.sum() < 30 or s.sum() < 10:
        return -1, -1, 0.0
    mt = probs[t].mean(0)
    ms = probs[s].mean(0)
    best = (-1e9, -1, -1)
    for i in range(probs.shape[1]):
        for j in range(probs.shape[1]):
            if i == j:
                continue
            score = float(mt[i] + ms[j] - mt[j] - ms[i])
            if score > best[0]:
                best = (score, i, j)
    return best[1], best[2], best[0]


def map_windows(raw_windows, mask, n_frames: int, log=print):
    """逐窗映射到 (teacher, student) 两路后还原成整课序列。"""
    total = np.zeros((n_frames, 2), np.float32)
    weight = np.zeros(n_frames, np.float32)
    prev = None
    for wi, (f0, f1, p) in enumerate(raw_windows):
        sub = {k: v[f0:f1] for k, v in mask.items()}
        i, j, margin = assign(p, sub)
        if i < 0:
            if prev is None:
                log(f"  窗 {wi}: 角色证据不足且无前窗映射，跳过")
                continue
            i, j = prev
            log(f"  窗 {wi}: 角色证据不足，沿用前窗 slot ({i},{j})")
        else:
            prev = (i, j)
            log(f"  窗 {wi}: teacher=slot{i} student=slot{j} margin {margin:+.2f}")
        n = min(f1 - f0, p.shape[0], len(total) - f0)
        if n <= 0:
            continue
        total[f0:f0 + n] += p[:n][:, [i, j]]
        weight[f0:f0 + n] += 1.0
    weight[weight == 0] = 1.0
    return total / weight[:, None]


# --------------------------------------------------------------------------- #
# 重叠区
# --------------------------------------------------------------------------- #
def regions_from(probs: np.ndarray, thr: float, min_dur: float = 0.10,
                 frame_step: float = 0.01) -> list[dict]:
    """两路同时 ≥thr 的连续帧 → 区间表。"""
    both = (probs >= thr).all(1)
    out, start = [], None
    for k, v in enumerate(both):
        if v and start is None:
            start = k
        elif not v and start is not None:
            if (k - start) * frame_step >= min_dur:
                out.append({"start": round(start * frame_step, 3),
                            "end": round(k * frame_step, 3),
                            "dur": round((k - start) * frame_step, 3)})
            start = None
    if start is not None and (len(both) - start) * frame_step >= min_dur:
        out.append({"start": round(start * frame_step, 3),
                    "end": round(len(both) * frame_step, 3),
                    "dur": round((len(both) - start) * frame_step, 3)})
    return out


def speech_stats(probs: np.ndarray, thr: float) -> dict:
    active = probs >= thr
    any_ = active.any(1)
    both = active.all(1)
    n_speech = int(any_.sum())
    return {
        "frames": int(probs.shape[0]),
        "speech_frames": n_speech,
        "teacher_frames": int(active[:, 0].sum()),
        "student_frames": int(active[:, 1].sum()),
        "overlap_frames": int(both.sum()),
        # 抢话率：同时发声帧 / 有语音的帧
        "overlap_ratio_of_speech": round(float(both.sum()) / max(1, n_speech), 4),
        "student_share": round(float(active[:, 1].sum()) / max(1, n_speech), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(ROOT / "data" / "lecture" / "L6_congcong.mp3"))
    ap.add_argument("--run", default=str(ROOT / "outputs" / "l6_mtd_p1c"),
                    help="映射用的角色来源（取 transcript.json 的 speaker）")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "p3_diar" / "l6_mtd_p1c"))
    ap.add_argument("--regions-out", default=str(ROOT / "reports" / "p3_osd_regions.json"))
    ap.add_argument("--win", type=float, default=300.0)
    ap.add_argument("--hop", type=float, default=290.0)
    ap.add_argument("--thresh", type=float, default=THRESH)
    ap.add_argument("--cut-end", type=float, default=CUT_END)
    ap.add_argument("--max-s", type=float, default=0.0, help="只跑前 N 秒（调试用，0=全课）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("加载模型 ...")
    proc, model, dev = load_model()
    sr = int(proc.feature_extractor.sampling_rate)
    print(f"采样率 {sr} | 设备 {dev}")

    n_keep = int(min(args.cut_end, 1e9) * sr)
    audio = decode(args.audio, sr)
    audio = audio[: min(len(audio), n_keep)]
    if args.max_s > 0:
        audio = audio[: int(args.max_s * sr)]
    n_frames = len(audio) // (sr // 100)
    print(f"音频 {len(audio) / sr:.1f}s → {n_frames} 帧（10 ms）")

    probs8, raw = infer(proc, model, dev, audio, sr, args.win, args.hop)
    mask = role_intervals(Path(args.run), sr, len(audio))

    print("通道 → 角色映射：")
    probs = map_windows(raw, mask, n_frames)

    regions = regions_from(probs, args.thresh)
    stats = speech_stats(probs, args.thresh)
    stats["n_overlap_regions"] = len(regions)
    stats["overlap_seconds"] = round(sum(r["dur"] for r in regions), 2)
    stats["cut_end"] = args.cut_end
    stats["role_source"] = Path(args.run).name

    print("\n=== 全课统计 ===")
    for k, v in stats.items():
        print(f"  {k:24} {v}")

    np.savez_compressed(
        out_dir / "frame_probs.npz",
        probs=probs.astype(np.float32),      # (T, 2) teacher / student
        probs8=probs8.astype(np.float16),    # (T, 8) 原始 slot，便于核查多路/第三人的情况
        frame_step=np.float32(0.01),
        thresh=np.float32(args.thresh),
    )
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    Path(args.regions_out).write_text(
        json.dumps({"cut_end": args.cut_end, "thresh": args.thresh,
                    "source": "nvidia/Nemotron-3-Diarization",
                    "regions": regions}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n写出 {out_dir / 'frame_probs.npz'}")
    print(f"写出 {args.regions_out}（{len(regions)} 段 / {stats['overlap_seconds']} s）")


if __name__ == "__main__":
    main()

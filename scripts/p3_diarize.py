# -*- coding: utf-8 -*-
"""P3 诊断脚本：全课 10 ms 帧级概率 + 同时发声区 + 抢话率。

推理与映射都在 ``src/speaker/nemotron.py``（overlap 后端的同一份实现），
这里只负责落盘与报告——避免"脚本一套、后端一套"漂移。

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess.audio import decode  # noqa: E402
from src.speaker.nemotron import NemotronDiarizer  # noqa: E402
from src.speaker.rttm import Turn  # noqa: E402

CUT_END = 2333.0          # 与评测窗口一致：录音尾部有无关旁白


def turns_of(run_dir: Path, cut: float) -> list[Turn]:
    utts = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    return [Turn(float(u["start"]), float(u["end"]), str(u["speaker"]))
            for u in utts if float(u["start"]) < cut]


def speech_stats(probs: np.ndarray, thr: float) -> dict:
    active = probs >= thr
    n_speech = int(active.any(1).sum())
    both = int(active.all(1).sum())
    return {
        "frames": int(probs.shape[0]),
        "speech_frames": n_speech,
        "teacher_frames": int(active[:, 0].sum()),
        "student_frames": int(active[:, 1].sum()),
        "overlap_frames": both,
        "overlap_ratio_of_speech": round(both / max(1, n_speech), 5),
        "student_share": round(float(active[:, 1].sum()) / max(1, n_speech), 4),
    }


def threshold_table(probs: np.ndarray, levels=(0.2, 0.3, 0.4, 0.5)) -> dict:
    """重叠对阈值极敏感（0.5→0.007%、0.2→0.33%），一次给全，别只报一个数。"""
    out = {}
    for t in levels:
        a = probs >= t
        speech = max(1, int(a.any(1).sum()))
        both = int(a.all(1).sum())
        out[str(t)] = {"both_frames": both, "both_seconds": round(both * 0.01, 2),
                       "ratio_of_speech": round(both / speech, 5)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=str(ROOT / "data" / "lecture" / "L6_congcong.mp3"))
    ap.add_argument("--run", default=str(ROOT / "outputs" / "l6_mtd_p1c"),
                    help="映射用的角色来源（取 transcript.json 的 speaker）")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "p3_diar" / "l6_mtd_p1c"))
    ap.add_argument("--regions-out", default=str(ROOT / "reports" / "p3_osd_regions.json"))
    ap.add_argument("--win", type=float, default=300.0)
    ap.add_argument("--hop", type=float, default=290.0)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--cut-end", type=float, default=CUT_END)
    ap.add_argument("--max-s", type=float, default=0.0, help="只跑前 N 秒（调试用，0=全课）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run)

    diar = NemotronDiarizer(win_s=args.win, hop_s=args.hop, thresh=args.thresh,
                            min_duration_s=0.1)
    print("加载模型 ...")
    diar._ensure()
    sr = diar.sample_rate
    print(f"采样率 {sr} | 设备 {diar._dev}")

    audio = decode(args.audio, sr)[: int(args.cut_end * sr)]
    if args.max_s > 0:
        audio = audio[: int(args.max_s * sr)]
    n_frames = len(audio) // int(sr * 0.01)
    print(f"音频 {len(audio) / sr:.1f}s → {n_frames} 帧（10 ms）")

    turns = turns_of(run_dir, args.cut_end)
    teacher = (json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
               .get("summary", {}).get("teacher")) if (run_dir / "metrics.json").exists() else None

    probs8, raws = diar.frame_probs(audio, sr)
    print("通道 → 角色映射：")
    trace: list = []
    probs = diar.map_to_roles(raws, turns, n_frames, teacher=teacher, trace=trace)
    for wi, i, j, margin, carried in trace:
        if i < 0:
            print(f"  窗 {wi}: 证据不足且无前窗映射，跳过")
        else:
            span = f"{raws[wi][0] * 0.01:6.1f}-{raws[wi][1] * 0.01:6.1f}s" if wi < len(raws) else "?"
            print(f"  窗 {wi} ({span}): teacher=slot{i} student=slot{j}"
                  f" margin {margin:+.2f}{'（沿用前窗）' if carried else ''}")

    regions = diar.regions_from(probs, turns, teacher)
    stats = speech_stats(probs, args.thresh)
    stats.update({
        "n_overlap_regions": len(regions),
        "overlap_seconds": round(sum(r.duration for r in regions), 2),
        "thresholds": threshold_table(probs),
        "cut_end": args.cut_end,
        "role_source": run_dir.name,
        "teacher": teacher,
    })

    print("\n=== 全课统计 ===")
    for k in ("frames", "speech_frames", "teacher_frames", "student_frames",
              "overlap_frames", "overlap_ratio_of_speech", "student_share",
              "n_overlap_regions", "overlap_seconds"):
        print(f"  {k:24} {stats[k]}")
    print("  阈值敏感性：")
    for t, v in stats["thresholds"].items():
        print(f"    ≥{t}: {v['both_frames']:5d} 帧 = {v['both_seconds']:6.2f}s"
              f"  占语音 {v['ratio_of_speech'] * 100:.3f}%")

    np.savez_compressed(
        out_dir / "frame_probs.npz",
        probs=probs.astype(np.float32),      # (T, 2) teacher / student
        probs8=probs8.astype(np.float16),    # (T, 8) 原始 slot，便于核查空闲通道
        frame_step=np.float32(0.01),
        thresh=np.float32(args.thresh),
    )
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    Path(args.regions_out).write_text(
        json.dumps({"cut_end": args.cut_end, "thresh": args.thresh,
                    "source": "nvidia/Nemotron-3-Diarization",
                    "regions": [r.to_dict() for r in regions]},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n写出 {out_dir / 'frame_probs.npz'}")
    print(f"写出 {args.regions_out}（{len(regions)} 段 / {stats['overlap_seconds']} s）")


if __name__ == "__main__":
    main()

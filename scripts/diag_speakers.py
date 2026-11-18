"""诊断互动课堂的说话人日志质量。

不依赖人工标注，用声纹自洽性判断标签是否可用：

1. 逐句重算 CAM++ 嵌入，看每句与自己簇心的相似度（纯度）；
2. 看每句离另一个簇心有多远（可分性）；
3. 统计"被判给 A 却更像 B"的比例 —— 这是标签错配的直接证据；
4. 对最像的错配样本打印上下文，便于人工确认是哪一类错误
   （教师被劈成两簇 / 学生被并成一簇）。

用法：
    python scripts/diag_speakers.py --audio work/lecture/L5_erquan_16000.wav \
        --transcript outputs/interact/L5_erquan/transcript.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess.audio import read_wav  # noqa: E402
from src.speaker.embed import CAMPPEmbedder  # noqa: E402
from src.config import load_config  # noqa: E402
from src.utils import get_logger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--min-dur", type=float, default=1.0, help="参与统计的最短句长（秒）")
    ap.add_argument("--max-dur", type=float, default=12.0, help="超过该长度则取中段截断")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("csr.diag")

    audio, sr = read_wav(args.audio)
    data = json.loads(Path(args.transcript).read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data

    embedder = CAMPPEmbedder(cfg.get_path("speaker.campplus_model"))
    embs, labels, spans = [], [], []
    for u in utts:
        dur = u["end"] - u["start"]
        if dur < args.min_dur:
            continue
        lo, hi = u["start"], min(u["end"], u["start"] + args.max_dur)
        seg = audio[int(lo * sr):int(hi * sr)]
        if len(seg) < int(0.5 * sr):
            continue
        try:
            e = embedder.embed_segment(seg, sr)
        except Exception as exc:  # pragma: no cover
            log.warning("嵌入失败 [%.1f]: %s", u["start"], exc)
            continue
        embs.append(e)
        labels.append(u["speaker"])
        spans.append((u["start"], u["end"], u["text"], u["duration"]))

    if not embs:
        log.error("没有可用片段")
        return 1
    E = np.vstack(embs)
    labels = np.array(labels)
    uniq = sorted(set(labels))

    cent = {k: E[labels == k].mean(axis=0) for k in uniq}
    for k in cent:
        cent[k] = cent[k] / (np.linalg.norm(cent[k]) + 1e-9)

    print(f"参与统计片段：{len(E)} / {len(utts)}（>= {args.min_dur}s）")
    print(f"标签：{uniq}")
    print()
    print("簇内自洽性（与自身簇心余弦相似度）：")
    for k in uniq:
        s = E[labels == k] @ cent[k]
        print(f"  {k}: n={len(s):3d}  均值 {s.mean():.3f}  标准差 {s.std():.3f}  "
              f"最低 {s.min():.3f}  <0.5 占比 {100*(s < 0.5).mean():.0f}%")
    if len(uniq) > 1:
        print()
        print("簇间相似度矩阵：")
        print("      " + "  ".join(f"{k:>6s}" for k in uniq))
        for a in uniq:
            row = "  ".join(f"{float(cent[a] @ cent[b]):6.3f}" for b in uniq)
            print(f"  {a:>4s}  {row}")

        sims = E @ np.column_stack([cent[k] for k in uniq])
        best = np.array(uniq)[sims.argmax(axis=1)]
        wrong = best != labels
        print()
        print(f"「更像另一个簇」的片段：{int(wrong.sum())} / {len(labels)} "
              f"（{100*wrong.mean():.1f}%）")
        for a in uniq:
            m = labels == a
            if m.sum() == 0:
                continue
            print(f"  {a}: {int(wrong[m].sum())}/{int(m.sum())} 句判错 "
                  f"({100*wrong[m].mean():.0f}%)")

        if wrong.any():
            idx = np.where(wrong)[0]
            idx = idx[np.argsort(-(sims[idx].max(axis=1) - sims[idx, [uniq.index(l) for l in labels[idx]]]))]
            print()
            print(f"错配样本（前 {args.examples} 条，按偏差从大到小）：")
            for i in idx[: args.examples]:
                st, en, txt, dur = spans[i]
                print(f"  [{st:7.1f}-{en:7.1f}] {dur:5.1f}s 判为 {labels[i]:>4s} "
                      f"但更像 {best[i]:>4s}  | {txt[:46]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

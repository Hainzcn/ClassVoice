"""评估「设问过滤」在互动课堂上的误删率，并测试声纹校验能否救回。

背景：`suppress_self_questions` 的依据是"同一说话人 1 s 内接着说话"，
它依赖说话人标签正确。互动课堂里教师/学生标签有噪声（实测约 12% 句子
更靠近另一个簇心），导致「学生回答被标成教师」时，真提问被当成设问删掉。

本脚本做两件事：
1. 打印被删的设问及其后续句，便于人工判定真伪；
2. 用 CAM++ 对「疑问句」与「后续句」各算一次嵌入，若两者声纹差异大
   （说明其实是两个人），则不删——按不同阈值给出保留数量。

用法：
    python scripts/eval_self_question.py --audio work/lecture/L5_erquan_16000.wav \
        --transcript outputs/interact/L5_erquan/transcript.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.metrics.teaching import Utterance, is_question  # noqa: E402
from src.preprocess.audio import read_wav  # noqa: E402
from src.speaker.embed import CAMPPEmbedder  # noqa: E402
from src.utils import get_logger  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--min-next-chars", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("csr.evalq")
    audio, sr = read_wav(args.audio)
    utts = json.loads(Path(args.transcript).read_text(encoding="utf-8"))["utterances"]

    uts = [Utterance(i, u["start"], u["end"], u["text"], u["speaker"]) for i, u in enumerate(utts)]
    for u in uts:
        u.is_question = is_question(u.text)

    embedder = CAMPPEmbedder(cfg.get_path("speaker.campplus_model"))
    cache: dict[int, np.ndarray] = {}

    def emb(idx: int) -> np.ndarray:
        if idx not in cache:
            u = uts[idx]
            lo, hi = u.start, min(u.end, u.start + 8.0)
            seg = audio[int(lo * sr): int(hi * sr)]
            cache[idx] = embedder.embed_segment(seg, sr) if len(seg) > int(0.4 * sr) else np.zeros(192, np.float32)
        return cache[idx]

    rows = []
    for i, cur in enumerate(uts):
        if not cur.is_question or i + 1 >= len(uts):
            continue
        nxt = uts[i + 1]
        same_spk = nxt.speaker == cur.speaker
        long_enough = nxt.n_chars >= args.min_next_chars
        soon = (nxt.start - cur.end) <= args.gap
        if not (same_spk and long_enough and soon):
            continue
        a, b = emb(i), emb(i + 1)
        sim = float(a @ b) if a.any() and b.any() else 1.0
        rows.append((i, cur, nxt, sim))

    print(f"按现行规则会被删除的设问：{len(rows)} 条\n")
    print(f"{'时间':>7s} {'声纹相似度':>8s}  疑问句 → 后续句")
    for _, cur, nxt, sim in rows:
        print(f"{cur.start:7.0f} {sim:8.3f}  {cur.text[:30]} → {nxt.text[:30]}")

    print("\n不同声纹阈值下「不删除」的条数（阈值越高越保守，删得越少）：")
    print(f"{'阈值':>5s} {'保留为提问':>10s} {'仍判设问':>10s}")
    for th in (0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.01):
        kept = sum(1 for _, _, _, s in rows if s < th)
        print(f"{th:5.2f} {kept:10d} {len(rows)-kept:10d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

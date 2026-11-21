"""探针：句内换人是否可用词级声纹判定。

针对「教师提问 + 学生短答被 ASR 并成一句」的情形，按词边界搜索切点，
看两侧声纹能否给出决定性归属。只做诊断，不改任何产物。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.speaker.embed import get_embedder, l2_normalize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/l6_cur_default")
    ap.add_argument("--wav", default="work/L6_congcong/L6_congcong_16000.wav")
    ap.add_argument("--cfg", default="configs/unified.yaml")
    ap.add_argument("--min-side", type=float, default=0.45)
    args = ap.parse_args()

    cfg = load_config(args.cfg)
    sr = 16000
    audio, file_sr = sf.read(args.wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert file_sr == sr, file_sr

    data = json.loads((Path(args.run) / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"]

    emb = get_embedder(cfg, sr)
    # 质心：用 ≥3 s 的句子，按时长加权
    buckets: dict[str, list[tuple[np.ndarray, float]]] = {}
    longs = [u for u in utts if u["end"] - u["start"] >= 3.0 and u["speaker"] != "unknown"]
    vecs = l2_normalize(np.asarray(emb.embed(audio, sr, [(u["start"], u["end"]) for u in longs]), dtype=np.float64))
    for u, v in zip(longs, vecs):
        buckets.setdefault(u["speaker"], []).append((v, u["end"] - u["start"]))
    cent = {k: l2_normalize(np.average([v for v, _ in vs], axis=0, weights=[w for _, w in vs])) for k, vs in buckets.items()}
    print("质心", {k: len(v) for k, v in buckets.items()})

    def sim(v, spk):
        return float(np.dot(l2_normalize(v), cent[spk]))

    for u in utts:
        dur = u["end"] - u["start"]
        if dur < 3.0 or u["speaker"] != "spk1":
            continue
        words = [w for w in u.get("words", []) if w["text"].strip()]
        if len(words) < 4:
            continue
        best = None
        for k in range(1, len(words)):
            a_end, b_start = words[k - 1]["end"], words[k]["start"]
            if words[k - 1]["start"] - u["start"] < args.min_side or u["end"] - words[k]["end"] < args.min_side:
                continue
            va, vb = emb.embed(audio, sr, [(u["start"], a_end), (b_start, u["end"])])
            va, vb = l2_normalize(np.asarray(va)), l2_normalize(np.asarray(vb))
            m_a = sim(va, "spk1") - max(sim(va, s) for s in cent if s != "spk1")
            m_b = sim(vb, "spk2") - sim(vb, "spk1")
            gap = b_start - a_end
            sc = min(m_a, m_b) + 0.05 * min(gap, 0.6)
            if best is None or sc > best[0]:
                best = (sc, k, m_a, m_b, gap, "".join(w["text"] for w in words[:k]), "".join(w["text"] for w in words[k:]))
        if best is None:
            continue
        print(f"H? {u['start']:.1f}-{u['end']:.1f} ({dur:.1f}s) 全文={u['text'][:34]}")
        print(f"   最佳切点 score={best[0]:.3f} mA={best[2]:+.3f} mB={best[3]:+.3f} gap={best[4]:.2f}s")
        print(f"   左={best[5][:26]} | 右={best[6][:26]}")


if __name__ == "__main__":
    main()

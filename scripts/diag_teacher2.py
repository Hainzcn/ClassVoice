"""诊断：逐句列表——系统标签、模板判定、真源角色三者对照。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config  # noqa: E402
from src.preprocess.audio import read_wav  # noqa: E402
from src.speaker.embed import get_embedder  # noqa: E402
from src.speaker.teacher import refine_teacher  # noqa: E402
from sweep_recluster import to_utts  # noqa: E402


def main() -> None:
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.55
    cfg = load_config(overrides=["speaker.backend=campplus"])
    audio, sr = read_wav(ROOT / "work/L5_erquan_16000/L5_erquan_16000_16000.wav")
    embedder = get_embedder(cfg, sr)
    rows = json.loads((ROOT / "outputs/L5_recl_on2/transcript.json").read_text(encoding="utf-8"))["utterances"]
    ref = json.loads((ROOT / "annot/L5_erquan/ref_aligned.json").read_text(encoding="utf-8"))["utterances"]

    utts = to_utts(rows)
    res = refine_teacher(audio, sr, utts, embedder, seed_label="spk1", iters=2,
                         gray_margin=0.0, threshold=thr, emb_cache={})

    # 真源角色：按中点最近匹配
    ref_mid = np.array([0.5 * (r["start"] + r["end"]) for r in ref])
    ref_role = [r["role"] for r in ref]

    print(f"阈值 {thr}  教师占比 {res.teacher_ratio:.2f}")
    print(f"{'起点':>8} {'时长':>5} {'系统':>5} {'真源':>8} {'sim':>6} 判定 文本")
    rows_out = []
    for i, u in enumerate(rows):
        mid = 0.5 * (u["start"] + u["end"])
        k = int(np.abs(ref_mid - mid).argmin())
        sim = res.sims.get(int(u.get("index", i)))
        if sim is None:
            continue
        pred = "teacher" if sim >= thr else "student"
        rows_out.append((sim, u, ref_role[k], pred))

    # 只打印"模板判教师但真源是学生"和"模板判学生但真源是教师"的
    print("\n=== 模板判教师、真源是学生（假阳性）===")
    for sim, u, rr, pred in sorted(rows_out, key=lambda r: -r[0]):
        if pred == "teacher" and rr == "student":
            print(f"{u['start']:8.1f} {u['end']-u['start']:5.1f} {u['speaker']:>5} {rr:>8} {sim:6.3f} {pred:>7} {u['text'][:26]}")
    print("\n=== 模板判学生、真源是教师（漏检）===")
    for sim, u, rr, pred in sorted(rows_out, key=lambda r: -r[0]):
        if pred == "student" and rr == "teacher":
            print(f"{u['start']:8.1f} {u['end']-u['start']:5.1f} {u['speaker']:>5} {rr:>8} {sim:6.3f} {pred:>7} {u['text'][:26]}")

    # 系统标签 vs 真源
    print("\n=== 系统标签与真源不一致的句子 ===")
    n_bad = 0
    for sim, u, rr, pred in rows_out:
        sysr = "teacher" if u["speaker"] == "spk1" else "student"
        if sysr != rr:
            n_bad += 1
            print(f"{u['start']:8.1f} {u['end']-u['start']:5.1f} 系统={sysr:7s} 真={rr:7s} sim={sim:6.3f} {u['text'][:26]}")
    print(f"共 {n_bad} / {len(rows_out)} 句不一致")


if __name__ == "__main__":
    main()

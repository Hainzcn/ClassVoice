"""诊断：无神谕模板与神谕模板差多少，逐句判定卡在哪。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.preprocess.audio import read_wav  # noqa: E402
from src.speaker.embed import get_embedder  # noqa: E402
from src.speaker.teacher import refine_teacher  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from sweep_recluster import to_utts  # noqa: E402


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def main() -> None:
    cfg = load_config(overrides=["speaker.backend=campplus"])
    audio, sr = read_wav(ROOT / "work/L5_erquan_16000/L5_erquan_16000_16000.wav")
    embedder = get_embedder(cfg, sr)
    rows = json.loads((ROOT / "outputs/L5_recl_on2/transcript.json").read_text(encoding="utf-8"))["utterances"]
    ref = json.loads((ROOT / "annot/L5_erquan/ref_aligned.json").read_text(encoding="utf-8"))["utterances"]

    cache: dict = {}
    utts = to_utts(rows)
    res = refine_teacher(audio, sr, utts, embedder, seed_label="spk1", iters=3,
                         gray_margin=0.05, emb_cache=cache)

    # 神谕模板：真源 teacher 且 ≥3 s
    spans, roles, durs = [], [], []
    for r in ref:
        if r["end"] - r["start"] < 0.6:
            continue
        spans.append((r["start"], r["end"]))
        roles.append(r["role"])
        durs.append(r["end"] - r["start"])
    roles = np.array(roles)
    durs = np.array(durs)
    emb = l2(np.asarray(embedder.embed(audio, sr, spans), dtype=np.float64))
    sel = (roles == "teacher") & (durs >= 3.0)
    oracle = (emb[sel] * durs[sel][:, None]).sum(0)
    oracle /= np.linalg.norm(oracle)

    print(f"无神谕模板 vs 神谕模板 余弦 = {float(res.template @ oracle):.3f}")
    print(f"判定阈值 {res.threshold:.3f}  教师占比 {res.teacher_ratio:.2f}")

    # 无神谕模板下的 sims 分布（按真源角色分）
    sims_o = emb @ oracle
    sims_m = emb @ res.template
    for name, arr in (("teacher", roles == "teacher"), ("student", roles == "student")):
        a = sims_o[arr]
        b = sims_m[arr]
        print(f"{name:8s} 神谕模板 sim mean={a.mean():.3f} p5={np.percentile(a,5):.3f} | "
              f"自估模板 sim mean={b.mean():.3f} p5={np.percentile(b,5):.3f} p95={np.percentile(b,95):.3f}")

    # 自估模板 + 各自阈值下的句级准确率
    for tag, sims in (("神谕", sims_o), ("自估", sims_m)):
        best = max(((t, float(((sims >= t) == (roles == "teacher")).mean()))
                    for t in np.arange(0.2, 0.9, 0.01)), key=lambda kv: kv[1])
        print(f"{tag}模板最佳阈值 {best[0]:.2f} -> 句级准确率 {best[1]:.1%}")

    # 系统标签与真源
    sys_spk = {}
    for u, r in zip(rows, ref):
        pass
    print("\n系统 spk1 的长句（≥8 s）平均与神谕模板相似度：", end="")
    m = (roles == "teacher")
    print(f"{sims_o[(roles=='teacher') & (durs>=8)].mean():.3f}")


if __name__ == "__main__":
    main()

"""教师模板法的天花板诊断（离线，不改流水线）。

问题：现有做法是"先聚成 N 个簇、再判哪个簇是老师"。学生簇一多，老师簇的
相对权重就被稀释，而且簇级映射一旦错，整簇全错。

本脚本换一个问法：**如果给一个干净的教师声纹模板，逐句打分会怎样？**
用真源里的 teacher 长句构造"神谕模板"（oracle），算每句与模板的余弦，
看 teacher / student 两句分布能不能分开、最佳阈值能到多少。

这一步只测上限，不引入任何启发式；上限不够就说明该走内容侧线索
（称呼语、复述检测），不必在声纹上继续堆规则。

用法：
    python scripts/teacher_probe.py --run outputs/L5_recl_on2 \
        --ref annot/L5_erquan/ref_aligned.json \
        --wav work/L5_erquan_16000/L5_erquan_16000_16000.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.preprocess.audio import read_wav  # noqa: E402
from src.speaker.embed import get_embedder  # noqa: E402


def l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-8, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/L5_recl_on2")
    ap.add_argument("--ref", default="annot/L5_erquan/ref_aligned.json")
    ap.add_argument("--wav", default="work/L5_erquan_16000/L5_erquan_16000_16000.wav")
    ap.add_argument("--out", default="reports/teacher_probe.json")
    ap.add_argument("--min-template-s", type=float, default=3.0)
    args = ap.parse_args()

    cfg = load_config(overrides=["speaker.backend=campplus"])
    embedder = get_embedder(cfg, 16000)
    audio, sr = read_wav(ROOT / args.wav)
    audio = audio.astype(np.float32)

    ref = json.loads((ROOT / args.ref).read_text(encoding="utf-8"))
    utts = ref["utterances"]

    spans, roles, texts = [], [], []
    for u in utts:
        s, e = float(u["start"]), float(u["end"])
        if e - s < 0.6:
            continue
        spans.append((max(0.0, s), min(len(audio) / sr, e)))
        roles.append(u["role"])
        texts.append(u.get("text", ""))
    emb = l2norm(np.asarray(embedder.embed(audio, sr, spans), dtype=np.float64))
    durs = np.array([e - s for s, e in spans])
    roles = np.array(roles)
    print(f"句子 {len(spans)} 条；teacher {int((roles=='teacher').sum())} / student {int((roles=='student').sum())}")

    # --- 神谕模板：只用真源 teacher 且够长的句子，按时长加权 ---
    mask = (roles == "teacher") & (durs >= args.min_template_s)
    w = durs[mask]
    tmpl = (emb[mask] * w[:, None]).sum(0)
    tmpl /= np.linalg.norm(tmpl)
    sims = emb @ tmpl
    print(f"模板来自 {int(mask.sum())} 句，共 {w.sum():.0f} s")

    # --- 分位数分布 ---
    st, ss = sims[roles == "teacher"], sims[roles == "student"]
    for name, arr in (("teacher", st), ("student", ss)):
        q = np.percentile(arr, [5, 25, 50, 75, 95])
        print(f"  {name:8s} n={len(arr):3d} mean={arr.mean():.3f} p5/25/50/75/95="
              + "/".join(f"{v:.3f}" for v in q))

    # --- 扫描阈值，报准确率（含"短句不判、沿用系统标签"的对照） ---
    best = None
    for thr in np.arange(0.10, 0.75, 0.01):
        pred = np.where(sims >= thr, "teacher", "student")
        acc = float((pred == roles).mean())
        if best is None or acc > best[1]:
            best = (float(thr), acc)
    thr, acc = best
    pred = np.where(sims >= thr, "teacher", "student")
    n_err = int((pred != roles).sum())
    print(f"\n最佳阈值 {thr:.2f} -> 句级角色准确率 {acc:.1%}（错 {n_err} 句）")

    # 只算"够长的句子"（短句声纹本就不可靠）
    for min_s in (1.0, 2.0, 3.0):
        ok = durs >= min_s
        b = max(((float(t), float(((sims >= t) == (roles == "teacher"))[ok].mean()))
                 for t in np.arange(0.10, 0.75, 0.01)), key=lambda kv: kv[1])
        print(f"  仅 ≥{min_s:.0f}s 的句子（{int(ok.sum())} 句）：阈值 {b[0]:.2f} -> {b[1]:.1%}")

    # --- 与系统当前标签对比 ---
    tr = json.loads((ROOT / args.run / "transcript.json").read_text(encoding="utf-8"))
    run_teacher = (tr.get("summary") or {}).get("teacher") or tr.get("teacher")
    print(f"\n系统当前判定的教师簇：{run_teacher}")
    sys_role = np.array([
        "teacher" if u.get("speaker") == run_teacher else "student"
        for u in tr["utterances"]
    ])
    # 系统句与真源句不是一一对应，只能按时间最近匹配做粗比
    sys_span = np.array([[u["start"], u["end"]] for u in tr["utterances"]])
    centers = (sys_span[:, 0] + sys_span[:, 1]) / 2
    ref_centers = np.array([(s + e) / 2 for s, e in spans])
    idx = np.abs(ref_centers[:, None] - centers[None, :]).argmin(1)
    hit = sys_role[idx] == roles
    print(f"按最近时间匹配，系统句级准确率 ≈ {hit.mean():.1%}")

    rows = []
    for i, (s, e) in enumerate(spans):
        rows.append({
            "start": round(s, 2), "dur": round(float(durs[i]), 2),
            "role": str(roles[i]), "sim": round(float(sims[i]), 4),
            "sys": str(sys_role[idx[i]]), "text": texts[i][:24],
        })
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "run": args.run, "best_thr": thr, "best_acc": acc,
        "oracle_template_s": float(w.sum()), "utterances": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n明细已写入 {out}")

    print("\n--- 错得最离谱的 15 句（|sim-thr| 最大的反向错误）---")
    wrong = np.where(pred != roles)[0]
    wrong = sorted(wrong, key=lambda i: abs(float(sims[i]) - thr), reverse=True)[:15]
    for i in wrong:
        print(f"  {spans[i][0]:7.1f} {durs[i]:5.1f}s 真={roles[i]:7s} sim={sims[i]:.3f} {texts[i][:26]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

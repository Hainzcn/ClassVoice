"""教师模板法的离线验证与参数扫描（不重跑流水线）。

复用 `sweep_recluster.evaluate()`：把 transcript 的说话人标签按 `refine_teacher`
改写后交给 `eval_vs_ref.py`，用同一把尺子量。

    python scripts/probe_teacher.py --run outputs/L5_recl_on2

产物：reports/teacher_refine.md / .json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.speaker.embed import get_embedder  # noqa: E402
from src.speaker.teacher import refine_teacher  # noqa: E402
from scripts.sweep_recluster import evaluate, load_audio, to_utts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/L5_recl_on2")
    ap.add_argument("--audio", default="work/L5_erquan_16000/L5_erquan_16000_16000.wav")
    ap.add_argument("--ref", default="annot/L5_erquan/ref_aligned.json")
    ap.add_argument("--out", default="reports/teacher_refine.md")
    args = ap.parse_args()

    run_dir = ROOT / args.run
    audio, sr = load_audio(ROOT / args.audio)
    rows = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    seed = (metrics.get("summary") or {}).get("teacher")
    print(f"播种教师簇：{seed}（role_scores={metrics.get('role_scores')}）")

    cfg = load_config(overrides=["speaker.backend=campplus"])
    embedder = get_embedder(cfg, sr)

    base = evaluate(run_dir, ROOT / args.ref, to_utts(rows))
    print(f"基线（不启用模板）：acc {base.get('role_part_acc'):.3f} "
          f"conf {(base.get('der') or {}).get('conf'):.3f} turns {(base.get('turns') or {}).get('hyp')}")

    grid = [(2, 0.05, t) for t in (0.52, 0.55, 0.58, 0.61, 0.64, 0.67, 0.70)]
    cache: dict = {}
    results = []
    for iters, gray, thr in grid:
        utts = to_utts(rows)
        res = refine_teacher(audio, sr, utts, embedder, seed_label=seed,
                             iters=iters, gray_margin=gray, threshold=thr,
                             emb_cache=cache)
        ev = evaluate(run_dir, ROOT / args.ref, utts)
        rec = {
            "iters": iters, "gray": gray, "thr_set": thr,
            "threshold": res.threshold,
            "to_teacher": res.n_to_teacher, "from_teacher": res.n_from_teacher,
            "reverted": res.n_reverted, "stability": res.similarity,
            "teacher_ratio": res.teacher_ratio,
            "role_part_acc": ev.get("role_part_acc"),
            "conf": (ev.get("der") or {}).get("conf"),
            "switches": (ev.get("turns") or {}).get("hyp"),
            "ref_switches": (ev.get("turns") or {}).get("ref"),
            "cer": ev.get("cer_all"),
            "n_wrong": len(ev.get("role_part_wrong") or []),
        }
        results.append(rec)
        print(f"thr_set={thr:.2f} "
              f"+{res.n_to_teacher}/-{res.n_from_teacher} revert={res.n_reverted} "
              f"ratio={res.teacher_ratio:.2f} -> acc {rec['role_part_acc']:.3f} "
              f"conf {rec['conf']:.3f} turns {rec['switches']}")


    best = max(results, key=lambda r: (r["role_part_acc"] or 0, -(r["conf"] or 1)))
    (ROOT / args.out.replace(".md", ".json")).write_text(
        json.dumps({"run": args.run, "seed": seed, "baseline": {
            "role_part_acc": base.get("role_part_acc"),
            "conf": (base.get("der") or {}).get("conf"),
            "switches": (base.get("turns") or {}).get("hyp"),
        }, "best": best, "grid": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    lines = ["# 教师模板法（逐句 teacher / 非 teacher）", "",
             f"运行 `{args.run}`，播种簇 `{seed}`（数值由 `scripts/probe_teacher.py` 生成）", "",
             f"基线：分段级角色正确率 {base.get('role_part_acc'):.1%}、"
             f"CONF {(base.get('der') or {}).get('conf'):.2%}、"
             f"话轮 {(base.get('turns') or {}).get('hyp')}", "",
             "| 阈值 | 吸入 | 踢出 | 回滚 | 教师占比 | 角色正确率 | CONF | 话轮 | CER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['thr_set']:.2f} | {r['to_teacher']} | "
            f"{r['from_teacher']} | {r['reverted']} | {r['teacher_ratio']:.0%} | "
            f"{r['role_part_acc']:.1%} | {r['conf']:.2%} | {r['switches']} | {r['cer']:.2%} |")
    lines += ["", f"**最优**：阈值 {best['thr_set']:.2f} -> "
                  f"分段级角色正确率 {best['role_part_acc']:.1%}。"]
    (ROOT / args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

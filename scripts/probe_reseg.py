"""跨角色句拆分的离线验证与参数扫描。

    python scripts/probe_reseg.py --run outputs/L5_recl_on2

产物：reports/reseg.md / .json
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
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config  # noqa: E402
from src.speaker.embed import get_embedder  # noqa: E402
from src.speaker.resegment import resegment_by_speaker, speaker_centroids  # noqa: E402
from sweep_recluster import evaluate, load_audio, to_utts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/L5_recl_on2")
    ap.add_argument("--audio", default="work/L5_erquan_16000/L5_erquan_16000_16000.wav")
    ap.add_argument("--ref", default="annot/L5_erquan/ref_aligned.json")
    ap.add_argument("--out", default="reports/reseg.md")
    args = ap.parse_args()

    run_dir = ROOT / args.run
    audio, sr = load_audio(ROOT / args.audio)
    rows = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    cfg = load_config(overrides=["speaker.backend=campplus"])
    embedder = get_embedder(cfg, sr)

    cache: dict = {}
    centroids = speaker_centroids(audio, sr, to_utts(rows), embedder, emb_cache=cache)
    print("质心：" + "、".join(f"{k}({v.shape[0]}维)" for k, v in centroids.items()))

    base = evaluate(run_dir, ROOT / args.ref, to_utts(rows), rebuild=True)
    print(f"基线：acc {base['role_part_acc']:.3f} conf {(base['der'] or {}).get('conf'):.3f} "
          f"cross {(base['segmentation'] or {}).get('cross_role')} "
          f"turns {(base['turns'] or {}).get('hyp')}")

    grid = [(3.5, 0.20), (3.5, 0.30), (5.0, 0.20)]
    results = []
    for min_split, margin in grid:
        utts = to_utts(rows)
        res = resegment_by_speaker(audio, sr, utts, embedder, centroids,
                                   min_split_s=min_split, switch_margin=margin)
        ev = evaluate(run_dir, ROOT / args.ref, utts, rebuild=True)
        rec = {
            "min_split": min_split, "margin": margin,
            "split": res.n_split, "scanned": res.n_scanned,
            "n_utt": len(utts),
            "role_part_acc": ev.get("role_part_acc"),
            "conf": (ev.get("der") or {}).get("conf"),
            "cross": (ev.get("segmentation") or {}).get("cross_role"),
            "switches": (ev.get("turns") or {}).get("hyp"),
            "cer": ev.get("cer_all"),
        }
        results.append(rec)
        print(f"min_split={min_split} margin={margin:.2f} split={res.n_split} "
              f"n_utt={len(utts)} -> acc {rec['role_part_acc']:.3f} "
              f"conf {rec['conf']:.3f} cross {rec['cross']} turns {rec['switches']} cer {rec['cer']:.4f}")

    best = max(results, key=lambda r: (r["role_part_acc"] or 0, -(r["conf"] or 1)))
    (ROOT / args.out.replace(".md", ".json")).write_text(
        json.dumps({"run": args.run, "baseline": {
            "role_part_acc": base.get("role_part_acc"),
            "conf": (base.get("der") or {}).get("conf"),
            "cross": (base.get("segmentation") or {}).get("cross_role"),
        }, "best": best, "grid": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 跨角色句拆分（句内说话人变更检测）", "",
             f"运行 `{args.run}`（数值由 `scripts/probe_reseg.py` 生成）", "",
             f"基线：角色正确率 {base['role_part_acc']:.1%}、"
             f"CONF {(base['der'] or {}).get('conf'):.2%}、"
             f"跨角色句 {(base['segmentation'] or {}).get('cross_role')}", "",
             "| 最短可切 | 切换阈值 | 切出句数 | 总句数 | 角色正确率 | CONF | 跨角色句 | 话轮 | CER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['min_split']} | {r['margin']:.2f} | {r['split']} | {r['n_utt']} | "
                     f"{r['role_part_acc']:.1%} | {r['conf']:.2%} | {r['cross']} | "
                     f"{r['switches']} | {r['cer']:.2%} |")
    (ROOT / args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {args.out}  best acc {best['role_part_acc']:.3f}")


if __name__ == "__main__":
    main()

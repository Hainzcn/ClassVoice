# -*- coding: utf-8 -*-
"""跑一次 MTD（端到端分人）轨道，并可选直接用精校真源评审。

    conda activate torch
    python scripts/run_mtd.py --audio data/lecture/L6_congcong.mp3 \
        --out outputs/l6_mtd --hotwords "朱自清, 匆匆, 一去不复返"

评审（换真源/换角色映射都只改参数）：

    python scripts/eval_plain_ref.py --run outputs/l6_mtd --json-out reports/eval_plain_l6_mtd.json
    python scripts/eval_cpcer.py --run outputs/l6_mtd --json-out reports/cpcer_l6_mtd.json

只跑前 N 秒调试：加 ``--limit-s 300``（时间轴仍是原坐标）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit-s", type=float, default=None)
    ap.add_argument("--hotwords", default=None)
    ap.add_argument("--reuse", default=None, metavar="RUN_DIR",
                    help="复用该目录下 mtd_segments.json，跳过推理（调归并参数时用）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖配置，如 --set mtd.window_s=420")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    if cfg.get_path("mtd.enabled", False) is False:
        cfg["mtd"]["enabled"] = True   # 本脚本的存在意义就是跑这条轨道

    from src.mtd.parse import MTDSegment
    from src.mtd.pipeline import run_mtd_pipeline

    raw = None
    if args.reuse:
        # 优先用真原始段（合并前）。老目录没有 mtd_raw.json 时才退回 mtd_segments.json，
        # 后者已合并、local_label 不全，复跑会污染"标签级多数"归并。
        base = Path(args.reuse)
        src = base / "mtd_raw.json"
        if src.exists():
            data = json.loads(src.read_text(encoding="utf-8"))
        else:
            src = base / "mtd_segments.json"
            data = json.loads(src.read_text(encoding="utf-8"))
        raw = [
            MTDSegment(
                start=d["start"], end=d["end"], text=d["text"],
                label=d.get("label", ""),
                local_label=d["local_label"], window=d.get("window", 0),
                split_depth=int(d.get("split_depth", 0)),
            )
            for d in data["segments"]
        ]
        print(f"[reuse] {src} → {len(raw)} 段", file=sys.stderr)

    res = run_mtd_pipeline(
        args.audio, cfg, args.out, limit_s=args.limit_s, hotwords=args.hotwords,
        raw_segments=raw,
    )
    print(json.dumps({
        "out_dir": res.out_dir,
        "duration_s": round(res.duration_s, 1),
        "n_utterances": len(res.utterances),
        "rtf": res.timings.get("total_s", 0) / max(1e-6, res.duration_s),
        "mtd_s": res.timings.get("mtd_s"),
        "peak_vram_mb": res.meta.get("peak_vram_mb"),
        "merge": res.meta.get("speaker_merge"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""列出"一句话里含两个角色"的系统句（eval 口径 cross_role 的明细）。"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def main() -> None:
    run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "outputs/L5_recl_on2")
    rows = json.loads((run / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    ref = json.loads((ROOT / "annot/L5_erquan/ref_aligned.json").read_text(encoding="utf-8"))["utterances"]

    cross = []
    for u in rows:
        ov: Counter[str] = Counter()
        for r in ref:
            o = overlap(u["start"], u["end"], r["start"], r["end"])
            if o > 0:
                ov[r["role"]] += o
        strong = [k for k, v in ov.items() if v >= 0.3]
        if len(strong) >= 2:
            total = sum(ov.values())
            cross.append((u, {k: round(v / total, 2) for k, v in ov.items()}))

    print(f"跨角色句 {len(cross)} / {len(rows)}")
    for u, ratio in cross:
        print(f"{u['start']:8.1f} {u['end']-u['start']:5.1f}s {u['speaker']:>5} "
              f"{ratio} {u['text'][:34]}")
    durs = [u["end"] - u["start"] for u, _ in cross]
    print(f"\n时长合计 {sum(durs):.0f}s，中位 {sorted(durs)[len(durs)//2]:.1f}s，"
          f"≥4s 的 {sum(1 for d in durs if d >= 4)} 条")


if __name__ == "__main__":
    main()

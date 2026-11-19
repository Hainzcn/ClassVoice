"""把若干次 `eval_vs_ref.py` 的结果汇总成一张对比表（数值全部读自 JSON）。

用法：
    python scripts/compare_runs.py reports/eval_L5_baseline.json reports/eval_L5_opt.json \
        --out reports/opt_compare.md

只列可直接比较的指标；MISS/FA/时长占比依赖"参考时刻从哪来"，单独标注。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ROWS = [
    ("句数（真源 190 段）", lambda d: str(d["segmentation"]["n_utt"])),
    ("分段级角色正确率", lambda d: f"{d['role_part_acc']:.1%}"),
    ("帧级角色错误率 CONF", lambda d: f"{d['der'].get('conf', 0):.2f}%"),
    ("跨角色句（一句含两人）", lambda d: f"{d['segmentation']['cross_role_utt']}/{d['segmentation']['n_utt']}"
                                f" ({d['segmentation']['cross_role_ratio']:.1%})"),
    ("短句（<4 字）", lambda d: str(d["segmentation"]["short_utt"])),
    ("CER（整篇）", lambda d: f"{d['cer_all']:.2%}"),
    ("提问 精确率", lambda d: f"{d['question']['precision']:.1%}"),
    ("提问 召回率", lambda d: f"{d['question']['recall']:.1%}"),
    ("提问数（参考 22）", lambda d: str(d["question"]["n_hyp"])),
    ("话轮切换（参考 88）", lambda d: str(d["turns"]["system"])),
    ("RTF", lambda d: f"{d['rtf']:.4f}" if d.get("rtf") else "-"),
    ("显存 MB", lambda d: f"{d['gpu_mb']:.0f}" if d.get("gpu_mb") else "-"),
    ("MISS（口径受限）", lambda d: f"{d['der'].get('miss', 0):.1f}%"),
    ("FA（口径受限）", lambda d: f"{d['der'].get('fa', 0):.1f}%"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "reports" / "opt_compare.md"))
    ap.add_argument("--title", default="改进前后对比（L5《二泉映月》，人工精校 190 段真源）")
    args = ap.parse_args()

    data = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.runs]
    heads = [d["label"] or d["tag"] for d in data]

    lines = [f"# {args.title}", ""]
    lines.append("| 指标 | " + " | ".join(heads) + " |")
    lines.append("|" + "---|" * (len(heads) + 1))
    for name, fn in ROWS:
        lines.append(f"| {name} | " + " | ".join(fn(d) for d in data) + " |")

    lines += ["", "## 口径说明", ""]
    for d in data:
        lines.append(f"- **{d['label'] or d['tag']}**：`{d['run']}`，参考 `{d['ref']}`，"
                     f"教师判定 `{d['teacher']}`，对齐命中 {d.get('align_hit', '-')}")
    lines.append("")
    lines.append("MISS / FA 及任何时长占比只在同一套参考时刻下可比。参考时刻由"
                 "`scripts/align_ref.py` 对齐到各次运行自己的逐字时间戳，"
                 "因此这两行仅作诊断，不用于结论。")
    lines.append("")
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

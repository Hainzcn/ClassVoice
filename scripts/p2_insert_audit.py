"""P2 插入审计：把"多识别出来的字"逐段拉出来，判断是幻觉还是真话。

CER 只给一个总数，看不出 209 个插入是"模型乱编"还是"真源没记"。
本脚本做三件事：

1. 整篇文本的 `sub / del / ins` 分解（用项目自己的 Levenshtein，不用 difflib——
   后者是 Ratcliff/Obershelp 启发式，不保证最小编辑距离，会把 190 算成 218）；
2. 把连续插入串按出现顺序列出来（人工一眼能判性质：课文原句 / 带读重复 / 旁白）；
3. 统计 6-gram 重复量：小模型幻觉的典型症状是同一串字反复出现，
   如果重复量与基线同量级，说明插入是"别处也说了"，不是"这里卡住了"。

用法：
    python scripts/p2_insert_audit.py \
        --runs para=outputs/l6_cur_default qwen=outputs/l6_qwen3 \
        --out reports/p2_insert_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate.text import normalize_text  # noqa: E402


def _ops(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """带回溯的编辑距离：返回 [('sub'|'del'|'ins', ref_ch, hyp_ch), ...]。"""
    n, m = len(ref), len(hyp)
    import numpy as np

    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1,
                           dp[i - 1, j - 1] + (0 if ri == hyp[j - 1] else 1))
    i, j = n, m
    out = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                out.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            out.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            out.append(("ins", "", hyp[j - 1]))
            j -= 1
    return list(reversed(out))


def _hyp_text(run: Path, cut_end: float | None) -> str:
    items = json.loads((run / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    if cut_end is not None:
        items = [x for x in items if float(x["start"]) < cut_end]
    return "".join(str(x.get("text", "")) for x in items)


def _ref_text(path: Path) -> str:
    """拼接真源正文。与 `eval_plain_ref.load_plain_ref` 同口径：说话人 0/3 视为旁白
    （片尾挂的课外视频等），不计入整篇文本，否则它们会被当成大量删除。"""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        head, _, rest = s.partition(" ")
        if head in ("0", "3"):
            continue
        out.append(rest.strip() if head.isdigit() else s)
    return "".join(out)


def _repeat_grams(text: str, n: int = 6) -> int:
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    return sum(v - 1 for v in Counter(grams).values() if v > 1)


def audit(run: Path, ref: str, cut_end: float | None) -> dict:
    hyp_raw = _hyp_text(run, cut_end)
    hyp = normalize_text(hyp_raw)
    ops = _ops(ref, hyp)
    counts = Counter(k for k, _, _ in ops)

    runs: list[str] = []
    cur = ""
    for kind, _, ch in ops:
        if kind == "ins":
            cur += ch
        elif cur:
            runs.append(cur)
            cur = ""
    if cur:
        runs.append(cur)

    return {
        "run": run.name,
        "n_ref_chars": len(ref),
        "n_hyp_chars": len(hyp),
        "sub": counts.get("sub", 0),
        "del": counts.get("del", 0),
        "ins": counts.get("ins", 0),
        "cer": round(100.0 * (counts.get("sub", 0) + counts.get("del", 0) + counts.get("ins", 0)) / max(1, len(ref)), 2),
        "n_ins_runs": len(runs),
        "ins_runs": runs,
        "repeated_6gram": _repeat_grams(hyp),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P2 插入审计")
    ap.add_argument("--runs", nargs="+", default=["para=outputs/l6_cur_default", "qwen=outputs/l6_qwen3"])
    ap.add_argument("--ref", default="annot/L6_congcong_标注_简表.txt")
    ap.add_argument("--cut-end", type=float, default=2333.0)
    ap.add_argument("--out", default="reports/p2_insert_audit.json")
    args = ap.parse_args()

    ref = normalize_text(_ref_text(Path(args.ref)))
    report = {"ref": args.ref, "ref_chars": len(ref), "cut_end": args.cut_end, "runs": {}}
    for spec in args.runs:
        name, _, path = spec.partition("=")
        info = audit(Path(path), ref, args.cut_end)
        report["runs"][name] = info
        print(f"{name:6} chars {info['n_hyp_chars']:5}  sub {info['sub']:3} del {info['del']:3} "
              f"ins {info['ins']:3}  CER {info['cer']:5.2f}%  插入段 {info['n_ins_runs']:2}  "
              f"6-gram 重复 {info['repeated_6gram']}")
        for s in info["ins_runs"]:
            print(f"        + {s}")
        print()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

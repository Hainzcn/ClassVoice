# -*- coding: utf-8 -*-
"""两种交付模式在同一段音频上的一致性对照（无人工参考时的阶段性证据）。

用途：独立课堂尚未建立人工参考时，先用「同一输入、冻结配置、两种模式」的
互相一致性说明结果是否稳定。它**不是准确率**：两种模式一起错时一致性仍然很高。

输出四类量：
  * 角色一致率：按时间重叠配对后，同一时间片两人给出同一角色的比例；
  * 配对覆盖率：A 的时长中有多少能被 B 的时间片覆盖；
  * 文本一致性：两人整篇文本的字错率（把 B 当参考，只反映差异大小）；
  * 教师占比差：两种模式对「教师讲了多久」的分歧，直接影响教学指标。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate.text import edit_distance, normalize_text  # noqa: E402


def load(run: Path, teacher: str) -> list[dict]:
    data = json.loads((run / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    return [{"start": float(u["start"]), "end": float(u["end"]),
             "role": "teacher" if u["speaker"] == teacher else "student",
             "text": u["text"]} for u in utts]


def overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def teacher_share(rows: list[dict], total: float) -> float:
    t = sum(r["end"] - r["start"] for r in rows if r["role"] == "teacher")
    return round(t / max(1e-6, total), 4)


def compare(a: list[dict], b: list[dict]) -> dict:
    span = max((r["end"] for r in a + b), default=0.0)
    paired_dur = agree_dur = 0.0
    n_paired = n_agree = 0
    for r in a:
        best, best_ov = None, 0.0
        for s in b:
            ov = overlap(r["start"], r["end"], s["start"], s["end"])
            if ov > best_ov:
                best, best_ov = s, ov
        dur = r["end"] - r["start"]
        if best is not None and dur > 0 and best_ov / dur >= 0.5:
            n_paired += 1
            paired_dur += dur
            agree = best["role"] == r["role"]
            n_agree += int(agree)
            agree_dur += dur if agree else 0.0
    ta = normalize_text("".join(r["text"] for r in a))
    tb = normalize_text("".join(r["text"] for r in b))
    dist, *_ = edit_distance(ta, tb)
    return {
        "n_utt_a": len(a), "n_utt_b": len(b),
        "n_paired": n_paired,
        "coverage_by_duration": round(paired_dur / max(1e-6, sum(r["end"] - r["start"] for r in a)), 4),
        "role_agreement": round(n_agree / max(1, n_paired), 4),
        "role_agreement_by_duration": round(agree_dur / max(1e-6, paired_dur), 4),
        "text_diff_rate": round(dist / max(1, len(ta)), 4),
        "text_chars_a": len(ta), "text_chars_b": len(tb),
        "teacher_share_a": teacher_share(a, span), "teacher_share_b": teacher_share(b, span),
        "span_s": round(span, 1),
        "denominator_note": "分母为按时间重叠≥50%成功配对的 A 句；未覆盖部分不计入角色一致率",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--teacher-a", default="spk1")
    ap.add_argument("--teacher-b", default="spk1")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "mode_agreement.json")
    args = ap.parse_args()

    a = load(args.a, args.teacher_a)
    b = load(args.b, args.teacher_b)
    res = {
        "kind": "inter_mode_agreement",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_a": str(args.a.resolve()), "run_b": str(args.b.resolve()),
        "warning": "两模式一致性不是准确率；共同错误不会被此指标发现",
        **compare(a, b),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

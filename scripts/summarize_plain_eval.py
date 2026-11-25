# -*- coding: utf-8 -*-
"""汇总精校真源上的评审数字（一次算全，避免手工抄数）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import eval_plain_ref as E  # noqa: E402
from src.evaluate.text import normalize_text  # noqa: E402


def summarize(ref_path: Path, run: str) -> dict:
    ref, _ = E.load_plain_ref(ref_path)
    hyp = E.load_run(ROOT / "outputs" / run, "spk1")
    pairs = E.align(ref, hyp, 0.4)
    rb = [E.bigrams(r["text"]) for r in ref]

    errs = [(i, j) for i, j in pairs if ref[i]["role"] != hyp[j]["role"]]
    merge = 0
    for i, j in errs:
        hb = E.bigrams(hyp[j]["text"])
        if any(k != i and ref[k]["role"] != ref[i]["role"] and rb[k]
               and len(rb[k] & hb) / len(rb[k]) >= 0.6 for k in range(len(ref))):
            merge += 1

    def acc(rows):
        return sum(ref[i]["role"] == hyp[j]["role"] for i, j in rows) / max(1, len(rows))

    th = [(i, j) for i, j in pairs if ref[i]["role"] == "teacher"]
    st = [(i, j) for i, j in pairs if ref[i]["role"] == "student"]
    missed = [ref[i] for i in range(len(ref)) if i not in {a for a, _ in pairs}]
    cut = max((hyp[j]["end"] for _, j in pairs), default=0)
    return {
        "run": run,
        "ref_lines": len(ref),
        "hyp_utt": len(hyp),
        "hyp_chars": len(normalize_text("".join(u["text"] for u in hyp))),
        "pairs": len(pairs),
        "coverage": round(len(pairs) / len(ref), 4),
        "acc": round(acc(pairs), 4),
        "err": len(errs),
        "merge_err": merge,
        "pure_err": len(errs) - merge,
        "teacher": round(acc(th), 4), "n_teacher": len(th),
        "student": round(acc(st), 4), "n_student": len(st),
        "missed": len(missed),
        "missed_chars": sum(len(normalize_text(m["text"])) for m in missed),
        "cer": round(E.cer_whole(ref, [h for h in hyp if h["start"] <= cut + 1])[0]
                     / max(1, E.cer_whole(ref, [h for h in hyp if h["start"] <= cut + 1])[1]), 4),
        "pure_list": [{"line": i + 1, "ref": ref[i]["text"][:26],
                       "ref_role": ref[i]["role"][:1], "hyp": hyp[j]["text"][:26],
                       "hyp_role": hyp[j]["role"][:1]} for i, j in errs
                      if (i, j) not in [(a, b) for a, b in errs if any(
                          k != a and ref[k]["role"] != ref[a]["role"] and rb[k]
                          and len(rb[k] & E.bigrams(hyp[b]["text"])) / len(rb[k]) >= 0.6
                          for k in range(len(ref)))]],
    }


def main() -> None:
    runs = sys.argv[1:] or ["l6_cur_default", "l6_seam_on", "l6_base57", "l6_mid_bd9"]
    ref_new = ROOT / "annot" / "L6_congcong_标注_简表.txt"
    ref_old = ROOT / "work" / "annot_v0" / "L6_congcong_标注_简表.txt"
    out = {}
    for run in runs:
        out[run] = summarize(ref_new, run)
        out[run]["cer_old_ref"] = None
    for run in [r for r in runs if r in ("l6_cur_default", "l6_base57")]:
        old = summarize(ref_old, run)
        out[run]["cer_old_ref"] = old["cer"]
        out[run]["acc_old_ref"] = old["acc"]
        out[run]["pairs_old_ref"] = old["pairs"]
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

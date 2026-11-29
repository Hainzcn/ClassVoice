# -*- coding: utf-8 -*-
"""cpCER（拼接字错率）：按说话人把文本揉成一条再比字。

和整篇 CER 的区别：整篇 CER 只按顺序拼全文，一句话判给了错的人也照样算对；
cpCER 先把系统输出按它自己给的说话人分开、真源按角色分开，各自拼成一条再比，
于是「把老师的话记成学生」会同时记一次缺失和一次多出——归属错误被真正惩罚。

输出每个角色的字数、替换/删除/插入，以及
  acc = 1 − CP CER  （字面准确率）
  recall = 1 − 删除/真源字数（该角色真说过的字，找回了多少）
两种看法都给，因为"多出来的字"算不算错，取决于你怎么用这份转写。
"""

from __future__ import annotations

import argparse
import json
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import eval_plain_ref as E  # noqa: E402
from src.evaluate.text import edit_distance, normalize_text  # noqa: E402

ROLE_CN = {"teacher": "老师", "student": "学生"}


def cpcer(ref: list[dict], hyp: list[dict]) -> dict:
    per = {}
    for role in ("teacher", "student"):
        rt = normalize_text("".join(r["text"] for r in ref if r["role"] == role))
        ht = normalize_text("".join(h["text"] for h in hyp if h["role"] == role))
        d, sub, dele, ins = edit_distance(rt, ht)
        n = max(1, len(rt))
        per[role] = {
            "ref_chars": len(rt), "hyp_chars": len(ht),
            "sub": sub, "del": dele, "ins": ins, "dist": d,
            "cpcer": round(d / n, 4),
            "acc": round(1 - d / n, 4),
            "recall": round(1 - dele / n, 4),
            "char_prec": round(1 - ins / max(1, len(ht)), 4),
        }
    n = sum(v["ref_chars"] for v in per.values())
    d = sum(v["dist"] for v in per.values())
    per["overall"] = {
        "ref_chars": n, "dist": d,
        "cpcer": round(d / max(1, n), 4),
        "acc": round(1 - d / max(1, n), 4),
        "recall": round(sum(v["recall"] * v["ref_chars"] for k, v in per.items() if k != "overall") / max(1, n), 4),
        "acc_macro": round((per["teacher"]["acc"] + per["student"]["acc"]) / 2, 4),
    }
    return per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L6_congcong_标注_简表.txt"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--cut-end", type=float, default=None,
                    help="显式裁切秒数（录音尾部有无关素材时）；不给则用『最后一句对上真源的结尾+1s』")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    ref, _ = E.load_plain_ref(Path(args.ref))
    hyp = E.load_run(Path(args.run), args.teacher)
    pairs = E.align(ref, hyp, 0.4)                      # 只为定课堂时间范围
    n_raw = len(hyp)
    if args.cut_end is None:
        cut = max((hyp[j]["end"] for _, j in pairs), default=0.0)
        hyp = [h for h in hyp if h["start"] <= cut + 1]  # 剔掉片尾视频旁白
    else:
        cut = float(args.cut_end)
        hyp = [h for h in hyp if h["start"] < cut]
    res = {"run": Path(args.run).name, "ref": Path(args.ref).name, "n_hyp": len(hyp),
           "ref_sha256": hashlib.sha256(Path(args.ref).read_bytes()).hexdigest(),
           "hyp_sha256": hashlib.sha256((Path(args.run) / "transcript.json").read_bytes()).hexdigest(),
           "n_hyp_dropped": n_raw - len(hyp), "cut_s": round(cut, 1),
           "cut_mode": "explicit" if args.cut_end is not None else "auto",
           **cpcer(ref, hyp)}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()

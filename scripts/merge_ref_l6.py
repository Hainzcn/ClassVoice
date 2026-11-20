"""把「人工核对的前 N 组 + 模型判读的其余句」捏成一份 L6 真源。

来源优先级：
  1. 标注表里人工核对过的组（默认前 52 组，按 --human-upto 控制）——原样保留，含句内拆分；
  2. 其余句按 configs/L6_role_model.json 的 student_idx 判角色，文本仍取标注表（= 系统 ASR，未订正）；
  3. narrator_from_idx 之后记为 other，不进课堂指标。

用法：
  python scripts/merge_ref_l6.py --xlsx annot/L6_congcong_标注_二分类.xlsx \
      --tag L6_congcong --human-upto 52 --out-dir annot
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import annot_to_ref as A  # noqa: E402

ROLE_SPK = {"teacher": "老师", "student": "学生", "other": "旁白"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="annot/L6_congcong_标注_二分类.xlsx")
    ap.add_argument("--tag", default="L6_congcong")
    ap.add_argument("--out-dir", default="annot")
    ap.add_argument("--human-upto", type=int, default=52, help="前多少个组按人工标注保留")
    ap.add_argument("--map", default="configs/L6_role_model.json")
    args = ap.parse_args()

    cfg = json.loads((ROOT / args.map).read_text(encoding="utf-8"))
    student = set(cfg["student_idx"])
    low = set(cfg.get("low_conf_idx", []))
    narr_from = int(cfg["narrator_from_idx"])

    groups = A.load_groups(Path(args.xlsx), teacher="老师")

    # 人工核对区间：空标签就地补成学生（行 48「白白」），并记录改了哪几处
    filled = []
    for g in groups:
        if g["index"] and int(g["index"]) <= args.human_upto:
            for p in g["parts"]:
                if p["text"] and not p["speaker"]:
                    p["speaker"] = "学生"
                    p["role"] = "student"
                    filled.append((p.get("row"), p["text"][:20]))

    # 其余按模型判读
    for g in groups:
        idx = int(g["index"])
        if idx <= args.human_upto:
            g["provenance"] = "human"
            continue
        role = "other" if idx >= narr_from else ("student" if idx in student else "teacher")
        text = "".join(p["text"] for p in g["parts"])
        g["provenance"] = "model"
        g["model_low_conf"] = idx in low
        g["parts"] = [{"row": g["row"], "speaker": ROLE_SPK[role], "role": role, "text": text}]

    utts = A.allocate(groups)
    n_other = sum(1 for g in groups for p in g["parts"] if p["role"] == "other")
    scope = None
    if n_other and utts:
        scope = [round(min(u["start"] for u in utts), 3), round(max(u["end"] for u in utts), 3)]

    out_dir = ROOT / args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = {
        "source": f"{Path(args.xlsx).as_posix()} + {args.map}",
        "teacher_label": "老师",
        "n_groups": len(groups),
        "n_utterances": len(utts),
        "n_excluded_parts": n_other,
        "scope_s": scope,
        "provenance": {
            "human_groups": sum(1 for g in groups if g["provenance"] == "human"),
            "model_groups": sum(1 for g in groups if g["provenance"] == "model"),
            "model_low_conf": sorted(low),
            "blank_filled": filled,
        },
        "groups": groups,
        "utterances": utts,
    }
    (out_dir / "ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    A.write_rttm(utts, out_dir / "ref.rttm", key="role")
    A.write_rttm(utts, out_dir / "ref_labels.rttm", key="speaker")

    lines = [f"{g['start']:.2f}\t{g['end']:.2f}\t"
             f"{''.join(p['text'] for p in g['parts'] if p['role'] != 'other')}" for g in groups]
    (out_dir / "ref.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    role_dur = Counter()
    for u in utts:
        role_dur[u["role"]] += u["end"] - u["start"]
    total = sum(role_dur.values()) or 1.0
    print(f"[真源] {args.tag}  人工 {ref['provenance']['human_groups']} 组 / 模型 {ref['provenance']['model_groups']} 组")
    print(f"  分段 {len(utts)} | 教师 {role_dur['teacher']/60:.1f} min ({role_dur['teacher']/total:.1%})"
          f" | 学生 {role_dur['student']/60:.1f} min ({role_dur['student']/total:.1%})")
    print(f"  排除旁白 {n_other} 段 | 课堂范围 {scope[0]:.1f}–{scope[1]:.1f} s"
          f"（{ (scope[1]-scope[0])/60:.1f} min）")
    if filled:
        print(f"  补齐空标签 {len(filled)} 处：{filled}")
    print(f"  低置信（混合句）{len(low)} 处：{sorted(low)}")
    print(f"  写出 {out_dir}/ref.json|ref.rttm|ref_labels.rttm|ref.txt")


if __name__ == "__main__":
    main()

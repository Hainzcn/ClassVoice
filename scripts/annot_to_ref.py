"""把人工精校的标注表固化为评测真源（ground truth）。

输入：annot/L5_erquan_标注.xlsx
输出：annot/L5_erquan/   （随仓库走；data/ 被 gitignore）
  ref.json  按"系统句"分组的参考结果（组内可含多个说话人分段）
  ref.rttm  角色级 RTTM（teacher/student），供 DER 计算
  ref.txt   组级参考文本（每行一句），供 CER 计算

为什么以"系统句"为组：
老师是在系统分好句的基础上改的，所以能确定的是「这句话里有哪些人、各说了什么」，
而**无法**得到组内精确的分段时刻（那正是系统没做好的地方）。因此：
  - 组级边界可信 → 用于 CER、提问判定、句数统计；
  - 组内分段按字数比例分配时间 → 仅用于 RTTM/回合统计，报告里必须注明是近似。
诚实标注这一点，比编一个精确到毫秒的假边界更有用。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
H = {
    "idx": 0, "start": 1, "end": 2, "dur": 3, "sys_spk": 4, "conf": 5,
    "sys_text": 6, "sys_judge": 7, "spk": 8, "text": 9, "is_q": 10,
    "answered": 11, "note": 12,
}
STUDENT_ALIASES = {"全体", "学生", "students", "student", "all"}


def ts(value) -> float | None:
    """'04:45.75' / '1:02:03.5' / 数字 -> 秒。"""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    parts = str(value).strip().split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    total = 0.0
    for p in parts:
        total = total * 60.0 + p
    return total


def to_role(spk: str | None, teacher: str) -> str:
    if not spk:
        return "unknown"
    s = str(spk).strip()
    if s == teacher:
        return "teacher"
    if s in STUDENT_ALIASES or s.startswith("spk") or s.startswith("stu"):
        return "student"
    return "student"


def load_groups(xlsx: Path, teacher: str = "spk1") -> list[dict]:
    wb = load_workbook(xlsx, data_only=True)
    if "标注表" not in wb.sheetnames:
        raise SystemExit(f"{xlsx} 缺少 sheet：标注表")
    ws = wb["标注表"]

    def cell(r: int, key: str):
        return ws.cell(row=r, column=H[key] + 1).value

    groups: list[dict] = []
    cur: dict | None = None
    for r in range(2, ws.max_row + 1):
        spk = cell(r, "spk")
        text = cell(r, "text")
        text = "" if text is None else str(text).strip()
        start, end = ts(cell(r, "start")), ts(cell(r, "end"))
        if start is not None:
            cur = {
                "row": r,
                "index": cell(r, "idx"),
                "start": start,
                "end": end if end is not None else start,
                "sys_speaker": cell(r, "sys_spk"),
                "speaker_conf": cell(r, "conf"),
                "sys_text": str(cell(r, "sys_text") or "").strip(),
                "is_question": str(cell(r, "is_q") or "").strip() == "是",
                "answered": str(cell(r, "answered") or "").strip() == "是",
                "parts": [],
            }
            groups.append(cur)
            if text or spk:
                cur["parts"].append({"speaker": spk, "role": to_role(spk, teacher), "text": text})
        else:
            if cur is None:
                if not text:
                    continue
                raise SystemExit(f"行 {r} 无时间戳且没有可附着的上一句：{text[:30]}")
            if text or spk:
                cur["parts"].append({"speaker": spk, "role": to_role(spk, teacher), "text": text})
    return groups


def allocate(groups: list[dict]) -> list[dict]:
    """给每个组内的分段按字数比例分配时间，得到扁平的 utterance 列表。"""
    flat: list[dict] = []
    for g in groups:
        parts = [p for p in g["parts"] if p["text"]]
        if not parts:
            continue
        span = max(0.0, g["end"] - g["start"])
        weights = [max(1, len(p["text"])) for p in parts]
        total_w = sum(weights)
        t = g["start"]
        for p, w in zip(parts, weights):
            dur = span * w / total_w if len(parts) > 1 else span
            flat.append({
                "group": g["row"],
                "start": round(t, 3),
                "end": round(t + dur, 3),
                "role": p["role"],
                "speaker": p["speaker"],
                "text": p["text"],
                "approx_time": len(parts) > 1,
            })
            t += dur
    return flat


def write_rttm(utterances: list[dict], path: Path, key: str = "role") -> None:
    lines = []
    for i, u in enumerate(sorted(utterances, key=lambda x: x["start"])):
        dur = max(0.01, u["end"] - u["start"])
        lines.append(
            f"SPEAKER L5_erquan 1 {u['start']:.3f} {dur:.3f} <NA> <NA> {u[key]} <NA> <NA>"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(ROOT / "annot" / "L5_erquan_标注.xlsx"))
    ap.add_argument("--tag", default="L5_erquan")
    ap.add_argument("--teacher", default="spk1", help="哪个标注标签代表教师")
    ap.add_argument("--out-dir", default=str(ROOT / "annot"))
    ap.add_argument("--dump", action="store_true", help="打印组结构供核对")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = load_groups(Path(args.xlsx), teacher=args.teacher)
    utterances = allocate(groups)

    ref = {
        "source": str(Path(args.xlsx).relative_to(ROOT)).replace("\\", "/"),
        "teacher_label": args.teacher,
        "n_groups": len(groups),
        "n_utterances": len(utterances),
        "groups": groups,
        "utterances": utterances,
    }
    (out_dir / "ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    write_rttm(utterances, out_dir / "ref.rttm", key="role")
    write_rttm(utterances, out_dir / "ref_labels.rttm", key="speaker")

    lines = []
    for g in groups:
        text = "".join(p["text"] for p in g["parts"])
        lines.append(f"{g['start']:.2f}\t{g['end']:.2f}\t{text}")
    (out_dir / "ref.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- 汇总 ----
    role_dur = Counter()
    for u in utterances:
        role_dur[u["role"]] += u["end"] - u["start"]
    total = sum(role_dur.values()) or 1.0
    n_split = sum(1 for g in groups if len([p for p in g["parts"] if p["text"]]) > 1)
    n_q = sum(1 for g in groups if g["is_question"])
    spk_used = Counter(p["speaker"] for g in groups for p in g["parts"] if p["text"])
    switched = 0
    prev = None
    for u in utterances:
        if prev is not None and u["role"] != prev:
            switched += 1
        prev = u["role"]

    print(f"[真源] {args.tag}")
    print(f"  组数 {len(groups)} | 分段 {len(utterances)} | 组内多人 {n_split} | 近似时间 {sum(1 for u in utterances if u['approx_time'])}")
    print(f"  教师发言 {role_dur['teacher']/60:.1f} min ({role_dur['teacher']/total:.1%})"
          f" | 学生 {role_dur['student']/60:.1f} min ({role_dur['student']/total:.1%})")
    print(f"  角色切换 {switched} 次 | 真提问 {n_q} 句")
    print(f"  标注说话人清点: {dict(spk_used)}  -> 学生侧不同标签 {len([k for k in spk_used if k != args.teacher])} 个")
    print(f"  写出: {out_dir}/ref.json|ref.rttm|ref_labels.rttm|ref.txt")

    if args.dump:
        for g in groups:
            if len(g["parts"]) > 1:
                print(f"  [组 {g['row']}] {g['start']:.1f}-{g['end']:.1f} {g['sys_text'][:30]}")
                for p in g["parts"]:
                    print(f"      {p['speaker']:6} {p['text'][:34]}")


if __name__ == "__main__":
    main()

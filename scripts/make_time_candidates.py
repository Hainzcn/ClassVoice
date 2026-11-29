# -*- coding: utf-8 -*-
"""为无时间戳的精校真源生成**机器时间候选**，供人工听音核验。

真源 ``annot/L6_congcong_标注_简表.txt`` 只有顺序、角色与文本，没有时刻。
本脚本用一次真实运行的转写做单调序列对齐（与 ``eval_plain_ref.py`` 同一口径），
把每个系统句的起止当作该参考行的候选时刻，并标注三类不确定性：

  single  一行只配到一个系统句：候选时刻较可信，仍需听音确认；
  merged  多行参考配到同一系统句（系统把换人处并成了一句）：候选时刻只覆盖整段，
          行内边界不可用；
  unmatched 没有配上：没有候选时刻。

**输出不是人工真值。** 人工核验结果填进 xlsx 的「人工确认起/止」列后，
再由 ``scripts/eval_region_ref.py`` 读取并计算局部窗口指标。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import eval_plain_ref as plain  # noqa: E402

SHEET_HEAD = [
    "参考行号", "角色", "文本", "候选起", "候选止", "候选时长", "配对系统句",
    "配对方式", "字面覆盖", "人工确认起", "人工确认止", "人工判定角色",
    "核验人", "核验日期", "备注",
]


def build_candidates(ref: list[dict], hyp: list[dict], pairs: list[tuple[int, int]],
                     match_min: float) -> list[dict]:
    by_ref: dict[int, list[int]] = {}
    for i, j in pairs:
        by_ref.setdefault(i, []).append(j)
    rbig = [plain.bigrams(r["text"]) for r in ref]
    hbig = [plain.bigrams(h["text"]) for h in hyp]
    rows = []
    for i, r in enumerate(ref):
        hits = by_ref.get(i, [])
        row = {
            "ref_line": r["line"], "role": r["role"], "text": r["text"],
            "cand_start": None, "cand_end": None, "cand_dur": None,
            "hyp_index": None, "match": "unmatched", "char_cover": 0.0,
        }
        if hits:
            start = min(hyp[j]["start"] for j in hits)
            end = max(hyp[j]["end"] for j in hits)
            cover = max((len(rbig[i] & hbig[j]) / max(1, len(rbig[i]))) for j in hits)
            row.update(cand_start=round(start, 3), cand_end=round(end, 3),
                       cand_dur=round(end - start, 3),
                       hyp_index=",".join(str(hyp[j].get("index", j)) for j in hits),
                       match="single" if len(hits) == 1 else "merged",
                       char_cover=round(cover, 3))
            if row["char_cover"] < match_min:
                row["match"] = "weak"
        rows.append(row)
    return rows


def pick_representative(rows: list[dict], limit: int = 8) -> list[dict]:
    """挑出短应答、快速换人、长朗读三类代表行，供人工优先听音。"""
    picked: dict[int, str] = {}

    def add(row: dict, why: str) -> None:
        if row["cand_start"] is None or row["ref_line"] in picked:
            return
        picked[row["ref_line"]] = why

    timed = [r for r in rows if r["cand_start"] is not None]
    # 1) 短应答：学生行且不超过 6 字，且上一行是教师
    for prev, cur in zip(timed, timed[1:]):
        if cur["role"] == "student" and len(cur["text"]) <= 6 and prev["role"] == "teacher":
            add(cur, "短应答")
    # 2) 快速换人：相邻两行角色不同且间隔不足 0.5 s
    for prev, cur in zip(timed, timed[1:]):
        if prev["role"] != cur["role"] and (cur["cand_start"] - prev["cand_end"]) < 0.5:
            add(cur, "快速换人")
            add(prev, "快速换人")
    # 3) 长朗读/齐读：学生行且文本长度不少于 40 字
    for row in timed:
        if row["role"] == "student" and len(row["text"]) >= 40:
            add(row, "长朗读")
    out = []
    for row in rows:
        if row["ref_line"] in picked:
            out.append({**row, "why": picked[row["ref_line"]]})
        if len(out) >= limit * 3:
            break
    return out


def write_sheet(path: Path, rows: list[dict], region_rows: list[dict],
                representative: list[dict], meta: dict) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    note = wb.active
    note.title = "说明"
    lines = [
        "L6 精校真源时间戳候选（机器对齐，非人工真值）",
        "",
        f"来源运行：{meta['run']}",
        f"运行转写 SHA256：{meta['run_sha256']}",
        f"参考文件：{meta['ref']}",
        f"参考 SHA256：{meta['ref_sha256']}",
        f"生成时间：{meta['created_at']}",
        f"对齐阈值 match_min={meta['match_min']}；配对行数 {meta['n_pairs']}／参考行数 {meta['n_ref_lines']}",
        "",
        "用法：",
        "1. 只核验「待核验」工作表中的行，听原录音确认每行起止时刻与角色；",
        "2. 在「人工确认起」「人工确认止」填秒数（保留两位小数），角色有争议时填「人工判定角色」；",
        "3. 填「核验人」「核验日期」；无法确定的行在备注写「不确定」并保留空时间；",
        "4. 有争议的行建议由第二位成员复核，两人结论不一致时在备注记录。",
        "",
        "注意：候选时刻来自系统输出，候选与系统一致不等于正确；本表不得在未核验时当作人工真值。",
        "局部窗口指标由 scripts/eval_region_ref.py 读取本表计算，分母只含已核验行。",
    ]
    for i, text in enumerate(lines, 1):
        cell = note.cell(row=i, column=1, value=text)
        if i == 1:
            cell.font = Font(bold=True, size=13)
    note.column_dimensions["A"].width = 110

    def sheet(title: str, data: list[dict], why: bool = False) -> None:
        ws = wb.create_sheet(title)
        head = SHEET_HEAD + (["选取原因"] if why else [])
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDE7F5")
        for row in data:
            ws.append([
                row["ref_line"], row["role"], row["text"], row["cand_start"], row["cand_end"],
                row["cand_dur"], row["hyp_index"], row["match"], row["char_cover"],
                None, None, None, None, None, None,
            ] + ([row.get("why", "")] if why else []))
        widths = [9, 7, 44, 9, 9, 9, 10, 9, 9, 11, 11, 11, 9, 11, 24]
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[chr(64 + i)].width = w
        for r in ws.iter_rows(min_row=2):
            r[2].alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"

    sheet("待核验", region_rows + [r for r in representative if r not in region_rows], why=True)
    sheet("全部候选", rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_clips(rows: list[dict], audio: Path, out_dir: Path, pad: float) -> list[dict]:
    """按候选区间切出小段 wav，便于逐条听音。"""
    try:
        import numpy as np
        import soundfile as sf
    except Exception as exc:  # pragma: no cover
        print(f"[跳过切片] 缺少 soundfile/numpy：{exc}")
        return []
    data, rate = sf.read(str(audio), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for row in rows:
        if row["cand_start"] is None:
            continue
        lo = max(0, int((row["cand_start"] - pad) * rate))
        hi = min(len(data), int((row["cand_end"] + pad) * rate))
        if hi - lo < int(0.2 * rate):
            continue
        name = f"L{row['ref_line']:03d}_{row['role'][:1]}.wav"
        sf.write(out_dir / name, data[lo:hi], rate, subtype="PCM_16")
        made.append({"ref_line": row["ref_line"], "file": name,
                     "start": round(lo / rate, 3), "end": round(hi / rate, 3)})
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", type=Path, default=ROOT / "annot" / "L6_congcong_标注_简表.txt")
    ap.add_argument("--run", type=Path, required=True, help="带 transcript.json 的一次运行目录")
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--match-min", type=float, default=0.4)
    ap.add_argument("--window", nargs="*", default=["440:468"],
                    help="优先核验的时间窗，格式 起:止，可给多个")
    ap.add_argument("--audio", type=Path, default=ROOT / "data" / "lecture" / "L6_congcong_50pct.mp3")
    ap.add_argument("--clip-dir", type=Path, default=None)
    ap.add_argument("--pad", type=float, default=1.5)
    ap.add_argument("--out-json", type=Path, default=ROOT / "reports" / "l6_time_candidates.json")
    ap.add_argument("--out-xlsx", type=Path,
                    default=ROOT / "annot" / "L6_congcong" / "时间标注候选_自动对齐.xlsx")
    args = ap.parse_args()

    ref, n_aside = plain.load_plain_ref(args.ref)
    hyp = plain.load_run(args.run, args.teacher)
    pairs = plain.align(ref, hyp, args.match_min)
    rows = build_candidates(ref, hyp, pairs, args.match_min)

    windows = []
    for spec in args.window:
        lo, hi = (float(x) for x in spec.split(":"))
        windows.append((lo, hi))
    region_rows = []
    for row in rows:
        if row["cand_start"] is None:
            continue
        mid = 0.5 * (row["cand_start"] + row["cand_end"])
        if any(lo <= mid <= hi for lo, hi in windows):
            region_rows.append({**row, "why": "指定窗口"})
    representative = pick_representative(rows)

    meta = {
        "kind": "machine_time_candidates",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": str(args.run.resolve()), "ref": str(args.ref.resolve()),
        "run_sha256": hashlib.sha256((args.run / "transcript.json").read_bytes()).hexdigest(),
        "ref_sha256": hashlib.sha256(args.ref.read_bytes()).hexdigest(),
        "match_min": args.match_min, "n_pairs": len(pairs),
        "n_ref_lines": len(ref), "n_ref_aside": n_aside,
        "windows": windows,
        "counts": {
            "single": sum(r["match"] == "single" for r in rows),
            "merged": sum(r["match"] == "merged" for r in rows),
            "weak": sum(r["match"] == "weak" for r in rows),
            "unmatched": sum(r["match"] == "unmatched" for r in rows),
        },
        "warning": "机器候选，未经人工听音确认，不得当作人工真值使用",
        "rows": rows,
    }

    clip_dir = args.clip_dir or (args.run / "annotation_clips")
    clips = write_clips(region_rows + [r for r in representative if r not in region_rows],
                        args.audio, clip_dir, args.pad)
    meta["clips"] = {"dir": str(clip_dir), "n": len(clips), "items": clips}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    write_sheet(args.out_xlsx, rows, region_rows, representative, meta)

    print(json.dumps({k: meta[k] for k in ("n_pairs", "n_ref_lines", "counts", "windows")},
                     ensure_ascii=False, indent=2))
    print(f"[写出] {args.out_json}")
    print(f"[写出] {args.out_xlsx}")
    print(f"[切片] {len(clips)} 段 -> {clip_dir}")


if __name__ == "__main__":
    main()

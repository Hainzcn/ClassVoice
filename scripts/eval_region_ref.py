# -*- coding: utf-8 -*-
"""在已人工核验的局部窗口上计算角色、边界与 DER 指标。

与整课评测的分工：
  * 整课口径（``benchmark_frozen.py``／``eval_plain_ref.py``）不依赖时间戳，只按文本配对；
  * 本脚本只在**已带时间戳的局部窗口**上计算含时间的指标，分母只含该窗口内已核验行。

数据来源是 ``make_time_candidates.py`` 生成的 xlsx：只有填了「人工确认起/止」的行
才计入分母；未填的行既不进分母也不进分子。加 ``--use-candidate`` 可以用机器候选
跑通流程，但输出会标记 ``reference_status=machine_candidate``，不得作为验收指标。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate.der import compute_der  # noqa: E402
from src.speaker.rttm import Turn  # noqa: E402


def read_sheet(path: Path, use_candidate: bool) -> tuple[list[dict], str, dict]:
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True)
    if "全部候选" not in wb.sheetnames:
        raise SystemExit("xlsx 缺少「全部候选」工作表")
    ws = wb["全部候选"]
    head = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    idx = {name: head.index(name) for name in head}

    def cell(row, name):
        i = idx.get(name)
        return row[i] if i is not None else None

    rows, n_confirmed, n_candidate = [], 0, 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row is None or row[0] is None:
            continue
        role_ref = "teacher" if str(cell(row, "角色")).startswith("t") else "student"
        start = cell(row, "人工确认起")
        end = cell(row, "人工确认止")
        reviewer = cell(row, "核验人")
        status = "human_confirmed"
        if not (isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start):
            if not use_candidate:
                continue
            start, end = cell(row, "候选起"), cell(row, "候选止")
            if not (isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start):
                continue
            status, reviewer = "machine_candidate", "自动对齐"
            n_candidate += 1
        else:
            n_confirmed += 1
        role_final = cell(row, "人工判定角色") or role_ref
        role_final = "teacher" if str(role_final).startswith(("t", "师", "1")) else "student"
        rows.append({
            "ref_line": int(cell(row, "参考行号")), "role": role_final,
            "role_ref": role_ref, "text": str(cell(row, "文本") or ""),
            "start": float(start), "end": float(end), "status": status,
            "reviewer": reviewer or "", "note": str(cell(row, "备注") or ""),
        })
    status = "human_confirmed" if n_confirmed else ("machine_candidate" if n_candidate else "empty")
    return rows, status, {"n_confirmed": n_confirmed, "n_candidate": n_candidate}


def load_hyp(run_dir: Path, teacher: str) -> list[dict]:
    data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    return [{"index": u.get("index"), "start": float(u["start"]), "end": float(u["end"]),
             "speaker": u["speaker"], "text": u["text"],
             "role": "teacher" if u["speaker"] == teacher else "student"} for u in utts]


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def evaluate_region(ref: list[dict], hyp: list[dict], window: tuple[float, float],
                    min_overlap_ratio: float, collar_s: float) -> dict:
    lo, hi = window
    ref = [r for r in ref if r["end"] > lo and r["start"] < hi]
    hyp = [h for h in hyp if h["end"] > lo and h["start"] < hi]
    if not ref:
        return {"status": "empty_region", "window": [lo, hi]}

    start_err, end_err, matched_rows, correct_rows = [], [], 0, 0
    details = []
    for r in ref:
        dur = r["end"] - r["start"]
        best, best_ov = None, 0.0
        for h in hyp:
            ov = overlap(r["start"], r["end"], h["start"], h["end"])
            if ov > best_ov:
                best, best_ov = h, ov
        item = {"ref_line": r["ref_line"], "role": r["role"], "text": r["text"][:24],
                "ref_start": round(r["start"], 2), "ref_end": round(r["end"], 2)}
        if best is not None and best_ov >= max(0.2, min_overlap_ratio * max(dur, 1e-6)):
            matched_rows += 1
            ok = best["role"] == r["role"]
            correct_rows += int(ok)
            start_err.append(abs(best["start"] - r["start"]))
            end_err.append(abs(best["end"] - r["end"]))
            item.update(hyp_start=round(best["start"], 2), hyp_end=round(best["end"], 2),
                        hyp_role=best["role"], role_ok=ok,
                        overlap_s=round(best_ov, 2))
        else:
            item.update(hyp_role=None, role_ok=False, overlap_s=round(best_ov, 2))
        details.append(item)

    # 帧级 DER：局部标注没覆盖整段窗口，若按整窗算分母，未标注区间会被当成
    # 系统的误报（上一版就出现过 DER 415%）。因此取「已标注参考时段的并集」，
    # 把参考与系统都裁剪到这些时段再拼成连续时间轴，分母只含并集时长。
    spans = sorted((r["start"], r["end"]) for r in ref)
    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    def to_axis(t: float) -> float:
        offset = 0.0
        for s, e in merged:
            if t <= s:
                return offset
            if t < e:
                return offset + (t - s)
            offset += e - s
        return offset

    def clip(rows, key):
        out = []
        for r in rows:
            for s, e in merged:
                a, b = max(s, r["start"]), min(e, r["end"])
                if b > a:
                    out.append(Turn(start=to_axis(a), end=to_axis(b), speaker=key(r)))
        return out

    total_marked = sum(e - s for s, e in merged)
    der = compute_der(clip(ref, lambda r: r["role"]), clip(hyp, lambda h: h["role"]),
                      total_marked, collar_s=collar_s, ignore_overlap=True)
    der["basis"] = "仅参考已标注时段的并集；未标注区间不计入"
    der["n_marked_spans"] = len(merged)
    der["marked_duration_s"] = round(total_marked, 2)

    n_ref = len(ref)
    return {
        "status": "ok", "window": [lo, hi], "window_s": round(hi - lo, 2),
        "n_ref_lines": n_ref,
        "n_matched": matched_rows,
        "n_role_correct": correct_rows,
        "coverage": round(matched_rows / max(1, n_ref), 4),
        "role_acc_matched": round(correct_rows / max(1, matched_rows), 4),
        "correct_reference_coverage": round(correct_rows / max(1, n_ref), 4),
        "boundary_abs_err_s": {
            "start_median": round(statistics.median(start_err), 3) if start_err else None,
            "end_median": round(statistics.median(end_err), 3) if end_err else None,
            "start_p90": round(sorted(start_err)[int(0.9 * (len(start_err) - 1))], 3) if start_err else None,
            "end_p90": round(sorted(end_err)[int(0.9 * (len(end_err) - 1))], 3) if end_err else None,
        },
        "der": der,
        "denominator_note": "分母只含本窗口内已核验（或候选）参考行；未核验行不计入",
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sheet", type=Path,
                    default=ROOT / "annot" / "L6_congcong" / "时间标注候选_自动对齐.xlsx")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--window", required=True, help="起:止，例如 440:468")
    ap.add_argument("--use-candidate", action="store_true",
                    help="没有人工确认时用机器候选跑通流程；输出会标记 machine_candidate")
    ap.add_argument("--min-overlap-ratio", type=float, default=0.5)
    ap.add_argument("--collar", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "l6_window_eval.json")
    args = ap.parse_args()

    lo, hi = (float(x) for x in args.window.split(":"))
    ref, status, counts = read_sheet(args.sheet, args.use_candidate)
    hyp = load_hyp(args.run, args.teacher)
    result = evaluate_region(ref, hyp, (lo, hi), args.min_overlap_ratio, args.collar)
    result.update({
        "kind": "region_eval",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sheet": str(args.sheet.resolve()), "run": str(args.run.resolve()),
        "reference_status": status, "sheet_counts": counts,
        "tolerance": {"min_overlap_ratio": args.min_overlap_ratio, "der_collar_s": args.collar},
        "warning": ("参考为机器候选，未经人工听音确认，本结果只用于检查流程与口径，"
                    "不得作为验收指标" if status != "human_confirmed" else
                    "参考为人工确认行，仍需注明窗口范围与分母"),
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in
                      ("reference_status", "status", "n_ref_lines", "n_matched", "role_acc_matched",
                       "coverage", "correct_reference_coverage", "boundary_abs_err_s")},
                     ensure_ascii=False, indent=2))
    print(f"[写出] {args.out}")


if __name__ == "__main__":
    main()

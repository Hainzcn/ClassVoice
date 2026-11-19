"""生成人工标注表（Excel）。

把流水线的转写结果整理成一张可直接纠正的表：系统判定预填好，人只改错的地方。
表格填完后由 annot_to_ref.py 转成 RTTM / 参考文本，算 DER、CER、cpCER。

用法：
    python scripts/make_annotation_sheet.py --tag L5_erquan
    python scripts/make_annotation_sheet.py --tag L6_congcong --out annot/L6_标注.xlsx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "interact_v3"
ANNOT_DIR = ROOT / "annot"

HEAD_FILL = PatternFill("solid", fgColor="E8E6DF")
LOW_CONF_FILL = PatternFill("solid", fgColor="FFF3C4")
QUESTION_FILL = PatternFill("solid", fgColor="E6F1FB")
EDIT_FILL = PatternFill("solid", fgColor="FFFFFF")
THIN = Side(style="thin", color="D0CEC6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

COLUMNS = [
    ("序号", 6),
    ("起始", 11),
    ("结束", 11),
    ("时长(s)", 8),
    ("系统说话人", 11),
    ("归属置信度", 10),
    ("系统文本（参考，勿改）", 52),
    ("系统判定", 9),
    ("标注说话人", 12),
    ("文本订正（直接改这里）", 52),
    ("是否提问", 9),
    ("学生是否作答", 11),
    ("备注", 18),
]


def fmt_time(sec: float) -> str:
    m, s = divmod(float(sec), 60.0)
    return f"{int(m):02d}:{s:05.2f}"


def judge(u: dict) -> str:
    if u.get("self_question"):
        return "设问"
    if u.get("is_question"):
        return "提问"
    return "陈述"


def build(tag: str, out_path: Path) -> Path:
    # tag 既可以是 interact_v3 下的目录名，也可以直接是运行目录（outputs/L6_reseg）
    direct = Path(tag)
    direct = direct if direct.is_absolute() else ROOT / direct
    src = direct / "transcript.json"
    if not src.exists():
        src = OUT_DIR / str(tag) / "transcript.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    meta = data.get("meta", {}) if isinstance(data, dict) else {}

    wb = Workbook()
    ws = wb.active
    ws.title = "标注表"

    for i, (name, width) in enumerate(COLUMNS, start=1):
        ws.cell(row=1, column=i, value=name)
        ws.column_dimensions[get_column_letter(i)].width = width
    for i in range(1, len(COLUMNS) + 1):
        c = ws.cell(row=1, column=i)
        c.fill, c.border = HEAD_FILL, BORDER
        c.font = Font(bold=True, size=10)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 34

    for r, u in enumerate(utts, start=2):
        conf = float(u.get("speaker_conf") or 0.0)
        kind = judge(u)
        values = [
            r - 1,
            fmt_time(u["start"]),
            fmt_time(u["end"]),
            round(float(u["end"]) - float(u["start"]), 2),
            u.get("speaker") or "",
            round(conf, 3),
            u.get("text", ""),
            kind,
            u.get("speaker") or "",
            u.get("text", ""),
            "是" if kind == "提问" else ("否" if kind == "陈述" else "否"),
            "",
            "",
        ]
        for i, v in enumerate(values, start=1):
            c = ws.cell(row=r, column=i, value=v)
            c.border = BORDER
            c.alignment = Alignment(vertical="top", wrap_text=i in (7, 10, 13))
        if conf < 0.6:
            for i in range(1, len(COLUMNS) + 1):
                ws.cell(row=r, column=i).fill = LOW_CONF_FILL
        if kind in ("提问", "设问"):
            ws.cell(row=r, column=8).fill = QUESTION_FILL
            ws.cell(row=r, column=11).fill = QUESTION_FILL
        ws.cell(row=r, column=9).fill = EDIT_FILL
        ws.cell(row=r, column=10).fill = EDIT_FILL
        ws.cell(row=r, column=11).fill = EDIT_FILL
        ws.cell(row=r, column=12).fill = EDIT_FILL
        ws.cell(row=r, column=13).fill = EDIT_FILL
        ws.row_dimensions[r].height = 30

    last = len(utts) + 1
    low_n = sum(1 for u in utts if float(u.get("speaker_conf") or 0.0) < 0.6)
    q_n = sum(1 for u in utts if judge(u) in ("提问", "设问"))
    dv_spk = DataValidation(type="list", formula1='"spk1,spk2,全体,非语音"', allow_blank=True)
    dv_spk.error, dv_spk.errorTitle = "请从下拉里选，或直接输入新的说话人标签", "无效输入"
    dv_yn = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    ws.add_data_validation(dv_spk)
    ws.add_data_validation(dv_yn)
    dv_spk.add(f"I2:I{last}")
    dv_yn.add(f"K2:K{last}")
    dv_yn.add(f"L2:L{last}")

    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:M{last}"

    info = wb.create_sheet("填表说明")
    info.column_dimensions["A"].width = 108
    lines = [
        ("素材", True),
        (f"{meta.get('audio', tag)}", False),
        (f"时长 {meta.get('duration_s', 0) / 60:.1f} min，共 {len(utts)} 句，"
         f"系统判定 {meta.get('clustering', {}).get('n_speakers', '?')} 位说话人", False),
        ("", False),
        ("要填的只有三列", True),
        ("I 标注说话人：这句是谁说的。系统已预填，对就不动，错了改。", False),
        ("  可选 spk1 / spk2 / 全体（齐读、全班应答）/ 非语音（咳嗽、掌声、翻页）。", False),
        ("  spk1、spk2 只是代号，谁对应老师不影响计算，不用改成 teacher/student。", False),
        ("  “全体”会被计入学生侧，不是第三个人。", False),
        ("J 文本订正：直接在原格里改，改错字漏字多字即可，不用重打整句。", False),
        ("  标点不用管（计算前会去标点）；断句错了要动——把切成两句的合成一句，", False),
        ("  或者反过来在句末补一句。", False),
        ("K 是否提问：这句是不是面向学生的提问。设问、自问自答填“否”。", False),
        ("L 学生是否作答：仅对该句是提问时填，其余留空。", False),
        ("", False),
        ("什么算“提问”，什么算“设问”", True),
        ("提问：说给学生的，期待有人答。例：“同学们，这个基区怎么样呢？”", False),
        ("设问：自问自答、只为推进讲解，不等人答。例：“这是为什么呢？因为……”，填“否”。", False),
        ("陈述：不带疑问的讲述，填“否”。即使句尾有个“吧”“啊”也别当提问。", False),
        ("", False),
        ("一句里其实有两个人在说怎么办", True),
        ("最省事的做法：把该行整句复制成两行（序号两行写同一个值即可），", False),
        ("上面一行填先说话的人、只留他那半句，下面一行填后说话的人、只留另半句。", False),
        ("系统确实识别不出的（全是噪声），I 填“非语音”。", False),
        ("", False),
        ("怎么判断哪些行要重点看", True),
        (f"黄色底 = 归属置信度低于 0.6，全表最可能是错的，共 {low_n} 行，优先核这些。", False),
        (f"浅蓝底 = 系统判定为提问或设问，共 {q_n} 行，重点复核 K 列判断对不对。", False),
        ("注意：K 列的初值来自规则启发式，实测精确率约六成，不要因为“系统说否”就跳过。", False),
        ("", False),
        ("填完怎么办", True),
        ("把文件放回 annot/ 下（原名即可），告诉我一声，我转成 RTTM 与参考文本，", False),
        ("算出 DER、CER、cpCER 和提问的精确率/召回率，写进 reports/。", False),
        ("不需要标：音素、逐字时间戳、情感、教学法编码——这些不进评测口径。", False),
    ]
    for r, (text, bold) in enumerate(lines, start=1):
        c = info.cell(row=r, column=1, value=text)
        c.font = Font(bold=bold, size=11 if bold else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if text == "":
            info.row_dimensions[r].height = 8

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="L5_erquan", help="outputs/interact_v3 下的运行目录名")
    ap.add_argument("--run", default=None,
                    help="直接指定一次运行目录（如 outputs/L6_reseg），优先于 --tag")
    ap.add_argument("--out", default=None, help="输出 xlsx 路径")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ANNOT_DIR / f"{args.tag}_标注.xlsx"
    if args.run:
        path = build(Path(args.run), out)
    else:
        path = build(args.tag, out)
    print(f"已生成 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

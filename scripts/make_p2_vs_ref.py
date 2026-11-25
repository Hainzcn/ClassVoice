# -*- coding: utf-8 -*-
"""生成「P2 转写 vs 真源」的按时间合并对照页，供修订真源使用。

`make_audit_table.py` 以真源行为骨架、回答"系统判对没有"；本脚本换成按时间
合并的双栏视图，回答"真源缺了什么、多了什么"，因为 P2 的粒度已经细于真源，
单纯按真源行遍历会把这些差异挤进同一个单元格里看不出来。

三种行：

    配对行    真源第 i 行 ↔ P2 第 j 句，附角色判定与字差；
    真源独有  该行没有 P2 句承接 → 漏句；
    P2 独有   该句没有真源行承接 → 真源缺记，附全局覆盖率提示。

覆盖率只作提示不作定论：P2 常把一句切成两三字的小段，真源其实写过（如"茫
然""赤裸"在真源里是词语认读行），这类片段覆盖率会偏低但并非缺漏，需人工
结合上下文判断。

用法：
    python scripts/make_p2_vs_ref.py
    python scripts/make_p2_vs_ref.py --cut-end 2333.0
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import eval_plain_ref as E  # noqa: E402

LINE_RE = re.compile(r"^\[\s*([\d.]+)\s*-\s*([\d.]+)\s*\]\s*(spk\d+)\s*[｜|]\s*(.*)$")
WS_RE = re.compile(r"\s+")

CSS = """
:root{--paper:#fbfaf7;--ink:#1c1b19;--soft:#6b665e;--line:#e4dfd5;
--t1:#1f5f8b;--t2:#a8621b;--ok:#2f7a52;--bad:#b3372c;--miss:#8a8378;--gap:#7a5ea8;}
*{box-sizing:border-box}
body{margin:0;background:#efece5;color:var(--ink);
font-family:"Songti SC","Source Han Serif SC","Noto Serif SC",Georgia,"SimSun",serif}
.page{max-width:1180px;margin:0 auto;background:var(--paper);padding:46px 54px 64px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h1{font-size:20px;margin:0 0 6px;font-weight:600}
.sub{font-size:12.5px;color:var(--soft);line-height:1.7;border-bottom:2px solid var(--ink);padding-bottom:12px;margin-bottom:8px}
.stat{display:flex;gap:26px;flex-wrap:wrap;margin:16px 0 22px;font-size:12.5px;color:var(--soft)}
.stat b{color:var(--ink);font-weight:600;font-size:15px}
table{width:100%;border-collapse:collapse;font-size:13.5px;line-height:1.7}
th{text-align:left;font-weight:600;font-size:11.5px;letter-spacing:.06em;color:var(--soft);
border-bottom:1.5px solid var(--ink);padding:7px 8px;background:var(--paper);position:sticky;top:0}
td{padding:4px 8px;vertical-align:top;border-bottom:1px solid var(--line)}
td.n{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;color:var(--soft);text-align:right;width:38px}
td.ln{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;color:var(--soft);text-align:right;width:34px}
td.t{width:104px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;color:var(--soft);white-space:nowrap}
td.v{width:74px;font-size:12px;white-space:nowrap}
td.d{width:52px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;white-space:nowrap;text-align:right}
.sid{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;font-weight:700;color:#fff;
display:inline-block;width:17px;height:17px;line-height:17px;text-align:center;border-radius:4px;margin-right:5px}
.s1{background:var(--t1)} .s2{background:var(--t2)}
tr.bad td{background:#fdf0ee}
tr.bad td.v{color:var(--bad);font-weight:600}
tr.miss td{background:#f4f2ed;color:var(--miss)}
tr.merge td.v{color:var(--bad);font-weight:600}
tr.extra td{background:#f8f4fc}
tr.extra td.v{color:var(--gap);font-weight:600}
tr.frag td{background:#f4f3ef}
tr.frag td.v{color:var(--soft)}
tr.out td{background:#eeebe4;color:#9a948a}
tr.frag td.tx, tr.out td.tx{color:#8f897e}
td.tx{color:#33312d}
ins{background:#e8f3ec;border-bottom:1px solid var(--ok);text-decoration:none;color:#1d5c3c}
del{color:var(--bad);text-decoration:line-through;text-decoration-thickness:1px;opacity:.75}
.note{margin-top:28px;padding-top:14px;border-top:1px solid var(--line);font-size:11.5px;color:var(--soft);line-height:1.9}
.note b{color:var(--ink)}
@media print{body{background:#fff}.page{box-shadow:none;max-width:none;padding:0 8mm}th{position:static}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def load_hyp(path: Path) -> list[dict]:
    """解析 `[  10.6-  11.7] spk1｜文本` 形式的转写。"""
    out = []
    for ln, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        m = LINE_RE.match(s)
        if not m:
            raise SystemExit(f"[中止] 第 {ln} 行格式不符：{s!r}")
        start, end, spk, text = m.groups()
        out.append({
            "start": float(start), "end": float(end), "speaker": spk,
            "role": "teacher" if spk == "spk1" else "student",
            "text": text.strip(), "line": ln,
        })
    return out


def _ws(s: str) -> str:
    return WS_RE.sub("", s or "")


def diff_cells(ref_text: str, hyp_text: str) -> tuple[str, str]:
    """返回 (真源单元格, 系统单元格)，各自标出缺失/多出的字。"""
    a, b = _ws(ref_text), _ws(hyp_text)
    ref_parts: list[str] = []
    hyp_parts: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        ra, hb = html.escape(a[i1:i2]), html.escape(b[j1:j2])
        if tag == "equal":
            ref_parts.append(ra)
            hyp_parts.append(hb)
        elif tag == "delete":
            ref_parts.append(f"<del>{ra}</del>")
        elif tag == "insert":
            hyp_parts.append(f"<ins>{hb}</ins>")
        else:
            ref_parts.append(f"<del>{ra}</del>")
            hyp_parts.append(f"<ins>{hb}</ins>")
    return "".join(ref_parts), "".join(hyp_parts)


def sid_html(role: str) -> str:
    s = "1" if role == "teacher" else "2"
    return f'<span class="sid s{s}">{s}</span>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L6_congcong_标注_简表.txt"))
    ap.add_argument("--hyp", default=str(ROOT / "reports" / "p2_transcript.txt"))
    ap.add_argument("--match-min", type=float, default=0.4)
    ap.add_argument("--cut-end", type=float, default=2333.0,
                    help="该秒数之后的系统句视为片尾素材，不计入真源（沿用评测口径）")
    ap.add_argument("--out", default=str(ROOT / "reports" / "L6_真源修订对照.html"))
    args = ap.parse_args()

    ref, n_aside = E.load_plain_ref(Path(args.ref))
    hyp = load_hyp(Path(args.hyp))
    pairs = E.align(ref, hyp, args.match_min)

    hyp_of = {i: j for i, j in pairs}
    hyp_hit = {j for _, j in pairs}
    by_hyp: dict[int, list[int]] = {}
    for i, j in pairs:
        by_hyp.setdefault(j, []).append(i)

    # 真源全文双连字集合：只用于给"P2 独有句"一个覆盖率提示
    ref_grams: set[str] = set()
    ref_chars: set[str] = set()
    for r in ref:
        ref_grams |= E.bigrams(r["text"])
        ref_chars |= set(E.normalize_text(r["text"]))

    def coverage(text: str) -> float:
        """双连字覆盖率；单字句退化为字表命中，避免把"请""茫"一律算成 0。"""
        norm = E.normalize_text(text)
        if not norm:
            return 1.0
        if len(norm) == 1:
            return 1.0 if norm in ref_chars else 0.0
        b = E.bigrams(text)
        return len(b & ref_grams) / len(b) if b else 1.0

    # ---- 按时间合并：真源行与 P2 句交替输出 ----
    seq = sorted(pairs, key=lambda p: p[1])
    rows: list[str] = []
    last_i, last_j = -1, -1
    n_role_err = n_merge = 0

    def emit_ref_only(i: int) -> None:
        r = ref[i]
        rows.append(
            f'<tr class="miss"><td class="ln">{i + 1}</td>'
            f'<td class="tx">{sid_html(r["role"])}{html.escape(r["text"])}</td>'
            f'<td class="t">—</td><td class="tx">—</td>'
            f'<td class="d">—</td><td class="v">漏句</td></tr>')

    def emit_hyp_only(j: int) -> None:
        h = hyp[j]
        cov = coverage(h["text"])
        if h["start"] >= args.cut_end:
            cls, verdict = "out", "窗口外"
        elif cov >= 0.8:
            cls, verdict = "frag", "碎片"
        else:
            cls, verdict = "extra", "真源缺记"
        rows.append(
            f'<tr class="{cls}"><td class="ln">—</td>'
            f'<td class="tx">—</td>'
            f'<td class="t">{h["start"]:.1f}<span style="opacity:.4">–</span>{h["end"]:.1f}</td>'
            f'<td class="tx">{sid_html(h["role"])}{html.escape(h["text"])}</td>'
            f'<td class="d">{cov:.0%}</td><td class="v">{verdict}</td></tr>')

    for i, j in seq:
        for k in range(last_i + 1, i):
            emit_ref_only(k)
        for k in range(last_j + 1, j):
            if k not in hyp_hit:
                emit_hyp_only(k)
        r, h = ref[i], hyp[j]
        ref_cell, hyp_cell = diff_cells(r["text"], h["text"])
        if r["role"] == h["role"]:
            cls, verdict = "", "对"
        else:
            other = [k for k in by_hyp.get(j, []) if ref[k]["role"] != r["role"]]
            if other:
                cls, verdict = "merge", "并句致错"
                n_merge += 1
            else:
                cls, verdict = "bad", "判错"
            n_role_err += 1
        dr = len(_ws(h["text"])) - len(_ws(r["text"]))
        rows.append(
            f'<tr class="{cls}"><td class="ln">{i + 1}</td>'
            f'<td class="tx">{sid_html(r["role"])}{ref_cell}</td>'
            f'<td class="t">{h["start"]:.1f}<span style="opacity:.4">–</span>{h["end"]:.1f}</td>'
            f'<td class="tx">{sid_html(h["role"])}{hyp_cell}</td>'
            f'<td class="d">{dr:+d}</td><td class="v">{verdict}</td></tr>')
        last_i, last_j = i, j

    for k in range(last_i + 1, len(ref)):
        emit_ref_only(k)
    for k in range(len(hyp)):
        if k > last_j and k not in hyp_hit:
            emit_hyp_only(k)

    # ---- 统计 ----
    inside_extra = [j for j in range(len(hyp))
                    if j not in hyp_hit and hyp[j]["start"] < args.cut_end]
    missing = [j for j in inside_extra if coverage(hyp[j]["text"]) < 0.8]
    frag = [j for j in inside_extra if coverage(hyp[j]["text"]) >= 0.8]
    outside = [j for j in range(len(hyp))
               if j not in hyp_hit and hyp[j]["start"] >= args.cut_end]
    miss_chars = sum(len(_ws(hyp[j]["text"])) for j in missing)
    n_miss_ref = len(ref) - len(pairs)

    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>L6 真源修订对照 · P2 vs 真源</title><style>{CSS}</style></head><body><div class="page">
<h1>L6《匆匆》真源修订对照</h1>
<div class="sub">真源：{html.escape(Path(args.ref).name)}（{len(ref)} 行{"" if not n_aside else f"，另 {n_aside} 行旁白未计"}）　
P2 转写：{html.escape(Path(args.hyp).name)}（{len(hyp)} 句）　评测窗口：0–{args.cut_end:g} s　
按时间合并，一行一句，左右两栏对读</div>
<div class="stat">
<span>对齐覆盖 <b>{len(pairs)}/{len(ref)}</b></span>
<span>角色一致 <b>{sum(1 for i, j in pairs if ref[i]["role"] == hyp[j]["role"]) / max(1, len(pairs)):.1%}</b></span>
<span>判错 <b>{n_role_err}</b></span>
<span>其中并句致错 <b>{n_merge}</b></span>
<span>真源漏句 <b>{n_miss_ref}</b></span>
<span>真源缺记 <b>{len(missing)} 句 / {miss_chars} 字</b></span>
<span>断句碎片 <b>{len(frag)}</b></span>
<span>窗口外 <b>{len(outside)}</b></span>
</div>

<table><thead><tr><th>行</th><th>真源（1 老师 / 2 学生）</th><th>P2 时刻</th>
<th>P2 输出</th><th>覆盖</th><th>判定</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>

<div class="note">
<b>怎么读这张表</b>：按时间顺序，一行一句。真源有行号、P2 有时刻；两侧都有内容的是配对行，
只有一侧有内容的就是差异行。<br>
<b>漏句</b>（灰底）= 真源有这行，P2 没产出这段文字，属识别或断句问题，不是真源要改的。<br>
<b>真源缺记</b>（紫底）= P2 说了这句，真源里没有对应行，这是需要补的地方。<br>
<b>碎片</b>（浅灰）= P2 多出的句，但其双连字几乎都能在真源里找到，多半是同一句被切碎，不必补
（例：P2 把"茫茫然"切成"茫 / 然"，真源第 55 行已记"茫然"）。<br>
<b>窗口外</b>（深灰）= 起点在 {args.cut_end:g} s 之后，是录尾挂的公开课讲解视频，按既定口径不入真源。<br>
<b>覆盖</b>列是该句双连字在真源全文里出现的比例，仅作提示；单字句按字表命中计。判断补不补仍以听音为准。<br>
<b>字差</b>列 = P2 字数 − 真源字数；真源栏的红色删除线是真源有而 P2 没有的字，
P2 栏的绿色下划线是 P2 多出的字，可用于判断真源是否漏字或 P2 是否误识。
</div>
</div></body></html>
"""
    Path(args.out).write_text(doc, encoding="utf-8")
    print(args.out)
    print(f"  真源 {len(ref)} 行 / P2 {len(hyp)} 句 / 对齐 {len(pairs)} / 合并输出 {len(rows)} 行")
    print(f"  判错 {n_role_err}（含并句致错 {n_merge}）/ 漏句 {n_miss_ref}")
    print(f"  真源缺记 {len(missing)} 句 {miss_chars} 字 / 碎片 {len(frag)} / 窗口外 {len(outside)}")


if __name__ == "__main__":
    main()

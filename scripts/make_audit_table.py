# -*- coding: utf-8 -*-
"""生成逐行评审表：真源每行 vs 系统对上的那句，一眼看出对错。

输出 `reports/L6_评审_逐行.html`：左侧真源（1/2 + 文本），右侧系统（时刻 + 1/2 + 文本），
对错用底色和边线区分，漏行、并句单独标出。
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import eval_plain_ref as E  # noqa: E402


CSS = """
:root{--paper:#fbfaf7;--ink:#1c1b19;--soft:#6b665e;--line:#e4dfd5;
--t1:#1f5f8b;--t2:#a8621b;--ok:#2f7a52;--bad:#b3372c;--miss:#8a8378;}
*{box-sizing:border-box}
body{margin:0;background:#efece5;color:var(--ink);
font-family:"Songti SC","Source Han Serif SC","Noto Serif SC",Georgia,"SimSun",serif}
.page{max-width:1080px;margin:0 auto;background:var(--paper);padding:46px 54px 64px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h1{font-size:20px;margin:0 0 6px;font-weight:600}
.sub{font-size:12.5px;color:var(--soft);line-height:1.7;border-bottom:2px solid var(--ink);padding-bottom:12px;margin-bottom:8px}
.stat{display:flex;gap:26px;flex-wrap:wrap;margin:16px 0 22px;font-size:12.5px;color:var(--soft)}
.stat b{color:var(--ink);font-weight:600;font-size:15px}
table{width:100%;border-collapse:collapse;font-size:13.5px;line-height:1.7}
th{text-align:left;font-weight:600;font-size:11.5px;letter-spacing:.06em;color:var(--soft);
border-bottom:1.5px solid var(--ink);padding:7px 8px;background:var(--paper);position:sticky;top:0}
td{padding:5px 8px;vertical-align:top;border-bottom:1px solid var(--line)}
td.n{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px;color:var(--soft);text-align:right;width:44px}
.sid{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.5px;font-weight:700;color:#fff;
display:inline-block;width:18px;height:18px;line-height:18px;text-align:center;border-radius:4px;margin-right:6px}
.s1{background:var(--t1)} .s2{background:var(--t2)}
tr.bad td{background:#fdf0ee}
tr.bad td.v{color:var(--bad);font-weight:600}
tr.miss td{background:#f4f2ed;color:var(--miss)}
tr.merge td.v{color:var(--bad);font-weight:600}
td.v{width:86px;font-size:12px;white-space:nowrap}
td.t{width:96px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11px;color:var(--soft);white-space:nowrap}
.hyp{color:#33312d}
.note{margin-top:28px;padding-top:14px;border-top:1px solid var(--line);font-size:11.5px;color:var(--soft);line-height:1.8}
@media print{body{background:#fff}.page{box-shadow:none;max-width:none;padding:0 8mm}th{position:static}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L6_congcong_标注_简表.txt"))
    ap.add_argument("--run", default=str(ROOT / "outputs" / "l6_cur_default"))
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--match-min", type=float, default=0.4)
    ap.add_argument("--out", default=str(ROOT / "reports" / "L6_评审_逐行.html"))
    args = ap.parse_args()

    ref, _ = E.load_plain_ref(Path(args.ref))
    hyp = E.load_run(Path(args.run), args.teacher)
    pairs = E.align(ref, hyp, args.match_min)
    by_hyp: dict[int, list[int]] = {}
    for i, j in pairs:
        by_hyp.setdefault(j, []).append(i)
    hyp_of = {i: j for i, j in pairs}
    rb = [E.bigrams(r["text"]) for r in ref]

    def swallowed_other_role(i: int, j: int) -> bool:
        """该系统句是否还完整吞进了另一角色的某一行（文本覆盖 ≥0.6）。"""
        hb = E.bigrams(hyp[j]["text"])
        for k in range(len(ref)):
            if k == i or ref[k]["role"] == ref[i]["role"] or not rb[k]:
                continue
            if len(rb[k] & hb) / len(rb[k]) >= 0.6:
                return True
        return False

    ok = sum(1 for i, j in pairs if ref[i]["role"] == hyp[j]["role"])
    rows = []
    for i, r in enumerate(ref):
        sid = "1" if r["role"] == "teacher" else "2"
        if i not in hyp_of:
            rows.append(
                f'<tr class="miss"><td class="n">{i + 1}</td>'
                f'<td><span class="sid s{sid}">{sid}</span>{html.escape(r["text"])}</td>'
                f'<td class="t">—</td><td class="hyp">系统未产出这段文字</td>'
                f'<td class="v">漏句</td></tr>')
            continue
        j = hyp_of[i]
        h = hyp[j]
        hsid = "1" if h["role"] == "teacher" else "2"
        if ref[i]["role"] == h["role"]:
            cls, verdict = "", "对"
        elif swallowed_other_role(i, j):
            cls, verdict = "merge", "并句致错"
        else:
            cls, verdict = "bad", "判错"
        rows.append(
            f'<tr class="{cls}"><td class="n">{i + 1}</td>'
            f'<td><span class="sid s{sid}">{sid}</span>{html.escape(r["text"])}</td>'
            f'<td class="t">{h["start"]:.1f}s</td>'
            f'<td class="hyp"><span class="sid s{hsid}">{hsid}</span>{html.escape(h["text"])}</td>'
            f'<td class="v">{verdict}</td></tr>')

    n_miss = sum(1 for i in range(len(ref)) if i not in hyp_of)
    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>L6 逐行评审 · 精校真源</title><style>{CSS}</style></head><body><div class="page">
<h1>L6《匆匆》逐行评审</h1>
<div class="sub">真源：{html.escape(Path(args.ref).name)}（{len(ref)} 行）　系统：{html.escape(args.run.split('/')[-1].split(chr(92))[-1])}（{len(hyp)} 句）</div>
<div class="stat">
<span>行级角色准确率 <b>{ok / max(1, len(pairs)):.1%}</b></span>
<span>对齐覆盖 <b>{len(pairs)}/{len(ref)}</b></span>
<span>漏句 <b>{n_miss}</b></span>
<span>错 <b>{len(pairs) - ok}</b></span>
</div>
<table><thead><tr><th>行</th><th>真源（1 老师 / 2 学生）</th><th>时刻</th><th>系统输出</th><th>判定</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<div class="note">判定口径：真源行按文本双连字单调对齐到系统句；「判错」= 系统这一句独立成句但给了错的人；
「并句致错」= 该系统句同时吞进了另一角色的真源行，必然有一行判错；「漏句」= 系统没产出这段文字。</div>
</div></body></html>
"""
    Path(args.out).write_text(doc, encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()

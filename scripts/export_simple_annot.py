# -*- coding: utf-8 -*-
"""导出极简标注表：每行只有「说话人 + 文本」，说话人 1=老师、2=学生。

数据源：annot/L6_congcong/ref.json（人工二分类标注，part 级为最小单位）
产出：
  annot/L6_congcong_标注_简表.txt   纯文本，严格 `1 <文本>` 一行
  annot/L6_congcong_标注_简表.html  阅读/打印用，按角色着色
片尾视频旁白（role=other，非课堂现场）单独附在文件末尾，标 0，不混入 1/2。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "annot" / "L6_congcong" / "ref.json"
TXT_OUT = ROOT / "annot" / "L6_congcong_标注_简表.txt"
HTML_OUT = ROOT / "annot" / "L6_congcong_标注_简表.html"

ROLE_ID = {"teacher": "1", "student": "2"}


def load_parts():
    data = json.loads(REF.read_text(encoding="utf-8"))
    rows, aside = [], []
    for g in data["groups"]:
        for p in g["parts"]:
            text = (p.get("text") or "").strip()
            if not text:
                continue
            role = p.get("role")
            if role in ROLE_ID:
                rows.append((ROLE_ID[role], text, g["start"]))
            else:
                aside.append(("0", text, g["start"]))
    return data, rows, aside


def write_txt(rows, aside):
    lines = [f"{sid} {text}" for sid, text, _ in rows]
    if aside:
        lines.append("")
        lines.append("# 以下是片尾视频旁白（非课堂现场），标 0，不计入 1/2")
        lines += [f"0 {text}" for _, text, _ in aside]
    TXT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


CSS = """
:root{
  --paper:#fbfaf7; --ink:#1c1b19; --ink-soft:#6b665e; --line:#e6e1d8;
  --t1:#1f5f8b; --t1-bg:#eaf2f8;
  --t2:#a8621b; --t2-bg:#faf0e4;
  --t0:#6f6a62; --t0-bg:#f1efea;
}
*{box-sizing:border-box}
body{
  margin:0; background:#efece5; color:var(--ink);
  font-family:"Songti SC","Source Han Serif SC","Noto Serif SC",Georgia,"SimSun",serif;
  -webkit-font-smoothing:antialiased;
}
.page{
  max-width:820px; margin:0 auto; background:var(--paper);
  padding:52px 64px 72px; box-shadow:0 1px 3px rgba(0,0,0,.08);
}
header{border-bottom:2px solid var(--ink); padding-bottom:14px; margin-bottom:6px}
h1{font-size:21px; font-weight:600; letter-spacing:.02em; margin:0 0 6px}
.sub{font-size:12.5px; color:var(--ink-soft); line-height:1.7}
.legend{display:flex; gap:22px; align-items:center; margin:14px 0 26px; font-size:12.5px; color:var(--ink-soft)}
.legend .k{display:flex; align-items:center; gap:7px}
.legend .num{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:12px; font-weight:700; width:20px; height:20px; line-height:20px;
  text-align:center; border-radius:5px}
.num.s1{color:#fff; background:var(--t1)} .num.s2{color:#fff; background:var(--t2)}
.num.s0{color:#fff; background:var(--t0)}

ol.rows{list-style:none; margin:0; padding:0; counter-reset:none}
ol.rows li{
  display:grid; grid-template-columns:38px 1fr; gap:14px; align-items:baseline;
  padding:5px 10px 5px 8px; border-left:3px solid transparent;
  font-size:15.5px; line-height:1.85;
}
ol.rows li:nth-child(even){background:rgba(0,0,0,.022)}
ol.rows li.r1{border-left-color:var(--t1)}
ol.rows li.r2{border-left-color:var(--t2)}
ol.rows li.r0{border-left-color:var(--t0); color:var(--ink-soft); font-size:14.5px}
ol.rows li.newturn{margin-top:5px}
ol.rows li .sid{
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:13px; font-weight:700; text-align:center;
  width:24px; height:24px; line-height:24px; border-radius:6px;
}
li.r1 .sid{color:#fff; background:var(--t1)}
li.r2 .sid{color:#fff; background:var(--t2)}
li.r0 .sid{color:#fff; background:var(--t0)}
ol.rows li .tx{white-space:pre-wrap; word-break:break-word}
h2.aside{
  font-size:13px; font-weight:600; color:var(--ink-soft); letter-spacing:.04em;
  margin:38px 0 10px; padding-top:16px; border-top:1px dashed var(--line);
}
.note{font-size:11.5px; color:var(--ink-soft); line-height:1.75; margin-top:34px;
  padding-top:14px; border-top:1px solid var(--line)}
@media print{
  body{background:#fff}
  .page{box-shadow:none; margin:0; max-width:none; padding:0 10mm}
  ol.rows li{break-inside:avoid}
  *{-webkit-print-color-adjust:exact; print-color-adjust:exact}
}
"""


def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def write_html(data, rows, aside):
    n1 = sum(1 for r in rows if r[0] == "1")
    n2 = len(rows) - n1
    body = []
    prev = None
    for sid, text, _ in rows:
        cls = f"r{sid}" + (" newturn" if prev and prev != sid else "")
        body.append(f'<li class="{cls}"><span class="sid">{sid}</span><span class="tx">{esc(text)}</span></li>')
        prev = sid
    aside_html = ""
    if aside:
        items = "".join(
            f'<li class="r0"><span class="sid">0</span><span class="tx">{esc(t)}</span></li>' for _, t, _ in aside
        )
        aside_html = (
            '<h2 class="aside">附 · 片尾视频旁白（非课堂现场，标 0）</h2>'
            f'<ol class="rows">{items}</ol>'
        )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>L6《匆匆》课堂转写 · 说话人结构标注表</title>
<style>{CSS}</style></head>
<body><div class="page">
<header>
  <h1>L6《匆匆》课堂转写 · 说话人结构标注表</h1>
  <div class="sub">共 {len(rows)} 行 ｜ 1 = 老师（{n1} 行）· 2 = 学生（{n2} 行）｜ 一行一段，不含时间戳</div>
</header>
<div class="legend">
  <span class="k"><span class="num s1">1</span>老师</span>
  <span class="k"><span class="num s2">2</span>学生（含全班齐答）</span>
</div>
<ol class="rows">{''.join(body)}</ol>
{aside_html}
<div class="note">
以 <code>annot/L6_congcong/ref.json</code> 的 part 级切分为准：同一句内换人即拆行，
空文本行已略去。片尾 {len(aside)} 行为视频配音，与课堂无关，单列在末尾标 0。
</div>
</div></body></html>
"""
    HTML_OUT.write_text(html, encoding="utf-8")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "annot"), help="输出目录")
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的文件")
    args = ap.parse_args()

    global TXT_OUT, HTML_OUT
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    TXT_OUT = out / TXT_OUT.name
    HTML_OUT = out / HTML_OUT.name
    for p in (TXT_OUT, HTML_OUT):
        if p.exists() and not args.force:
            raise SystemExit(f"拒绝覆盖已存在文件：{p}（确需覆盖加 --force）")

    data, rows, aside = load_parts()
    write_txt(rows, aside)
    write_html(data, rows, aside)
    print(f"rows={len(rows)} teacher={sum(1 for r in rows if r[0]=='1')} "
          f"student={sum(1 for r in rows if r[0]=='2')} aside={len(aside)}")
    print(TXT_OUT)
    print(HTML_OUT)


if __name__ == "__main__":
    main()

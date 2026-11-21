"""把 docs/REPORT.md 构建为 docs/REPORT_v2.docx（含 PDF 对照）。

流程
----
1. 生成构建副本 docs/_build/REPORT_v2.md
   · 图注合并：图片的替代文本与紧随其后的"**图 X-Y** …"段落合并为一条图注，
     避免 pandoc 把两者各输出一次；
   · 标题降级：`#` 只保留文档题目，其余标题整体上移一级（mdreport 的约定）；
   · 引号：ASCII 直引号按出现顺序转为中文弯引号（pandoc smart 对中文判错方向）；
   · 图片路径：docs/_build/ 下相对路径需多退一级。
2. 调用 tools/mdreport 构建 docx。
3. 运行 docs/_build/docx_polish.py 做版式修补（分页、列表缩进）。
4. 导出 PDF 以便核对版式。

用法（必须用装了 pyyaml 的解释器）
--------------------------------
    PY=/c/Users/Hainzcn/AppData/Local/Programs/Python/Python310/python
    $PY scripts/build_report_docx.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "REPORT.md"
BUILD = ROOT / "docs" / "_build"
MD = BUILD / "REPORT_v2.md"
DOCX = ROOT / "docs" / "REPORT_v2.docx"
TOOL = ROOT / "tools" / "mdreport" / "mdreport.py"
POLISH = BUILD / "docx_polish.py"

FIG_RE = re.compile(
    r"^!\[(?P<alt>图\s*[\d\-]+[^\]]*)\]\((?P<path>[^)]+)\)\n\n"
    r"\*\*(?P<num>图\s*[\d\-]+)\*\*\s*(?P<cap>.+)$",
    re.M,
)


def merge_captions(text: str) -> str:
    """把图片替代文本与后续的粗体图注合并成一条完整图注。"""

    def repl(m: re.Match) -> str:
        alt = m.group("alt").split(" ", 1)
        title = alt[1] if len(alt) > 1 else ""
        cap = m.group("cap").strip().replace("`", "")
        return f"![{m.group('num')}\u3000{cap}]({m.group('path')})"

    n = len(FIG_RE.findall(text))
    out = FIG_RE.sub(repl, text)
    print(f"   图注合并 {n} 处")
    return out


def demote_headings(text: str) -> str:
    """首个 `#` 视为文档题目，其余标题降一级。"""
    out, seen_title = [], False
    for line in text.split("\n"):
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            hashes = m.group(1)
            if len(hashes) == 1 and not seen_title:
                seen_title = True
                out.append(line)
                continue
            out.append("#" * min(6, len(hashes) + 1) + " " + m.group(2))
            continue
        out.append(line)
    return "\n".join(out)


def fix_quotes(text: str) -> str:
    """按出现顺序交替转成 “ ”，使方向正确。"""
    out, opening = [], True
    for ch in text:
        if ch == '"':
            out.append("\u201c" if opening else "\u201d")
            opening = not opening
        else:
            out.append(ch)
    s = "".join(out)
    assert s.count("\u201c") == s.count("\u201d"), "引号未配对"
    print(f"   引号配对 {s.count(chr(0x201C))} 对")
    return s


def main() -> int:
    py = sys.executable
    BUILD.mkdir(parents=True, exist_ok=True)

    text = SRC.read_text(encoding="utf-8")
    text = merge_captions(text)
    text = demote_headings(text)
    text = fix_quotes(text)
    text = text.replace("](../reports/figs/", "](../../reports/figs/")
    MD.write_text(text, encoding="utf-8")
    print(f"   构建副本 {MD.relative_to(ROOT)}  {len(text)} 字符")

    subprocess.run([py, str(TOOL), "build", str(MD), "-o", str(DOCX)], check=True)
    if POLISH.exists():
        subprocess.run([py, str(POLISH), str(DOCX)], check=True)
    subprocess.run([py, str(TOOL), "pdf", str(DOCX)], check=True)
    print(f"   产物 {DOCX.relative_to(ROOT)} 与同名 PDF")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

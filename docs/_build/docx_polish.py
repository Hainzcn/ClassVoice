"""对 mdreport 产物做三处排版修补。

1. 标题 1 段前分页：mdreport 不处理分页，正式报告每章宜另起一页；
2. 列表项去掉重复缩进：docxpost 会给列表段落追加 w:ind，LibreOffice 把它与
   编号自身的缩进累加（Word 则是覆盖），导致编号与正文之间出现过大间隙。
   删掉该 w:ind，让编号定义里的 720/360 生效，两种软件结果一致；
3. 图注段落清零缩进：Image Caption 样式的基样式带首行缩进，居中后首行会
   越过版心左边界，需显式置零。

三处都直接改 XML，不插入空段落、不改动内容。

用法：python docx_polish.py <docx>
"""

import io
import re
import sys
import zipfile
from pathlib import Path

PAGE_BREAK = "<w:pPr><w:pageBreakBefore/></w:pPr>"


def patch_heading_pagebreak(xml: str) -> tuple[str, bool]:
    """在 heading 1 样式的 pPr 里插入 pageBreakBefore。"""
    parts = re.split(r"(?=<w:style )", xml)
    for i, block in enumerate(parts):
        if not block.startswith("<w:style "):
            continue
        name = re.search(r'<w:name w:val="([^"]+)"\s*/?>', block)
        if not name or name.group(1).strip().lower() != "heading 1":
            continue
        if "<w:pageBreakBefore/>" in block:
            return xml, False
        if "<w:pPr>" in block:
            parts[i] = block.replace("<w:pPr>", "<w:pPr><w:pageBreakBefore/>", 1)
        else:
            parts[i] = block.replace("</w:style>", PAGE_BREAK + "</w:style>", 1)
        return "".join(parts), True
    return xml, False


def _strip_ind(block: str) -> str:
    """删除列表段落的 w:ind，避免与编号缩进重复累加。"""
    if "<w:numPr>" not in block:
        return block
    return re.sub(r"<w:ind [^>]*/>", "", block, count=1)


def patch_list_ind(xml: str) -> tuple[str, int]:
    """去掉含 numPr 段落的重复缩进。"""
    out, last, count = [], 0, 0
    for m in re.finditer(r"<w:p\b[^>]*>.*?</w:p>", xml, re.S):
        block = m.group(0)
        if "<w:numPr>" not in block:
            continue
        fixed = _strip_ind(block)
        if fixed == block:
            continue
        out.append(xml[last:m.start()])
        out.append(fixed)
        last = m.end()
        count += 1
    if not out:
        return xml, 0
    out.append(xml[last:])
    return "".join(out), count


def patch_caption_indent(xml: str) -> tuple[str, int]:
    """给 Image Caption 段落补零缩进，避免居中后首行越出版心。"""
    out, last, count = [], 0, 0
    for m in re.finditer(r"<w:p\b[^>]*>.*?</w:p>", xml, re.S):
        block = m.group(0)
        if 'w:pStyle w:val="ImageCaption"' not in block:
            continue
        if "<w:ind " in block:
            fixed = re.sub(r"<w:ind [^>]*/>", '<w:ind w:left="0" w:right="0" w:firstLine="0" />',
                           block, count=1)
        else:
            fixed = block.replace("</w:pPr>",
                                  '<w:ind w:left="0" w:right="0" w:firstLine="0" /></w:pPr>', 1)
        if fixed == block:
            continue
        out.append(xml[last:m.start()])
        out.append(fixed)
        last = m.end()
        count += 1
    if not out:
        return xml, 0
    out.append(xml[last:])
    return "".join(out), count


def main() -> int:
    if len(sys.argv) != 2:
        print("用法：python docx_polish.py <docx>")
        return 2
    path = Path(sys.argv[1])
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        data = {n: z.read(n) for n in names}

    styles, pb = patch_heading_pagebreak(data["word/styles.xml"].decode("utf-8"))
    doc, n_tabs = patch_list_ind(data["word/document.xml"].decode("utf-8"))
    doc, n_cap = patch_caption_indent(doc)
    data["word/styles.xml"] = styles.encode("utf-8")
    data["word/document.xml"] = doc.encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr(n, data[n])
    with open(path, "wb") as f:
        f.write(buf.getvalue())

    print(f"{path.name}：分页 {'已设置' if pb else '无需改动'}；"
          f"列表缩进清理 {n_tabs} 处；图注缩进清零 {n_cap} 处")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

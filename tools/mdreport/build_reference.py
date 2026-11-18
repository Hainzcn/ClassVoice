#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从一份"样板 docx"中抽取样式，生成干净的 pandoc 参考文档（reference.docx）。

只保留 样式表 / 编号 / 主题 / 字体表 / 页面设置 / 页脚，去掉正文、图片与多余关系，
这样 pandoc 套用它时不会把样板里的图片一起搬进输出。

用法：
    python tools/build_reference.py 样板.docx 输出.docx
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

NS_KEEP = ("xmlns:w=", "xmlns:r=", "xmlns:wp=", "xmlns:a=", "xmlns:pic=",
           "xmlns:m=", "xmlns:w14=", "xmlns:w15=", "xmlns:mc=", "xmlns:o=",
           "xmlns:v=", "xmlns:w10=", "xmlns:wne=", "xmlns:wps=", "xmlns:wpg=",
           "xmlns:wpi=", "xmlns:wpc=", "xmlns:cx=", "xmlns:cx1=", "xmlns:cx2=",
           "xmlns:cx3=", "xmlns:cx4=", "xmlns:cx5=", "xmlns:cx6=", "xmlns:cx7=",
           "xmlns:cx8=", "xmlns:aink=", "xmlns:am3d=", "xmlns:oel=")


def _root_attrs(document_xml: str) -> str:
    """取原 document.xml 根标签上的全部命名空间声明，避免重写时丢前缀。"""
    m = re.search(r"<w:document\b([^>]*)>", document_xml)
    raw = m.group(1) if m else ""
    parts = re.findall(r'(xmlns:[\w]+="[^"]*")', raw)
    return " ".join(parts)


def _sect_pr(document_xml: str) -> str:
    """取 body 末尾的 sectPr（含页脚引用、纸张与页边距）。"""
    i = document_xml.rfind("<w:sectPr")
    if i < 0:
        return ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1361" w:right="1361" w:bottom="1361" '
                'w:left="1474" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    j = document_xml.find("</w:sectPr>", i)
    return document_xml[i:j + len("</w:sectPr>")]


def build(src: Path, dst: Path) -> dict:
    src, dst = Path(src), Path(dst)
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        parts = {n: z.read(n) for n in names}

    doc = parts["word/document.xml"].decode("utf-8")
    attrs = _root_attrs(doc)
    sect = _sect_pr(doc)

    # 1) 用最小 body 替换正文：只有 sectPr，没有任何内容与图片引用
    minimal = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f"<w:document {attrs}><w:body>{sect}</w:body></w:document>"
    )
    parts["word/document.xml"] = minimal.encode("utf-8")

    # 2) 删掉图片等媒体，并清理 document.xml.rels 中的对应关系
    media = [n for n in names if n.startswith("word/media/")]
    for n in media:
        parts.pop(n, None)

    rels_key = "word/_rels/document.xml.rels"
    if rels_key in parts:
        rels = parts[rels_key].decode("utf-8")
        rels = re.sub(r'<Relationship\b[^>]*Target="media/[^"]*"[^>]*/>', "", rels)
        parts[rels_key] = rels.encode("utf-8")

    # 3) Content_Types 去掉图片扩展名的 Default（没有媒体就不需要）
    ct_key = "[Content_Types].xml"
    if ct_key in parts and media:
        ct = parts[ct_key].decode("utf-8")
        for ext in {Path(m).suffix.lstrip(".").lower() for m in media}:
            ct = re.sub(r'<Default\b[^>]*Extension="%s"[^>]*/>' % ext, "", ct)
        parts[ct_key] = ct.encode("utf-8")

    # 4) 丢掉不需要的部件（批注、脚注正文、customXml 等）
    drop_prefix = ("word/comments", "customXml/", "docProps/thumbnail")
    for n in list(parts):
        if any(n.startswith(p) for p in drop_prefix):
            parts.pop(n, None)

    # 5) 首行缩进补一个 twips 回退值：Word 认 firstLineChars，LibreOffice 只认 firstLine，
    #    两者都写，导 PDF 时才不会丢缩进。
    styles_key = "word/styles.xml"
    if styles_key in parts:
        sx = parts[styles_key].decode("utf-8")
        fixed = [0]

        def _ind(mm):
            tag = mm.group(0)
            chars = re.search(r'w:firstLineChars="(\d+)"', tag)
            if not chars:
                return tag
            fallback = int(int(chars.group(1)) / 100 * 220)   # 11pt 正文，1 字符 ≈ 220 twips
            if re.search(r'w:firstLine="\d+"', tag):
                cur = int(re.search(r'w:firstLine="(\d+)"', tag).group(1))
                if cur >= fallback:
                    return tag
                fixed[0] += 1
                return re.sub(r'w:firstLine="\d+"', f'w:firstLine="{fallback}"', tag)
            fixed[0] += 1
            return tag.replace("<w:ind ", f'<w:ind w:firstLine="{fallback}" ', 1)

        sx = re.sub(r"<w:ind\b[^>]*/>", _ind, sx)
        parts[styles_key] = sx.encode("utf-8")
        patched_indent = fixed[0]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in parts.items():
            z.writestr(n, data)

    return {
        "parts": len(parts),
        "removed_media": len(media),
        "size_kb": round(dst.stat().st_size / 1024, 1),
        "footer": "word/footer1.xml" in parts,
        "indent_fixed": patched_indent,
    }


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    info = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"参考文档已生成：{sys.argv[2]}  {info['size_kb']} KB，"
          f"{info['parts']} 个部件，剔除图片 {info['removed_media']} 张，"
          f"页脚{'已保留' if info['footer'] else '无'}")


if __name__ == "__main__":
    main()

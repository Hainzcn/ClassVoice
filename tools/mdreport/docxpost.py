#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pandoc 输出的语义化后处理。

原则：所有样式都按 **样式名** 定位（`Body Text` / `heading 1` / `Table Caption` …），
不依赖 styleId，因此参考文档换成任何一套模板都能用。

处理内容：
  1. `#` 文档题目 → 标题（Title）；其余标题整体上移一级（heading N → heading N-1）
  2. 正文统一"正文文本"（Body Text，带首行缩进），清掉 pandoc 的 FirstParagraph/Compact
  3. 表格：根据窗口自动调整、仅表头下一根横线、表内正文文本、表头加粗
  4. `-` / `1.` 列表：正文文本样式 + 保留编号（清除样式首行缩进以免与悬挂缩进打架）
  5. 图片与图题居中，超宽图片按版心宽度等比缩放
  6. 表题（"表 N …"）识别为表题注，并保证排在表格上方
"""
import html
import re
import zipfile
from pathlib import Path

CM = 360000  # 1 cm = 360000 EMU


# --------------------------------------------------------------------------- #
# 样式表
# --------------------------------------------------------------------------- #
class StyleBook:
    def __init__(self, styles_xml: str):
        self.by_name = {}
        self.by_id = {}
        for m in re.finditer(r"<w:style\b([^>]*)>(.*?)</w:style>", styles_xml, re.S):
            head, body = m.group(1), m.group(2)
            sid = re.search(r'w:styleId="([^"]*)"', head)
            nm = re.search(r'<w:name w:val="([^"]*)"', body)
            if not sid or not nm:
                continue
            self.by_id[sid.group(1)] = nm.group(1)
            self.by_name[nm.group(1).strip().lower()] = sid.group(1)

    def sid(self, name: str, default=None):
        return self.by_name.get(name.strip().lower(), default)

    def name(self, sid: str):
        return self.by_id.get(sid)


# --------------------------------------------------------------------------- #
# 基础 XML 工具（字符串级，避免对 lxml 的依赖）
# --------------------------------------------------------------------------- #
def get_pstyle(p: str):
    m = re.search(r'<w:pStyle w:val="([^"]*)"\s*/>', p)
    return m.group(1) if m else None


def set_pstyle(p: str, style_id: str) -> str:
    if re.search(r'<w:pStyle w:val="[^"]*"\s*/>', p):
        return re.sub(r'<w:pStyle w:val="[^"]*"\s*/>',
                      f'<w:pStyle w:val="{style_id}" />', p, count=1)
    tag = f'<w:pStyle w:val="{style_id}" />'
    if "<w:pPr>" in p:
        return p.replace("<w:pPr>", "<w:pPr>" + tag, 1)
    if "<w:pPr />" in p:
        return p.replace("<w:pPr />", "<w:pPr>" + tag + "</w:pPr>", 1)
    m = re.search(r"<w:p\b[^>]*>", p)
    return p[:m.end()] + "<w:pPr>" + tag + "</w:pPr>" + p[m.end():]


def drop_pstyle(p: str) -> str:
    return re.sub(r'<w:pStyle w:val="[^"]*"\s*/>', "", p, count=1)


def insert_pPr(p: str, xml: str) -> str:
    """把一段 pPr 子元素追加到段落属性末尾（没有 pPr 就建一个）。"""
    if "<w:pPr>" in p:
        return p.replace("</w:pPr>", xml + "</w:pPr>", 1)
    if "<w:pPr />" in p:
        return p.replace("<w:pPr />", "<w:pPr>" + xml + "</w:pPr>", 1)
    m = re.search(r"<w:p\b[^>]*>", p)
    if not m:
        return p
    return p[:m.end()] + "<w:pPr>" + xml + "</w:pPr>" + p[m.end():]


def set_ind(p: str, ind_xml: str) -> str:
    """替换/插入段落缩进。"""
    if re.search(r"<w:ind\b[^>]*/>", p):
        return re.sub(r"<w:ind\b[^>]*/>", ind_xml, p, count=1)
    return insert_pPr(p, ind_xml)


def add_jc_center(p: str) -> str:
    if re.search(r'<w:jc w:val="center"\s*/>', p):
        return p
    if re.search(r"<w:jc\b[^>]*/>", p):
        return re.sub(r"<w:jc\b[^>]*/>", '<w:jc w:val="center" />', p, count=1)
    return insert_pPr(p, '<w:jc w:val="center" />')


T_RE = re.compile(r"<w:t(?:\s[^>]*)?>(.*?)</w:t>", re.S)


def para_text(p: str) -> str:
    return html.unescape("".join(T_RE.findall(p))).strip()


def paragraphs(xml: str, lo: int = 0, hi: int = None):
    """返回 (start, end, xml) 段落列表；不处理嵌套（w:p 不会嵌套）。"""
    hi = len(xml) if hi is None else hi
    out = []
    for m in re.finditer(r"<w:p\b(?![A-Za-z])[^>]*?(?<!/)>", xml):
        s = m.start()
        if s < lo or s >= hi:
            continue
        e = xml.find("</w:p>", s)
        if e < 0:
            continue
        e += len("</w:p>")
        out.append((s, e, xml[s:e]))
    return out


def table_spans(xml: str):
    """表格块区间（pandoc 不生成嵌套表格）。"""
    spans = []
    for m in re.finditer(r"<w:tbl>", xml):
        e = xml.find("</w:tbl>", m.start())
        if e < 0:
            continue
        spans.append((m.start(), e + len("</w:tbl>")))
    return spans


def inside(pos: int, spans) -> bool:
    return any(a <= pos < b for a, b in spans)


# --------------------------------------------------------------------------- #
# 编号（列表）缩进
# --------------------------------------------------------------------------- #
def numbering_indents(xml: str) -> dict:
    """numId → {ilvl: (left, hanging)}，用于给列表段落写死悬挂缩进。"""
    abstract = {}
    for m in re.finditer(r'<w:abstractNum w:abstractNumId="([^"]+)".*?</w:abstractNum>',
                         xml, re.S):
        levels = {}
        for lm in re.finditer(r'<w:lvl w:ilvl="(\d+)".*?</w:lvl>', m.group(0), re.S):
            ind = re.search(r"<w:ind\b[^>]*/>", lm.group(0))
            if not ind:
                continue
            left = re.search(r'w:left="(\d+)"', ind.group(0))
            hang = re.search(r'w:hanging="(\d+)"', ind.group(0))
            levels[lm.group(1)] = (left.group(1) if left else "0",
                                   hang.group(1) if hang else "0")
        abstract[m.group(1)] = levels

    out = {}
    for m in re.finditer(r'<w:num w:numId="([^"]+)"[^>]*>\s*<w:abstractNumId w:val="([^"]+)"',
                         xml):
        out[m.group(1)] = abstract.get(m.group(2), {})
    return out


# --------------------------------------------------------------------------- #
# 表格
# --------------------------------------------------------------------------- #
NONE_BORDERS = (
    "<w:tblBorders>"
    + "".join(f'<w:{s} w:val="none" w:sz="0" w:space="0" w:color="auto" />'
              for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    + "</w:tblBorders>"
)


def tbl_pr(cfg: dict, style_id: str = "Table") -> str:
    width = cfg.get("width_pct", 5000)
    layout = cfg.get("layout", "fixed")
    return ("<w:tblPr>"
            f'<w:tblStyle w:val="{style_id}" />'
            f'<w:tblW w:type="pct" w:w="{width}" />'
            f'<w:tblLayout w:type="{layout}" />'
            + (NONE_BORDERS if cfg.get("borders", "none") == "none" else "")
            + '<w:tblLook w:val="0020" w:firstRow="1" w:lastRow="0" '
              'w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0" />'
            "</w:tblPr>")


def header_border(cfg: dict) -> str:
    b = cfg.get("header_border", {})
    return ('<w:tcBorders><w:bottom w:val="%s" w:sz="%d" w:space="0" w:color="%s" />'
            "</w:tcBorders>" % (b.get("val", "single"), int(b.get("sz", 8)),
                                b.get("color", "000000")))


def bold_run(run: str) -> str:
    if not re.search(r"<w:t[\s>]", run):
        return run
    if re.search(r"<w:b\s*/>|<w:b\b[^>]*w:val=\"(1|true|on)\"", run):
        return run
    if "<w:rPr>" in run:
        return run.replace("<w:rPr>", "<w:rPr><w:b /><w:bCs />", 1)
    if "<w:rPr />" in run:
        return run.replace("<w:rPr />", "<w:rPr><w:b /><w:bCs /></w:rPr>", 1)
    m = re.search(r"<w:r\b[^>]*>", run)
    return run[:m.end()] + "<w:rPr><w:b /><w:bCs /></w:rPr>" + run[m.end():]


def shape_cell(t: str):
    """返回 (整格排版宽度, 最长不可断词宽度)，单位 twips。

    11 pt 下汉字约 240 twips、西文约 120 twips；表格还留 260 twips 左右内边距。
    中文可任意断行，英文/路径不能断，所以要单独给最长英文串留够宽度，
    否则 ecapa_int8_dynamic.onnx 这种会被硬拆成两行。
    """
    width, longest, cur = 0, 0, 0
    for ch in t:
        if ch.isspace():
            longest = max(longest, cur)
            cur = 0
            width += 120
        elif ord(ch) > 127:
            longest = max(longest, cur)
            cur = 0
            width += 240
        else:
            cur += 1
            width += 120
    longest = max(longest, cur)
    return width + 260, longest * 120 + 260


def column_widths(rows_text, total: int):
    """列宽：短列不许折行，长文本列吸收压缩。

    1) 理想宽度 = 该列最宽单元格的排版宽度；
    2) 下限：短列（内容 ≤ 3.5 cm）直接按理想宽度，长列至少容下最长英文串；
    3) 剩余宽度按理想宽度比例分给各列。
    """
    ncol = max((len(r) for r in rows_text), default=0)
    if not ncol:
        return []

    ideal, floor = [], []
    for c in range(ncol):
        w_max, tok = 0, 0
        for r in rows_text:
            if c < len(r):
                w, b = shape_cell(r[c])
                w_max = max(w_max, w)
                tok = max(tok, b)
        ideal.append(max(w_max, 500))
        floor.append(ideal[c] if w_max <= 2000 else max(tok, 700))

    if sum(floor) > total:                      # 列太多，只能等比压缩
        k = total / sum(floor)
        widths = [int(f * k) for f in floor]
        widths[-1] += total - sum(widths)
        return widths

    extra = total - sum(floor)
    deficit = [max(0, ideal[i] - floor[i]) for i in range(ncol)]
    d_sum = sum(deficit)

    if d_sum <= 0:
        # 全部列都已满足理想宽度，富余按理想宽度比例分（不能全给最后一列）
        i_sum = sum(ideal) or 1
        widths = [floor[i] + int(extra * ideal[i] / i_sum) for i in range(ncol)]
    else:
        take = min(extra, d_sum)
        widths = [floor[i] + int(take * deficit[i] / d_sum) for i in range(ncol)]
        left = total - sum(widths)
        if left > 0:
            i_sum = sum(ideal) or 1
            widths = [widths[i] + int(left * ideal[i] / i_sum) for i in range(ncol)]

    widths[-1] += total - sum(widths)
    return widths


def process_table(tbl: str, book: StyleBook, cfg: dict, stats: dict) -> str:
    body_id = book.sid(cfg.get("cell_style", "Body Text"))
    tbl_style = book.sid("Table", "Table")

    if re.search(r"<w:tblPr>.*?</w:tblPr>", tbl, re.S):
        tbl = re.sub(r"<w:tblPr>.*?</w:tblPr>", tbl_pr(cfg, tbl_style),
                     tbl, count=1, flags=re.S)
    else:
        tbl = tbl.replace("<w:tbl>", "<w:tbl>" + tbl_pr(cfg, tbl_style), 1)

    rows = [(m.start(), m.end(), m.group(0))
            for m in re.finditer(r"<w:tr\b[^>]*>.*?</w:tr>", tbl, re.S)]
    if not rows:
        return tbl

    # 先取每格文字，用于算列宽
    rows_text = []
    for _, _, row in rows:
        rows_text.append([html.unescape("".join(T_RE.findall(c))).strip()
                          for c in re.findall(r"<w:tc>.*?</w:tc>", row, re.S)])

    total = int(cfg.get("content_twips", 9000))
    widths = column_widths(rows_text, total) if cfg.get("auto_width", True) else []

    new_rows = []
    for idx, (s, e, row) in enumerate(rows):
        is_head = idx == 0
        # 小表格不跨页：除最后一行外都 keepNext，整表要么全在本页要么整体下移
        keep_next = (bool(cfg.get("keep_together", True))
                     and len(rows) <= int(cfg.get("keep_together_max_rows", 10)) + 1
                     and idx < len(rows) - 1)
        trpr = "<w:trPr>"
        if is_head:
            trpr += '<w:tblHeader w:val="on" />'
        if cfg.get("row_cant_split", True):
            trpr += "<w:cantSplit />"
        trpr += "</w:trPr>"
        if re.search(r"<w:trPr>.*?</w:trPr>", row, re.S):
            row = re.sub(r"<w:trPr>.*?</w:trPr>", trpr, row, count=1, flags=re.S)
        elif re.search(r"<w:trPr\s*/>", row):
            row = re.sub(r"<w:trPr\s*/>", trpr, row, count=1)
        else:
            m = re.search(r"<w:tr\b[^>]*>", row)
            row = row[:m.end()] + trpr + row[m.end():]

        cells = [(cm.start(), cm.end(), cm.group(0))
                 for cm in re.finditer(r"<w:tc>.*?</w:tc>", row, re.S)]
        new_cells = []
        for cidx, (cs, ce, cell) in enumerate(cells):
            tcpr = "<w:tcPr>"
            if widths and cidx < len(widths):
                tcpr += f'<w:tcW w:w="{widths[cidx]}" w:type="dxa" />'
            elif re.search(r"<w:tcW\b[^>]*/>", cell):
                tcpr += re.search(r"<w:tcW\b[^>]*/>", cell).group(0)
            if is_head:
                tcpr += header_border(cfg)
            tcpr += '<w:vAlign w:val="center" /></w:tcPr>'

            if re.search(r"<w:tcPr>.*?</w:tcPr>", cell, re.S):
                cell = re.sub(r"<w:tcPr>.*?</w:tcPr>", tcpr, cell, count=1, flags=re.S)
            elif re.search(r"<w:tcPr\s*/>", cell):
                cell = re.sub(r"<w:tcPr\s*/>", tcpr, cell, count=1)
            else:
                m = re.search(r"<w:tc\b[^>]*>", cell)
                cell = cell[:m.end()] + tcpr + cell[m.end():]

            for ps, pe, para in paragraphs(cell):
                new = set_pstyle(para, body_id) if body_id else para
                if cfg.get("cell_indent_zero", True):
                    new = set_ind(new, '<w:ind w:firstLine="0" w:firstLineChars="0" />')
                if keep_next:
                    new = insert_pPr(new, "<w:keepNext />")
                cell = cell.replace(para, new, 1)
                stats["table_cells"] += 1

            if is_head and cfg.get("header_bold", True):
                cell = re.sub(r"<w:r\b[^>]*>.*?</w:r>",
                              lambda mm: bold_run(mm.group(0)), cell, flags=re.S)
            new_cells.append((cs, ce, cell))

        buf, pos = [], 0
        for cs, ce, cell in new_cells:
            buf.append(row[pos:cs])
            buf.append(cell)
            pos = ce
        buf.append(row[pos:])
        new_rows.append((s, e, "".join(buf)))

    out, pos = [], 0
    for s, e, row in new_rows:
        out.append(tbl[pos:s])
        out.append(row)
        pos = e
    out.append(tbl[pos:])
    tbl = "".join(out)

    # 行重建之后再改 tblGrid（放在前面会因为长度变化导致行偏移错位）
    if widths:
        grid = ("<w:tblGrid>" +
                "".join(f'<w:gridCol w:w="{w}" />' for w in widths) +
                "</w:tblGrid>")
        if re.search(r"<w:tblGrid>.*?</w:tblGrid>", tbl, re.S):
            tbl = re.sub(r"<w:tblGrid>.*?</w:tblGrid>", grid, tbl, count=1, flags=re.S)
        else:
            tbl = tbl.replace("</w:tblPr>", "</w:tblPr>" + grid, 1)

    stats["tables"] += 1
    return tbl


# --------------------------------------------------------------------------- #
# 图片
# --------------------------------------------------------------------------- #
def clamp_images(p: str, max_emu: int) -> str:
    def fix(mm):
        tag, cx, cy = mm.group(1), int(mm.group(2)), int(mm.group(3))
        if cx <= max_emu:
            return mm.group(0)
        k = max_emu / cx
        return f'<{tag} cx="{int(cx * k)}" cy="{int(cy * k)}"'

    p = re.sub(r'<(wp:extent|a:ext) cx="(\d+)" cy="(\d+)"', fix, p)
    return p


def set_run_size(p: str, half_points: int) -> str:
    """给段落内所有文字 run 设字号（半磅），用于封面信息行这类需要单独收窄的行。"""
    def fix(mm):
        run = mm.group(0)
        if not re.search(r"<w:t[\s>]", run):
            return run
        tag = f'<w:sz w:val="{half_points}" /><w:szCs w:val="{half_points}" />'
        if "<w:rPr>" in run:
            run = re.sub(r"<w:sz\b[^>]*/>|<w:szCs\b[^>]*/>", "", run)
            return run.replace("<w:rPr>", "<w:rPr>" + tag, 1)
        m = re.search(r"<w:r\b[^>]*>", run)
        return run[:m.end()] + "<w:rPr>" + tag + "</w:rPr>" + run[m.end():]

    return re.sub(r"<w:r\b[^>]*>.*?</w:r>", fix, p, flags=re.S)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
HEAD_RE = re.compile(r"^heading (\d+)$")


def process(path_in, path_out, cfg, verbose=True):
    path_in, path_out = Path(path_in), Path(path_out)
    with zipfile.ZipFile(path_in) as z:
        parts = {n: z.read(n) for n in z.namelist()}
        order = z.namelist()

    doc = parts["word/document.xml"].decode("utf-8")
    book = StyleBook(parts["word/styles.xml"].decode("utf-8"))
    indents = numbering_indents(parts["word/numbering.xml"].decode("utf-8")) \
        if "word/numbering.xml" in parts else {}

    body_s = doc.find("<w:body>") + len("<w:body>")
    body_e = doc.rfind("<w:sectPr")
    body = doc[body_s:body_e]

    # 版心宽度（twips）：表格按它铺满整行
    sect = doc[body_e:] if body_e > 0 else ""
    pg = re.search(r"<w:pgSz\b[^>]*/>", sect)
    mar = re.search(r"<w:pgMar\b[^>]*/>", sect)

    def _num(attr, text):
        mm = re.search(r'w:%s="(\d+)"' % attr, text or "")
        return int(mm.group(1)) if mm else 0

    if pg and mar:
        w = _num("w", pg.group(0)) - _num("left", mar.group(0)) - _num("right", mar.group(0))
        if w > 0:
            cfg["content_twips"] = w

    tspan = table_spans(body)
    blocks = [(s, e, "tbl", body[s:e]) for s, e in tspan]
    blocks += [(s, e, "p", x) for s, e, x in paragraphs(body) if not inside(s, tspan)]
    blocks.sort(key=lambda b: b[0])

    body_id = book.sid(cfg.get("body_style", "Body Text"))
    cap_t_id = book.sid(cfg.get("table_caption_style", "Table Caption"))
    cap_f_id = book.sid(cfg.get("figure_caption_style", "Image Caption"))
    title_id = book.sid(cfg.get("title_style", "Title"))
    code_id = book.sid(cfg.get("code_style", "Source Code"))

    body_names = {n.strip().lower() for n in cfg.get(
        "body_from", ["Body Text", "First Paragraph", "Compact"])}
    code_names = {"source code", "code-line"}
    cap_re = re.compile(cfg.get("table_caption_pattern", r"^表\s*\d+"))
    max_emu = int(float(cfg.get("max_width_cm", 15.5)) * CM)

    stats = {"tables": 0, "table_cells": 0, "title": 0, "headings": 0,
             "body": 0, "lists": 0, "table_captions": 0, "figures": 0,
             "figure_captions": 0, "moved_captions": 0, "info_lines": 0}

    seen_title = False
    out_blocks = []

    for idx, (s, e, kind, xml) in enumerate(blocks):
        if kind == "tbl":
            out_blocks.append((s, e, "tbl", process_table(xml, book, cfg, stats)))
            continue

        p = xml
        sid = get_pstyle(p)
        name = (book.name(sid) or "").lower() if sid else ""

        # ---- 代码块原样保留
        if name in code_names:
            out_blocks.append((s, e, "p", p))
            continue

        hm = HEAD_RE.match(name)
        if hm:
            level = int(hm.group(1))
            if level == 1 and not seen_title and title_id:
                p = set_pstyle(p, title_id)
                seen_title = True
                stats["title"] += 1
            else:
                new_level = max(1, level - 1) if cfg.get("shift_headings", True) else level
                target = book.sid(f"heading {new_level}")
                if target:
                    p = set_pstyle(p, target)
                stats["headings"] += 1
            out_blocks.append((s, e, "p", p))
            continue

        text = para_text(p)

        # ---- 图题
        if name in ("image caption", "图片题注", "圖表標題"):
            p = add_jc_center(p) if cfg.get("center_figures", True) else p
            stats["figure_captions"] += 1
            out_blocks.append((s, e, "p", p))
            continue

        # ---- 图片段落
        if "<w:drawing>" in p:
            if cfg.get("center_figures", True):
                p = add_jc_center(p)
            p = clamp_images(p, max_emu)
            stats["figures"] += 1
            out_blocks.append((s, e, "p", p))
            continue

        # ---- 表题：紧邻表格才认，且必须在表格上方
        is_caption = (bool(cap_re.match(text)) and len(text) <= 60
                      and "。" not in text
                      and not re.match(r"^表\s*\d+\s*[与和是]", text))
        prev_kind = out_blocks[-1][2] if out_blocks else None
        nxt_kind = blocks[idx + 1][2] if idx + 1 < len(blocks) else None
        if is_caption and (prev_kind == "tbl" or nxt_kind == "tbl"):
            cap_xml = set_pstyle(p, cap_t_id) if cap_t_id else p
            if prev_kind == "tbl" and nxt_kind != "tbl":
                # 题注跑到了表格下方 → 让它在表格原来占的位置输出，表格顺延到后面
                ts, te, _, tbl_xml = out_blocks.pop()
                out_blocks.append((ts, te, "p", cap_xml))
                out_blocks.append((s, e, "tbl", tbl_xml))
                stats["moved_captions"] += 1
            else:
                out_blocks.append((s, e, "p", cap_xml))
            stats["table_captions"] += 1
            continue

        # ---- 封面信息行（姓名 / 学号 / 班级 / 日期）
        info_pat = cfg.get("info_line_pattern")
        if info_pat and re.match(info_pat, text):
            if body_id:
                p = set_pstyle(p, body_id)
            p = add_jc_center(p)
            p = set_ind(p, '<w:ind w:firstLine="0" w:firstLineChars="0" />')
            size = cfg.get("info_line_size_hp")
            if size:
                p = set_run_size(p, int(size))
            stats["info_lines"] += 1
            out_blocks.append((s, e, "p", p))
            continue

        # ---- 正文 / 列表
        if name in body_names or not sid:
            if body_id:
                p = set_pstyle(p, body_id)
            if "<w:numPr>" in p:
                num = re.search(r'<w:numId w:val="([^"]*)"', p)
                lvl = re.search(r'<w:ilvl w:val="([^"]*)"', p)
                left, hang = indents.get(num.group(1) if num else "", {}) \
                    .get(lvl.group(1) if lvl else "0", ("720", "360"))
                if cfg.get("list_hanging_twips"):
                    hang = str(int(cfg["list_hanging_twips"]))
                p = set_ind(p, f'<w:ind w:left="{left}" w:hanging="{hang}" '
                                'w:firstLine="0" w:firstLineChars="0" />')
                stats["lists"] += 1
            stats["body"] += 1
            out_blocks.append((s, e, "p", p))
            continue

        out_blocks.append((s, e, "p", p))

    # 依据（可能被换过序的）块序列重建 body
    buf, pos = [], 0
    for s, e, kind, xml in out_blocks:
        buf.append(body[pos:s])
        buf.append(xml)
        pos = max(pos, e)
    buf.append(body[pos:])
    new_body = "".join(buf)

    parts["word/document.xml"] = (doc[:body_s] + new_body + doc[body_e:]).encode("utf-8")

    path_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path_out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in order:
            if n in parts:
                z.writestr(n, parts[n])

    if verbose:
        print("  表格 {tables} 个 / 单元格 {table_cells}；标题 {title} 个，"
              "下级标题 {headings} 个；正文 {body} 段（其中列表 {lists}）；"
              "表题 {table_captions}（上移 {moved_captions}）；"
              "图 {figures} 张、图题 {figure_captions}。".format(**stats))
    return stats

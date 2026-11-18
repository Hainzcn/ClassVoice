#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""mdreport —— Markdown → Word（pandoc + 语义样式后处理）一条龙。

用法：
    python tools/mdreport.py build 报告.md [-o 输出.docx] [--pdf]
    python tools/mdreport.py check 报告.md
    python tools/mdreport.py pdf   输出.docx
    python tools/mdreport.py styles [模板.docx]

设计要点
  * 版式全部来自 tools/templates/reference.docx（由样板 docx 抽取），脚本不写死字体字号；
  * 换模板只需改 tools/profile.yaml 的 reference.source 并删掉旧 ref 文件；
  * 目标文件被 Word 占用时自动另存为 *_导出.docx，不会失败退出。
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import docxpost  # noqa: E402

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
def load_profile(path: Path) -> dict:
    if yaml is None:
        sys.exit("缺少 pyyaml：pip install pyyaml")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    st = raw.get("styles", {})
    tb = raw.get("table", {})
    fg = raw.get("figure", {})
    ck = raw.get("checks", {})

    cfg = {
        "title_style": st.get("title", "Title"),
        "body_style": st.get("body", "Body Text"),
        "body_from": st.get("body_from", ["Body Text", "First Paragraph", "Compact"]),
        "table_caption_style": st.get("table_caption", "Table Caption"),
        "figure_caption_style": st.get("figure_caption", "Image Caption"),
        "code_style": st.get("code", "Source Code"),
        "shift_headings": st.get("shift_headings", True),
        "title_from_first_h1": st.get("title_from_first_h1", True),
        "table_caption_pattern": ck.get("table_caption_pattern", r"^表\s*\d+"),
        "center_figures": fg.get("center", True),
        "max_width_cm": fg.get("max_width_cm", 15.5),
        "list_hanging_twips": st.get("list_hanging_twips", 0),
        "info_line_pattern": st.get("info_line_pattern", ""),
        "info_line_size_hp": st.get("info_line_size_hp", 0),
    }
    cfg.update(tb)
    return {"raw": raw, "cfg": cfg}


def ensure_reference(raw: dict, force=False) -> Path:
    rp = Path(raw["reference"]["file"])
    ref = rp if rp.is_absolute() else (HERE.parent / rp)
    if ref.exists() and not force:
        return ref
    src = Path(raw["reference"]["source"])
    if not src.exists():
        sys.exit(f"样板文档不存在：{src}")
    print(f"[ref] 从 {src.name} 抽取样式 → {ref.name}")
    import build_reference
    info = build_reference.build(src, ref)
    print(f"[ref] {info['size_kb']} KB，{info['parts']} 个部件，"
          f"剔除图片 {info['removed_media']} 张")
    return ref


# --------------------------------------------------------------------------- #
# pandoc
# --------------------------------------------------------------------------- #
def run_pandoc(md: Path, out: Path, ref: Path, raw: dict):
    p = raw.get("pandoc", {})
    cmd = [
        "pandoc", str(md),
        "-f", p.get("from", "markdown+pipe_tables+tex_math_dollars+implicit_figures"),
        "-t", "docx",
        "--reference-doc", str(ref),
        "--wrap", p.get("wrap", "none"),
        "--resource-path", str(md.parent),
        "-o", str(out),
    ] + list(p.get("extra_args", []))
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.exit("pandoc 失败：\n" + r.stderr.decode("utf-8", "replace"))


# --------------------------------------------------------------------------- #
# 体检
# --------------------------------------------------------------------------- #
def parse_md(md: Path):
    lines = md.read_text(encoding="utf-8").split("\n")
    headings, tables, captions, images = [], [], [], []
    in_code = False
    for i, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            headings.append((i + 1, len(m.group(1)), m.group(2).strip()))
        if ln.lstrip().startswith("|") and ln.count("|") >= 2:
            if not (i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1] or "")
                    and ln.lstrip().startswith("|")):
                pass
            tables.append(i + 1)
        if re.match(r"^表\s*\d+", ln.strip()):
            t = ln.strip()
            # 只有"表 N　标题"这种独立短行才算表题；"表 2 与图 1 是对比"这类正文句子不算
            if len(t) <= 60 and "。" not in t and not re.match(r"^表\s*\d+\s*[与和是]", t):
                captions.append((i + 1, t))
        for mm in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)", ln):
            images.append((i + 1, mm.group(1)))
    # 表格块起始（首行为表头、次行为分隔线）
    tstarts = []
    for i in range(len(lines) - 1):
        if lines[i].lstrip().startswith("|") and re.match(r"^\s*\|?[\s:\-|]+$", lines[i + 1]) \
                and "-" in lines[i + 1]:
            tstarts.append(i + 1)
    return {"lines": lines, "headings": headings, "table_starts": tstarts,
            "captions": captions, "images": images}


def cmd_check(md: Path, prof: dict) -> int:
    info = parse_md(md)
    lines = info["lines"]
    problems, warns = [], []

    # 1) 标题层级：首个 # 是题目，其余不得跳级
    levels = [h[1] for h in info["headings"]]
    prev = 0
    for ln, lv, txt in info["headings"]:
        if txt and lv > prev + 1 and prev > 0 and not prof["cfg"].get("allow_heading_jump"):
            problems.append(f"第 {ln} 行 标题跳级：{prev} → {lv}（{txt[:24]}）")
        prev = lv

    # 2) 图片路径
    for ln, p in info["images"]:
        target = (md.parent / p).resolve()
        if not target.exists():
            problems.append(f"第 {ln} 行 图片缺失：{p}")
        elif target.stat().st_size < 1024:
            warns.append(f"第 {ln} 行 图片过小（{target.stat().st_size} B）：{p}")

    # 3) 表题与表格一一对应，且在表格上方
    caps = info["captions"]
    ts = info["table_starts"]
    if len(caps) != len(ts):
        warns.append(f"表题 {len(caps)} 个，表格 {len(ts)} 个，数量不一致"
                     "（有的表格可能是无编号的清单表，属正常）")
    cap_lines = [c[0] for c in caps]
    for t in ts:
        above = [c for c in cap_lines if 0 < t - c <= 3]
        if not above:
            warns.append(f"第 {t} 行 表格上方 3 行内没有表题")

    # 4) 表格列数一致性
    for t in ts:
        head = lines[t - 1]
        n = len([c for c in head.strip().strip("|").split("|")])
        j = t + 1
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            c = len(lines[j].strip().strip("|").split("|"))
            if c != n:
                problems.append(f"第 {j+1} 行 表格列数 {c} ≠ 表头 {n}")
            j += 1

    # 5) 未闭合代码块
    if md.read_text(encoding="utf-8").count("```") % 2:
        problems.append("代码围栏 ``` 数量为奇数，可能有未闭合代码块")

    words = len(re.findall(r"[\u4e00-\u9fff]", md.read_text(encoding="utf-8")))
    print(f"文件：{md.name}　汉字 {words} 字　标题 {len(info['headings'])} 个　"
          f"表格 {len(ts)} 个　图片 {len(info['images'])} 张　表题 {len(caps)} 个")
    for w in warns:
        print("  ! " + w)
    for p in problems:
        print("  ✗ " + p)
    if not problems:
        print("  ✓ 结构检查通过")
    return 1 if problems else 0


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def cmd_build(md: Path, out: Path, prof: dict, do_pdf=False) -> int:
    md = md.resolve()
    if not md.exists():
        sys.exit(f"找不到 {md}")
    ref = ensure_reference(prof["raw"])
    tmp = md.parent / ("_pandoc_" + md.stem + ".docx")

    print(f"[1/3] pandoc 转换（参考文档 {ref.name}）")
    run_pandoc(md, tmp, ref, prof["raw"])

    print("[2/3] 语义样式后处理")
    final = out

    def _move(src: Path, dst: Path):
        """跨盘符时 os.replace 会失败，退化为复制 + 删除。"""
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(src, dst)
        except OSError:
            shutil.move(str(src), str(dst))

    try:
        docxpost.process(tmp, tmp, prof["cfg"])
        try:
            _move(tmp, final)
        except OSError:
            final = out.with_name(out.stem + "_导出" + out.suffix)
            _move(tmp, final)
            print(f"  ! 目标被占用，已另存为 {final.name}")
    finally:
        if tmp.exists():
            tmp.unlink()

    with zipfile.ZipFile(final) as z:
        n = z.namelist()
        imgs = [x for x in n if x.startswith("word/media/")]
        # XML 合法性自检：宁可在这里报错，也不要交付一个打不开的 docx
        from xml.etree import ElementTree as ET
        for part in ("word/document.xml", "word/styles.xml"):
            try:
                ET.fromstring(z.read(part))
            except ET.ParseError as exc:
                tmp.unlink(missing_ok=True)
                final.unlink(missing_ok=True)
                sys.exit(f"生成的 {part} 不是合法 XML：{exc}")
        print(f"[3/3] 完成：{final.name}  "
              f"{final.stat().st_size/1024:.0f} KB，内嵌图片 {len(imgs)} 张，"
              f"页脚{'有' if 'word/footer1.xml' in n else '无'}")

    if do_pdf:
        cmd_pdf(final)
    return 0


def cmd_pdf(docx: Path) -> int:
    docx = docx.resolve()
    if not docx.exists():
        sys.exit(f"找不到 {docx}")
    soffice = None
    for c in [r"C:\Program Files\LibreOffice\program\soffice.exe",
              r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
              shutil.which("soffice")]:
        if c and Path(c).exists():
            soffice = c
            break
    if not soffice:
        sys.exit("未找到 LibreOffice，无法导出 PDF")
    subprocess.run([soffice, "--headless", "--convert-to", "pdf",
                    "--outdir", str(docx.parent), str(docx)],
                   capture_output=True, timeout=600)
    pdf = docx.with_suffix(".pdf")
    if pdf.exists():
        print(f"[pdf] {pdf.name}  {pdf.stat().st_size/1024:.0f} KB")
        try:
            import pymupdf
            print(f"[pdf] 页数：{pymupdf.open(pdf).page_count}")
        except ImportError:
            pass
        return 0
    sys.exit("PDF 转换失败")


def cmd_styles(ref: Path):
    with zipfile.ZipFile(ref) as z:
        book = docxpost.StyleBook(z.read("word/styles.xml").decode("utf-8"))
    want = ["Normal", "Body Text", "First Paragraph", "Compact", "Title",
            "heading 1", "heading 2", "heading 3", "caption", "Table Caption",
            "Image Caption", "Captioned Figure", "Source Code", "Table"]
    print(f"参考文档：{ref.name}")
    for n in want:
        sid = book.sid(n)
        print(f"  {'✓' if sid else '✗'} {n:20s} {'styleId=' + sid if sid else '（缺少）'}")
    return 0


def main():
    ap = argparse.ArgumentParser(prog="mdreport", description="Markdown → Word 报告导出")
    ap.add_argument("command", choices=["build", "check", "pdf", "styles"])
    ap.add_argument("target", nargs="?", help="build/check 传 md；pdf 传 docx；styles 传模板")
    ap.add_argument("-o", "--output", help="输出 docx 路径")
    ap.add_argument("--profile", default=str(HERE / "profile.yaml"))
    ap.add_argument("--pdf", action="store_true", help="顺带导出 PDF")
    ap.add_argument("--rebuild-ref", action="store_true", help="强制重建参考文档")
    a = ap.parse_args()

    prof = load_profile(Path(a.profile))

    if a.command == "build":
        if not a.target:
            sys.exit("请给出 Markdown 路径")
        md = Path(a.target)
        out = Path(a.output) if a.output else md.with_suffix(".docx")
        if out.suffix.lower() != ".docx":
            out = out.with_suffix(".docx")
        if a.rebuild_ref:
            ensure_reference(prof["raw"], force=True)
        sys.exit(cmd_build(md, out, prof, a.pdf))

    if a.command == "check":
        if not a.target:
            sys.exit("请给出 Markdown 路径")
        sys.exit(cmd_check(Path(a.target), prof))

    if a.command == "pdf":
        if not a.target:
            sys.exit("请给出 docx 路径")
        sys.exit(cmd_pdf(Path(a.target)))

    if a.command == "styles":
        ref = Path(a.target) if a.target else ensure_reference(prof["raw"])
        if not ref.exists():
            sys.exit(f"找不到模板文件：{ref}")
        sys.exit(cmd_styles(ref))


if __name__ == "__main__":
    main()

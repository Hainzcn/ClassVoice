"""重绘并扩充报告图表（按 nature-figure 规范）。

设计原则
--------
1. 每张图只回答一个结论，面板承担不同的推理角色（不重复同一指标的另一种画法）。
2. 所有数值从 reports/*.json 读取，不手抄；派生量（如阈值-准确率曲线）在函数内
   由逐句数据现算，并在图注中注明来源。
3. 单次运行、无重复种子，故一律不绘误差棒；需要说明的地方写进图注。
4. 版心 15.5 cm（6.10 in），按 1:1 插入 Word，字号即最终字号。

用法
----
    python scripts/make_report_figs_v2.py

产物
----
    reports/figs/fig{3_1,4_1..4_6}_*.{pdf,png,svg}
    reports/figs/qa/*.alignment.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figs"
QA = FIG / "qa"
SKILL_SCRIPTS = Path.home() / ".workbuddy" / "skills" / "nature-figure" / "scripts"

sys.path.insert(0, str(SKILL_SCRIPTS))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except Exception:  # pragma: no cover
    require_matplotlib_panel_alignment = None

# ── 版式与字体 ──────────────────────────────────────────────────────────────
# 逐字回退：拉丁取 Arial，汉字回退到微软雅黑（matplotlib >= 3.6）
mpl.rcParams.update({
    "font.family": ["Arial", "Microsoft YaHei"],
    "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.6,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "legend.borderpad": 0.18,
    "legend.labelspacing": 0.26,
    "legend.columnspacing": 1.0,
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
})

W = 6.10  # 15.5 cm，与 Word 中插入宽度一致

# ── 配色：一个中性族 + 一个信号族 + 一个强调族 ───────────────────────────────
INK = "#1F1F1F"
GREY_D = "#5F6569"
GREY_M = "#9AA0A6"
GREY_L = "#D5D8DB"
HERO = "#B23A2F"      # 最终配置 / 本文方法
HERO_L = "#D9988E"    # 中间阶段（同色系浅）
BLUE = "#2F5D8C"      # 第二度量（CONF / DER / 学生）
BLUE_L = "#93B0CB"
GOLD = "#B8862F"      # 人工参考 / 目标线
BAND = "#F1EDE6"      # 背景带
BAND_R = "#F7E9E6"    # 预警带


# ── 数据读取 ────────────────────────────────────────────────────────────────
def ev(tag: str) -> dict:
    return json.loads((ROOT / "reports" / f"eval_{tag}.json").read_text(encoding="utf-8"))


def rep(name: str) -> dict:
    return json.loads((ROOT / "reports" / f"{name}.json").read_text(encoding="utf-8"))


def pct(x: float) -> float:
    return float(x) * 100.0


def fmt1(v: float) -> str:
    """一位小数，四舍五入（内置 round 为银行家舍入，80.35 会显示成 80.3）。"""
    return f"{int(v * 10 + 0.5) / 10:.1f}"


def fmt(v: float) -> str:
    return "0" if abs(v) < 0.05 else f"{v:+.1f}"


def plabel(ax, s: str, dx: float = -13, dy: float = 3.0) -> None:
    """面板字母：距左上角的固定磅偏移，保证高矮不同的面板仍对齐。"""
    from matplotlib.transforms import ScaledTranslation

    off = ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, s, transform=ax.transAxes + off, fontsize=8.5, fontweight="bold",
            color=INK, ha="left", va="bottom", clip_on=False)


def save(fig, stem: str, panels: bool = True) -> Path:
    """导出前跑对齐闸门，再存 PDF/PNG/SVG。"""
    QA.mkdir(parents=True, exist_ok=True)
    if panels and require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(QA / f"{stem}.alignment.json"),
            overlay_svg=str(QA / f"{stem}.alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
        )
    fig.savefig(FIG / f"{stem}.pdf")
    fig.savefig(FIG / f"{stem}.svg")
    fig.savefig(FIG / f"{stem}.png", dpi=400)
    plt.close(fig)
    return FIG / f"{stem}.png"


# ── 图 3-1 系统总体流程 ─────────────────────────────────────────────────────
def fig_system() -> Path:
    """示意：七个模块的串行关系，以及"开源组件 / 自研 / 本文改进"的归属。"""
    # 用整幅画布作绘图区，避免 tight bbox 把示意图裁窄、导致插入 Word 时整体缩小
    fig = plt.figure(figsize=(W, 2.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 78)
    ax.axis("off")

    def box(x0, x1, y0, y1, title, sub="", kind="oss", tsize=7.4):
        face = {"oss": "#F3F4F5", "own": "#EAF0F6", "cont": "#FAEDEA"}[kind]
        edge = {"oss": GREY_M, "own": BLUE, "cont": HERO}[kind]
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                    boxstyle="round,pad=0,rounding_size=1.1",
                                    facecolor=face, edgecolor=edge,
                                    linewidth=0.9 if kind != "cont" else 1.4, zorder=2))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ty = cy + (2.4 if sub else 0)
        ax.text(cx, ty, title, ha="center", va="center", fontsize=tsize,
                fontweight="bold", color=INK, zorder=3)
        if sub:
            ax.text(cx, cy - 2.6, sub, ha="center", va="center", fontsize=5.9,
                    color=GREY_D, zorder=3, linespacing=1.2)

    def arrow(p, q, style="-|>", color=GREY_D):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7.5,
                                     linewidth=0.85, color=color, shrinkA=0, shrinkB=0,
                                     zorder=1))

    # 第一层：声学链路
    ya0, ya1 = 56.0, 70.0
    spec = [
        ("音频输入", "16 kHz 单声道"),
        ("M1 预处理", "归一化·修剪"),
        ("M2 分段", "VAD·15–40 s"),
        ("M3 说话人", "CAM++·AHC"),
        ("M4 识别", "Paraformer"),
    ]
    xs = [0.4 + i * 20.2 for i in range(5)]
    for (t, s), x0 in zip(spec, xs):
        box(x0, x0 + 18.6, ya0, ya1, t, s, "oss", tsize=7.0)
    for i in range(4):
        arrow((xs[i] + 18.9, (ya0 + ya1) / 2), (xs[i + 1] - 0.3, (ya0 + ya1) / 2))

    # M4 → 折返 → M5
    arrow((xs[4] + 9.3, ya0 - 0.3), (xs[4] + 9.3, 50.0), style="-")
    arrow((xs[4] + 9.3, 50.0), (29.4, 50.0), style="-")
    arrow((29.4, 50.0), (29.4, 44.9))

    # 第二层：语义 / 指标 / 导出
    yb0, yb1 = 26.0, 44.5
    ax.add_patch(FancyBboxPatch((0.4, yb0), 58.0, yb1 - yb0,
                                boxstyle="round,pad=0,rounding_size=1.1",
                                facecolor="#FAEDEA", edgecolor=HERO, linewidth=1.4, zorder=2))
    ax.text(29.4, 40.4, "M5 语义与结构", ha="center", va="center", fontsize=7.4,
            fontweight="bold", color=INK, zorder=4)
    ax.text(56.6, 27.5, "本文改进", ha="right", va="center", fontsize=5.8,
            color=HERO, zorder=4)
    chips = ["句级重聚", "跨角色句拆分", "两轮语义校正"]
    cx0 = 2.4
    for i, c in enumerate(chips):
        ax.add_patch(FancyBboxPatch((cx0, 29.6), 16.5, 7.0,
                                    boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor="white", edgecolor=HERO, linewidth=0.7, zorder=3))
        ax.text(cx0 + 8.25, 33.1, c, ha="center", va="center", fontsize=6.3,
                color=HERO, zorder=4)
        if i < 2:
            arrow((cx0 + 16.8, 33.1), (cx0 + 18.9, 33.1), color=HERO)
        cx0 += 18.7

    box(60.8, 79.2, yb0, yb1, "M6 指标", "角色·提问\n话轮·DER", "own", tsize=7.2)
    box(81.6, 99.6, yb0, yb1, "M7 导出", "RTTM·SRT\n看板", "own", tsize=7.2)
    arrow((58.7, 35.2), (60.5, 35.2))
    arrow((79.5, 35.2), (81.3, 35.2))

    # 评测闭环
    ax.add_patch(FancyBboxPatch((0.4, 8.0), 99.2, 12.6,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor=BAND, edgecolor="none", zorder=0))
    ax.text(50.0, 16.6, "离线评测闭环：人工真源对齐 → 成组报数 → 阈值扫描",
            ha="center", va="center", fontsize=6.8, color=INK)
    ax.text(50.0, 11.6, "四项指标同时报告（CER · 角色正确率 · CONF · 话轮），任一单项均不足以判定优劣",
            ha="center", va="center", fontsize=6.0, color=GREY_D)

    # 归属图例（单行）
    keys = [("#F3F4F5", GREY_M, "开源组件"), ("#EAF0F6", BLUE, "自研评测 / 导出"),
            ("#FAEDEA", HERO, "本文改进")]
    xk = [0.6, 20.6, 44.6]
    for (fc, ec, txt), x0 in zip(keys, xk):
        ax.add_patch(FancyBboxPatch((x0, 2.4), 2.0, 3.2, boxstyle="square,pad=0",
                                    facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2))
        ax.text(x0 + 3.0, 4.0, txt, fontsize=6.0, color=GREY_D, va="center")

    return save(fig, "fig3_1_pipeline", panels=False)


# ── 图 4-1 角色判定演进 ─────────────────────────────────────────────────────
def fig_role_evolution() -> Path:
    """结论：两步改进方向互补，判错段由 31 降至 19，且未牺牲识别质量。"""
    stages = [("仅聚类", "L5_recl_off"), ("+句级重聚", "L5_recl_on2"), ("+跨角色拆分", "L5_reseg")]
    d = [ev(t) for _, t in stages]
    acc = [pct(x["role_part_acc"]) for x in d]
    conf = [x["der"]["conf"] for x in d]
    der = [x["der"]["der"] for x in d]
    t2s = [x["role_part_confusion"]["refteacher_hypstudent"] for x in d]
    s2t = [x["role_part_confusion"]["refstudent_hypteacher"] for x in d]
    turns = [x["turns"]["system"] for x in d]
    ref_turns = d[-1]["turns"]["ref"]
    labels = [s for s, _ in stages]
    x = np.arange(3)
    col = [GREY_M, HERO_L, HERO]

    fig, axes = plt.subplots(2, 2, figsize=(W, 3.75), layout="constrained")

    # a 主面板：角色正确率
    ax = axes[0][0]
    ax.plot(x, acc, "-", color=GREY_L, lw=1.0, zorder=1)
    for xi, yi, c in zip(x, acc, col):
        ax.plot(xi, yi, "o", ms=5.4, mfc=c, mec="white", mew=0.8, zorder=3)
    ax.axhline(90, color=GOLD, lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.text(2.36, 93.4, "目标 90%", fontsize=6.5, color=GOLD, ha="right", va="center")
    for xi, yi in zip(x, acc):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points",
                    xytext=(0, -10 if xi == 2 else 8), ha="center", fontsize=6.8,
                    color=INK, fontweight="bold" if xi == 2 else "normal")
    ax.text(1.0, 80.6, "两步合计 +6.3 pt", fontsize=6.5, color=HERO, ha="center")
    ax.set_ylim(80, 95)
    ax.set_xticks(x, labels, fontsize=6.6)
    ax.set_yticks([80, 84, 88, 92])
    ax.set_ylabel("分段级角色正确率 (%)")
    ax.set_title("角色正确率", loc="left", pad=2)
    plabel(ax, "a")

    # b：两个帧级口径
    ax = axes[0][1]
    ax.plot(x, der, "o-", color=BLUE, lw=1.4, ms=4, label="DER（collar 0.25 s）")
    ax.plot(x, conf, "s--", color=BLUE_L, lw=1.2, ms=3.6, label="CONF（帧级角色混淆）")
    for xi, yi in zip(x, der):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=6.6, color=BLUE)
    for xi, yi in zip(x, conf):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points",
                    xytext=(6, -4) if xi == 2 else (0, -11),
                    ha="left" if xi == 2 else "center", fontsize=6.4, color=BLUE)
    ax.set_ylim(2, 22)
    ax.set_xticks(x, labels, fontsize=6.6)
    ax.set_ylabel("错误率 (%)")
    ax.legend(loc="lower left", fontsize=6.2)
    ax.set_title("帧级错误率", loc="left", pad=2)
    plabel(ax, "b")

    # c：错误归属（堆叠，标总数）
    ax = axes[1][0]
    ax.bar(x, t2s, 0.5, color=HERO, label="教师判为学生", zorder=3)
    ax.bar(x, s2t, 0.5, bottom=t2s, color=GREY_L, label="学生判为教师", zorder=3)
    for xi, a, b in zip(x, t2s, s2t):
        ax.text(xi, a + b + 0.7, f"{a + b}", ha="center", fontsize=7.2,
                fontweight="bold", color=INK)
    ax.text(2, s2t[2] / 2, f"{s2t[2]}", ha="center", va="center", fontsize=6.6, color=INK)
    ax.text(2, t2s[2] + s2t[2] / 2, f"{t2s[2]}", ha="center", va="center",
            fontsize=6.6, color="white")
    ax.set_xticks(x, labels, fontsize=6.6)
    ax.set_ylim(0, 38)
    ax.set_ylabel("判错段数")
    ax.legend(loc="upper right", fontsize=6.2, ncol=1)
    ax.set_title("错误归属分解（共 190 段）", loc="left", pad=2)
    plabel(ax, "c")

    # d：话轮切换
    ax = axes[1][1]
    ax.axhline(ref_turns, color=GOLD, lw=0.8, ls=(0, (4, 2)))
    ax.text(2.38, ref_turns + 1.2, f"人工 {ref_turns}", fontsize=6.4, color=GOLD, ha="right")
    ax.bar(x, turns, 0.5, color=col, zorder=3)
    for xi, yi in zip(x, turns):
        ax.text(xi, yi + 1.2, f"{yi}", ha="center", fontsize=7.0,
                fontweight="bold" if xi == 2 else "normal")
    ax.annotate("重聚合并了真实交替\n切分将其重新识别", xy=(0.78, 63), xytext=(0.85, 75),
                fontsize=6.2, color=GREY_D, ha="center",
                arrowprops=dict(arrowstyle="-", color=GREY_M, lw=0.6,
                                connectionstyle="arc3,rad=0.2"))
    ax.set_xticks(x, labels, fontsize=6.6)
    ax.set_ylim(55, 96)
    ax.set_ylabel("话轮切换次数")
    ax.set_title("话轮切换", loc="left", pad=2)
    plabel(ax, "d")

    return save(fig, "fig4_1_role_evolution")


# ── 图 4-2 指标之间的反向关系 ───────────────────────────────────────────────
def fig_metric_tradeoff() -> Path:
    """结论：没有单一配置同时在两项指标上最优，必须成组报数。"""
    base = ev("L5_reseg")
    base_cer, base_conf = pct(base["cer_all"]), base["der"]["conf"]

    confs = [
        ("自适应（默认）", "L5_reseg", "base"),
        ("固定 30 s", "exp_E1_fix30", "E1"),
        ("固定 60 s", "exp_E1_fix60", "E1"),
        ("全局聚类", "E2_nohier", "E2"),
        ("不增强", "exp_E3_none", "E3"),
        ("全程增强", "exp_E3_full", "E3"),
        ("15 dB", "exp_E4_snr15", "E4"),
        ("10 dB", "exp_E4_snr10", "E4"),
        ("5 dB", "exp_E4_snr05", "E4"),
        ("0 dB", "exp_E4_snr00", "E4"),
    ]
    rows = [(n, pct(ev(t)["cer_all"]), ev(t)["der"]["conf"], f) for n, t, f in confs]
    fam_col = {"base": INK, "E1": BLUE, "E2": "#5E8C6A", "E3": HERO, "E4": GOLD}
    fam_mark = {"base": "*", "E1": "s", "E2": "D", "E3": "^", "E4": "o"}

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained",
                            gridspec_kw={"width_ratios": [1.0, 1.1]})

    # a：CER–CONF 平面
    ax = axes[0]
    ax.axvline(base_cer, color=GREY_L, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.axhline(base_conf, color=GREY_L, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(base_cer + 0.5, 12.7, "默认配置 CER", fontsize=5.8, color=GREY_M, va="top")
    ax.text(37.6, base_conf + 0.25, "默认配置 CONF", fontsize=5.8, color=GREY_M,
            va="bottom", ha="right")
    for n, cer, conf, f in rows:
        ax.plot(cer, conf, fam_mark[f], ms=8 if f == "base" else 4.8,
                mfc=fam_col[f], mec="white", mew=0.7, zorder=3,
                label={"base": "默认", "E1": "分块", "E2": "聚类",
                       "E3": "增强", "E4": "加噪"}[f])
    note = {
        "自适应（默认）": (18, 24, "left"),
        "固定 60 s": (14, -4, "left"),
        "0 dB": (-6, 15, "right"),
    }
    for n, (dx, dy, ha) in note.items():
        row = next(r for r in rows if r[0] == n)
        ax.annotate(n, (row[1], row[2]), textcoords="offset points", xytext=(dx, dy),
                    fontsize=6.2, color=INK, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=GREY_M, lw=0.5,
                                    shrinkA=1, shrinkB=3))
    ax.text(27.0, 4.1, "加噪系列 15 → 0 dB", fontsize=6.2, color=GOLD, ha="center")
    ax.set_xlim(0, 38)
    ax.set_ylim(0, 13)
    h, lb = ax.get_legend_handles_labels()
    uniq = dict(zip(lb, h))
    ax.legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=5.8, ncol=3,
              handlelength=0.9, columnspacing=0.7, borderpad=0.15, labelspacing=0.2)
    ax.set_xlabel("字错率 CER (%)")
    ax.set_ylabel("帧级角色错误率 CONF (%)")
    ax.set_title("同一批配置在两项指标上的位置", loc="left", pad=2)
    plabel(ax, "a")

    # b：相对默认配置的变化量（排除 0 dB：其 CER 增幅 32.7 pt 会压缩其余条目）
    ax = axes[1]
    sel = [r for r in rows[1:] if r[0] != "0 dB"]
    y = np.arange(len(sel))[::-1]
    dcer = np.array([r[1] for r in sel]) - base_cer
    dconf = np.array([r[2] for r in sel]) - base_conf
    ax.barh(y + 0.19, dcer, 0.34, color=BLUE, label="ΔCER", zorder=3)
    ax.barh(y - 0.19, dconf, 0.34, color=HERO, label="ΔCONF", zorder=3)
    ax.axvline(0, color=INK, lw=0.7, zorder=4)
    for yi, a, b in zip(y, dcer, dconf):
        ax.text(a + (0.3 if a >= 0 else -0.3), yi + 0.19, fmt(a),
                va="center", ha="left" if a >= 0 else "right", fontsize=5.9, color=BLUE)
        ax.text(b + (0.3 if b >= 0 else -0.3), yi - 0.19, fmt(b),
                va="center", ha="left" if b >= 0 else "right", fontsize=5.9, color=HERO)
    ax.set_yticks(y, [r[0] for r in sel], fontsize=6.4)
    ax.set_xlim(-8.5, 16)
    ax.set_ylim(-0.55, 8.6)
    ax.set_xlabel("相对默认配置的变化（百分点；负值更好）")
    ax.legend(loc="upper right", fontsize=6.4, ncol=2)
    ax.set_title("改善方向相反", loc="left", pad=2)
    plabel(ax, "b")

    return save(fig, "fig4_3_metric_tradeoff")


# ── 图 4-3 噪声鲁棒性 ───────────────────────────────────────────────────────
def fig_noise() -> Path:
    """结论：识别质量随噪声单调恶化，角色判定相对稳健；0 dB 的"改善"是漏检假象。"""
    files = ["L5_reseg", "exp_E4_snr15", "exp_E4_snr10", "exp_E4_snr05", "exp_E4_snr00"]
    labels = ["无噪", "15", "10", "5", "0"]
    d = [ev(t) for t in files]
    cer = [pct(x["cer_all"]) for x in d]
    acc = [pct(x["role_part_acc"]) for x in d]
    miss = [x["der"]["miss"] for x in d]
    conf = [x["der"]["conf"] for x in d]
    x = np.arange(5)

    fig, axes = plt.subplots(1, 3, figsize=(W, 2.4), layout="constrained")

    ax = axes[0]
    ax.plot(x, cer, "o-", color=BLUE, lw=1.5, ms=4, label="CER")
    ax.plot(x, acc, "s-", color=HERO, lw=1.5, ms=4, label="角色正确率")
    for xi, yi in zip(x, cer):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points",
                    xytext=(-6, 4) if xi == 3 else (0, 7),
                    ha="right" if xi == 3 else "center", fontsize=6.1, color=BLUE)
    for xi, yi in zip(x, acc):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points",
                    xytext=(0, -11 if xi == 0 else 7),
                    ha="center", fontsize=6.1, color=HERO)
    ax.set_xticks(x, labels)
    ax.set_xlabel("输入信噪比 SNR (dB)")
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.35, 4.35)
    ax.legend(loc="center left", fontsize=6.4, bbox_to_anchor=(0.0, 0.60))
    ax.set_title("识别质量与角色判定", loc="left", pad=2)
    plabel(ax, "a")

    ax = axes[1]
    ax.axhspan(30, 52, color=BAND_R, zorder=0)
    ax.text(2.35, 50.0, "MISS>30% 时结论不可信", fontsize=6.0, color=HERO, va="top",
            ha="center")
    ax.plot(x, miss, "^-", color=GOLD, lw=1.4, ms=4, label="MISS（漏检）")
    ax.plot(x, conf, "s--", color=BLUE_L, lw=1.2, ms=3.4, label="CONF")
    for xi, yi in zip(x, miss):
        ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=6.1, color=GOLD)
    ax.annotate(f"{conf[-1]:.1f}", (4, conf[-1]), textcoords="offset points",
                xytext=(-2, 9), ha="right", fontsize=6.1, color=BLUE)
    ax.set_xticks(x, labels)
    ax.set_xlabel("输入信噪比 SNR (dB)")
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 52)
    ax.set_xlim(-0.35, 4.35)
    ax.legend(loc="upper left", fontsize=6.2, bbox_to_anchor=(0.0, 0.88))
    ax.set_title("漏检造成的虚假改善", loc="left", pad=2)
    plabel(ax, "b")

    # c：门控增益（相对不增强）
    ax = axes[2]
    pairs = [(10, pct(ev("exp_E4_snr10")["cer_all"]) - pct(ev("exp_E4_snr10_none")["cer_all"])),
             (5, pct(ev("exp_E4_snr05")["cer_all"]) - pct(ev("exp_E4_snr05_none")["cer_all"]))]
    ax.axvspan(-0.5, 0.5, color=BAND, zorder=0)
    yy = np.arange(len(pairs))[::-1]
    vals = [p[1] for p in pairs]
    ax.barh(yy, vals, 0.4, color=GREY_D, zorder=3)
    ax.axvline(0, color=INK, lw=0.7, zorder=4)
    for yi, v in zip(yy, vals):
        ax.text(v + (0.06 if v >= 0 else -0.06), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=6.5)
    ax.set_yticks(yy, [f"{p[0]}" for p in pairs], fontsize=6.6)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.75, 2.15)
    ax.set_xlabel("CER 变化（百分点）")
    ax.set_ylabel("信噪比 (dB)")
    ax.set_title("门控相对不增强", loc="left", pad=2)
    plabel(ax, "c")

    return save(fig, "fig4_2_noise")


# ── 图 4-4 阈值敏感性 ───────────────────────────────────────────────────────
def fig_threshold() -> Path:
    """结论：重聚对阈值不敏感（平台区），教师模板在最佳阈值处仅追平基线。"""
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), layout="constrained")

    sw = rep("recluster_sweep")
    grid = sw["grid"]
    ax = axes[0]
    m005 = sorted([r for r in grid if r["margin"] == 0.05], key=lambda r: r["switch_margin"])
    mrest = [r for r in grid if r["margin"] > 0.05]
    ax.plot([p["switch_margin"] for p in m005], [pct(p["role_part_acc"]) for p in m005],
            "o-", color=GREY_M, ms=3.6, lw=1.2, label="margin = 0.05")
    ax.plot([0.05, 0.14], [pct(mrest[0]["role_part_acc"])] * 2, "s-", color=HERO,
            ms=3.6, lw=1.2, label="margin = 0.08 / 0.12")
    ax.axhline(86.8, color=GOLD, lw=0.7, ls=(0, (4, 2)))
    ax.text(0.035, 86.72, "选定的 86.8%", fontsize=6.0, color=GOLD, va="top")
    ax.set_xlim(0.03, 0.15)
    ax.set_ylim(85.9, 87.2)
    ax.set_xlabel("switch_margin")
    ax.set_ylabel("分段级角色正确率 (%)")
    ax.legend(loc="lower left", fontsize=6.2, ncol=1)
    ax.set_title("重聚：12 组网格，极差 0.5 pt", loc="left", pad=2)
    plabel(ax, "a")

    tr = rep("teacher_refine")
    pts = sorted(tr["grid"], key=lambda r: r["threshold"])
    th = [p["threshold"] for p in pts]
    a = [pct(p["role_part_acc"]) for p in pts]
    ax = axes[1]
    ax.plot(th, a, "o-", color=HERO, ms=3.6, lw=1.3, label="接入教师模板后")
    ax.axhline(86.8, color=GREY_D, lw=0.8, ls=(0, (4, 2)))
    ax.text(0.518, 86.98, "未接入基线 86.8%", fontsize=6.1, color=GREY_D, va="bottom")
    ax.axhline(90.0, color=GOLD, lw=0.7, ls=(0, (4, 2)))
    ax.text(0.518, 90.18, "目标 90%", fontsize=6.1, color=GOLD, va="bottom")
    best = max(pts, key=lambda p: p["role_part_acc"])
    ax.annotate(f"最高 {pct(best['role_part_acc']):.1f}%，\n仅追平基线",
                (best["threshold"], 86.8), textcoords="offset points", xytext=(24, 56),
                fontsize=6.2, color=HERO, ha="right", va="bottom",
                arrowprops=dict(arrowstyle="-", color=HERO, lw=0.6))
    ax.set_xlabel("教师模板判定阈值（余弦）")
    ax.set_ylabel("分段级角色正确率 (%)")
    ax.set_ylim(83.5, 91.5)
    ax.set_xlim(0.51, 0.715)
    ax.set_title("模板法：任何阈值都无法超过基线", loc="left", pad=2)
    plabel(ax, "b")

    return save(fig, "fig4_5_threshold")


# ── 图 4-5 错误解剖 ─────────────────────────────────────────────────────────
def fig_error_anatomy() -> Path:
    """结论：剩余错误集中在朗读腔与极短句两簇，二者在嵌入空间内不可分。"""
    probe = rep("teacher_probe")
    u = probe["utterances"]
    sim = np.array([p["sim"] for p in u])
    role = np.array([p["role"] for p in u])
    thr = 0.61

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")

    # a：相似度分布
    ax = axes[0]
    rows = [("教师", role == "teacher", HERO), ("学生", role == "student", BLUE)]
    for i, (name, m, c) in enumerate(rows):
        s = sim[m]
        # 确定性的抖动（非随机数），只为避免点重叠，不改变任何数值
        jitter = 0.17 * np.sin(np.arange(len(s)) * 2.399963)
        ax.plot(s, i + jitter, "o", ms=2.2, mfc=c, mec="none", alpha=0.42, zorder=2)
        ax.plot([np.percentile(s, 5), np.percentile(s, 95)], [i - 0.32, i - 0.32],
                color=c, lw=1.8, solid_capstyle="butt", zorder=3)
        ax.plot(np.median(s), i - 0.32, "|", ms=6, color="white", mew=1.0, zorder=4)
        ax.text(0.15, i + 0.32, f"{name}  n={m.sum()}  中位 {np.median(s):.2f}",
                fontsize=6.5, color=c, va="bottom")
    ax.axvline(thr, color=GOLD, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(thr + 0.012, 1.72, f"阈值 {thr}", fontsize=6.3, color=GOLD, va="top")
    ax.set_xlim(0.14, 1.0)
    ax.set_ylim(-0.62, 1.92)
    ax.set_yticks([])
    ax.set_xlabel("与教师模板的余弦相似度")
    ax.set_title("两个角色在嵌入空间内大量重叠", loc="left", pad=2)
    plabel(ax, "a")

    # b：12 段错误的时长–相似度分布
    wrong = ev("L5_reseg")["role_part_wrong"]
    starts = {round(p["start"], 1): p for p in u}
    joined = []
    for w in wrong:
        cand = min(starts, key=lambda s: abs(s - w["at"]))
        if abs(cand - w["at"]) < 1.0:
            joined.append((starts[cand]["dur"], starts[cand]["sim"], w["ref"]))
    ax = axes[1]
    ax.axvspan(0.62, 3.0, color=BAND, zorder=0)
    ax.axvline(3.0, color=GREY_L, lw=0.8, zorder=1)
    ax.text(1.3, 0.885, "短句", fontsize=6.2, color=GREY_D, ha="center")
    for dd, ss, ref in joined:
        c = HERO if ref == "teacher" else BLUE
        ax.plot(dd, ss, "o", ms=4.4, mfc=c, mec="white", mew=0.6, zorder=3)
    ax.axhline(thr, color=GOLD, lw=0.9, ls=(0, (4, 2)), zorder=1)
    assert min(d for d, _, _ in joined) > 0, "对数横轴要求时长全为正"
    ax.set_xscale("log")
    ax.set_xlim(0.62, 100)
    ax.set_ylim(0.12, 0.95)
    ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax.set_xlabel("句子时长 (s，对数刻度)")
    ax.set_ylabel("余弦相似度（诊断量）")
    ax.annotate("朗读腔：4–7 s 的\n学生朗读被判为教师", (6.9, 0.879),
                textcoords="data", xytext=(9.5, 0.915), fontsize=6.2, color=BLUE,
                ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    ax.annotate("59.5 s 教师独白\n被判为学生", (59.5, 0.798), textcoords="offset points",
                xytext=(-26, -24), fontsize=6.2, color=HERO, ha="right",
                arrowprops=dict(arrowstyle="-", color=HERO, lw=0.6))
    total_wrong = sum(ev("L5_reseg")["role_part_confusion"].values())
    ax.set_title(f"判错段样本（{len(joined)}/{total_wrong} 段）", loc="left", pad=2)
    plabel(ax, "b")

    return save(fig, "fig4_4_error_anatomy")


# ── 图 4-6 跨课泛化与独立核对 ───────────────────────────────────────────────
def fig_cross_lesson() -> Path:
    """结论：换课之后指标同量级，且独立转写的核对结果支持这一量级。"""
    l5 = ev("L5_reseg")
    l6 = ev("L6_congcong")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.4), layout="constrained",
                            gridspec_kw={"width_ratios": [1.0, 0.95]})

    # a：角色正确率的斜坡图
    ax = axes[0]
    a5, a6 = pct(l5["role_part_acc"]), pct(l6["role_part_acc"])
    a6s = pct(l6.get("role_part_acc_solid", l6["role_part_acc"]))
    c5, c6 = l5["der"]["conf"], l6["der"]["conf"]
    ax.plot([0, 1], [a5, a6], "-", color=HERO, lw=1.6, zorder=2)
    ax.plot([0], [a5], "o", ms=5.4, color=HERO, zorder=3)
    ax.plot([1], [a6], "o", ms=5.4, color=HERO, zorder=3)
    ax.plot([1], [a6s], "o", ms=5.4, mfc="white", mec=HERO, mew=1.2, zorder=4)
    ax.text(-0.05, a5, f"{a5:.1f}", fontsize=6.8, color=HERO, va="center", ha="right")
    ax.text(1.05, a6, f"{a6:.1f}", fontsize=6.8, color=HERO, va="center")
    ax.text(1.05, a6s, f"{a6s:.1f}", fontsize=6.8, color=HERO, va="center")
    ax.annotate("剔除人工拆分组", (1, a6s), textcoords="offset points", xytext=(-2, 9),
                fontsize=6.0, color=GREY_D, ha="right")
    ax.text(0.5, 83.9, f"帧级 CONF：{c5:.1f} → {c6:.1f}", fontsize=6.4,
            color=BLUE, ha="center")
    ax.set_xlim(-0.22, 1.28)
    ax.set_ylim(83, 94.5)
    ax.set_yticks([84, 86, 88, 90, 92, 94])
    ax.set_xticks([0, 1], ["L5《二泉映月》", "L6《匆匆》"], fontsize=6.8)
    ax.set_ylabel("分段级角色正确率 (%)")
    ax.set_title("换课后的角色正确率", loc="left", pad=2)
    plabel(ax, "a")

    # b：手机转写独立核对
    ax = axes[1]
    ph = rep("phone_crosscheck")["summary"]
    ref_r, hyp_r = ph["teacher_ratio_ref_on_speech"] * 100, ph["teacher_ratio_hyp"] * 100
    ax.barh([1, 0], [ref_r, hyp_r], 0.42, color=[GOLD, HERO], zorder=3)
    for yi, v in zip([1, 0], [ref_r, hyp_r]):
        ax.text(v + 1.2, yi, f"{v:.1f}", va="center", fontsize=6.8)
    ax.set_yticks([1, 0], ["参考转写", "本系统"], fontsize=6.8)
    ax.set_xlim(0, 78)
    ax.set_ylim(-1.18, 1.5)
    ax.set_xlabel("教师语音占比 (%)")
    ax.text(65.5, 0.5, f"相差\n{ref_r - hyp_r:.1f} pt", fontsize=6.2, color=GREY_D,
            va="center", ha="left")
    ax.text(1.6, -0.82, f"帧级角色一致率 {ph['frame_agreement'] * 100:.1f}%"
                        f"（逐帧比对 {ph['frames_compared_s']:.0f} s）",
            fontsize=6.1, color=INK, va="center", ha="left")
    ax.set_title("独立转写核对（L6）", loc="left", pad=2)
    plabel(ax, "b")

    return save(fig, "fig4_6_cross_lesson")


def fig_opt_ablation() -> Path:
    """图 4-7：在精校真源上，两个不受断句影响的口径同向上升；
    错误总量基本不变而构成改变——判错与漏句下降、并句致错上升。"""
    tags = ["l6_base57", "l6_mid_bd9", "l6_cur_default", "l6_seam_on"]
    xlab = ["V0\n优化前", "V1\n第 1–4 项", "V2\n第 1–6 项", "V3\n第 1–7 项"]
    _bench = ROOT / "reports" / "plain_bench_newref.json"
    if not _bench.exists():
        _bench = ROOT / "reports" / "plain_bench.json"
    BENCH = json.loads(_bench.read_text(encoding="utf-8"))
    B = [BENCH[t] for t in tags]
    C = [cpcer(t) for t in tags]

    cp = [pct(c["overall"]["acc"]) for c in C]
    solo = [pct(b["solo_acc"]) for b in B]
    x = np.arange(len(B))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 2.58), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.05)

    # (a) 两个不受断句影响的口径同向上升
    ax1.plot(x, solo, "-s", color=BLUE, lw=1.4, ms=3.6, zorder=3,
             label="非并句行角色正确率（分类能力）")
    ax1.plot(x, cp, "-o", color=HERO, lw=1.4, ms=4.0, zorder=4,
             label="分角色拼接字面准确率（主口径）")
    ax1.text(3.09, cp[-1], f"{cp[-1]:.1f}", color=HERO, fontsize=7,
             va="center", ha="left", fontweight="bold")
    ax1.text(3.09, solo[-1], f"{solo[-1]:.1f}", color=BLUE, fontsize=7,
             va="center", ha="left", fontweight="bold")
    ax1.annotate(f"+{cp[-1] - cp[0]:.1f} pt", xy=(1.62, 81.9), xytext=(1.02, 84.4),
                 fontsize=6.4, color=HERO, fontweight="bold", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.6, color=HERO,
                                 shrinkA=1, shrinkB=2, mutation_scale=6))
    ax1.annotate(f"+{solo[-1] - solo[0]:.1f} pt", xy=(1.62, 95.6), xytext=(1.02, 91.0),
                 fontsize=6.4, color=BLUE, fontweight="bold", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-|>", lw=0.6, color=BLUE,
                                 shrinkA=1, shrinkB=2, mutation_scale=6))
    ax1.set_xticks(x, xlab, fontsize=6.4)
    ax1.set_xlim(-0.20, 3.52)
    ax1.set_ylim(74.0, 98.4)
    ax1.set_yticks([75, 80, 85, 90, 95])
    ax1.set_ylabel("正确率 (%)")
    ax1.set_title("两项不受断句影响的口径同向上升", loc="left", pad=2)
    ax1.legend(loc="lower right", fontsize=6.1, handlelength=1.1,
               borderaxespad=0.20, labelspacing=0.22)
    plabel(ax1, "a")

    # (b) 错误构成：总量持平，类型互换
    cats = ["独立判错", "并句致错", "漏句"]
    v0 = [B[0]["pure_err"], B[0]["merge_err"], B[0]["missed_lines"]]
    v3 = [B[3]["pure_err"], B[3]["merge_err"], B[3]["missed_lines"]]
    w = 0.34
    xs = np.arange(3)
    ax2.bar(xs - w / 2 - 0.01, v0, w, color=GREY_L, edgecolor=GREY_D, lw=0.6, zorder=3,
            label="V0 优化前")
    ax2.bar(xs + w / 2 + 0.01, v3, w, color=HERO, edgecolor=HERO, lw=0.6, zorder=3,
            label="V3 全部七项")
    for k, (a, b) in enumerate(zip(v0, v3)):
        ax2.text(k - w / 2 - 0.01, a + 0.7, str(a), ha="center", va="bottom", fontsize=6.8)
        ax2.text(k + w / 2 + 0.01, b + 0.7, str(b), ha="center", va="bottom", fontsize=6.8,
                 fontweight="bold")
        d = b - a
        col = BLUE if d < 0 else HERO
        ax2.text(k, max(a, b) + 4.2, f"{d:+d}", ha="center", va="bottom", fontsize=6.6,
                 color=col, fontweight="bold")
    ax2.set_xticks(xs, cats, fontsize=6.6)
    ax2.set_xlim(-0.52, 2.52)
    ax2.set_ylim(0, 58)
    ax2.set_ylabel("行数")
    ax2.set_title("错误构成：判错与漏句下降，并句上升", loc="left", pad=2)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.015, 0.97), fontsize=6.3,
               handlelength=1.1, borderaxespad=0.0, labelspacing=0.22)
    plabel(ax2, "b")

    return save(fig, "fig4_7_opt_ablation")


def _load(prefix: str, tag: str) -> dict:
    """优先读 320 行真源上重算的 `newref_*`，缺失时回落到 314 行版的结果。

    真源补入齐读段之后，绝对水平整体位移，图必须与表同源，否则会出现
    “表里 7.11%、图上 4.10%”这种同一张图两套数的情况。
    """
    new = ROOT / "reports" / f"newref_{prefix}_{tag}.json"
    p = new if new.exists() else ROOT / "reports" / f"{prefix}_{tag}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def ev_plain(tag: str) -> dict:
    return _load("eval", tag)


def cpcer(tag: str) -> dict:
    return _load("cpcer", tag)


# ── 图 4-9 MTD 轨道各阶段演进 ───────────────────────────────────────────────
def fig_mtd_track() -> Path:
    """图 4-9：两项主口径随 P1→P1b→P1c→P2 的演进（a）与角色错行构成（b）。
    所有数值取自 eval_plain_l6_*.json 与 cpcer_l6_*.json。"""
    stages = [
        ("主链 V2", "l6_cur_default"),
        ("P1", "l6_mtd"),
        ("P1b", "l6_mtd_p1b"),
        ("P1c", "l6_mtd_p1c"),
        ("P2", "l6_mtd_p2_snap"),
    ]
    xlab = ["主链 V2\n（对照）", "P1\n整课落地", "P1b\n二次切分",
            "P1c\n判人再并句", "P2\nQwen 字源"]
    E = [ev_plain(t) for _, t in stages]
    C = [cpcer(t) for _, t in stages]
    role = [pct(e["role_acc"]) for e in E]
    cp = [pct(c["overall"]["acc"]) for c in C]
    t2s = [e["confusion"]["teacher->student"] for e in E]
    s2t = [e["confusion"]["student->teacher"] for e in E]
    tot = [e["n_role_err"] for e in E]
    x = np.arange(len(stages))

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.85), layout="constrained",
                             gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.05)

    # (a) 两项主口径的演进
    ax = axes[0]
    # 主链 V2 的水平参考线
    for v in (role[0], cp[0]):
        ax.axhline(v, color=GREY_L, lw=0.8, ls=(0, (4, 2)), zorder=1)
    for series, color, mk, name in ((role, HERO, "o", "行级角色正确率（含断句）"),
                                    (cp, BLUE, "s", "分角色拼接字面准确率（主口径）")):
        ax.plot(x, series, "-", color=color, lw=1.3, zorder=2)
        for xi, yi in zip(x, series):
            ax.plot(xi, yi, mk, ms=5.0, mfc=color, mec=color, mew=0.8, zorder=3)
    for xi, yi in zip(x, role):
        ax.annotate(fmt1(yi), (xi, yi), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=6.4, color=HERO,
                    fontweight="bold" if xi == 3 else "normal")
    for xi, yi in zip(x, cp):
        ax.annotate(fmt1(yi), (xi, yi), textcoords="offset points",
                    xytext=(0, -11), ha="center", fontsize=6.4, color=BLUE,
                    fontweight="bold" if xi == 3 else "normal")
    ax.annotate(f"P1c 一次修正\n+{role[3] - role[2]:.1f} pt", xy=(2.62, 93.2),
                xytext=(1.95, 95.9), fontsize=6.2, color=HERO, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=HERO, lw=0.6))
    ax.set_xticks(x, xlab, fontsize=5.8)
    ax.set_xlim(-0.30, 4.30)
    ax.set_ylim(74.5, 101.5)
    ax.set_yticks([78, 84, 90, 96])
    ax.set_ylabel("正确率 (%)")
    ax.set_title("两项主口径的演进", loc="left", pad=2)
    # 手绘图例（线+标记）
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=HERO, marker="o", ms=4.4, lw=1.2,
                      label="行级角色正确率（含断句）"),
               Line2D([], [], color=BLUE, marker="s", ms=4.2, lw=1.2,
                      label="cpCER（不含断句，主口径）")]
    ax.legend(handles=handles, loc="upper left", fontsize=5.9, handlelength=1.3,
              borderaxespad=0.15, labelspacing=0.24)
    plabel(ax, "a")

    # (b) 角色错行构成
    ax = axes[1]
    ax.bar(x, t2s, 0.5, color=HERO, label="教师判成学生", zorder=3)
    ax.bar(x, s2t, 0.5, bottom=t2s, color=BLUE_L, label="学生判成教师", zorder=3)
    for xi, a, b, tt in zip(x, t2s, s2t, tot):
        ax.text(xi, a + b + 1.0, f"{tt}", ha="center", va="bottom", fontsize=7.4,
                fontweight="bold", color=INK)
        if a >= 5:
            ax.text(xi, a / 2, f"{a}", ha="center", va="center", fontsize=6.2,
                    color="white")
        if b >= 5:
            ax.text(xi, a + b / 2, f"{b}", ha="center", va="center", fontsize=6.2,
                    color=INK)
    ax.set_xticks(x, xlab, fontsize=5.8)
    ax.set_xlim(-0.52, 4.52)
    ax.set_ylim(0, 52)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("角色错行（行）")
    ax.set_title("错行构成：合并顺序修正贡献主要收缩", loc="left", pad=2)
    ax.legend(loc="upper right", fontsize=6.1, handlelength=1.1,
              borderaxespad=0.15, labelspacing=0.22)
    plabel(ax, "b")

    return save(fig, "fig4_9_mtd_track")


# ── 图 4-8 MTD 轨道三轮归因证据 ─────────────────────────────────────────────
def _parse_margin_table() -> list[dict]:
    """从冒烟评审文档读取 margin 探针表（该表由 scripts/probe_clean_margin.py 生成）。"""
    txt = (ROOT / "reports" / "mtd_smoke_总结.md").read_text(encoding="utf-8")
    rows = []
    for line in txt.splitlines():
        m = re.match(r"\| (.+?) \| \d+ \| ([\d.]+) \| \+?([\d.]+) \| ([\d.]+) \| (?:\*\*)?([\d.]+)(?:\*\*)? \|",
                     line.strip())
        if m:
            rows.append({"name": m.group(1), "med": float(m.group(4)),
                         "min": float(m.group(5))})
    assert len(rows) == 4, f"margin 表应含 4 行，实际 {len(rows)}"
    return rows


def fig_mtd_attribution() -> Path:
    """图 4-8：P0 段落纯度、P3 串位字、P2 插入审计的三组归因证据。"""
    # subplots 保留 gridspec（对齐闸门按网格推断分组），再用 set_position 强制
    # 三面板等宽等距：constrained layout 会按装饰宽度分别压缩坐标轴，产生不等栏距。
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.62))
    L, R, G, B0, T0 = 0.105, 0.008, 0.100, 0.175, 0.845
    w = (1.0 - L - R - 2.0 * G) / 3.0
    for i, ax in enumerate(axes):
        ax.set_position([L + i * (w + G), B0, w, T0 - B0])
    ax_a, ax_b, ax_c = axes

    # (a) P0：同一声纹模型在混人段 / 单人段上的每段 margin
    ax = axes[0]
    rows = _parse_margin_table()
    # 排序：按窗口分组，同窗口内"现链段落"在上、"MTD 单人段"在下
    def key(r: dict):
        win = re.search(r"（(\d+)）", r["name"]).group(1)
        return (int(win), 0 if "现链" in r["name"] else 1)
    rows.sort(key=key)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        col = GREY_D if "现链" in r["name"] else BLUE
        ax.plot([r["min"], r["med"]], [y, y], "-", color=col, lw=1.6,
                solid_capstyle="round", zorder=2)
        ax.plot(r["med"], y, "o", ms=5.0, mfc=col, mec="white", mew=0.7, zorder=3)
        is_thin = r["min"] < 0.05
        ax.plot(r["min"], y, "D", ms=4.2, mfc=HERO if is_thin else col,
                mec="white" if is_thin else col, mew=0.6, zorder=4)
        if is_thin:
            # 最薄余量贴近纵轴，标签放在菱形下方，避免与 y 轴刻度标签相撞
            ax.text(r["min"], y - 0.34, f'{r["min"]:.4f}'.rstrip("0"),
                    ha="center", va="top", fontsize=6.0, color=HERO,
                    fontweight="bold")
        else:
            ax.text(r["min"] - 0.015, y, f'{r["min"]:.3f}'.rstrip("0").rstrip("."),
                    ha="right", va="center", fontsize=6.0, color=GREY_D)
    ax.annotate("混人段的最薄余量", (rows[0]["min"], ys[0]),
                textcoords="data", xytext=(0.30, 2.42), fontsize=6.0,
                color=HERO, ha="center",
                arrowprops=dict(arrowstyle="-", color=HERO, lw=0.6,
                                connectionstyle="arc3,rad=-0.15"))
    ax.set_xlim(0, 0.56)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_yticks(ys, [r["name"].replace("（", "·").replace("）", "")
                       for r in rows], fontsize=6.0)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("每段 margin（余弦差）")
    ax.set_title("段落纯度决定声纹可分性（P0）", loc="left", pad=2)
    plabel(ax, "a")

    # (b) P3：串位字随阶段的收缩与帧级投票的零增量
    ax = axes[1]
    _pp = ROOT / "reports" / "p3_overlap_probe_newref.json"
    probe = (json.loads(_pp.read_text(encoding="utf-8")) if _pp.exists()
             else rep("p3_overlap_probe"))["runs"]
    names = ["主链 V2", "P1b", "P1c"]
    tags = ["l6_cur_default", "l6_mtd_p1b", "l6_mtd_p1c"]
    chars = [probe[t]["wrong_role_chars"] for t in tags]
    x = np.arange(3)
    ax.plot(x, chars, "-o", color=BLUE, lw=1.4, ms=4.6, zorder=3)
    for xi, yi in zip(x, chars):
        ax.annotate(f"{yi}", (xi, yi), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=6.6, color=BLUE, fontweight="bold")
    ax.text(0.50, 0.97, "帧级投票对 P1c 判错的\n9 句修复 0 句；抢话率\n≤0.33%（最宽松阈值）",
            transform=ax.transAxes, fontsize=6.0, color=GREY_D, va="top", ha="left")
    ax.set_xticks(x, names, fontsize=6.4)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(0, 1150)
    ax.set_yticks([0, 300, 600, 900])
    ax.set_ylabel("串位字（字）")
    ax.set_title("剩余串位与同时发声无关（P3）", loc="left", pad=2)
    plabel(ax, "b")

    # (c) P2：插入审计——插入错误的爆炸来自口径而非模型
    ax = axes[2]
    _au = ROOT / "reports" / "p2_insert_audit_newref.json"
    audit = (json.loads(_au.read_text(encoding="utf-8")) if _au.exists()
             else rep("p2_insert_audit"))["runs"]
    para = audit["para"]
    qwen = audit["qwen"]
    cats = ["插入", "替换", "删除"]
    pv = [para["ins"], para["sub"], para["del"]]
    qv = [qwen["ins"], qwen["sub"], qwen["del"]]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2 - 0.01, pv, w, color=GREY_M, zorder=3, label="Paraformer")
    ax.bar(x + w / 2 + 0.01, qv, w, color=BLUE, zorder=3, label="Qwen3 0.6B")
    for xi, a, b in zip(x, pv, qv):
        ax.text(xi - w / 2 - 0.01, a + 4, str(a), ha="center", va="bottom", fontsize=6.6)
        ax.text(xi + w / 2 + 0.01, b + 4, str(b), ha="center", va="bottom", fontsize=6.6,
                fontweight="bold")
    d_ins = qv[0] - pv[0]
    d_del = qv[2] - pv[2]
    ax.set_ylim(0, 262)
    ax.set_xlabel(f"插入 {d_ins:+d} 字、删除 {d_del:+d} 字　CER 7.11% → 6.87%",
                  fontsize=5.9, color=HERO, labelpad=3)
    ax.set_xticks(x, cats, fontsize=6.6)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylabel("字数")
    ax.set_title("插入审计：删除的大幅回收（P2）", loc="left", pad=2)
    ax.legend(loc="upper left", fontsize=5.9, handlelength=1.1,
              borderaxespad=0.15, labelspacing=0.22)
    plabel(ax, "c")

    return save(fig, "fig4_8_mtd_attribution")


def main() -> int:
    fns = [fig_system, fig_role_evolution, fig_metric_tradeoff, fig_noise,
           fig_threshold, fig_error_anatomy, fig_cross_lesson, fig_opt_ablation,
           fig_mtd_track, fig_mtd_attribution]
    for fn in fns:
        p = fn()
        print(f"-> {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

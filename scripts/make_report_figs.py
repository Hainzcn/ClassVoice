"""生成报告用图（全部从 reports/eval_*.json 读，不手抄数字）。

    python scripts/make_report_figs.py

产物：reports/figs/*.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figs"
FIG.mkdir(parents=True, exist_ok=True)

# Windows 自带中文字体；找不到就退回 DejaVu（图里中文会变方框，会打印告警）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160

C_RED = "#c0392b"      # 涨/主色（中文习惯：重要、正面用红）
C_BLUE = "#2c6fbb"
C_GREY = "#8a8a8a"


def load(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def fig_role_progress() -> Path:
    runs = [
        ("仅聚类", "eval_L5_recl_off.json"),
        ("+句级重聚", "eval_L5_recl_on2.json"),
        ("+跨角色句拆分", "eval_L5_reseg.json"),
    ]
    acc = [load(f)["role_part_acc"] * 100 for _, f in runs]
    # der.conf 本身就是百分数（5.905 表示 5.905%），不要再乘 100
    conf = [load(f)["der"]["conf"] for _, f in runs]
    turns = [(load(f).get("turns") or {}).get("system", 0) for _, f in runs]
    labels = [n for n, _ in runs]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), layout="constrained")
    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x - 0.2, acc, 0.38, color=C_RED, label="角色正确率")
    ax.bar(x + 0.2, conf, 0.38, color=C_BLUE, label="CONF")
    ax.set_xticks(x, labels)
    ax.axhline(90, ls="--", lw=1, color=C_GREY)
    ax.text(2.45, 90.6, "目标 90%", fontsize=8, color=C_GREY, ha="right")
    for i, (a, c) in enumerate(zip(acc, conf)):
        ax.text(i - 0.2, a + 0.6, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, c + 0.6, f"{c:.1f}", ha="center", fontsize=8)
    ax.set_ylim(0, 128)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("(a) 角色正确率(%) 与帧级错误率 CONF(%)", fontsize=9)
    ax.legend(fontsize=8, loc="upper center", ncol=2, framealpha=0.9)

    ax = axes[1]
    ax.plot(x, turns, "o-", color=C_RED, lw=1.8, ms=6)
    ax.axhline(88, ls="--", lw=1, color=C_GREY)
    ax.text(0.05, 88.6, "人工标注 88 次", fontsize=8, color=C_GREY)
    for i, t in enumerate(turns):
        ax.annotate(str(t), (i, t), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(55, 95)
    ax.set_ylabel("话轮切换次数")
    ax.set_title("(b) 话轮切换（参考 88）", fontsize=9)

    path = FIG / "fig_role_progress.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_noise_curve() -> Path:
    snrs = [None, 15, 10, 5, 0]
    files = ["eval_L5_reseg.json", "eval_exp_E4_snr15.json", "eval_exp_E4_snr10.json",
             "eval_exp_E4_snr05.json", "eval_exp_E4_snr00.json"]
    cer, acc, miss = [], [], []
    for f in files:
        d = load(f)
        cer.append(d["cer_all"] * 100)
        acc.append(d["role_part_acc"] * 100)
        miss.append(float((d.get("der") or {}).get("miss", 0.0)))
    labels = ["无噪", "15", "10", "5", "0"]

    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
    x = np.arange(len(labels))
    ax.plot(x, cer, "o-", color=C_BLUE, lw=1.8, label="CER (%)")
    ax.plot(x, acc, "s-", color=C_RED, lw=1.8, label="分段级角色正确率 (%)")
    ax.plot(x, miss, "^--", color=C_GREY, lw=1.2, label="MISS (%)（口径受限）")
    for i, v in enumerate(cer):
        ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7.5, color=C_BLUE)
    ax.set_xticks(x, labels)
    ax.set_xlabel("输入信噪比 SNR (dB)")
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 118)
    ax.set_title("噪声鲁棒性：CER 随 SNR 单调恶化，角色指标相对稳健", fontsize=9.5)
    ax.legend(fontsize=8, loc="upper left", ncol=1, framealpha=0.92)
    ax.grid(alpha=0.25)

    path = FIG / "fig_noise_curve.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_metric_trap() -> Path:
    """E1 + E3：CER 与 CONF 反向，说明为什么不能只看 DER。"""
    names = ["自适应\n(默认)", "固定 30 s", "固定 60 s", "不增强", "全程增强"]
    files = ["eval_L5_reseg.json", "eval_exp_E1_fix30.json", "eval_exp_E1_fix60.json",
             "eval_exp_E3_none.json", "eval_exp_E3_full.json"]
    cer, conf = [], []
    for f in files:
        d = load(f)
        cer.append(d["cer_all"] * 100)
        conf.append(d["der"]["conf"])

    fig, ax = plt.subplots(figsize=(7.4, 3.5), layout="constrained")
    x = np.arange(len(names))
    ax.bar(x - 0.2, cer, 0.38, color=C_BLUE, label="CER (%)")
    ax.bar(x + 0.2, conf, 0.38, color=C_RED, label="帧级角色错误率 CONF (%)")
    for i, (c, k) in enumerate(zip(cer, conf)):
        ax.text(i - 0.2, c + 0.3, f"{c:.1f}", ha="center", fontsize=7.5)
        ax.text(i + 0.2, k + 0.3, f"{k:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, names, fontsize=8)
    ax.axvline(2.5, color=C_GREY, lw=0.8, ls=":")
    ax.text(1.0, 17.5, "分块策略 (E1)", ha="center", fontsize=8, color=C_GREY)
    ax.text(3.5, 17.5, "增强门控 (E3)", ha="center", fontsize=8, color=C_GREY)
    ax.set_ylim(0, 20)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("指标陷阱：CER 与 CONF 在多数配置下反向", fontsize=9.5)
    ax.legend(fontsize=8)

    path = FIG / "fig_metric_trap.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> int:
    for fn in (fig_role_progress, fig_noise_curve, fig_metric_trap):
        try:
            print(f"-> {fn().relative_to(ROOT)}")
        except Exception as exc:  # pragma: no cover
            print(f"!! {fn.__name__} 失败: {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

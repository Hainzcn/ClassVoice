"""matplotlib 统一风格：中文字体、浅色主题、无上右边框。

Windows / Linux / macOS 的可用中文字体不同，这里按候选列表逐个探测，
避免图表出现"豆腐块"方框。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, rcParams  # noqa: E402

CANDIDATES = [
    "Microsoft YaHei",      # Windows
    "SimHei",               # Windows
    "Noto Sans CJK SC",     # Linux
    "Source Han Sans SC",
    "PingFang SC",          # macOS
    "Heiti SC",
    "SimSun",
]

# 浅色主题下的配色：教师暖色、学生冷色
PALETTE = ["#C0392B", "#2471A3", "#1E8449", "#B7950B", "#7D3C98", "#117A65"]

_CONFIGURED = False


def setup(font_size: float = 9.5) -> str | None:
    """配置全局 rcParams，返回实际选中的中文字体名。"""
    global _CONFIGURED
    chosen: str | None = None
    try:
        available = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:  # pragma: no cover
        available = set()
    for name in CANDIDATES:
        if name in available:
            chosen = name
            break

    rcParams["font.sans-serif"] = ([chosen] if chosen else []) + ["DejaVu Sans"]
    rcParams["font.family"] = "sans-serif"
    rcParams["axes.unicode_minus"] = False
    rcParams["font.size"] = font_size
    rcParams["axes.titlesize"] = font_size + 1.5
    rcParams["axes.labelsize"] = font_size
    rcParams["xtick.labelsize"] = font_size - 0.5
    rcParams["ytick.labelsize"] = font_size - 0.5
    rcParams["legend.fontsize"] = font_size - 0.5
    rcParams["figure.facecolor"] = "white"
    rcParams["axes.facecolor"] = "white"
    rcParams["savefig.facecolor"] = "white"
    rcParams["axes.edgecolor"] = "#B7B7B7"
    rcParams["axes.grid"] = False
    _CONFIGURED = True
    return chosen


if __name__ == "__main__":
    print("选中字体:", setup())

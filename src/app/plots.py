"""可视化：时间轴、语速曲线、时长占比、噪声鲁棒性曲线。

图表统一由本模块生成，供 Gradio 页面与报告制图共用，
避免"手工抄录数值再画图"造成的结果不一致（PLAN 5.3）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..metrics.teaching import Utterance
from ..speaker.rttm import Turn
from . import mpl_style

mpl_style.setup()
PALETTE = mpl_style.PALETTE


def _speaker_colors(speakers: list[str]) -> dict[str, str]:
    return {spk: PALETTE[i % len(PALETTE)] for i, spk in enumerate(speakers)}


def plot_timeline(turns: list[Turn], total_s: float, title: str = "说话人时间轴"):
    """说话人时间轴：每条横轴为时间，行对应说话人。"""
    speakers = sorted({t.speaker for t in turns})
    colors = _speaker_colors(speakers)
    fig, ax = plt.subplots(figsize=(11, 0.9 * max(1.6, len(speakers)) + 0.9), dpi=120)

    for row, spk in enumerate(speakers):
        for turn in turns:
            if turn.speaker != spk:
                continue
            ax.barh(row, turn.duration, left=turn.start, height=0.55,
                    color=colors[spk], edgecolor="none", alpha=0.9)

    ax.set_yticks(range(len(speakers)))
    ax.set_yticklabels(speakers)
    ax.set_xlim(0, max(1.0, total_s))
    ax.set_xlabel("时间（秒）")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_speaking_rate(series: list[dict], title: str = "语速曲线（教师）"):
    """语速曲线：按时间 bin 的每分钟字数。"""
    fig, ax = plt.subplots(figsize=(11, 2.8), dpi=120)
    if series:
        xs = [(b["bin_start"] + b["bin_end"]) / 2 for b in series]
        ys = [b["cpm"] for b in series]
        ax.plot(xs, ys, marker="o", color="#C0392B", linewidth=1.8, markersize=4)
        ax.fill_between(xs, ys, color="#C0392B", alpha=0.12)
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("字/分钟")
    ax.set_title(title)
    ax.grid(linestyle=":", alpha=0.45)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_talk_ratio(per_speaker: dict, title: str = "发言时长占比"):
    """时长占比横向条形图。"""
    speakers = list(per_speaker)
    ratios = [per_speaker[s]["ratio_of_speech"] * 100 for s in speakers]
    colors = _speaker_colors(speakers)
    fig, ax = plt.subplots(figsize=(7, 0.55 * max(2, len(speakers)) + 0.9), dpi=120)
    bars = ax.barh(speakers, ratios, color=[colors[s] for s in speakers], height=0.55)
    for bar, value in zip(bars, ratios):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(10, max(ratios) * 1.18))
    ax.set_xlabel("占语音总时长比例（%）")
    ax.set_title(title)
    ax.invert_yaxis()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_noise_curve(points: list[dict], metric: str = "cer", title: str | None = None):
    """噪声鲁棒性曲线：横轴 SNR，纵轴指定指标。"""
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=120)
    snrs = [p["snr_db"] for p in points if p.get(metric) is not None]
    values = [p[metric] for p in points if p.get(metric) is not None]
    if snrs:
        ax.plot(snrs, values, marker="s", color="#2471A3", linewidth=1.8)
    ax.set_xlabel("信噪比（dB）")
    ax.set_ylabel(metric.upper() if metric in ("cer", "cpcer", "der") else metric)
    ax.set_title(title or f"{metric.upper()} 随信噪比变化")
    ax.grid(linestyle=":", alpha=0.45)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_confusion_like(matrix: dict, title: str = "参考说话人 → 假设说话人 时间占比"):
    """参考-假设说话人对应关系热力图（说话人日志的直观诊断）。"""
    rows = list(matrix)
    if not rows:
        return None
    cols = sorted({c for r in rows for c in matrix[r]["hyp_speakers"]})
    data = np.zeros((len(rows), len(cols)))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            data[i, j] = matrix[r]["hyp_speakers"].get(c, 0.0) * 100

    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.4, 0.7 * len(rows) + 1.8), dpi=120)
    im = ax.imshow(data, cmap="Reds", vmin=0, vmax=max(1.0, data.max()))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("假设说话人")
    ax.set_ylabel("参考说话人")
    ax.set_title(title)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if data[i, j] > 0:
                ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if data[i, j] > data.max() * 0.6 else "#333333")
    fig.colorbar(im, ax=ax, shrink=0.8, label="%")
    fig.tight_layout()
    return fig


def save_figure(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_utterance_density(utterances: list[Utterance], total_s: float, bin_s: float = 30.0):
    """每 bin 的话轮数与提问数，用于观察互动密度变化。"""
    n_bins = max(1, int(np.ceil(total_s / bin_s)))
    turns = np.zeros(n_bins)
    questions = np.zeros(n_bins)
    for u in utterances:
        idx = min(n_bins - 1, int(u.start // bin_s))
        turns[idx] += 1
        if u.is_question:
            questions[idx] += 1

    fig, ax = plt.subplots(figsize=(11, 2.6), dpi=120)
    xs = np.arange(n_bins) * bin_s + bin_s / 2
    ax.bar(xs, turns, width=bin_s * 0.7, color="#2471A3", alpha=0.75, label="话轮数")
    ax.plot(xs, questions, marker="o", color="#C0392B", label="提问数")
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("次数")
    ax.set_title("互动密度")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig

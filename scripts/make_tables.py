"""从 exp/*/summary.json 生成报告用表格与图表。

原则（PLAN 5.3）：所有报告数字都由脚本从 metrics 文件生成，禁止手工抄录。
输出：
    reports/assets/table_E*.md / .csv    可直接粘入报告
    reports/assets/fig_E*.png            对应图表
    reports/assets/ALL_RESULTS.md        汇总索引
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import mpl_style  # noqa: E402
from src.utils import read_json  # noqa: E402

mpl_style.setup()

TITLES = {
    "E1": "分块策略对比（改进点 A）",
    "E2": "聚类方式对比（改进点 B）",
    "E3": "增强门控对比（改进点 C）",
    "E4": "噪声鲁棒性",
    "E5": "识别模型对比",
    "E6": "端到端效率",
}
LABELS = {
    "cpcer": "cpCER (%)",
    "cer": "CER (%)",
    "der": "DER (%)",
    "miss": "MISS (%)",
    "fa": "FA (%)",
    "conf": "CONF (%)",
    "boundary_f1": "边界 F1",
    "boundary_inside_ratio": "边界落在语音内比例",
    "rtf": "RTF",
    "mean_chunk_s": "平均块长 (s)",
    "mean_snr_db": "平均 SNR (dB)",
    "n_speakers_hyp": "估计说话人数",
    "gpu_peak_mb": "显存峰值 (MB)",
    "enhance_ratio": "增强触发比例",
    "rollback_ratio": "回退比例",
}


def _get(summary: dict, variant: str, metric: str) -> float | None:
    entry = summary.get(variant, {}).get(metric)
    if isinstance(entry, dict):
        return entry.get("mean")
    return None


def _std(summary: dict, variant: str, metric: str) -> float:
    entry = summary.get(variant, {}).get(metric)
    return float(entry.get("std", 0.0)) if isinstance(entry, dict) else 0.0


def write_markdown(exp_id: str, payload: dict, out_dir: Path) -> Path:
    summary = payload["summary"]
    metrics = [m for m in payload["metrics"] if any(_get(summary, v, m) is not None for v in summary)]
    header = "| 变体 | " + " | ".join(LABELS.get(m, m) for m in metrics) + " |"
    sep = "| --- | " + " | ".join("---" for _ in metrics) + " |"
    lines = [f"**表 {exp_id}　{TITLES.get(exp_id, exp_id)}**", "", header, sep]
    for variant in summary:
        cells = []
        for metric in metrics:
            value = _get(summary, variant, metric)
            if value is None:
                cells.append("—")
            elif metric in ("rtf",):
                cells.append(f"{value:.3f}")
            else:
                cells.append(f"{value:.2f} ± {_std(summary, variant, metric):.2f}")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"数据：{payload.get('data_dir')}，{payload.get('n_audio')} 段音频。"
                 "数值为均值 ± 标准差。")
    if payload.get("simulated"):
        lines.append("\n> 注：包含 mock 后端运行，仅供参考，不得作为实验结果。")
    path = out_dir / f"table_{exp_id}.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    csv_path = out_dir / f"table_{exp_id}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant"] + metrics)
        for variant in summary:
            writer.writerow([variant] + [
                "" if _get(summary, variant, m) is None else round(_get(summary, variant, m), 4)
                for m in metrics
            ])
    return path


def write_snr_markdown(exp_id: str, payload: dict, out_dir: Path) -> Path:
    """E4 专用：变体 × 信噪比 的透视表（每种 SNR 一行结果更便于写进报告）。"""
    rows = payload.get("rows", {})
    metrics = [m for m in ("cpcer", "der", "mean_snr_db") if any(
        r.get(m) is not None for rs in rows.values() for r in rs)]
    snrs = sorted({r["snr_nominal"] for rs in rows.values() for r in rs if r.get("snr_nominal") is not None})
    lines = [f"**表 {exp_id}　{TITLES.get(exp_id, exp_id)}（按信噪比展开）**", "",
             "| 变体 | 信噪比 (dB) | " + " | ".join(LABELS.get(m, m) for m in metrics) + " |",
             "| --- | --- | " + " | ".join("---" for _ in metrics) + " |"]
    for variant, rs in rows.items():
        for snr in snrs:
            subset = [r for r in rs if r.get("snr_nominal") == snr]
            if not subset:
                continue
            cells = []
            for metric in metrics:
                values = [r[metric] for r in subset if r.get(metric) is not None]
                cells.append(f"{np.mean(values):.2f}" if values else "—")
            lines.append(f"| {variant} | {snr:g} | " + " | ".join(cells) + " |")
    lines += ["", f"数据：{payload.get('data_dir')}。"]

    path = out_dir / f"table_{exp_id}.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    csv_path = out_dir / f"table_{exp_id}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "snr_db"] + metrics)
        for variant, rs in rows.items():
            for r in sorted([r for r in rs if r.get("snr_nominal") is not None], key=lambda x: x["snr_nominal"]):
                writer.writerow([variant, r["snr_nominal"]] + [
                    "" if r.get(m) is None else round(float(r[m]), 4) for m in metrics])
    return path


def plot_grouped(exp_id: str, payload: dict, out_dir: Path) -> Path | None:
    """按变体分组的柱状图（最多 3 个指标）。"""
    summary = payload["summary"]
    metrics = [m for m in payload["metrics"] if any(_get(summary, v, m) is not None for v in summary)][:3]
    if not metrics:
        return None
    variants = list(summary)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.2), dpi=140, squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        vals = [_get(summary, v, metric) or 0.0 for v in variants]
        errs = [_std(summary, v, metric) for v in variants]
        bars = ax.bar(variants, vals, yerr=errs, capsize=3,
                      color=["#2471A3", "#C0392B", "#1E8449", "#B7950B"][: len(variants)])
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(LABELS.get(metric, metric), fontsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"{exp_id} {TITLES.get(exp_id, '')}", fontsize=11)
    fig.tight_layout()
    path = out_dir / f"fig_{exp_id}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_noise_curve(payload: dict, out_dir: Path) -> Path | None:
    """E4：指标随 SNR 变化，每个变体一条曲线。"""
    rows = payload.get("rows", {})
    if not rows:
        return None
    metric = "cpcer" if any(r.get("cpcer") is not None for rs in rows.values() for r in rs) else "der"
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=140)
    for variant, rs in rows.items():
        pts = sorted({(r["snr_nominal"], r[metric]) for r in rs
                      if r.get("snr_nominal") is not None and r.get(metric) is not None})
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", label=variant)
    ax.set_xlabel("信噪比 (dB)")
    ax.set_ylabel(LABELS.get(metric, metric))
    ax.set_title(f"E4 {metric.upper()} 随信噪比变化")
    ax.grid(linestyle=":", alpha=0.45)
    ax.legend(frameon=False, fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path = out_dir / "fig_E4.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成实验表格与图表")
    parser.add_argument("--exp-root", default="exp")
    parser.add_argument("--out", default="reports/assets")
    parser.add_argument("--exp", default=None, help="只处理某个实验")
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    index: list[str] = ["# 实验结果索引", ""]
    for summary_path in sorted(exp_root.glob("*/summary.json")):
        exp_id = summary_path.parent.name
        if args.exp and exp_id != args.exp:
            continue
        payload = read_json(summary_path)
        payload["simulated"] = any(
            r.get("simulated") for rows in payload.get("rows", {}).values() for r in rows
        )
        has_snr = any(r.get("snr_nominal") is not None
                      for rows in payload.get("rows", {}).values() for r in rows)
        md = write_snr_markdown(exp_id, payload, out_dir) if has_snr else write_markdown(exp_id, payload, out_dir)
        fig = plot_noise_curve(payload, out_dir) if has_snr else plot_grouped(exp_id, payload, out_dir)
        index.append(f"- [{exp_id} {TITLES.get(exp_id, '')}]({md.name})"
                     + (f" · [{fig.name}]({fig.name})" if fig else ""))

    (out_dir / "ALL_RESULTS.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"已生成 {len(index) - 2} 组表格，输出目录: {out_dir}")


if __name__ == "__main__":
    main()

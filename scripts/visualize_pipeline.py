"""Run a selected audio interval and render the complete analysis timeline.

Example::

    python scripts/visualize_pipeline.py --audio lesson.m4a \
        --start 50 --end 70 --config configs/base.yaml \
        --out outputs/lesson_50_70_timeline.png

The script is intentionally independent from the web UI.  It runs the same
``run_pipeline`` entry point, keeps the interval on the original time axis,
and reads stage artefacts from the run directory to draw one horizontal row
per processing stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import mpl_style  # noqa: E402
from src.config import load_config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.preprocess.audio import decode, write_wav  # noqa: E402

mpl_style.setup()

COLORS = ["#2E86AB", "#E67E22", "#27AE60", "#8E44AD", "#C0392B",
          "#16A085", "#D35400", "#7F8C8D"]
STAGE_COLORS = {
    "VAD 语音区间": "#95A5A6", "分析单元": "#5DADE2", "自适应分块": "#AF7AC5",
    "ASR 句段": "#F5B041", "对齐置信度": "#48C9B0", "最终断句": "#2E86AB",
    "重叠语音": "#E74C3C", "漏识别复核": "#F4D03F",
}


def _read(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _shift(items: list[dict], offset: float) -> list[dict]:
    out = []
    for item in items:
        try:
            row = dict(item)
            row["start"] = float(row.get("start", 0.0)) + offset
            row["end"] = float(row.get("end", row["start"])) + offset
            if row["end"] > row["start"]:
                out.append(row)
        except (TypeError, ValueError, KeyError):
            continue
    return out


def _read_rttm(path: Path, offset: float) -> list[dict]:
    """Read the exported speaker turns without requiring an RTTM parser."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[0].upper() != "SPEAKER":
            continue
        try:
            start = float(fields[3]) + offset
            end = start + float(fields[4])
        except (TypeError, ValueError):
            continue
        if end > start:
            rows.append({"start": start, "end": end, "speaker": fields[7]})
    return rows


def _records(run_dir: Path, offset: float) -> tuple[dict[str, list[dict]], dict]:
    vad = _read(run_dir / "vad.json", {})
    units = _read(run_dir / "units.json", {})
    chunks = _read(run_dir / "chunks.json", {})
    asr = _read(run_dir / "asr_segments.json", {})
    alignment = _read(run_dir / "alignment.json", {})
    transcript = _read(run_dir / "transcript.json", {})
    overlap = _read(run_dir / "overlap.json", {})
    metrics = _read(run_dir / "metrics.json", {})

    unit_rows = _shift(units.get("units", []), offset)
    chunk_rows = _shift(chunks.get("chunks", []), offset)
    asr_rows = _shift(asr.get("segments", []), offset)
    final_rows = _shift(transcript.get("utterances", []), offset)
    vad_rows = _shift(vad.get("regions", []), offset)
    overlap_rows = _shift(overlap.get("regions", []), offset)
    speaker_rows = _read_rttm(run_dir / "diarization.rttm", offset)
    if not speaker_rows:
        # Older runs may not have RTTM; reconstruct the same layer from the
        # final utterances so the visualization remains useful.
        speaker_rows = [{"start": x["start"], "end": x["end"], "speaker": x.get("speaker", "unknown")}
                        for x in final_rows if x.get("speaker")]
    align_by_index = {str(x.get("index")): x for x in alignment.get("utterances", [])}
    for row in final_rows:
        info = align_by_index.get(str(row.get("index")), {})
        row["alignment_confidence"] = info.get("alignment_confidence")
        row["timestamp_source"] = info.get("timestamp_source", "")
    recovery = []
    for item in (metrics.get("quality", {}).get("asr_gap_recovery", []) or []):
        if item.get("accepted"):
            recovery.append({"start": float(item.get("start", 0)) + offset,
                             "end": float(item.get("end", 0)) + offset,
                             "text": "采纳"})
    return {
        "VAD 语音区间": vad_rows,
        "分析单元": unit_rows,
        "说话人时间轴": speaker_rows,
        "自适应分块": chunk_rows,
        "ASR 句段": asr_rows,
        "对齐置信度": final_rows,
        "最终断句": final_rows,
        "重叠语音": overlap_rows,
        "漏识别复核": recovery,
    }, metrics


def _clip_and_run(audio: Path, start: float, end: float, cfg_path: str | None,
                  overrides: list[str], out: Path) -> tuple[Path, float]:
    if end <= start:
        raise ValueError("--end 必须大于 --start")
    sr = 16000
    source = decode(audio, sr)
    lo, hi = int(round(start * sr)), int(round(end * sr))
    clip = source[max(0, lo):min(len(source), hi)]
    if len(clip) < sr // 2:
        raise ValueError("目标区间至少需要 0.5 秒音频")
    run_dir = out.with_suffix("") if out.suffix.lower() == ".png" else out
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="csr-viz-") as temp:
        clip_path = Path(temp) / "interval.wav"
        write_wav(clip_path, clip, sr)
        # Keep clip-local timestamps stable; trimming would silently move the
        # plotted bars away from their original audio positions.
        cfg = load_config(cfg_path, [*overrides, "preprocess.trim_silence=false"])
        result = run_pipeline(clip_path, cfg, out_dir=run_dir, save_intermediate=True)
    return run_dir, float(start)


def render(run_dir: Path, start: float, end: float, output: Path, audio: Path | None = None) -> Path:
    rows, metrics = _records(run_dir, start)
    stage_names = list(rows)
    speakers = sorted({str(x.get("speaker")) for values in rows.values() for x in values
                       if x.get("speaker")})
    speaker_colors = {s: COLORS[i % len(COLORS)] for i, s in enumerate(speakers)}

    fig_h = max(8.0, 0.58 * (len(stage_names) + 1) + 1.7)
    fig, axes = plt.subplots(len(stage_names) + 1, 1, figsize=(17, fig_h), sharex=True,
                             gridspec_kw={"hspace": 0.08})
    axes = np.atleast_1d(axes)
    wave_ax = axes[0]
    wave_ax.set_ylim(-1, 1)
    wave_ax.set_yticks([])
    wave_ax.set_ylabel("原始波形", rotation=0, ha="right", va="center", labelpad=72, fontsize=9)
    if audio is not None and audio.exists():
        samples = decode(audio, 16000)
        lo, hi = int(max(0, start) * 16000), int(min(len(samples) / 16000, end) * 16000)
        clip = samples[lo:hi]
        if len(clip):
            bins = min(1800, len(clip))
            edges = np.linspace(0, len(clip), bins + 1, dtype=int)
            x = np.array([start + (a + b) / 2 / 16000 for a, b in zip(edges[:-1], edges[1:])])
            y = np.array([np.max(np.abs(clip[a:b])) if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
            wave_ax.fill_between(x, -y, y, color="#34495E", alpha=0.78, linewidth=0)
    wave_ax.grid(axis="x", linestyle=":", alpha=0.38)
    wave_ax.spines[["top", "right", "left"]].set_visible(False)
    for ax, name in zip(axes[1:], stage_names):
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=72, fontsize=9)
        for item in rows[name]:
            lo, hi = max(start, float(item["start"])), min(end, float(item["end"]))
            if hi <= lo:
                continue
            if name in ("说话人时间轴", "最终断句", "对齐置信度"):
                color = speaker_colors.get(str(item.get("speaker")), COLORS[-1])
            elif name == "分析单元":
                label = item.get("speaker", -1)
                color = speaker_colors.get(f"spk{int(label) + 1}", "#BDC3C7") if isinstance(label, (int, float)) and label >= 0 else "#BDC3C7"
            else:
                color = STAGE_COLORS[name]
            alpha = 0.92
            if name == "对齐置信度":
                conf = item.get("alignment_confidence")
                alpha = max(0.18, min(1.0, float(conf) if conf is not None else 0.35))
            ax.add_patch(Rectangle((lo, 0.14), hi - lo, 0.72, color=color, alpha=alpha, linewidth=0))
            text = str(item.get("text", ""))
            if name == "最终断句" and text and hi - lo >= max(0.8, (end - start) / 24):
                ax.text((lo + hi) / 2, 0.5, text[:18], ha="center", va="center", fontsize=7,
                        color="white" if color != "#BDC3C7" else "#333333", clip_on=True)
            elif name == "自适应分块" and item.get("reason") and hi - lo >= (end - start) / 18:
                ax.text((lo + hi) / 2, 0.5, str(item["reason"]), ha="center", va="center",
                        fontsize=7, color="white", clip_on=True)
        ax.grid(axis="x", linestyle=":", alpha=0.38)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1].set_xlim(start, end)
    axes[-1].set_xlabel("原始音频时间（秒）")
    axes[-1].set_xticks(np.linspace(start, end, min(12, max(3, int((end - start) / 2) + 1))))
    title = f"语音分析流水线时间轴  [{start:.2f}s, {end:.2f}s]"
    summary = metrics.get("summary", {})
    n_speakers = int(summary.get("n_speakers") or len(speakers))
    title += f"  · {n_speakers} 个说话人"
    fig.suptitle(title, fontsize=13, y=0.995)
    legend = [Patch(color=c, label=s) for s, c in speaker_colors.items()]
    legend += [Patch(color=STAGE_COLORS["VAD 语音区间"], label="阶段区间（颜色）")]
    if legend:
        fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.995, 0.995),
                   frameon=False, fontsize=8, ncol=min(4, len(legend)))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    manifest = output.with_suffix(".json")
    manifest.write_text(json.dumps({"run_dir": str(run_dir), "start_s": start, "end_s": end,
                                    "stages": stage_names}, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def _offset_for_existing_run(run_dir: Path, start: float, end: float) -> float:
    """Use absolute timestamps for full runs, local timestamps for interval runs."""
    metrics = _read(run_dir / "metrics.json", {})
    duration = float((metrics.get("meta") or {}).get("duration_s") or 0.0)
    # A full recording covers the requested original interval. A generated
    # clip is approximately (end-start) seconds long and starts at zero.
    return 0.0 if duration >= end - 0.5 else start


def main() -> int:
    p = argparse.ArgumentParser(description="将选定音频区间的完整语音分析流程绘制为多层时间轴")
    p.add_argument("--audio", required=True, help="输入音频")
    p.add_argument("--start", type=float, required=True, help="区间起点（原始音频秒）")
    p.add_argument("--end", type=float, required=True, help="区间终点（原始音频秒）")
    p.add_argument("--config", default=None, help="配置文件")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out", default=None, help="PNG 输出路径；缺省写入 outputs/pipeline_timeline.png")
    p.add_argument("--run-dir", default=None, help="已有运行目录；提供后跳过重新分析")
    args = p.parse_args()
    audio = Path(args.audio)
    if not audio.exists():
        p.error(f"音频不存在: {audio}")
    output = Path(args.out or "outputs/pipeline_timeline.png")
    if args.run_dir:
        run_dir = Path(args.run_dir)
        offset = _offset_for_existing_run(run_dir, args.start, args.end)
    else:
        run_dir, offset = _clip_and_run(audio, args.start, args.end, args.config, args.set, output)
    # The display window is always the user's original interval. ``offset``
    # only converts records from a local clip to that coordinate system.
    render(run_dir, args.start, args.end, output, audio)
    print(f"时间轴图片: {output}")
    print(f"运行产物: {run_dir}")
    if offset == 0.0:
        print("说明：已将运行目录视为完整音频结果，按原始绝对时间筛选区间。")
    else:
        print("说明：已将运行目录视为区间局部结果，已加回区间起点。")
    metrics = _read(run_dir / "metrics.json", {})
    n_speakers = int((metrics.get("summary") or {}).get("n_speakers") or 0)
    if n_speakers < 2:
        print("警告：该运行产物只识别出 1 个说话人；可视化无法凭空恢复 spk2，需重新运行说话人分析。")
    transcript = _read(run_dir / "transcript.json", {})
    sample_text = "".join(str(x.get("text", "")) for x in (transcript.get("utterances", [])[:20]))
    if "�" in sample_text:
        print("警告：该运行产物的 transcript.json 含字符解码替换符，字幕错误来自上游识别/导出结果。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

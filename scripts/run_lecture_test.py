"""真实课堂录音批量测试。

四份实录课程（mp3，12~48 min）逐份解码为 16 kHz 单声道，按 ``--chunk-s``
切成互不重叠的片段（默认 10 min），逐片跑完整流水线，最后汇总成
``reports/lecture_test.json`` 与 ``reports/lecture_test.md``。

为什么分片：
    1. 单份最长 48 min，一次性送进 Paraformer 的时间戳预测器显存与
       内存峰值不可控；
    2. 分片后可得到「同一位教师在连续片段上的说话人数量是否稳定」这一
       贴合真实场景的一致性证据，比整段跑一次更能暴露 M3 的问题；
    3. 任意一片失败不影响其余片段的结论，便于定位。

用法
----
    # 全部四份，默认前 10 min + 后 10 min 各一片（共 8 片）
    python scripts/run_lecture_test.py --all --chunk-s 600 --chunks-per-file 2

    # 指定单份并覆盖配置
    python scripts/run_lecture_test.py --audio data/lecture/L1_calc_infinitesimal.mp3 \
        --set asr.backend=paraformer --set vad.backend=fsmn
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.utils import ensure_dir, get_logger, slugify  # noqa: E402

DEFAULT_DIR = ROOT / "data" / "lecture"
WORK = ROOT / "work" / "lecture"
REPORT_DIR = ROOT / "reports"


# --------------------------------------------------------------------------- #
# 音频准备
# --------------------------------------------------------------------------- #
def _dur(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, check=True,
        )
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def ensure_wav(src: Path, sr: int = 16000) -> Path:
    """mp3/m4a -> 16 kHz 单声道 wav（缓存在 work/lecture）。"""
    src = Path(src)
    if src.suffix.lower() == ".wav" and _dur(src) > 0:
        return src
    out = WORK / f"{slugify(src.name)}_16000.wav"
    if out.exists() and out.stat().st_size > 1024:
        return out
    ensure_dir(WORK)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1",
         "-ar", str(sr), "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    return out


def slice_chunk(wav: Path, start: float, length: float, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    ensure_dir(dst.parent)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}",
         "-i", str(wav), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )
    return dst


def plan_chunks(total: float, chunk_s: float, per_file: int, mode: str) -> list[tuple[float, float]]:
    """返回 [(start, length), ...]。mode=head|tail|both|even。

    head/tail 各自按整片步进生成候选，最后按「起点相差不足半片即视为重复」
    去重，避免 20 min 文件在 10 min 片长下产出两片几乎重合的任务。
    """
    if per_file <= 0:
        per_file = max(1, int(total // chunk_s))
    cands: list[tuple[float, float]] = []
    if mode in ("head", "both"):
        for i in range(per_file):
            s = i * chunk_s
            if s + 30 > total:
                break
            cands.append((s, min(chunk_s, total - s)))
    if mode in ("tail", "both"):
        base = max(0.0, total - per_file * chunk_s)
        for i in range(per_file):
            s = base + i * chunk_s
            if s + 30 > total:
                break
            cands.append((s, min(chunk_s, total - s)))
    if mode == "even":
        n = max(1, per_file)
        step = total / n
        for i in range(n):
            s = i * step
            cands.append((s, min(chunk_s, step)))

    plan: list[tuple[float, float]] = []
    for s, length in sorted(cands):
        if any(abs(s - p[0]) < chunk_s * 0.5 for p in plan):
            continue
        plan.append((s, length))
    return plan


# --------------------------------------------------------------------------- #
# 单片执行
# --------------------------------------------------------------------------- #
def run_one(audio: Path, cfg, overrides: list[str], tag: str) -> dict:
    log = get_logger(f"csr.lecture.{tag}")
    try:  # 每个片段独立统计显存峰值，避免同进程内累加
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass
    t0 = time.perf_counter()
    try:
        result = run_pipeline(
            audio, cfg,
            out_dir=ROOT / "outputs" / "lecture" / tag,
            logger=log,
            save_intermediate=False,
        )
    except Exception as exc:  # noqa: BLE001 - 单片失败不应中断整批
        log.exception("片段失败: %s", tag)
        return {"tag": tag, "audio": str(audio), "ok": False, "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.perf_counter() - t0, 2)}
    s = result.metrics.get("summary", {})
    sil = result.metrics.get("silence", {})
    return {
        "tag": tag,
        "audio": str(audio),
        "ok": True,
        "duration_s": round(result.duration_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rtf": result.rtf,
        "n_chunks": len(result.chunks),
        "chunk_mean_s": result.quality.get("mean_duration_s"),
        "chunk_boundaries_in_speech": f"{result.quality.get('inside_speech', 0)}/{result.quality.get('boundaries', 0)}",
        "n_speakers": s.get("n_speakers"),
        "teacher": s.get("teacher"),
        "n_units": (result.meta.get("clustering") or {}).get("n_clusters_raw", None),
        "speech_coverage": result.quality.get("speech_coverage"),
        "mean_snr_db": result.quality.get("mean_snr_db"),
        "enhance_ratio": result.quality.get("enhance_ratio"),
        "n_utterances": len(result.utterances),
        "n_turns": len(result.turns),
        "teacher_talk_ratio": round(float(s.get("teacher_talk_ratio_of_speech", 0)) * 100, 1),
        "student_talk_ratio": round(float(s.get("student_talk_ratio_of_speech", 0)) * 100, 1),
        "speaking_rate_cpm": round(float(s.get("teacher_speaking_rate_cpm", 0)), 1),
        "questions": s.get("teacher_questions"),
        "turn_switches": s.get("turn_switches"),
        "silence_ratio": round(float(sil.get("ratio", 0)) * 100, 1),
        "seams": result.quality.get("seams_stitched", 0),
        "seam_dropped": result.quality.get("seam_dropped", 0),
        "absorbed": len((result.meta.get("clustering") or {}).get("absorbed_clusters") or []),
        "gpu_peak_mb": result.meta.get("gpu_peak_mb"),
        "timings": result.timings,
        "out_dir": result.out_dir,
        "sample_text": [u.text for u in result.utterances[:3]],
    }


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def write_report(rows: list[dict], meta: dict) -> None:
    ensure_dir(REPORT_DIR)
    (REPORT_DIR / "lecture_test.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ok = [r for r in rows if r.get("ok")]
    lines = ["# 真实课堂录音端到端测试报告", ""]
    lines.append(f"- 生成时间：{meta.get('timestamp')}")
    lines.append(f"- 后端：VAD={meta.get('vad')} / 声纹={meta.get('speaker')} / ASR={meta.get('asr')}")
    lines.append(f"- 设备：{meta.get('device')}，片段长度 {meta.get('chunk_s')} s")
    lines.append(f"- 片段数：{len(rows)}（成功 {len(ok)}，失败 {len(rows) - len(ok)}）")
    if ok:
        total_audio = sum(r["duration_s"] for r in ok)
        total_time = sum(r["elapsed_s"] for r in ok)
        lines.append(f"- 累计音频 {total_audio / 60:.1f} min，累计耗时 {total_time / 60:.1f} min，"
                     f"整体 RTF {total_time / total_audio:.3f}")
        gpus = [r["gpu_peak_mb"] for r in ok if r.get("gpu_peak_mb")]
        if gpus:
            lines.append(f"- 显存峰值 {max(gpus):.0f} MB")
    lines.append("")
    lines.append("| 片段 | 时长(s) | 耗时(s) | RTF | 说话人 | 语音占比 | 平均SNR | 分块 | 边界落语音内 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if not r.get("ok"):
            lines.append(f"| {r['tag']} | - | - | - | - | - | - | - | 失败：{r.get('error', '')} |")
            continue
        lines.append(
            f"| {r['tag']} | {r['duration_s']:.0f} | {r['elapsed_s']:.1f} | {r['rtf']:.3f} | "
            f"{r['n_speakers']} | {r.get('speech_coverage', 0) * 100:.0f}% | {r.get('mean_snr_db')} dB | "
            f"{r['n_chunks']}×{r.get('chunk_mean_s') or 0:.0f}s | {r.get('chunk_boundaries_in_speech')} |"
        )
    lines.append("")
    lines.append("| 片段 | 片段数 | 讲授占比 | 语速(字/分) | 提问 | 话轮切换 | 静音占比 | 接缝去重 | 碎簇吸收 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in ok:
        lines.append(
            f"| {r['tag']} | {r['n_utterances']} | {r['teacher_talk_ratio']:.0f}% | "
            f"{r['speaking_rate_cpm']:.0f} | {r['questions']} | {r['turn_switches']} | {r['silence_ratio']:.0f}% | "
            f"{r.get('seams', 0)}(丢{r.get('seam_dropped', 0)}) | {r.get('absorbed', 0)} |"
        )
    lines.append("")
    lines.append("## 识别样例")
    for r in ok[:12]:
        if r.get("sample_text"):
            lines.append(f"- **{r['tag']}**：{' / '.join(r['sample_text'])}")
    (REPORT_DIR / "lecture_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写入: {REPORT_DIR / 'lecture_test.md'}")
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# 主函数
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="真实课堂录音批量测试")
    ap.add_argument("--audio", action="append", default=[], help="单个音频，可重复")
    ap.add_argument("--all", action="store_true", help="处理 data/lecture 下全部音频")
    ap.add_argument("--chunk-s", type=float, default=600.0, help="片段长度（秒）")
    ap.add_argument("--chunks-per-file", type=int, default=2, help="每份取几个片段")
    ap.add_argument("--mode", default="both", choices=["head", "tail", "both", "even"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--limit", type=int, default=0, help="最多处理多少片（调试用）")
    args = ap.parse_args()

    files: list[Path] = [Path(p) for p in args.audio]
    if args.all:
        files += sorted(DEFAULT_DIR.glob("*.mp3")) + sorted(DEFAULT_DIR.glob("*.wav"))
    files = [f for f in files if f.exists()]
    if not files:
        print(f"没有找到音频，检查 {DEFAULT_DIR}", file=sys.stderr)
        return 2

    cfg = load_config(args.config, args.set)
    ensure_dir(WORK)
    ensure_dir(ROOT / "outputs" / "lecture")

    rows: list[dict] = []
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    for src in files:
        wav = ensure_wav(src)
        total = _dur(wav)
        stem = slugify(src.name)
        plan = plan_chunks(total, args.chunk_s, args.chunks_per_file, args.mode)
        print(f"\n### {src.name}  总时长 {total / 60:.1f} min -> {len(plan)} 片")
        for idx, (s, length) in enumerate(plan):
            if args.limit and len(rows) >= args.limit:
                break
            tag = f"{stem}_c{idx:02d}_{int(s):05d}"
            chunk_path = slice_chunk(wav, s, length, WORK / "chunks" / f"{tag}.wav")
            print(f"  [{idx + 1}/{len(plan)}] {s / 60:.1f}~{(s + length) / 60:.1f} min -> {tag}", flush=True)
            row = run_one(chunk_path, cfg, args.set, tag)
            row["source"] = src.name
            row["offset_s"] = s
            rows.append(row)
            if row.get("ok"):
                print(f"      RTF {row['rtf']:.3f} | 说话人 {row['n_speakers']} | "
                      f"语音 {row['speech_coverage'] * 100:.0f}% | 片段 {row['n_utterances']} 条", flush=True)
            else:
                print(f"      失败: {row['error']}", flush=True)

    meta = {
        "timestamp": started,
        "vad": cfg.get_path("vad.backend"),
        "speaker": cfg.get_path("speaker.backend"),
        "asr": cfg.get_path("asr.backend"),
        "device": cfg.get_path("asr.device", "auto"),
        "chunk_s": args.chunk_s,
        "overrides": args.set,
    }
    write_report(rows, meta)
    return 0 if all(r.get("ok") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

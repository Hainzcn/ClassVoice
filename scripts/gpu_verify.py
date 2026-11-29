"""室友电脑的 GPU 实测入口；默认关闭语义服务，不混入历史性能数字。"""
from __future__ import annotations
import argparse
import json
import os
import sys
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from doctor import inspect


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--mode", choices=["fast", "precise", "enhanced"], default="fast")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-wav-without-ffmpeg", action="store_true",
                    help="输入为普通 WAV 时，允许缺少 ffmpeg/ffprobe（走本地回退读取）；"
                         "压缩音频仍必须安装完整 FFmpeg。该豁免会写入 environment.json。")
    args = ap.parse_args()
    os.chdir(ROOT); os.environ["MODELSCOPE_CACHE"] = str(ROOT / "models/modelscope")
    if not args.audio.is_file(): raise SystemExit("找不到音频文件")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit("输出目录非空，请指定新的目录以保留既有实验")
    args.out.mkdir(parents=True, exist_ok=True)
    environment = inspect(require_gpu=True)
    if args.allow_wav_without_ffmpeg and args.audio.suffix.lower() == ".wav":
        waived = [p for p in environment["problems"] if ("ffmpeg" in p or "ffprobe" in p)]
        environment["problems"] = [p for p in environment["problems"] if p not in waived]
        environment["waived_problems"] = waived
        environment["waiver"] = ("输入为普通 WAV，按 preprocess 的本地回退读取解码；"
                                "压缩音频（MP3/M4A/MP4）不适用该豁免")
    (args.out / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    record = {"mode": args.mode, "audio": str(args.audio.resolve()),
              "audio_sha256": _sha256(args.audio),
              "started_at": datetime.now(timezone.utc).isoformat(), "status": "environment_failed"}
    record_path = args.out / "gpu_verification.json"
    if environment["problems"]:
        record["errors"] = environment["problems"]
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit("\n".join(environment["problems"]))
    import torch
    from src.config import load_config
    from src.pipeline import run_pipeline
    config = {"fast": None, "precise": ROOT / "configs/E13_mtd_p1c.yaml", "enhanced": ROOT / "configs/E14_mtd_p2.yaml"}[args.mode]
    overrides = ["semantic.enabled=false", "runtime.cache.enabled=false", "preprocess.trim_silence=false",
                 "mtd.align_run=", "mtd.overlap_stats=false"]
    cfg = load_config(config, overrides)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        result = run_pipeline(args.audio, cfg, args.out, save_intermediate=False)
        torch.cuda.synchronize()
        record.update(status="completed", duration_s=result.duration_s, pipeline_rtf=result.rtf,
                      timings=result.timings)
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        elapsed = time.perf_counter() - started
        record.update(wall_time_s=elapsed, finished_at=datetime.now(timezone.utc).isoformat(),
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
                      memory_note="PyTorch 当前设备进程分配／保留峰值，不等于显卡所有进程占用")
        if record.get("duration_s"):
            record["wall_rtf"] = elapsed / record["duration_s"]
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__": main()

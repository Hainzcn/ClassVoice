"""真实模型后端的联通性自检。

在模型下载完成后先跑这个脚本，确认三个适配器（FSMN-VAD / CAM++ / Paraformer）
的入参、返回值与时间戳口径都和 `src/` 里的假设一致，再跑正式实验。

用法：
    python scripts/verify_backends.py --audio data/synthetic/classroom.wav --seconds 30
    python scripts/verify_backends.py --audio data/real/lesson01.wav --asr paraformer
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.preprocess.audio import preprocess  # noqa: E402


def check_vad(audio, sr, cfg) -> None:
    from src.segment.vad import detect_speech, speech_coverage

    t0 = time.perf_counter()
    regions = detect_speech(audio, sr, cfg, backend="fsmn")
    cost = time.perf_counter() - t0
    print(f"[FSMN-VAD] 区间 {len(regions)} 个, 覆盖 {speech_coverage(regions, len(audio)/sr):.2%}, "
          f"耗时 {cost:.2f}s")
    for region in regions[:3]:
        print(f"           {region.start:.2f} - {region.end:.2f} s")
    if len(regions) > 0 and regions[0].end > len(audio) / sr + 0.01:
        print("           ⚠️ 时间戳越界，检查单位（ms vs s）")


def check_embedder(audio, sr, cfg) -> None:
    import numpy as np

    from src.speaker.embed import get_embedder

    cfg.setdefault("speaker", {})["backend"] = "campplus"
    embedder = get_embedder(cfg, sr)
    segments = [(0.0, min(3.0, len(audio) / sr)), (min(3.0, len(audio)/sr), min(6.0, len(audio) / sr))]
    t0 = time.perf_counter()
    emb = embedder.embed(audio, sr, segments)
    cost = time.perf_counter() - t0
    print(f"[CAM++] 维度 {emb.shape[1]}, 零向量段 {int((np.linalg.norm(emb, axis=1) < 1e-6).sum())}, "
          f"耗时 {cost:.2f}s")
    if emb.shape[0] >= 2 and np.linalg.norm(emb[0]) > 0 and np.linalg.norm(emb[1]) > 0:
        sim = float(emb[0] @ emb[1])
        print(f"         两段余弦相似度 {sim:.3f}（同人应 > 0.5）")


def check_asr(audio, sr, cfg, backend: str) -> None:
    from src.asr.backends import get_backend

    cfg["asr"]["backend"] = backend
    if backend == "whisper":
        cfg.setdefault("asr", {})["whisper_model"] = "small"
    asr = get_backend(cfg)
    t0 = time.perf_counter()
    segments = asr.transcribe(audio, sr, offset=0.0)
    cost = time.perf_counter() - t0
    print(f"[{backend}] 句数 {len(segments)}, 耗时 {cost:.2f}s (RTF {cost / (len(audio)/sr):.3f})")
    for seg in segments[:5]:
        print(f"          {seg.start:7.2f} - {seg.end:7.2f}  conf={seg.confidence:.2f}  {seg.text}")
    if segments and segments[-1].end > len(audio) / sr + 0.5:
        print("          ⚠️ 末尾时间戳超出音频长度，检查 offset 是否重复相加")


def main() -> int:
    parser = argparse.ArgumentParser(description="真实模型后端联通性自检")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--seconds", type=float, default=30.0, help="只取前 N 秒，节省时间")
    parser.add_argument("--vad", action="store_true", help="检查 FSMN-VAD")
    parser.add_argument("--embedder", action="store_true", help="检查 CAM++")
    parser.add_argument("--asr", default=None, choices=["paraformer", "whisper", "mock"],
                        help="检查指定识别后端")
    parser.add_argument("--all", action="store_true", help="检查全部后端")
    args = parser.parse_args()

    cfg = load_config()
    prep = preprocess(args.audio, int(cfg.get_path("io.sample_rate", 16000)),
                      target_loudness_db=float(cfg.get_path("preprocess.target_loudness_db")),
                      peak_limit_db=float(cfg.get_path("preprocess.peak_limit_db")),
                      trim=True, trim_threshold_db=float(cfg.get_path("preprocess.trim_threshold_db")),
                      trim_tail_s=float(cfg.get_path("preprocess.trim_tail_s")))
    audio = prep["audio"][: int(args.seconds * prep["sample_rate"])]
    sr = prep["sample_rate"]
    print(f"音频: {args.audio}  取前 {len(audio)/sr:.1f}s / 原始 {prep['stats']['duration_s']:.1f}s\n")

    failures = 0
    checks = []
    if args.vad or args.all:
        checks.append(("FSMN-VAD", lambda: check_vad(audio, sr, cfg)))
    if args.embedder or args.all:
        checks.append(("CAM++", lambda: check_embedder(audio, sr, cfg)))
    if args.all:
        checks.append(("Paraformer", lambda: check_asr(audio, sr, cfg, "paraformer")))
    elif args.asr:
        checks.append((args.asr, lambda: check_asr(audio, sr, cfg, args.asr)))

    if not checks:
        print("未指定检查项，使用 --all 或 --vad/--embedder/--asr")
        return 2

    for name, fn in checks:
        try:
            fn()
        except Exception as exc:
            failures += 1
            print(f"[{name}] 失败: {type(exc).__name__}: {exc}")
        print()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""端到端流水线编排（对应 PLAN 4.1 的六层架构）。

    M1 预处理 -> M2 VAD/分块 -> M3 说话人日志 -> M4 识别 -> M5 指标 -> 产物导出

设计要点：
    - 各层以内存数据结构（SpeechRegion / Unit / Turn / ASRSegment）解耦，
      每层可单独替换与评测；
    - 改进点 A 的分块依赖 M3 的说话人标签，因此执行顺序为 VAD -> 聚类 -> 分块；
    - 改进点 C 的门控增强只作用于送入识别层的音频，不改变时间轴与说话人结果；
    - 模型选择全部交给 ``src/backends`` 的配置解析，本文件不出现模型分支；
    - 新增加的三层（强制对齐 / 重叠语音 / 运行时优化）都可单独关闭，
      关掉后与改造前逐位一致（见 configs/base.yaml 的开关说明）。
    - 全过程记录耗时、峰值显存与缓存命中率，用于 RTF 与显存验收（R5/R6）。
"""

from __future__ import annotations

import platform
import copy
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .alignment import align_segments
from .asr.base import ASRSegment
from .asr.backends import SenseVoiceASR
from .asr.recovery import recover_speech_gaps
from .asr.seam import stitch_seam
from .backends.registry import resolve_backends
from .config import Cfg, describe
from .enhance.gate import apply_gating, estimate_snr_db
from .evaluate.boundary import boundary_f1
from .evaluate.overlap import overlap_stats
from .metrics.export import export_all
from .metrics.teaching import (
    Utterance,
    build_utterances,
    compute_metrics,
    suppress_self_questions,
    overlap as overlap_s,
    timeline_matrix,
)
from .preprocess import audio as audio_ops
from .runtime.batching import MemoryTracker, run_batched
from .runtime.cache import CachedEmbedder, cache_key, hash_array
from .segment.chunker import Chunk, build_units, chunk_quality, make_chunks
from .segment.vad import SpeechRegion, speech_coverage
from .speaker.cluster import smooth_labels_by_time
from .speaker.boundary_decode import revise_speaker_seams
from .speaker.overlap import OverlapRegion, exclusive_durations
from .speaker.recluster import relabel_by_centroid, turns_from_utterances
from .speaker.resegment import resegment_by_speaker, speaker_centroids
from .speaker.rttm import Turn, speaker_summary, units_to_turns, write_rttm
from .speaker.timeline import refine_timeline
from .metrics.boundary_review import review_boundaries
from .utils import ensure_dir, fmt_dur, get_logger, set_seed, slugify, timer, write_json

EPS = 1e-9


@dataclass
class PipelineResult:
    """一次完整运行的结果，供脚本、网页端与实验脚本共同消费。"""

    audio_path: str
    duration_s: float
    turns: list[Turn] = field(default_factory=list)
    utterances: list[Utterance] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    chunks: list[Chunk] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
    out_dir: str = ""
    segments: list[ASRSegment] = field(default_factory=list)
    overlap_regions: list[OverlapRegion] = field(default_factory=list)
    alignment: dict = field(default_factory=dict)
    semantic: dict = field(default_factory=dict)   # 两轮语义校正的统计（关闭时为 enabled=False）
    # 语义校正开启时保留两个独立版本，避免优化结果覆盖声学原始转写。
    original_utterances: list[Utterance] = field(default_factory=list)
    original_turns: list[Turn] = field(default_factory=list)
    optimized_utterances: list[Utterance] = field(default_factory=list)
    optimized_turns: list[Turn] = field(default_factory=list)

    @property
    def rtf(self) -> float:
        total = self.timings.get("total_s", 0.0)
        return round(total / self.duration_s, 4) if self.duration_s > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "audio_path": self.audio_path,
            "duration_s": self.duration_s,
            "rtf": self.rtf,
            "metrics": self.metrics,
            "quality": self.quality,
            "timings": self.timings,
            "meta": self.meta,
            "paths": self.paths,
            "n_turns": len(self.turns),
            "n_utterances": len(self.utterances),
        }


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def load_script(path: str | Path | None) -> list[dict] | None:
    """读取模拟后端的台词脚本（与音频同名的 .json）。"""
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    from .utils import read_json

    data = read_json(path)
    if isinstance(data, dict):
        return data.get("utterances") or data.get("script")
    return data if isinstance(data, list) else None


def _make_split_verifier(audio, sample_rate: int, embedder):
    """给 metrics 层的句内拆句做声纹复核：返回 (l0, l1, r0, r1) -> 余弦相似度。

    只对"拟拆"的位置各算一次嵌入，候选量 = 每小时约 70 个，代价可忽略；
    嵌入器已被 :class:`CachedEmbedder` 包了一层，跨阶段（重聚/重分段/拆句）
    的相同切片不会重复前向。
    """
    if embedder is None:
        return None

    def verify(l0: float, l1: float, r0: float, r1: float) -> float:
        a = _safe_embed(embedder, audio, sample_rate, max(l0, l1 - 3.0), l1)
        b = _safe_embed(embedder, audio, sample_rate, r0, min(r1, r0 + 3.0))
        if a is None or b is None or a.size == 0 or b.size == 0:
            return 1.0
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 1.0
        return float(a @ b / (na * nb))

    return verify


def _safe_embed(embedder, audio, sample_rate, lo: float, hi: float):
    seg = audio[max(0, int(lo * sample_rate)):min(len(audio), int(hi * sample_rate))]
    if len(seg) < int(0.4 * sample_rate):
        return None
    try:
        return np.asarray(embedder.embed_segment(seg, sample_rate), dtype=np.float64).reshape(-1)
    except Exception:
        return None


def _mean_confidence(segments: list[ASRSegment]) -> float:
    if not segments:
        return 0.0
    weights = np.array([max(0.1, s.duration) for s in segments], dtype=np.float64)
    conf = np.array([s.confidence for s in segments], dtype=np.float64)
    return float(np.sum(weights * conf) / np.sum(weights))


def _gpu_peak_mb() -> float | None:
    """尝试读取 CUDA 显存峰值（MB），无 GPU 时返回 None。"""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
    except Exception:
        return None
    return None


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _env_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = str(torch.version.cuda) if torch.cuda.is_available() else "unavailable"
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        info["torch"] = "unavailable"
        info["cuda"] = "unavailable"
        info["cuda_available"] = False
    return info


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_pipeline(
    audio_path: str | Path,
    cfg: Cfg,
    out_dir: str | Path | None = None,
    *,
    script: Sequence[dict] | None = None,
    logger=None,
    save_intermediate: bool = True,
    ref_vad: list | None = None,
    ref_overlap: list[OverlapRegion] | None = None,
    progress=None,
    event_sink=None,
) -> PipelineResult:
    """跑通一次端到端处理。

    ``mtd.enabled: true`` 时整条链切到端到端分人轨道（``src/mtd``）—— 不再走
    VAD→分块→聚类→ASR→对齐，产物口径与主链一致，可直接用同一批判测脚本。
    默认关闭，关掉时本函数行为与改造前逐位一致。
    """
    if bool(cfg.get_path("mtd.enabled", False)):
        from .mtd.pipeline import run_mtd_pipeline

        return run_mtd_pipeline(
            audio_path, cfg, out_dir, logger=logger, progress=progress, event_sink=event_sink,
        )

    set_seed(int(cfg.get_path("project.seed", 0)))
    audio_path = Path(audio_path)
    out_dir = Path(out_dir or Path(cfg.get_path("io.out_dir", "outputs")) / slugify(audio_path.name))
    ensure_dir(out_dir)
    log = logger or get_logger("csr.pipeline", out_dir / "run.log")
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def event(kind: str, stage: str, message: str, progress_value: float | None = None,
              level: str = "info", payload: dict | None = None) -> None:
        if event_sink is None:
            return
        if hasattr(event_sink, "raise_if_cancelled"):
            event_sink.raise_if_cancelled()
        if hasattr(event_sink, "emit"):
            event_sink.emit(kind, stage=stage, progress=progress_value,
                            level=level, message=message, payload=payload or {})
        else:
            event_sink(kind=kind, stage=stage, progress=progress_value, level=level,
                       message=message, payload=payload or {})

    event("input_loaded", "input", f"已加载输入音频：{audio_path.name}", 0.02)

    sr_cfg = int(cfg.get_path("io.sample_rate", 16000))
    log.info("=" * 68)
    log.info("开始处理: %s", audio_path)
    log.info("配置摘要: %s", describe(cfg))

    # ---------------- 后端解析（配置驱动） ---------------- #
    bundle = resolve_backends(cfg, script=script, sample_rate=sr_cfg)
    caps = bundle.capabilities()
    cache = bundle.cache
    if caps["reasons"]:
        for key, reason in caps["reasons"].items():
            log.info("能力下传: %s -> %s", key, reason)
    log.info("后端: %s", {r.kind: r.spec.name for r in bundle.records()})

    # ---------------- M1 预处理 ---------------- #
    event("preprocess_started", "preprocess", "音频预处理开始", 0.05)
    with timer() as t:
        prep = audio_ops.preprocess(
            audio_path,
            sr_cfg,
            target_loudness_db=float(cfg.get_path("preprocess.target_loudness_db", -23.0)),
            peak_limit_db=float(cfg.get_path("preprocess.peak_limit_db", -1.0)),
            trim=bool(cfg.get_path("preprocess.trim_silence", True)),
            trim_threshold_db=float(cfg.get_path("preprocess.trim_threshold_db", -45.0)),
            trim_tail_s=float(cfg.get_path("preprocess.trim_tail_s", 0.3)),
            cache_dir=(Path(cfg.get_path("io.work_dir", "work")) / slugify(audio_path.name))
            if save_intermediate
            else None,
        )
    event("preprocess_completed", "preprocess", "音频预处理完成", 0.12)
    audio = prep["audio"]
    duration = audio_ops.duration_s(audio, sr_cfg)
    audio_hash = hash_array(audio)
    timings["preprocess_s"] = round(t["elapsed"], 3)
    log.info("M1 预处理完成: 时长 %.1f s (%s), RMS %.1f dB", duration, fmt_dur(duration), prep["stats"]["rms_db"])

    if duration < 0.5:
        log.warning("音频过短，跳过后续处理")

    tracker = MemoryTracker()
    tracker.start()

    # ---------------- M2 端点检测（含缓存） ---------------- #
    vad_key = cache_key(
        audio_hash=audio_hash, model=bundle.vad.spec.name,
        model_version=bundle.vad.spec.version, config_hash=bundle.config_hash,
        sample_rate=sr_cfg, interval=(0.0, round(duration, 3)),
    )
    with timer() as t:
        cached = cache.get("vad", vad_key)
        if cached:
            regions = [SpeechRegion(**r) for r in cached["regions"]]
        else:
            regions = bundle.vad.detect(audio, sr_cfg)
            cache.put("vad", vad_key, {"regions": [r.to_dict() for r in regions]})
    timings["vad_s"] = round(t["elapsed"], 3)
    log.info(
        "M2 VAD(%s): %d 个语音区间, 语音占比 %.1f%%",
        bundle.vad.spec.name, len(regions), 100 * speech_coverage(regions, duration),
    )
    event("preprocess_completed", "preprocess", "端点检测完成", 0.20,
          payload={"speech_regions": len(regions)})

    # ---------------- 分块单元 ---------------- #
    units = build_units(
        audio, sr_cfg, regions,
        max_subunit_s=float(cfg.get_path("chunking.max_subunit_s", 10.0)),
    )
    log.info("分块单元: %d 个, 平均 %.2f s", len(units), np.mean([u.duration for u in units]) if units else 0.0)

    # ---------------- M3 声纹与聚类 ---------------- #
    labels = np.full(len(units), -1, dtype=int)
    cluster_info: dict = {"strategy": "skipped", "n_speakers": 0}
    emb_dim = 0
    timeline_refinement = {"enabled": False}
    embedder = None
    if units:
        with timer() as t:
            embedder = CachedEmbedder(bundle.speaker, cache=cache)
            emb = embedder.embed(audio, sr_cfg, [(u.start, u.end) for u in units])
            emb_dim = int(emb.shape[1])
            durations = np.array([u.duration for u in units], dtype=np.float64)
            result = bundle.clustering.cluster(emb, durations)
            labels = result.labels
            starts = np.array([u.start for u in units])
            ends = np.array([u.end for u in units])
            labels = smooth_labels_by_time(labels, starts, ends)
            cluster_info = {"n_speakers": int(result.n_speakers), "embedder": bundle.speaker.spec.name,
                            "embedding_dim": emb_dim, **result.info}
            for unit, label in zip(units, labels):
                unit.speaker = int(label)
        timings["speaker_s"] = round(t["elapsed"], 3)
        log.info(
            "M3 说话人日志: %d 人（策略 %s）, 未知占比 %.1f%%",
            cluster_info["n_speakers"], cluster_info.get("strategy"), 100 * cluster_info.get("unknown_ratio", 0.0),
        )

    # ---------------- M2' 分块 ---------------- #
    with timer() as t:
        chunks = make_chunks(audio, sr_cfg, units, cfg, regions=regions)
    timings["chunking_s"] = round(t["elapsed"], 3)
    quality = chunk_quality(chunks, regions)
    log.info(
        "M2' 分块: %d 块, 平均 %.1f s, 落在语音内的边界 %d/%d",
        len(chunks), quality.get("mean_duration_s", 0.0),
        quality.get("inside_speech", 0), quality.get("boundaries", 0),
    )

    # ---------------- 说话人时间轴 ---------------- #
    turns = units_to_turns(units, labels) if units else []
    if embedder is not None and bool(cfg.get_path("speaker.timeline.enabled", False)):
        with timer() as timeline_timer:
            turns, detail = refine_timeline(
                audio, sr_cfg, units, labels, emb, embedder,
                window_s=float(cfg.get_path("speaker.timeline.window_s", 1.4)),
                hop_s=float(cfg.get_path("speaker.timeline.hop_s", 0.35)),
                min_similarity=float(cfg.get_path("speaker.timeline.min_similarity", 0.54)),
                margin=float(cfg.get_path("speaker.timeline.margin", 0.16)),
                min_run_s=float(cfg.get_path("speaker.timeline.min_run_s", 0.7)),
            )
        timeline_refinement = {"enabled": True, **detail}
        timings["speaker_timeline_s"] = round(timeline_timer["elapsed"], 3)
        log.info("声学话轮细化: 调整 %d 个单元，新增 %d 处边界",
                 detail["units_changed"], detail["new_boundaries"])
    acoustic_turns = turns
    if units:
        event("diarization_completed", "diarization", "说话人分析完成", 0.32,
              payload={"speakers": cluster_info.get("n_speakers", 0), "units": len(units)})

    # ---------------- 标点后端（识别后处理） ---------------- #
    asr_cfg_max_chars = int(cfg.get_path("asr.max_chars_per_cue", 32))
    gating_enabled = cfg.get_path("enhance.mode", "gated") != "none"

    # ---------------- M4 识别（门控 + 批处理 + 缓存） ---------------- #
    batch_cfg = cfg.get_path("runtime.asr_batch", {}) or {}
    batch_enabled = bool(batch_cfg.get("enabled", False)) and caps["batching"]
    batch_size = max(1, int(batch_cfg.get("size", 4))) if batch_enabled else 1

    chunk_records: list[dict] = []
    prepared: list[dict] = []
    seams: list[dict] = []
    asr_stats: dict = {"batch": {}, "cache_hits": 0}

    def _asr_call(audio_slice: np.ndarray, offset: float, interval: tuple[float, float],
                  tag: str) -> list[ASRSegment]:
        key = cache_key(
            audio_hash=audio_hash, model=bundle.asr.spec.name,
            model_version=bundle.asr.spec.version, config_hash=bundle.config_hash,
            sample_rate=sr_cfg, interval=interval, extra=tag,
        )
        hit = cache.get("asr", key)
        if hit is not None:
            asr_stats["cache_hits"] += 1
            return [ASRSegment(**s) for s in hit["segments"]]
        segs = bundle.asr.transcribe(audio_slice, sr_cfg, offset=offset)
        cache.put("asr", key, {"segments": [s.to_dict() for s in segs]})
        return segs

    with timer() as t:
        # --- 1) 逐块准备：SNR 与门控决策（CPU 侧，不阻塞 GPU） ---
        for chunk in chunks:
            lo = max(0, int(round(chunk.audio_start * sr_cfg)))
            hi = min(len(audio), int(round(chunk.end * sr_cfg)))
            chunk_audio = audio[lo:hi]
            record: dict[str, Any] = {
                "index": chunk.index,
                "start": round(chunk.start, 3),
                "end": round(chunk.end, 3),
                "audio_start": round(chunk.audio_start, 3),
                "lead_s": round(chunk.lead_s, 3),
                "duration": round(chunk.duration, 3),
                "reason": chunk.reason,
                "speakers": sorted({int(s) for s in chunk.speakers if s >= 0}),
                "snr_db": round(estimate_snr_db(chunk_audio, sr_cfg), 2),
            }
            gated = apply_gating(chunk_audio, sr_cfg, cfg, record["snr_db"]) if gating_enabled else {
                "audio": chunk_audio, "mode": "none", "applied": False,
                "reason": "disabled", "snr_db": record["snr_db"],
            }
            record.update({"enhance_applied": gated["applied"], "enhance_reason": gated.get("reason", "")})
            prepared.append({
                "chunk": chunk, "record": record, "audio": chunk_audio,
                "enhanced": gated["audio"] if gated["applied"] else None,
            })

        # --- 2) 主识别：可批处理 ---
        items = [(p["audio"], p["chunk"].audio_start) for p in prepared]
        batched = None
        if batch_enabled:
            batched = lambda batch: bundle.asr.transcribe_batch(  # noqa: E731
                [(a, off) for a, off in batch], sr_cfg
            )
        if cache.enabled:
            # 缓存开启时逐块走（每块一个缓存键），保证第二次运行能命中；
            # 批处理与缓存不同时生效——批量会把多块压进一次调用，缓存键就对不上了。
            primary = [_asr_call(a, off, (p["chunk"].audio_start, p["chunk"].end), "orig")
                       for (a, off), p in zip(items, prepared)]
            asr_stats["batch"] = {"enabled": False, "batch_size": 1, "n_items": len(items),
                                  "n_batches": 0, "n_single": len(items), "fallbacks": 0,
                                  "cache_path": True}
        else:
            primary, asr_stats["batch"] = run_batched(
                batched,
                lambda item: bundle.asr.transcribe(item[0], sr_cfg, offset=item[1]),
                items, batch_size=batch_size,
            )

        # --- 3) 增强一致性复核：只对已增强的块再跑一次 ---
        enhanced_idx = [i for i, p in enumerate(prepared) if p["enhanced"] is not None]
        enhanced_results: dict[int, list[ASRSegment]] = {}
        if enhanced_idx:
            enh_items = [(prepared[i]["enhanced"], prepared[i]["chunk"].audio_start) for i in enhanced_idx]
            if batch_enabled and not cache.enabled:
                enh_out, _ = run_batched(
                    lambda batch: bundle.asr.transcribe_batch([(a, o) for a, o in batch], sr_cfg),
                    lambda item: bundle.asr.transcribe(item[0], sr_cfg, offset=item[1]),
                    enh_items, batch_size=batch_size,
                )
            else:
                enh_out = [
                    _asr_call(a, o, (prepared[i]["chunk"].audio_start, prepared[i]["chunk"].end), "enh")
                    for (a, o), i in zip(enh_items, enhanced_idx)
                ]
            enhanced_results = dict(zip(enhanced_idx, enh_out))

        # --- 4) 逐块定稿：置信度比较 / 增强回退 / 接缝去重 ---
        all_segments: list[ASRSegment] = []
        prev_tail: ASRSegment | None = None
        seam_dedupe = bool(cfg.get_path("asr.seam_dedupe", True))
        seam_min_match = int(cfg.get_path("asr.seam_min_match", 4))
        seam_max_gap = float(cfg.get_path("asr.seam_max_gap_s", 0.35))

        for i, (p, segments) in enumerate(zip(prepared, primary)):
            chunk, record = p["chunk"], p["record"]
            record["confidence"] = round(_mean_confidence(segments), 4)
            record["n_segments"] = len(segments)

            if i in enhanced_results:
                margin = float(cfg.get_path("enhance.rollback_margin", 0.02))
                enh_segments = enhanced_results[i]
                enh_conf = _mean_confidence(enh_segments)
                record["confidence_enhanced"] = round(enh_conf, 4)
                if bool(cfg.get_path("enhance.consistency_check", True)):
                    if enh_conf >= record["confidence"] - margin:
                        segments = enh_segments
                        record["enhance_decision"] = "keep_enhanced"
                        record["confidence"] = round(enh_conf, 4)
                    else:
                        record["enhance_decision"] = "rollback"
                else:
                    segments = enh_segments
                    record["enhance_decision"] = "keep_enhanced"

            if seam_dedupe and prev_tail is not None and segments:
                info = stitch_seam(
                    prev_tail, segments,
                    min_match=seam_min_match, max_gap_s=seam_max_gap,
                )
                if info.get("action") in ("trim", "drop"):
                    info.update({"chunk": chunk.index, "at_s": round(chunk.start, 3)})
                    seams.append(info)
                    record["seam"] = info
                    if info["action"] == "drop" and prev_tail in all_segments:
                        all_segments.remove(prev_tail)

            all_segments.extend(segments)
            if segments:
                prev_tail = segments[-1]
            chunk_records.append(record)

    timings["asr_s"] = round(t["elapsed"], 3)
    log.info("M4 识别(%s): %d 条片段, 平均置信度 %.3f, 批大小 %d",
             bundle.asr.spec.name, len(all_segments), _mean_confidence(all_segments), batch_size)
    event("asr_completed", "asr", "语音识别完成", 0.58,
          payload={"segments": len(all_segments), "backend": bundle.asr.spec.name})

    gap_recovery: list[dict] = []
    if (caps["word_timestamps"] and not bundle.asr.spec.simulated
            and cfg.get_path("asr.gap_recovery.enabled", True)):
        def transcribe_window(start: float, end: float) -> list[ASRSegment]:
            samples = audio[round(start * sr_cfg):round(end * sr_cfg)]
            return _asr_call(samples, start, (start, end), "gap_recovery")

        with timer() as recovery_timer:
            all_segments, gap_recovery = recover_speech_gaps(
                all_segments, regions, duration, transcribe_window,
                min_gap_s=float(cfg.get_path("asr.gap_recovery.min_gap_s", 3.0)),
                min_speech_s=float(cfg.get_path("asr.gap_recovery.min_speech_s", 1.5)),
                window_s=float(cfg.get_path("asr.gap_recovery.window_s", 11.0)),
                max_repairs=int(cfg.get_path("asr.gap_recovery.max_repairs", 4)),
            )
        timings["gap_recovery_s"] = round(recovery_timer["elapsed"], 3)
        log.info("语音漏识别复核: 检查 %d 处，采纳 %d 处",
                 len(gap_recovery), sum(entry["accepted"] for entry in gap_recovery))

    # 标点后端：规则 / CT-Punc（CT-Punc 在识别内挂载时这里是 no-op）
    all_segments = bundle.punctuation.apply(all_segments)

    # ---------------- M4' 强制对齐 ---------------- #
    alignment_stats: dict = {"enabled": False}
    if bundle.alignment is not None:
        with timer() as t:
            all_segments, alignment_stats = align_segments(
                all_segments,
                audio,
                sr_cfg,
                bundle.alignment,
                min_confidence=float(cfg.get_path("alignment.min_confidence", 0.25)),
                fallback_to_asr=bool(cfg.get_path("alignment.fallback_to_asr_timestamp", True)),
                cache=cache,
            )
            alignment_stats["enabled"] = True
            alignment_stats["backend"] = getattr(bundle.alignment, "name", "unknown")
        timings["alignment_s"] = round(t["elapsed"], 3)
        log.info(
            "M4' 对齐(%s): %d/%d 句已对齐, 平均置信度 %.3f, 起点平均位移 %.1f ms, 回退 %d",
            alignment_stats["backend"], alignment_stats["n_aligned"], alignment_stats["n_segments"],
            alignment_stats["mean_confidence"], alignment_stats["mean_start_shift_ms"],
            alignment_stats["n_fallback"],
        )

    # ---------------- M5 指标 ---------------- #
    split_info: dict[str, int] = {}
    split_verify = None
    recluster_changes: list[dict] = []
    recluster_info: dict = {"enabled": False}
    reseg_splits: list[dict] = []
    reseg_info: dict = {"enabled": False}

    # 能力下传：没有词级时间戳就没有"精细切句"这回事，开关被强制关闭并留痕
    split_at_turn = bool(cfg.get_path("metrics.split_at_turn", True)) and caps["word_timestamps"]
    resegment_enabled = bool(cfg.get_path("speaker.resegment.enabled", True)) and caps["word_timestamps"]
    if split_at_turn:
        split_verify = _make_split_verifier(audio, sr_cfg, embedder)

    particles = list(cfg.get_path("metrics.question_particles", []) or [])
    prefixes = list(cfg.get_path("metrics.question_prefixes", []) or [])
    source_spans = [(s.start, s.end) for s in all_segments if s.words]
    with timer() as t:
        utterances = build_utterances(
            all_segments,
            turns,
            min_duration=float(cfg.get_path("metrics.min_utterance_s", 0.3)),
            particles=particles,
            prefixes=prefixes,
            mark_self_questions=False,
            split_at_turn=split_at_turn,
            split_stats=split_info,
            split_verify=split_verify,
            min_sentence_chars=int(cfg.get_path("metrics.min_sentence_chars", 4)),
        )

        protected_spans: set[tuple[float, float]] = set()
        # ---- 跨角色句拆分：句内找说话人变更点，按词级时间戳分文本 ----
        if resegment_enabled and embedder is not None:
            cent = speaker_centroids(audio, sr_cfg, utterances, embedder)
            if len(cent) >= 2:
                rg = resegment_by_speaker(
                    audio, sr_cfg, utterances, embedder, cent,
                    win_s=float(cfg.get_path("speaker.resegment.win_s", 2.0)),
                    hop_s=float(cfg.get_path("speaker.resegment.hop_s", 0.4)),
                    min_split_s=float(cfg.get_path("speaker.resegment.min_split_s", 3.5)),
                    min_part_s=float(cfg.get_path("speaker.resegment.min_part_s", 0.9)),
                    switch_margin=float(cfg.get_path("speaker.resegment.switch_margin", 0.30)),
                    min_similarity=float(cfg.get_path("speaker.resegment.min_similarity", 0.45)),
                    pause_s=float(cfg.get_path("speaker.resegment.pause_s", 0.65)),
                    min_pause_part_s=float(cfg.get_path("speaker.resegment.min_pause_part_s", 0.60)),
                    pause_margin=float(cfg.get_path("speaker.resegment.pause_margin", 0.10)),
                    question_particles=particles,
                    question_prefixes=prefixes,
                )
                reseg_info = {"enabled": True, **rg.summary()}
                reseg_splits = list(rg.splits)
                protected_spans = rg.split_spans
                if rg.n_split:
                    turns = turns_from_utterances(utterances)
                    reseg_info["turns_rebuilt"] = len(turns)
                log.info(
                    "跨角色句拆分: 扫描 %d 句, 切出 %d 句（无切换点 %d, 太短跳过 %d）",
                    rg.n_scanned, rg.n_split, rg.n_no_switch, rg.n_skipped_short,
                )

        # ---- 句级重聚：不再相信分块单元的标签，逐句与簇心比对 ----
        if bool(cfg.get_path("speaker.recluster.enabled", True)) and embedder is not None:
            rs = relabel_by_centroid(
                audio,
                sr_cfg,
                utterances,
                embedder,
                margin=float(cfg.get_path("speaker.recluster.margin", 0.08)),
                sim_floor=float(cfg.get_path("speaker.recluster.sim_floor", 0.45)),
                switch_margin=float(cfg.get_path("speaker.recluster.switch_margin", 0.10)),
                min_seg_s=float(cfg.get_path("speaker.recluster.min_seg_s", 1.5)),
                centroid_min_seg_s=float(cfg.get_path("speaker.recluster.centroid_min_seg_s", 3.0)),
                min_cluster_s=float(cfg.get_path("speaker.recluster.min_cluster_s", 10.0)),
                guard_isolated=bool(cfg.get_path("speaker.recluster.guard_isolated", True)),
                isolated_switch_margin=float(cfg.get_path("speaker.recluster.isolated_switch_margin", 0.25)),
                isolated_sim_cur=float(cfg.get_path("speaker.recluster.isolated_sim_cur", 0.50)),
                protected_spans=protected_spans,
            )
            recluster_info = {"enabled": True, **rs.summary()}
            recluster_changes = list(rs.changes)
            if rs.n_changed:
                turns = turns_from_utterances(utterances)
                recluster_info["turns_rebuilt"] = len(turns)
            log.info(
                "句级重聚: 检查 %d 句, 修正 %d 句（短句跳过 %d, 孤立翻面拦住 %d）",
                rs.n_checked, rs.n_changed, rs.n_skipped_short, rs.n_guarded,
            )

        if (embedder is not None and caps["word_timestamps"]
                and bool(cfg.get_path("metrics.boundary_review.enabled", True))):
            def review_decode(start: float, end: float) -> list[ASRSegment]:
                start, end = max(0.0, start), min(duration, end)
                return _asr_call(
                    audio[round(start * sr_cfg):round(end * sr_cfg)], start, (start, end),
                    "boundary_review",
                )
            cent = speaker_centroids(audio, sr_cfg, utterances, embedder)
            utterances, boundary_log = review_boundaries(
                utterances, audio, sr_cfg, embedder, cent,
                particles=particles, prefixes=prefixes,
                transcribe=review_decode if not bundle.asr.spec.simulated else None,
                term_aliases=dict(cfg.get_path("asr.term_aliases", {}) or {}),
            )
            if (not bundle.asr.spec.simulated
                    and cfg.get_path("metrics.boundary_review.speaker_seam_decode", False)):
                ctc = SenseVoiceASR(
                    model_id=str(cfg.get_path("asr.sensevoice_model", "iic/SenseVoiceSmall")),
                    device=str(cfg.get_path("asr.device", "auto")),
                )

                def review_ctc(start: float, end: float) -> list[ASRSegment]:
                    start, end = max(0.0, start), min(duration, end)
                    return ctc.transcribe_timed(audio[round(start * sr_cfg):round(end * sr_cfg)], sr_cfg, start)

                with timer() as seam_timer:
                    utterances, seam_changes = revise_speaker_seams(
                        utterances, source_spans, audio, sr_cfg, embedder, cent, review_decode,
                        regions=regions, transcribe_ctc=review_ctc, particles=particles, prefixes=prefixes,
                    )
                timings["speaker_seam_decode_s"] = round(seam_timer["elapsed"], 3)
                boundary_log.extend(seam_changes)
            if boundary_log:
                turns = turns_from_utterances(utterances)
                log.info("短话轮/断句复核: %d 处", len(boundary_log))
        else:
            boundary_log = []

        split_info["self_question_marked"] = suppress_self_questions(
            utterances,
            gap_s=float(cfg.get_path("metrics.self_question_gap_s", 1.0)),
            drop=bool(cfg.get_path("metrics.self_question_filter", False)),
        )

        # 保留语义校正前的声学版本。语义层在副本上运行，绝不覆盖原始转写。
        original_utterances = copy.deepcopy(utterances)
        original_turns = copy.deepcopy(turns)

        # ---- M4'' 两轮 LLM 语义校正（可关闭；任何异常整体降级回上面的声学结果） ----
        # 位置很关键：必须在句级重聚与跨角色拆分之后、指标计算之前——
        # 语义层拿到的就是"最终声学判断"，它改的标签要能立刻反映到 turns/metrics 上。
        semantic_stats: dict = {"enabled": False}
        semantic_log: dict | None = None
        if bool(cfg.get_path("semantic.enabled", False)) and utterances:
            with timer() as t_sem:
                from .semantic.agent import run_semantic_correction
                event("semantic_started", "llm", "LLM 转译优化开始", 0.62,
                      payload={"provider": cfg.get_path("semantic.provider", "mock"),
                               "model": cfg.get_path("semantic.model", "")})
                sem = run_semantic_correction(
                    copy.deepcopy(utterances), copy.deepcopy(turns), cfg, logger=log,
                    progress=progress,
                    event_sink=event_sink,
                )
            utterances = sem.utterances
            turns = sem.turns
            semantic_stats = sem.stats
            semantic_log = sem.log
            timings["semantic_s"] = round(t_sem["elapsed"], 3)

        optimized_metrics = compute_metrics(utterances, turns, duration, cfg)
        optimized_metrics["semantic"] = semantic_stats
        metrics = compute_metrics(original_utterances, original_turns, duration, cfg)
        metrics["semantic"] = {
            **semantic_stats,
            "variant": "original",
            "optimized_available": bool(semantic_stats.get("enabled")),
        }

        # ---- 重叠语音检测（在最终时间轴上做，便于给区域挂说话人） ----
        overlap_regions: list[OverlapRegion] = []
        if caps["overlap_metrics"]:
            with timer() as t_ov:
                overlap_regions = bundle.overlap.detect(
                    audio, sr_cfg, regions=regions, turns=turns
                )
            timings["overlap_s"] = round(t_ov["elapsed"], 3)
            log.info("重叠检测: %d 段, 合计 %.1f s", len(overlap_regions),
                     sum(r.duration for r in overlap_regions))

        # ---- 重叠区归属：不强行指定单一说话人 ----
        _mark_overlap_attribution(utterances, overlap_regions)
        _mark_overlap_attribution(original_utterances, overlap_regions)

        overlap_block = _overlap_metrics(
            overlap_regions, duration, turns, metrics, ref_overlap,
            enabled=caps["overlap_metrics"],
        )
        metrics["overlap"] = overlap_block
        metrics["exclusive_durations"] = exclusive_durations(turns, overlap_regions, duration)

        timeline = timeline_matrix(
            turns, duration, float(cfg.get_path("metrics.timeline_bins_s", 30.0))
        )
        original_timeline = timeline_matrix(
            original_turns, duration, float(cfg.get_path("metrics.timeline_bins_s", 30.0))
        )
    # 语义校正单独计时，避免把模型调用算进指标层耗时（RTF 口径不因开关漂移）
    timings["metrics_s"] = round(t["elapsed"] - timings.get("semantic_s", 0.0), 3)

    # ---------------- 质量与元信息 ---------------- #
    boundary_metrics = (
        boundary_f1(ref_vad, regions) if ref_vad and regions else {}
    )
    quality = {
        **quality,
        "vad_regions": len(regions),
        "speech_coverage": round(speech_coverage(regions, duration), 4),
        "mean_snr_db": round(
            float(np.mean([r["snr_db"] for r in chunk_records])) if chunk_records else 0.0, 2
        ),
        "enhance_ratio": round(
            float(np.mean([1.0 if r.get("enhance_applied") else 0.0 for r in chunk_records]))
            if chunk_records else 0.0, 4
        ),
        "rollback_ratio": round(
            float(np.mean([1.0 if r.get("enhance_decision") == "rollback" else 0.0
                           for r in chunk_records if r.get("enhance_applied")])) if any(
                r.get("enhance_applied") for r in chunk_records) else 0.0, 4
        ),
        "speaker_timeline": timeline_refinement,
        "asr_gap_recovery": gap_recovery,
        "boundary_review": boundary_log,
        "segments_split_at_turn": split_info.get("segments_split", 0),
        "segments_merged_short": split_info.get("short_merged", 0),
        "self_question_marked": split_info.get("self_question_marked", 0),
        "seams_stitched": len(seams),
        "seam_dropped": sum(1 for s in seams if s.get("action") == "drop"),
        "seam_trimmed": sum(1 for s in seams if s.get("action") == "trim"),
        "lead_total_s": round(float(sum(c.lead_s for c in chunks)), 2),
        "recluster": recluster_info,
        "resegment": reseg_info,
        "alignment": alignment_stats,
        "overlap": overlap_block.get("stats", {}),
        "capability_gating": caps.get("reasons", {}),
        # 语义校正：开关、是否降级、改了多少句，都要能从 quality 一眼看到
        "semantic": {
            "enabled": bool(semantic_stats.get("enabled", False)),
            "degraded": bool(semantic_stats.get("degraded", False)),
            "simulated": bool(semantic_stats.get("simulated", False)),
            "n_applied": semantic_stats.get("n_applied", 0),
            "n_reverted": semantic_stats.get("n_reverted", 0),
            "n_needs_review": semantic_stats.get("n_needs_review", 0),
        },
    }

    simulated = bool(bundle.asr.spec.simulated)
    memory = tracker.stop()
    meta = {
        "audio": str(audio_path),
        "audio_hash": audio_hash,
        "audio_info": prep["info"],
        "duration_s": round(duration, 3),
        "config": describe(cfg),
        "clustering": cluster_info,
        **bundle.describe(),
        "punctuation": bundle.punctuation.spec.to_dict(),
        "alignment": alignment_stats,
        "overlap_detector": bundle.overlap.spec.to_dict(),
        "speaker_summary": speaker_summary(turns, duration),
        "timings": {**timings, "total_s": 0.0},   # 稍后回填
        "rtf": 0.0,
        "gpu_peak_mb": memory.get("peak_gpu_mb") or _gpu_peak_mb(),
        "resources": memory,
        "runtime": {
            "cache": cache.stats(),
            "asr_batch": asr_stats["batch"],
            "asr_cache_hits": asr_stats["cache_hits"],
        },
        "simulated": simulated,
        "semantic": {
            "enabled": bool(semantic_stats.get("enabled", False)),
            "provider": semantic_stats.get("provider", ""),
            "model": semantic_stats.get("model", ""),
            "simulated": bool(semantic_stats.get("simulated", False)),
            "degraded": bool(semantic_stats.get("degraded", False)),
            "degrade_reason": semantic_stats.get("degrade_reason", ""),
            "optimized_available": bool(semantic_stats.get("enabled")),
        },
        "transcript_variants": ["original"] + (["optimized"] if semantic_stats.get("enabled") else []),
        "environment": _env_info(),
    }
    if simulated:
        log.warning("识别后端为 mock：输出仅用于联调，不得作为实验结果")
    if semantic_stats.get("simulated"):
        log.warning("语义校正 provider 为 mock：改写结果仅用于联调，不得作为实验结果")

    # ---------------- 落盘 ---------------- #
    # 默认文件名始终是原始声学转写，优化结果使用独立文件名，便于自由切换。
    paths = export_all(
        out_dir,
        original_utterances,
        metrics,
        meta,
        timeline=original_timeline,
        max_chars=asr_cfg_max_chars,
    )
    if semantic_stats.get("enabled"):
        optimized_paths = export_all(
            out_dir,
            utterances,
            optimized_metrics,
            {**meta, "transcript_variant": "optimized"},
            timeline=timeline,
            max_chars=asr_cfg_max_chars,
            variant="optimized",
        )
        paths.update({f"optimized_{k}": v for k, v in optimized_paths.items()})
    paths["rttm"] = str(write_rttm(out_dir / "diarization.rttm", turns, file_id=audio_path.stem))
    if timeline_refinement["enabled"]:
        paths["acoustic_rttm"] = str(write_rttm(
            out_dir / "diarization_acoustic.rttm", acoustic_turns, file_id=audio_path.stem,
        ))
    paths["chunks"] = str(write_json(out_dir / "chunks.json", {
        "quality": quality, "chunks": chunk_records,
        "boundary_eval": boundary_metrics,
    }))
    paths["units"] = str(write_json(out_dir / "units.json", {
        "n_units": len(units),
        "units": [u.to_dict() for u in units],
    }))
    # Keep stage-level timelines so offline diagnostics can compare each layer
    # without rerunning model inference.
    paths["vad"] = str(write_json(out_dir / "vad.json", {
        "sample_rate": sr_cfg,
        "duration_s": round(duration, 3),
        "regions": [r.to_dict() for r in regions],
    }))
    paths["asr_segments"] = str(write_json(out_dir / "asr_segments.json", {
        "segments": [s.to_dict() for s in all_segments],
    }))
    paths["config"] = str(write_json(out_dir / "config_used.json", {
        **cfg.to_dict(), "_resolved_backends": bundle.describe(),
    }))
    paths["overlap"] = str(write_json(out_dir / "overlap.json", {
        "detector": bundle.overlap.spec.to_dict(),
        "regions": [r.to_dict() for r in overlap_regions],
        "metrics": overlap_block,
    }))
    paths["alignment_summary"] = str(write_json(
        out_dir / "alignment.json",
        {"backend": alignment_stats.get("backend", "disabled"), "stats": alignment_stats,
        "utterances": [
             {"index": u.index, "start": round(u.start, 3), "end": round(u.end, 3),
              "timestamp_source": getattr(u, "timestamp_source", ""),
              "alignment_confidence": getattr(u, "alignment_confidence", None),
              "alignment_fallback": getattr(u, "alignment_fallback", False)}
            for u in original_utterances
         ]},
    ))
    if semantic_stats.get("enabled"):
        paths["optimized_alignment_summary"] = str(write_json(
            out_dir / "alignment_optimized.json",
            {"backend": alignment_stats.get("backend", "disabled"), "stats": alignment_stats,
             "utterances": [
                 {"index": u.index, "start": round(u.start, 3), "end": round(u.end, 3),
                  "timestamp_source": getattr(u, "timestamp_source", ""),
                  "alignment_confidence": getattr(u, "alignment_confidence", None),
                  "alignment_fallback": getattr(u, "alignment_fallback", False)}
                 for u in utterances
             ]},
        ))
    if reseg_splits:
        paths["resegment_log"] = str(write_json(
            out_dir / "resegment_log.json", {"splits": reseg_splits}))
    if recluster_changes:
        paths["recluster_log"] = str(write_json(
            out_dir / "recluster_log.json",
            {"summary": recluster_info, "changes": recluster_changes},
        ))
    # 语义校正的逐条留痕：两轮问题、筛选、动作、回退与降级原因
    if semantic_log is not None:
        paths["semantic_log"] = str(write_json(
            out_dir / str(cfg.get_path("semantic.log_name", "review_log.json")),
            semantic_log,
        ))

    total = time.perf_counter() - started
    timings["total_s"] = round(total, 3)
    meta["timings"] = timings
    meta["rtf"] = round(total / duration, 4) if duration > 0 else 0.0

    # 按需释放：大模型跑完后把权重交还给系统，便于连续跑多组实验时显存不累积
    if bool(cfg.get_path("runtime.offload_after_use", False)):
        from .runtime.batching import release_models, offload_to_cpu

        offloaded = offload_to_cpu(bundle.asr) + offload_to_cpu(bundle.speaker)
        released = release_models(bundle.asr, bundle.speaker, bundle.alignment, bundle.overlap)
        meta["runtime"]["released_models"] = released
        meta["runtime"]["offloaded_models"] = offloaded
        meta["runtime"]["peak_gpu_mb_after_release"] = _gpu_peak_mb()

    # metrics.json 已写盘，这里补写含完整计时的版本
    write_json(out_dir / "metrics.json", {**metrics, "meta": meta, "quality": quality,
                                          "boundary_eval": boundary_metrics})
    if semantic_stats.get("enabled"):
        write_json(out_dir / "metrics_optimized.json",
                   {**optimized_metrics, "meta": {**meta, "transcript_variant": "optimized"},
                    "quality": quality, "boundary_eval": boundary_metrics})
    log.info(
        "完成: 总耗时 %.1f s, RTF %.3f, 输出目录 %s", total, meta["rtf"], out_dir
    )

    return PipelineResult(
        audio_path=str(audio_path),
        duration_s=duration,
        turns=turns,
        utterances=utterances,
        metrics=metrics,
        chunks=chunks,
        quality=quality,
        timings=timings,
        meta=meta,
        paths=paths,
        out_dir=str(out_dir),
        segments=all_segments,
        overlap_regions=overlap_regions,
        alignment=alignment_stats,
        semantic=semantic_stats,
        original_utterances=original_utterances,
        original_turns=original_turns,
        optimized_utterances=utterances,
        optimized_turns=turns,
    )


# --------------------------------------------------------------------------- #
# 重叠相关的指标拼装
# --------------------------------------------------------------------------- #
def _mark_overlap_attribution(utterances: list[Utterance],
                              regions: list[OverlapRegion]) -> None:
    """重叠区的句子不再强行归给单一说话人（NEXT.md 三.7–三.9）。"""
    if not regions:
        for utt in utterances:
            utt.speakers = [utt.speaker]
            utt.attribution_confidence = float(utt.speaker_conf)
        return
    for utt in utterances:
        span = max(EPS, utt.duration)
        covered = sum(overlap_s(utt.start, utt.end, r.start, r.end) for r in regions)
        frac = min(1.0, covered / span)
        spk = sorted({s for r in regions
                      for s in r.speakers
                      if s != "unknown" and overlap_s(utt.start, utt.end, r.start, r.end) > 0.05})
        if frac >= 0.2 and len(spk) >= 2:
            utt.speakers = spk
            utt.overlap_unresolved = True
            utt.attribution_confidence = round(
                float(utt.speaker_conf) * max(0.0, 1.0 - frac), 4
            )
        else:
            utt.speakers = [utt.speaker]
            utt.overlap_unresolved = False
            utt.attribution_confidence = round(float(utt.speaker_conf) * max(0.0, 1.0 - frac), 4)


def _overlap_metrics(regions: list[OverlapRegion], duration: float, turns: list[Turn],
                     metrics: dict, ref_overlap: list[OverlapRegion] | None,
                     *, enabled: bool) -> dict:
    from .evaluate.overlap import (  # 局部导入：评测依赖只在需要时加载
        overlap_detection_scores,
        overlap_stats as ov_stats,
    )

    block: dict = {"enabled": enabled}
    if not enabled:
        block.update({
            "stats": None,
            "reason": "重叠检测未启用（overlap.name=disabled）：指标 unavailable，不以 0 代替",
        })
        return block

    speech_s = float(metrics.get("summary", {}).get("speech_duration_s") or 0.0)
    block["stats"] = ov_stats(regions, duration, speech_s)
    block["detection"] = overlap_detection_scores(ref_overlap, regions, duration)
    role_turns_ref = ref_overlap is not None

    # 教学侧口径：教师独占 / 学生独占 / 无法唯一归属
    ex = exclusive_durations(turns, regions, duration)
    teacher = (metrics.get("summary") or {}).get("teacher")
    per = ex.get("per_speaker_exclusive_s", {})
    block["teaching"] = {
        "speech_s": ex["speech_s"],
        "overlap_s": ex["overlap_s"],
        "overlap_ratio_of_speech": ex["overlap_ratio_of_speech"],
        "teacher_exclusive_s": per.get(teacher, 0.0) if teacher else None,
        "student_exclusive_s": round(
            sum(v for k, v in per.items() if k != teacher), 2) if teacher else None,
        "unattributable_s": ex["unattributable_s"],
    }
    block["der_note"] = (
        "参考重叠标注缺失，including/excluding overlap DER 未计算"
        if not role_turns_ref else "见 evaluate.overlap.compute_der_overlap（实验脚本调用）"
    )
    return block

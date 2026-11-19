"""端到端流水线编排（对应 PLAN 4.1 的六层架构）。

    M1 预处理 -> M2 VAD/分块 -> M3 说话人日志 -> M4 识别 -> M5 指标 -> 产物导出

设计要点：
    - 各层以内存数据结构（SpeechRegion / Unit / Turn / ASRSegment）解耦，
      每层可单独替换与评测；
    - 改进点 A 的分块依赖 M3 的说话人标签，因此执行顺序为 VAD -> 聚类 -> 分块；
    - 改进点 C 的门控增强只作用于送入识别层的音频，不改变时间轴与说话人结果；
    - 全过程记录耗时，用于 RTF 与显存验收（R5/R6）。
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .asr.backends import get_backend
from .asr.base import ASRSegment
from .asr.seam import stitch_seam
from .config import Cfg, describe
from .enhance.gate import apply_gating, estimate_snr_db
from .evaluate.boundary import boundary_f1
from .metrics.export import export_all
from .metrics.teaching import (
    Utterance,
    build_utterances,
    compute_metrics,
    timeline_matrix,
)
from .preprocess import audio as audio_ops
from .segment.chunker import Chunk, Unit, build_units, chunk_quality, make_chunks
from .segment.vad import detect_speech, speech_coverage
from .speaker.cluster import cluster_speakers, smooth_labels_by_time
from .speaker.embed import get_embedder
from .speaker.recluster import relabel_by_centroid, turns_from_utterances
from .speaker.resegment import resegment_by_speaker, speaker_centroids
from .speaker.rttm import Turn, speaker_summary, units_to_turns, write_rttm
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


def _make_split_verifier(audio, sample_rate: int, cfg):
    """给 metrics 层的句内拆句做声纹复核：返回 (l0, l1, r0, r1) -> 余弦相似度。

    只对"拟拆"的位置各算一次嵌入，候选量 = 每小时约 70 个，代价可忽略；
    缓存按时间戳取整，避免同一段重复前向。
    """
    try:
        from .speaker.embed import get_embedder

        embedder = get_embedder(cfg, sample_rate)
    except Exception:  # pragma: no cover - 缺依赖时退化为不拆
        return None

    cache: dict[tuple[int, int], Any] = {}

    def _emb(lo: float, hi: float):
        key = (int(lo * 10), int(hi * 10))
        if key in cache:
            return cache[key]
        seg = audio[max(0, int(lo * sample_rate)):min(len(audio), int(hi * sample_rate))]
        if len(seg) < int(0.4 * sample_rate):
            vec = None
        else:
            try:
                vec = np.asarray(embedder.embed_segment(seg, sample_rate), dtype=np.float64).reshape(-1)
            except Exception:
                vec = None
        cache[key] = vec
        return vec

    def verify(l0: float, l1: float, r0: float, r1: float) -> float:
        a, b = _emb(l0, min(l1, l0 + 8.0)), _emb(r0, min(r1, r0 + 8.0))
        if a is None or b is None or a.size == 0 or b.size == 0:
            return 1.0
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 1.0
        return float(a @ b / (na * nb))

    return verify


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
) -> PipelineResult:
    """跑通一次端到端处理。"""
    set_seed(int(cfg.get_path("project.seed", 0)))
    audio_path = Path(audio_path)
    out_dir = Path(out_dir or Path(cfg.get_path("io.out_dir", "outputs")) / slugify(audio_path.name))
    ensure_dir(out_dir)
    log = logger or get_logger("csr.pipeline", out_dir / "run.log")
    started = time.perf_counter()
    timings: dict[str, float] = {}

    sr_cfg = int(cfg.get_path("io.sample_rate", 16000))
    log.info("=" * 68)
    log.info("开始处理: %s", audio_path)
    log.info("配置摘要: %s", describe(cfg))

    # ---------------- M1 预处理 ---------------- #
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
    audio = prep["audio"]
    duration = audio_ops.duration_s(audio, sr_cfg)
    timings["preprocess_s"] = round(t["elapsed"], 3)
    log.info("M1 预处理完成: 时长 %.1f s (%s), RMS %.1f dB", duration, fmt_dur(duration), prep["stats"]["rms_db"])

    if duration < 0.5:
        log.warning("音频过短，跳过后续处理")

    # ---------------- M2 端点检测 ---------------- #
    with timer() as t:
        regions = detect_speech(audio, sr_cfg, cfg)
    timings["vad_s"] = round(t["elapsed"], 3)
    log.info(
        "M2 VAD: %d 个语音区间, 语音占比 %.1f%%",
        len(regions), 100 * speech_coverage(regions, duration),
    )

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
    embedder = None
    if units:
        with timer() as t:
            embedder = get_embedder(cfg, sr_cfg)
            emb = embedder.embed(audio, sr_cfg, [(u.start, u.end) for u in units])
            emb_dim = int(emb.shape[1])
            durations = np.array([u.duration for u in units], dtype=np.float64)
            result = cluster_speakers(
                emb,
                durations,
                distance_threshold=float(cfg.get_path("speaker.clustering.distance_threshold", 0.45)),
                max_speakers=int(cfg.get_path("speaker.clustering.max_speakers", 6)),
                linkage_method=cfg.get_path("speaker.clustering.linkage", "average"),
                hierarchical=bool(cfg.get_path("speaker.clustering.hierarchical", True)),
                long_seg_s=float(cfg.get_path("speaker.clustering.long_seg_s", 3.0)),
                short_assign_threshold=float(cfg.get_path("speaker.clustering.short_assign_threshold", 0.45)),
                merge_threshold=float(cfg.get_path("speaker.clustering.merge_threshold", 0.30)),
                min_speaker_ratio=float(cfg.get_path("speaker.clustering.min_speaker_ratio", 0.03)),
                min_speaker_s=float(cfg.get_path("speaker.clustering.min_speaker_s", 15.0)),
                absorb_sim=float(cfg.get_path("speaker.clustering.absorb_sim", 0.60)),
                tiny_cluster_s=float(cfg.get_path("speaker.clustering.tiny_cluster_s", 8.0)),
            )
            labels = result.labels
            starts = np.array([u.start for u in units])
            ends = np.array([u.end for u in units])
            labels = smooth_labels_by_time(labels, starts, ends)
            cluster_info = {"n_speakers": int(result.n_speakers), "embedder": embedder.name,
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

    # ---------------- M4 识别（含改进点 C） ---------------- #
    backend = get_backend(cfg, script=script)
    asr_cfg_max_chars = int(cfg.get_path("asr.max_chars_per_cue", 32))
    gating_enabled = cfg.get_path("enhance.mode", "gated") != "none"

    chunk_records: list[dict] = []
    all_segments: list[ASRSegment] = []
    seam_dedupe = bool(cfg.get_path("asr.seam_dedupe", True))
    seam_min_match = int(cfg.get_path("asr.seam_min_match", 4))
    seam_max_gap = float(cfg.get_path("asr.seam_max_gap_s", 0.35))
    prev_tail: ASRSegment | None = None
    seams: list[dict] = []
    with timer() as t:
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
                "audio": chunk_audio, "mode": "none", "applied": False, "reason": "disabled", "snr_db": record["snr_db"]
            }
            record.update({"enhance_applied": gated["applied"], "enhance_reason": gated.get("reason", "")})

            segments = backend.transcribe(chunk_audio, sr_cfg, offset=chunk.audio_start)
            record["confidence"] = round(_mean_confidence(segments), 4)
            record["n_segments"] = len(segments)

            if gated["applied"] and bool(cfg.get_path("enhance.consistency_check", True)):
                margin = float(cfg.get_path("enhance.rollback_margin", 0.02))
                enh_segments = backend.transcribe(gated["audio"], sr_cfg, offset=chunk.audio_start)
                enh_conf = _mean_confidence(enh_segments)
                record["confidence_enhanced"] = round(enh_conf, 4)
                if enh_conf >= record["confidence"] - margin:
                    segments = enh_segments
                    record["enhance_decision"] = "keep_enhanced"
                    record["confidence"] = round(enh_conf, 4)
                else:
                    record["enhance_decision"] = "rollback"
            elif gated["applied"]:
                segments = backend.transcribe(gated["audio"], sr_cfg, offset=chunk.audio_start)
                record["enhance_decision"] = "keep_enhanced"

            # 接缝去重：后一块带左上下文重听了被切断的词，前一块里的半截内容让位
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
    log.info("M4 识别: %d 条片段, 平均置信度 %.3f", len(all_segments), _mean_confidence(all_segments))

    # ---------------- M5 指标 ---------------- #
    split_info: dict[str, int] = {}
    split_verify = None
    recluster_changes: list[dict] = []
    recluster_info: dict = {"enabled": False}
    reseg_splits: list[dict] = []
    reseg_info: dict = {"enabled": False}
    if bool(cfg.get_path("metrics.split_at_turn", True)):
        split_verify = _make_split_verifier(audio, sr_cfg, cfg)
    with timer() as t:
        utterances = build_utterances(
            all_segments,
            turns,
            min_duration=float(cfg.get_path("metrics.min_utterance_s", 0.3)),
            particles=list(cfg.get_path("metrics.question_particles", []) or []),
            prefixes=list(cfg.get_path("metrics.question_prefixes", []) or []),
            filter_self_questions=bool(cfg.get_path("metrics.self_question_filter", False)),
            self_question_gap_s=float(cfg.get_path("metrics.self_question_gap_s", 1.0)),
            split_at_turn=bool(cfg.get_path("metrics.split_at_turn", True)),
            split_stats=split_info,
            split_verify=split_verify,
            min_sentence_chars=int(cfg.get_path("metrics.min_sentence_chars", 4)),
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
            )
            recluster_info = {"enabled": True, **rs.summary()}
            recluster_changes = list(rs.changes)
            if rs.n_changed:
                # 标签改了，时间轴必须跟着改，否则 RTTM / 时长占比与转写互相矛盾
                turns = turns_from_utterances(utterances)
                recluster_info["turns_rebuilt"] = len(turns)
            log.info(
                "句级重聚: 检查 %d 句, 修正 %d 句（短句跳过 %d, 孤立翻面拦住 %d）",
                rs.n_checked, rs.n_changed, rs.n_skipped_short, rs.n_guarded,
            )

        # ---- 跨角色句拆分：句内找说话人变更点，按词级时间戳分文本 ----
        # 上限诊断（scripts/diag_ceiling.py）：标签全对时分段级也只有 90.5%，
        # 剩下的损失全在"一句话横跨师生两段"。L5 实测 28 条跨角色句、286 s。
        if bool(cfg.get_path("speaker.resegment.enabled", True)) and embedder is not None:
            cent = speaker_centroids(audio, sr_cfg, utterances, embedder)
            if len(cent) >= 2:
                rg = resegment_by_speaker(
                    audio, sr_cfg, utterances, embedder, cent,
                    win_s=float(cfg.get_path("speaker.resegment.win_s", 2.0)),
                    hop_s=float(cfg.get_path("speaker.resegment.hop_s", 0.4)),
                    min_split_s=float(cfg.get_path("speaker.resegment.min_split_s", 3.5)),
                    min_part_s=float(cfg.get_path("speaker.resegment.min_part_s", 0.9)),
                    switch_margin=float(cfg.get_path("speaker.resegment.switch_margin", 0.30)),
                )
                reseg_info = {"enabled": True, **rg.summary()}
                reseg_splits = list(rg.splits)
                if rg.n_split:
                    turns = turns_from_utterances(utterances)
                    reseg_info["turns_rebuilt"] = len(turns)
                log.info(
                    "跨角色句拆分: 扫描 %d 句, 切出 %d 句（无切换点 %d, 太短跳过 %d）",
                    rg.n_scanned, rg.n_split, rg.n_no_switch, rg.n_skipped_short,
                )

        metrics = compute_metrics(utterances, turns, duration, cfg)

        timeline = timeline_matrix(
            turns, duration, float(cfg.get_path("metrics.timeline_bins_s", 30.0))
        )
    timings["metrics_s"] = round(t["elapsed"], 3)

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
        "segments_split_at_turn": split_info.get("segments_split", 0),
        "segments_merged_short": split_info.get("short_merged", 0),
        "self_question_marked": split_info.get("self_question_marked", 0),
        "seams_stitched": len(seams),
        "seam_dropped": sum(1 for s in seams if s.get("action") == "drop"),
        "seam_trimmed": sum(1 for s in seams if s.get("action") == "trim"),
        "lead_total_s": round(float(sum(c.lead_s for c in chunks)), 2),
        "recluster": recluster_info,
        "resegment": reseg_info,
    }

    simulated = getattr(backend, "name", "unknown") == "mock"
    meta = {
        "audio": str(audio_path),
        "audio_info": prep["info"],
        "duration_s": round(duration, 3),
        "config": describe(cfg),
        "clustering": cluster_info,
        "backends": {
            "vad": cfg.get_path("vad.backend"),
            "embedder": cluster_info.get("embedder", "none"),
            "asr": getattr(backend, "name", "unknown"),
            "enhance": cfg.get_path("enhance.mode"),
        },
        "speaker_summary": speaker_summary(turns, duration),
        "timings": {**timings, "total_s": 0.0},   # 稍后回填
        "rtf": 0.0,
        "gpu_peak_mb": _gpu_peak_mb(),
        "simulated": simulated,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    if simulated:
        log.warning("识别后端为 mock：输出仅用于联调，不得作为实验结果")

    # ---------------- 落盘 ---------------- #
    paths = export_all(
        out_dir,
        utterances,
        metrics,
        meta,
        timeline=timeline,
        max_chars=asr_cfg_max_chars,
    )
    paths["rttm"] = str(write_rttm(out_dir / "diarization.rttm", turns, file_id=audio_path.stem))
    paths["chunks"] = str(write_json(out_dir / "chunks.json", {
        "quality": quality, "chunks": chunk_records,
        "boundary_eval": boundary_metrics,
    }))
    paths["units"] = str(write_json(out_dir / "units.json", {
        "n_units": len(units),
        "units": [u.to_dict() for u in units],
    }))
    paths["config"] = str(write_json(out_dir / "config_used.json", cfg.to_dict()))
    if reseg_splits:
        paths["resegment_log"] = str(write_json(
            out_dir / "resegment_log.json", {"splits": reseg_splits}))
    if recluster_changes:
        paths["recluster_log"] = str(write_json(
            out_dir / "recluster_log.json",
            {"summary": recluster_info, "changes": recluster_changes},
        ))

    total = time.perf_counter() - started
    timings["total_s"] = round(total, 3)
    meta["timings"] = timings
    meta["rtf"] = round(total / duration, 4) if duration > 0 else 0.0
    # metrics.json 已写盘，这里补写含完整计时的版本
    write_json(out_dir / "metrics.json", {**metrics, "meta": meta, "quality": quality,
                                          "boundary_eval": boundary_metrics})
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
    )

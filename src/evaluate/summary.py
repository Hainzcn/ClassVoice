"""把一次运行的产物与参考标注对照，汇总为实验表格所需的一行。

所有实验脚本共用本模块，保证 E1–E6 的指标口径完全一致（PLAN 5.3）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..speaker.rttm import Turn, read_rttm
from ..segment.vad import SpeechRegion
from .boundary import boundary_f1, segment_iou
from .der import compute_der
from .text import TextUnit, compute_cpcer


def _load_script_units(script: list[dict] | None) -> list[TextUnit] | None:
    if not script:
        return None
    return [
        TextUnit(str(u["speaker"]), str(u["text"]), float(u["start"]), float(u["end"]))
        for u in script
    ]


def evaluate_result(
    result,
    *,
    ref_turns: list[Turn] | None = None,
    script: list[dict] | None = None,
    ref_vad: list[SpeechRegion] | None = None,
) -> dict:
    """汇总一次运行的全部评测指标。"""
    row: dict = {
        "audio": Path(result.audio_path).stem,
        "duration_s": round(result.duration_s, 2),
        "rtf": result.rtf,
        "n_chunks": len(result.chunks),
        "mean_chunk_s": result.quality.get("mean_duration_s"),
        "boundary_inside_ratio": result.quality.get("inside_speech_ratio"),
        "n_speakers_hyp": result.metrics.get("summary", {}).get("n_speakers"),
        "mean_snr_db": result.quality.get("mean_snr_db"),
        "enhance_ratio": result.quality.get("enhance_ratio"),
        "rollback_ratio": result.quality.get("rollback_ratio"),
        "gpu_peak_mb": result.meta.get("gpu_peak_mb"),
        "simulated": bool(result.meta.get("simulated")),
        "teacher_talk_ratio": result.metrics.get("summary", {}).get("teacher_talk_ratio_of_speech"),
        "teacher_cpm": result.metrics.get("summary", {}).get("teacher_speaking_rate_cpm"),
        "questions": result.metrics.get("summary", {}).get("questions_total"),
        # 新增层（对齐 / 重叠 / 运行时）的可追溯字段
        "alignment_backend": (result.meta.get("alignment") or {}).get("backend"),
        "alignment_fallback": (result.meta.get("alignment") or {}).get("n_fallback"),
        "alignment_confidence": (result.meta.get("alignment") or {}).get("mean_confidence"),
        "overlap_ratio": ((result.metrics.get("overlap") or {}).get("stats") or {}).get("overlap_ratio")
        if isinstance((result.metrics.get("overlap") or {}).get("stats"), dict) else None,
        "overlap_det_f1": ((result.metrics.get("overlap") or {}).get("detection") or {}).get("f1")
        if isinstance((result.metrics.get("overlap") or {}).get("detection"), dict) else None,
        "cpu_rss_mb": (result.meta.get("resources") or {}).get("cpu_rss_mb"),
        "gpu_util_mean": (result.meta.get("resources") or {}).get("gpu_util_mean"),
        "cache_hit_rate": ((result.meta.get("runtime") or {}).get("cache") or {}).get("hit_rate")
        if isinstance((result.meta.get("runtime") or {}).get("cache"), dict) else None,
    }

    if ref_turns:
        der = compute_der(ref_turns, result.turns, result.duration_s)
        row.update({
            "der": der.get("der"),
            "miss": der.get("miss"),
            "fa": der.get("fa"),
            "conf": der.get("conf"),
            "n_speakers_ref": der.get("n_ref_speakers"),
        })

    units = _load_script_units(script)
    if units:
        hyp_units = [
            TextUnit(u.speaker, u.text, u.start, u.end) for u in result.utterances
        ]
        cp = compute_cpcer(units, hyp_units)
        row.update({"cpcer": cp.get("cpcer"), "n_ref_chars": cp.get("n_ref_chars")})

    if ref_vad:
        bf = boundary_f1(ref_vad, [SpeechRegion(t.start, t.end) for t in result.turns])
        iou = segment_iou(ref_vad, [SpeechRegion(t.start, t.end) for t in result.turns])
        row.update({"boundary_f1": bf.get("f1"), "boundary_mae_ms": bf.get("mean_abs_error_ms"),
                    "seg_iou_matched": iou.get("matched_ratio")})

    return row


def aggregate(rows: list[dict]) -> dict:
    """跨音频求均值/标准差，忽略 None。"""
    keys = sorted({k for r in rows for k in r if isinstance(r.get(k), (int, float))})
    out: dict = {"n": len(rows)}
    for key in keys:
        values = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        if not values:
            continue
        out[key] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values)), 4),
            "n": len(values),
        }
    return out

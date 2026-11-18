"""分段边界评测：边界 F1 与边界时间误差。

口径：假设边界与参考边界在容差（默认 ±200 ms）内一对一匹配，
容差外的假设边界计为误检、未被匹配的参考边界计为漏检。
"""

from __future__ import annotations

import numpy as np

from ..segment.vad import SpeechRegion


def _boundaries(regions: list[SpeechRegion]) -> list[float]:
    pts: list[float] = []
    for r in regions:
        pts.append(r.start)
        pts.append(r.end)
    return sorted(pts)


def match_boundaries(
    ref: list[float],
    hyp: list[float],
    tolerance_s: float = 0.2,
) -> tuple[list[tuple[float, float]], list[float], list[float]]:
    """贪心一对一匹配（按时间顺序取最近未匹配点）。"""
    ref_left = sorted(ref)
    hyp_left = sorted(hyp)
    matches: list[tuple[float, float]] = []

    used_hyp: set[int] = set()
    unmatched_ref: list[float] = []
    for r in ref_left:
        best_j, best_d = -1, float("inf")
        for j, h in enumerate(hyp_left):
            if j in used_hyp:
                continue
            d = abs(h - r)
            if d < best_d:
                best_d, best_j = d, j
            if h > r + tolerance_s:
                break
        if best_j >= 0 and best_d <= tolerance_s:
            used_hyp.add(best_j)
            matches.append((r, hyp_left[best_j]))
        else:
            unmatched_ref.append(r)

    unmatched_hyp = [h for j, h in enumerate(hyp_left) if j not in used_hyp]
    return matches, unmatched_ref, unmatched_hyp


def boundary_f1(
    ref_regions: list[SpeechRegion],
    hyp_regions: list[SpeechRegion],
    tolerance_s: float = 0.2,
) -> dict:
    """边界 F1 与时间误差统计。"""
    ref = _boundaries(ref_regions)
    hyp = _boundaries(hyp_regions)
    if not ref and not hyp:
        return {"precision": None, "recall": None, "f1": None}
    matches, unmatched_ref, unmatched_hyp = match_boundaries(ref, hyp, tolerance_s)

    tp = len(matches)
    precision = tp / (tp + len(unmatched_hyp)) if (tp + len(unmatched_hyp)) else 0.0
    recall = tp / (tp + len(unmatched_ref)) if (tp + len(unmatched_ref)) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    errors = [abs(r - h) for r, h in matches]

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n_ref": len(ref),
        "n_hyp": len(hyp),
        "matched": tp,
        "false_alarm": len(unmatched_hyp),
        "miss": len(unmatched_ref),
        "tolerance_s": tolerance_s,
        "mean_abs_error_ms": round(float(np.mean(errors)) * 1000, 1) if errors else None,
        "p95_abs_error_ms": round(float(np.percentile(errors, 95)) * 1000, 1) if errors else None,
    }


def segment_iou(
    ref_regions: list[SpeechRegion],
    hyp_regions: list[SpeechRegion],
    iou_threshold: float = 0.5,
) -> dict:
    """语音区间的 IoU 匹配率，作为边界 F1 的补充口径。"""
    if not ref_regions or not hyp_regions:
        return {"matched_ratio": None, "mean_iou": None}
    best_ious: list[float] = []
    for r in ref_regions:
        best = 0.0
        for h in hyp_regions:
            inter = max(0.0, min(r.end, h.end) - max(r.start, h.start))
            union = max(r.end, h.end) - min(r.start, h.start)
            if union > 0:
                best = max(best, inter / union)
        best_ious.append(best)
    ious = np.array(best_ious)
    return {
        "matched_ratio": round(float(np.mean(ious >= iou_threshold)), 4),
        "mean_iou": round(float(ious.mean()), 4),
    }

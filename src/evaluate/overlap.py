"""重叠语音评测（NEXT.md 三.4 / 三.5）。

普通 DER 默认把参考重叠区整段排除，于是"重叠区判错"根本不会出现在读数里。
这里把口径拆开：

    excluding-overlap DER   排除参考重叠区（与 ``compute_der(ignore_overlap=True)`` 同口径）
    including-overlap DER   全部参考语音参与；重叠帧只要命中其中任一说话人即算对
    overlap-specific MISS   参考重叠帧里系统判为静音
    overlap-specific CONF   参考重叠帧里系统判成"不在该帧的人"
    overlap-specific FA     检测到的重叠区里参考其实没语音（检测器虚警，需 hyp 重叠区）

所有函数在"参考侧没有重叠"时返回 ``None`` + ``reason``，不返回 0——
0 会被读成"完美"，而实际情况是"没测"。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..speaker.overlap import OverlapRegion, overlap_mask
from ..speaker.rttm import Turn

EPS = 1e-9


# --------------------------------------------------------------------------- #
# 重叠区统计
# --------------------------------------------------------------------------- #
def overlap_stats(regions: list[OverlapRegion], total_s: float, speech_s: float | None = None) -> dict:
    """overlap_ratio / overlap_duration / count / average（NEXT.md 三.4）。"""
    if total_s <= 0:
        return {"overlap_count": 0, "overlap_duration_s": 0.0, "overlap_ratio": None,
                "average_overlap_duration_s": None}
    durations = [r.duration for r in regions]
    total = float(sum(durations))
    denom = speech_s if speech_s and speech_s > 0 else total_s
    return {
        "overlap_count": len(regions),
        "overlap_duration_s": round(total, 2),
        "overlap_ratio": round(total / denom, 4) if denom > 0 else None,
        "average_overlap_duration_s": round(total / len(durations), 2) if durations else None,
        "overlap_ratio_of_total": round(total / total_s, 4),
        "speakers": sorted({s for r in regions for s in r.speakers}),
    }


# --------------------------------------------------------------------------- #
# 检测质量
# --------------------------------------------------------------------------- #
def overlap_detection_scores(
    ref_regions: list[OverlapRegion] | None,
    hyp_regions: list[OverlapRegion] | None,
    total_s: float,
    *,
    hop_s: float = 0.01,
) -> dict:
    """帧级 P/R/F1。参考为空或未提供时返回 None + reason。"""
    if ref_regions is None:
        return {"precision": None, "recall": None, "f1": None,
                "reason": "未提供参考重叠标注"}
    n = max(1, int(round(total_s / hop_s)))
    ref = overlap_mask(ref_regions, n, hop_s)
    if not ref.any():
        return {"precision": None, "recall": None, "f1": None,
                "reason": "参考侧没有重叠语音（本课不构成重叠评测集）"}
    if hyp_regions is None:
        return {"precision": None, "recall": None, "f1": None,
                "reason": "未启用重叠检测"}
    hyp = overlap_mask(hyp_regions, n, hop_s)
    tp = int((ref & hyp).sum())
    fp = int((~ref & hyp).sum())
    fn = int((ref & ~hyp).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(EPS, precision + recall)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ref_duration_s": round(float(ref.sum() * hop_s), 2),
        "hyp_duration_s": round(float(hyp.sum() * hop_s), 2),
        "tp_s": round(tp * hop_s, 2), "fp_s": round(fp * hop_s, 2), "fn_s": round(fn * hop_s, 2),
        "hop_s": hop_s,
    }


# --------------------------------------------------------------------------- #
# DER：排除 / 包含重叠
# --------------------------------------------------------------------------- #
def _presence(turns: list[Turn], n_frames: int, hop_s: float) -> tuple[np.ndarray, list[str]]:
    speakers = sorted({t.speaker for t in turns})
    index = {s: i for i, s in enumerate(speakers)}
    presence = np.zeros((len(speakers), n_frames), dtype=bool)
    for turn in turns:
        lo = max(0, int(round(turn.start / hop_s)))
        hi = min(n_frames, int(round(turn.end / hop_s)))
        if hi > lo:
            presence[index[turn.speaker], lo:hi] = True
    return presence, speakers


def _labels(turns: list[Turn], n_frames: int, hop_s: float) -> tuple[np.ndarray, list[str]]:
    presence, speakers = _presence(turns, n_frames, hop_s)
    labels = np.where(presence.any(axis=0), presence.argmax(axis=0), -1).astype(np.int32)
    return labels, speakers


def compute_der_overlap(
    ref_turns: list[Turn],
    hyp_turns: list[Turn],
    total_s: float,
    *,
    hyp_overlap: list[OverlapRegion] | None = None,
    hop_s: float = 0.01,
    collar_s: float = 0.0,
) -> dict:
    """同时给出 excluding / including-overlap 两套 DER 与重叠专项分解。"""
    n = max(1, int(round(total_s / hop_s)))
    ref_presence, ref_speakers = _presence(ref_turns, n, hop_s)
    ref_count = ref_presence.sum(axis=0)
    ref_any = ref_count > 0
    ref_multi = ref_count > 1
    ref_single = ref_any & ~ref_multi
    hyp_labels, hyp_speakers = _labels(hyp_turns, n, hop_s)
    hyp_speech = hyp_labels >= 0

    scored = np.ones(n, dtype=bool)
    if collar_s > 0:
        for turn in ref_turns:
            for t in (turn.start, turn.end):
                lo = max(0, int((t - collar_s) / hop_s))
                hi = min(n, int((t + collar_s) / hop_s) + 1)
                scored[lo:hi] = False

    # --- 说话人映射只用"参考单人帧"，避免重叠帧污染最优匹配 ---
    mapping: dict[int, int] = {}
    both = ref_single & hyp_speech & scored
    if both.any():
        ref_ids = sorted(set(np.argmax(ref_presence[:, both], axis=0).tolist()))
        hyp_ids = sorted(set(hyp_labels[both].tolist()))
        matrix = np.zeros((len(ref_ids), len(hyp_ids)), dtype=np.int64)
        r_pos = {r: i for i, r in enumerate(ref_ids)}
        h_pos = {h: i for i, h in enumerate(hyp_ids)}
        for r, h in zip(np.argmax(ref_presence[:, both], axis=0), hyp_labels[both]):
            matrix[r_pos[int(r)], h_pos[int(h)]] += 1
        row, col = linear_sum_assignment(-matrix)
        for r_i, h_i in zip(row, col):
            mapping[ref_ids[r_i]] = hyp_ids[h_i]

    mapped = np.full(n, -2, dtype=np.int32)
    for r_idx, h_idx in mapping.items():
        mapped[ref_presence[r_idx]] = h_idx

    # --- excluding overlap ---
    excl_scored = ref_single & scored
    n_excl = int(excl_scored.sum()) or 1
    excl_miss = int((excl_scored & ~hyp_speech).sum())
    excl_fa = int((hyp_speech & ~ref_any & scored).sum())
    excl_conf = int((excl_scored & hyp_speech & (hyp_labels != mapped)).sum())

    # --- including overlap ---
    incl_scored = ref_any & scored
    n_incl = int(incl_scored.sum()) or 1
    in_set = np.zeros(n, dtype=bool)
    if ref_multi.any():
        # mapping 是 ref_idx -> hyp_idx，这里要反查"这个 hyp 对应哪个 ref 说话人"
        ref_of_hyp = {h: r for r, h in mapping.items()}
        for c in np.flatnonzero(ref_multi):
            h = int(hyp_labels[c])
            r = ref_of_hyp.get(h)
            in_set[c] = r is not None and bool(ref_presence[r, c])
    incl_miss = int((incl_scored & ~hyp_speech).sum())
    incl_fa = int((hyp_speech & ~ref_any & scored).sum())
    incl_conf = int((incl_scored & hyp_speech & ~in_set
                     & ~(ref_single & (hyp_labels == mapped))).sum())

    # --- overlap 专项 ---
    ov_scored = ref_multi & scored
    n_ov = int(ov_scored.sum())
    ov_miss = int((ov_scored & ~hyp_speech).sum())
    ov_conf = int((ov_scored & hyp_speech & ~in_set).sum())
    ov_fa = None
    ov_fa_reason = "未提供系统重叠区，无法计算重叠区虚警"
    if hyp_overlap is not None:
        hyp_ov = overlap_mask(hyp_overlap, n, hop_s) & scored
        # 系统判为重叠、但参考在该帧没有语音 -> 虚警
        ov_fa = int((hyp_ov & ~ref_any).sum())
        ov_fa_reason = ""

    result = {
        "der_excluding_overlap": round(100.0 * (excl_miss + excl_fa + excl_conf) / n_excl, 3),
        "miss_excluding_overlap": round(100.0 * excl_miss / n_excl, 3),
        "fa_excluding_overlap": round(100.0 * excl_fa / n_excl, 3),
        "conf_excluding_overlap": round(100.0 * excl_conf / n_excl, 3),
        "der_including_overlap": round(100.0 * (incl_miss + incl_fa + incl_conf) / n_incl, 3),
        "miss_including_overlap": round(100.0 * incl_miss / n_incl, 3),
        "fa_including_overlap": round(100.0 * incl_fa / n_incl, 3),
        "conf_including_overlap": round(100.0 * incl_conf / n_incl, 3),
        "overlap_frames_s": round(n_ov * hop_s, 2),
        "overlap_ratio_of_speech": round(n_ov / max(1, int(incl_scored.sum())), 4),
        "overlap_miss": round(100.0 * ov_miss / n_ov, 3) if n_ov else None,
        "overlap_conf": round(100.0 * ov_conf / n_ov, 3) if n_ov else None,
        "overlap_fa": round(100.0 * ov_fa / n_ov, 3) if (ov_fa is not None and n_ov) else None,
        "overlap_fa_reason": ov_fa_reason if (ov_fa is None or not n_ov) else "",
        "n_ref_frames": int(incl_scored.sum()),
        "n_hyp_speakers": len(hyp_speakers),
        "n_ref_speakers": len(ref_speakers),
        "mapping": {ref_speakers[r]: hyp_speakers[h] if h < len(hyp_speakers) else "?"
                    for r, h in sorted(mapping.items())},
        "hop_s": hop_s,
        "collar_s": collar_s,
        "note": "overlap_* 以参考重叠帧为分母；overlap_fa 以系统重叠区为范围",
    }
    if n_ov == 0:
        result.update({
            "overlap_miss": None, "overlap_conf": None, "overlap_fa": None,
            "overlap_reason": "参考侧没有重叠帧（本课不构成重叠评测集）",
        })
    return result

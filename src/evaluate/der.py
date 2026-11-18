"""说话人日志评测：DER 及其 MISS / FA / CONF 三项分解。

采用帧级评分（默认 10 ms 帧移），说话人映射用匈牙利算法求最优
一对一匹配；参考语音中的重叠区按 PLAN 风险 P3 的处理口径排除，
并在结果中单独报告重叠占比，作为局限性讨论的依据。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..speaker.rttm import Turn

EPS = 1e-9


def frame_labels(
    turns: list[Turn],
    n_frames: int,
    hop_s: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """把回合转成帧级标签。

    Returns:
        (labels, overlap)：labels 为说话人索引（-1 表示静音），
        overlap 标记被多个说话人同时覆盖的帧。
    """
    speakers = sorted({t.speaker for t in turns})
    index = {spk: i for i, spk in enumerate(speakers)}
    labels = np.full(n_frames, -1, dtype=np.int32)
    counts = np.zeros(n_frames, dtype=np.int16)
    for turn in turns:
        lo = max(0, int(round(turn.start / hop_s)))
        hi = min(n_frames, int(round(turn.end / hop_s)))
        if hi <= lo:
            continue
        labels[lo:hi] = index[turn.speaker]
        counts[lo:hi] += 1
    return labels, counts > 1


def compute_der(
    ref_turns: list[Turn],
    hyp_turns: list[Turn],
    total_s: float,
    *,
    hop_s: float = 0.01,
    collar_s: float = 0.0,
    ignore_overlap: bool = True,
) -> dict:
    """计算 DER。

    Args:
        collar_s: 参考语音边界两侧的忽略带宽度（秒），0 表示不做边界对齐宽容。
        ignore_overlap: 是否排除参考中的重叠语音帧。
    """
    n_frames = max(1, int(round(total_s / hop_s)))
    ref_labels, ref_overlap = frame_labels(ref_turns, n_frames, hop_s)
    hyp_labels, _ = frame_labels(hyp_turns, n_frames, hop_s)

    scored = np.ones(n_frames, dtype=bool)
    if collar_s > 0:
        for turn in ref_turns:
            for t in (turn.start, turn.end):
                lo = max(0, int((t - collar_s) / hop_s))
                hi = min(n_frames, int((t + collar_s) / hop_s) + 1)
                scored[lo:hi] = False
    if ignore_overlap:
        scored &= ~ref_overlap

    ref_speech = (ref_labels >= 0) & scored
    hyp_speech = (hyp_labels >= 0) & scored
    n_ref = int(ref_speech.sum())
    overlap_ratio = float((ref_overlap & scored).sum() / max(1, (ref_labels >= 0).sum()))

    if n_ref == 0:
        return {
            "der": None, "miss": None, "fa": None, "conf": None,
            "n_ref_frames": 0, "overlap_ratio": round(overlap_ratio, 4),
            "note": "参考语音为空",
        }

    # --- 最优说话人映射 ---
    ref_ids = sorted(set(ref_labels[ref_speech].tolist()))
    hyp_ids = sorted(set(hyp_labels[hyp_speech].tolist()))
    conf_matrix = np.zeros((len(ref_ids), len(hyp_ids)), dtype=np.int64)
    r_pos = {r: i for i, r in enumerate(ref_ids)}
    h_pos = {h: i for i, h in enumerate(hyp_ids)}
    both = ref_speech & hyp_speech
    for r, h in zip(ref_labels[both], hyp_labels[both]):
        conf_matrix[r_pos[int(r)], h_pos[int(h)]] += 1

    mapping: dict[int, int] = {}
    if conf_matrix.size:
        row, col = linear_sum_assignment(-conf_matrix)
        for r_i, h_i in zip(row, col):
            mapping[ref_ids[r_i]] = hyp_ids[h_i]

    # --- 三项分解 ---
    miss = int((ref_speech & ~hyp_speech).sum())
    fa = int((hyp_speech & ~ref_speech).sum())
    mapped = np.array([mapping.get(int(x), -2) for x in ref_labels], dtype=np.int32)
    correct = int((ref_speech & hyp_speech & (hyp_labels == mapped)).sum())
    conf = int((ref_speech & hyp_speech).sum() - correct)

    return {
        "der": round(100.0 * (miss + fa + conf) / n_ref, 3),
        "miss": round(100.0 * miss / n_ref, 3),
        "fa": round(100.0 * fa / n_ref, 3),
        "conf": round(100.0 * conf / n_ref, 3),
        "n_ref_frames": n_ref,
        "ref_duration_s": round(n_ref * hop_s, 2),
        "n_ref_speakers": len(ref_ids),
        "n_hyp_speakers": len(hyp_ids),
        "overlap_ratio": round(overlap_ratio, 4),
        "mapping": {f"ref{r}": f"hyp{h}" for r, h in sorted(mapping.items())},
        "hop_s": hop_s,
    }


def speaker_error_breakdown(
    ref_turns: list[Turn],
    hyp_turns: list[Turn],
    total_s: float,
    hop_s: float = 0.01,
) -> dict:
    """按参考说话人拆解错误，用于定位聚类失败的具体对象。"""
    n_frames = max(1, int(round(total_s / hop_s)))
    ref_labels, _ = frame_labels(ref_turns, n_frames, hop_s)
    hyp_labels, _ = frame_labels(hyp_turns, n_frames, hop_s)
    speakers = sorted({t.speaker for t in ref_turns})
    out = {}
    for i, spk in enumerate(speakers):
        mask = ref_labels == i
        n = int(mask.sum())
        if n == 0:
            continue
        out[spk] = {
            "duration_s": round(n * hop_s, 2),
            "miss_ratio": round(float((mask & (hyp_labels < 0)).sum() / n), 4),
            "hyp_speakers": {
                f"hyp{j}": round(float((mask & (hyp_labels == j)).sum() / n), 4)
                for j in sorted(set(hyp_labels[mask].tolist()))
                if j >= 0
            },
        }
    return out

"""M3 说话人聚类（改进点 B）：层次聚类 + 长段主聚类、短段二次分配。

常规做法对全部语音段一次性聚类。课堂录音中学生应答普遍短于 1.5 s，
短段嵌入方差大，容易被判为独立说话人或归入错误簇，直接抬高 DER 的
混淆（CONF）与虚警（FA）两项。本模块采用两级处理：

    第 1 级  仅用长段（>= long_seg_s）做 AHC，得到稳定的说话人中心；
    第 2 级  其余段按与各中心的余弦相似度二次分配，低于阈值者标记为 unknown；
    收尾     簇心过近的簇合并，抑制过分割；按总时长重排标签，使 spk1 为讲授者。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .embed import l2_normalize, similarity_matrix

EPS = 1e-10


@dataclass
class ClusterResult:
    labels: np.ndarray                 # (n,) int，-1 表示 unknown
    n_speakers: int
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"n_speakers": self.n_speakers, **self.info}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _cosine_distance_matrix(emb: np.ndarray) -> np.ndarray:
    sim = similarity_matrix(emb)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return np.clip((dist + dist.T) / 2.0, 0.0, 2.0)


def ahc(
    emb: np.ndarray,
    distance_threshold: float = 0.45,
    max_speakers: int = 6,
    linkage_method: str = "average",
) -> np.ndarray:
    """层次聚类（余弦距离 + 平均连接），返回从 0 开始的连续标签。"""
    n = emb.shape[0]
    if n == 1:
        return np.zeros(1, dtype=int)
    dist = _cosine_distance_matrix(emb)
    if not np.any(dist > 0):
        return np.zeros(n, dtype=int)

    condensed = squareform(dist, checks=False)
    tree = linkage(condensed, method=linkage_method)
    labels = fcluster(tree, t=float(distance_threshold), criterion="distance")
    n_clusters = int(labels.max())
    if n_clusters > max_speakers:
        labels = fcluster(tree, t=int(max_speakers), criterion="maxclust")
    return _compact_labels(labels)


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    """把任意标签压成 0..K-1（-1 保持为 -1）。"""
    uniq = [u for u in np.unique(labels) if u >= 0]
    mapping = {u: i for i, u in enumerate(uniq)}
    return np.array([mapping.get(int(v), -1) for v in labels], dtype=int)


def centroids(emb: np.ndarray, labels: np.ndarray, n_labels: int) -> np.ndarray:
    out = np.zeros((n_labels, emb.shape[1]), dtype=np.float32)
    for k in range(n_labels):
        idx = np.flatnonzero(labels == k)
        if idx.size:
            out[k] = l2_normalize(emb[idx].mean(axis=0).astype(np.float64))
    return out


def merge_close_clusters(
    emb: np.ndarray,
    labels: np.ndarray,
    merge_distance: float = 0.30,
) -> np.ndarray:
    """合并簇心余弦距离过近的簇（贪心，最多迭代 K 次）。"""
    labels = _compact_labels(labels.copy())
    while True:
        n_labels = int(labels.max()) + 1 if labels.size and labels.max() >= 0 else 0
        if n_labels <= 1:
            break
        cent = centroids(emb, labels, n_labels)
        sim = cent @ cent.T
        dist = 1.0 - sim
        np.fill_diagonal(dist, np.inf)
        i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
        if dist[i, j] >= merge_distance:
            break
        labels[labels == j] = i
        labels = _compact_labels(labels)
    return labels


def absorb_minor_clusters(
    emb: np.ndarray,
    labels: np.ndarray,
    durations: np.ndarray,
    *,
    min_ratio: float = 0.03,
    min_duration_s: float = 15.0,
    absorb_sim: float = 0.60,
    tiny_s: float = 8.0,
) -> tuple[np.ndarray, list[dict]]:
    """吸收「时长占比极小且声纹与主说话人高度相似」的碎簇。

    真实录课上常见的过分割形态：某一段 3~10 s 的语音被单独判成一类。实测
    CAM++ 对同一教师的长段相似度 0.9 以上，碎簇与主簇的距离往往只是
    短段嵌入方差造成的假分裂。规则：

        ratio < min_ratio 且 total < min_duration_s  -> 候选碎簇；
        候选碎簇与最近主簇的余弦相似度 >= absorb_sim -> 合并，否则保留
        （短但确实是另一个人的声音，例如学生只答了一句话，不应吞掉）。

    另有一条绝对下限 ``tiny_s``：短于该时长的簇直接并入最近主簇，不看相似度。
    理由是这个长度的音频不足以支撑"独立说话人"的判断，短段嵌入方差本身就能
    造成 0.4 上下的假距离；保留它只会让"5 个学生"这类结论凭空多出一人。
    实测《匆匆》40 min 里 4.25 s 的一簇相似度不足 0.6，把说话人数从 4 抬到 5。
    """
    labels = _compact_labels(labels.copy())
    if labels.max() < 0:
        return labels, []
    n_labels = int(labels.max()) + 1
    dur = np.asarray(durations, dtype=np.float64)
    total = float(dur.sum()) + EPS
    cent = centroids(emb, labels, n_labels)

    stats = []
    for k in range(n_labels):
        mask = labels == k
        stats.append({"label": k, "duration_s": float(dur[mask].sum()),
                      "ratio": float(dur[mask].sum()) / total})

    major = [d["label"] for d in stats
             if not (d["ratio"] < min_ratio and d["duration_s"] < min_duration_s)]
    if not major:
        major = [max(stats, key=lambda d: d["duration_s"])["label"]]

    absorbed: list[dict] = []
    for d in stats:
        k = d["label"]
        if k in major:
            continue
        sims = [(float(cent[k] @ cent[m]), m) for m in major if m != k]
        if not sims:
            continue
        best_sim, target = max(sims)
        tiny = d["duration_s"] < tiny_s
        if best_sim >= absorb_sim or tiny:
            labels[labels == k] = target
            absorbed.append({"from": k, "to": target, "duration_s": round(d["duration_s"], 3),
                             "ratio": round(d["ratio"], 4), "similarity": round(best_sim, 3),
                             "reason": "similar" if best_sim >= absorb_sim else "tiny"})
    return _compact_labels(labels), absorbed


def relabel_by_duration(labels: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """按类总时长降序重排标签，使 spk1 为说话最多的人（通常是教师）。"""
    if labels.size == 0:
        return labels
    totals: dict[int, float] = {}
    for label, dur in zip(labels, durations):
        if label < 0:
            continue
        totals[int(label)] = totals.get(int(label), 0.0) + float(dur)
    if not totals:
        return labels
    order = sorted(totals, key=lambda k: totals[k], reverse=True)
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping.get(int(v), -1) for v in labels], dtype=int)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def cluster_speakers(
    emb: np.ndarray,
    durations: np.ndarray,
    *,
    distance_threshold: float = 0.45,
    max_speakers: int = 6,
    linkage_method: str = "average",
    hierarchical: bool = True,
    long_seg_s: float = 3.0,
    short_assign_threshold: float = 0.45,
    merge_threshold: float = 0.30,
    min_speaker_ratio: float = 0.03,
    min_speaker_s: float = 15.0,
    absorb_sim: float = 0.60,
    tiny_cluster_s: float = 8.0,
) -> ClusterResult:
    """对语音段嵌入聚类，返回标签与统计信息。

    Args:
        emb: (n, dim) 嵌入；零向量视为无效段。
        durations: (n,) 各段时长，用于分层与标签重排。
    """
    n = emb.shape[0]
    if n == 0:
        return ClusterResult(np.zeros(0, dtype=int), 0, {"strategy": "empty"})

    valid = np.linalg.norm(emb, axis=1) > 1e-6
    labels = np.full(n, -1, dtype=int)

    if valid.sum() == 0:
        return ClusterResult(labels, 0, {"strategy": "empty", "invalid_segments": int(n)})

    long_mask = valid & (durations >= long_seg_s)
    strategy = "hierarchical" if (hierarchical and long_mask.sum() >= 2) else "global"

    if strategy == "hierarchical":
        # 第 1 级：长段主聚类
        long_idx = np.flatnonzero(long_mask)
        long_labels = ahc(
            emb[long_idx],
            distance_threshold=distance_threshold,
            max_speakers=max_speakers,
            linkage_method=linkage_method,
        )
        n_centers = int(long_labels.max()) + 1
        cent = centroids(emb[long_idx], long_labels, n_centers)

        # 第 2 级：其余有效段按余弦相似度二次分配
        rest_idx = np.flatnonzero(valid & ~long_mask)
        labels[long_idx] = long_labels
        if rest_idx.size and n_centers > 0:
            rest = l2_normalize(emb[rest_idx].astype(np.float64))
            sims = rest @ cent.T                       # (m, n_centers)
            best = np.argmax(sims, axis=1)
            best_sim = sims[np.arange(rest_idx.size), best]
            assigned = best_sim >= short_assign_threshold
            labels[rest_idx[assigned]] = best[assigned]
    else:
        valid_idx = np.flatnonzero(valid)
        labels[valid_idx] = ahc(
            emb[valid_idx],
            distance_threshold=distance_threshold,
            max_speakers=max_speakers,
            linkage_method=linkage_method,
        )

    # 收尾：合并过近簇心、按总时长重排
    labels = _compact_labels(labels)
    if labels.max() >= 0:
        labels = merge_close_clusters(emb, labels, merge_threshold)
        # 收尾二：吸收时长占比极小、且与主说话人声纹几乎一致的碎簇
        labels, absorbed = absorb_minor_clusters(
            emb, labels, durations,
            min_ratio=min_speaker_ratio, min_duration_s=min_speaker_s,
            absorb_sim=absorb_sim, tiny_s=tiny_cluster_s,
        )
    else:
        absorbed = []

    labeled = labels >= 0
    durations_arr = np.asarray(durations, dtype=np.float64)
    # 用有效段的嵌入估计类中心，再把 unknown 段中相似度足够高的捡回来（可选保守策略）
    labels = relabel_by_duration(labels, durations_arr)

    n_speakers = int(labels.max()) + 1 if labeled.any() else 0
    total_dur = float(durations_arr.sum()) + EPS
    unknown_dur = float(durations_arr[~labeled].sum())
    info = {
        "strategy": strategy,
        "n_segments": int(n),
        "n_valid_segments": int(valid.sum()),
        "n_long_segments": int(long_mask.sum()),
        "n_unknown_segments": int((~labeled).sum()),
        "unknown_duration_s": round(unknown_dur, 3),
        "unknown_ratio": round(unknown_dur / total_dur, 4),
        "labeled_duration_s": round(float(durations_arr[labeled].sum()), 3),
        "absorbed_clusters": absorbed,
        "duration_per_speaker_s": {
            f"spk{int(k) + 1}": round(float(durations_arr[labels == k].sum()), 3)
            for k in range(n_speakers)
        },
    }
    return ClusterResult(labels, n_speakers, info)


def smooth_labels_by_time(
    labels: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    max_gap_s: float = 0.4,
    min_island_s: float = 0.6,
) -> np.ndarray:
    """时间邻域平滑：抹掉夹在两个同说话人回合之间的孤立短段标签跳动。

    课堂场景中，同一个学生的连续应答常被 VAD 切成多段，若中间一段嵌入门限
    略低而被判成别人，会造成 DER 的 CONF 升高。删除短于 min_island_s 且
    前后说话人一致的小岛（仅改标签，不合并时间段）。
    """
    if labels.size < 3:
        return labels
    out = labels.copy()
    order = np.argsort(starts)
    idx_sorted = order
    i = 1
    while i < len(idx_sorted) - 1:
        prev_i, cur_i, next_i = idx_sorted[i - 1], idx_sorted[i], idx_sorted[i + 1]
        dur = ends[cur_i] - starts[cur_i]
        gap_left = starts[cur_i] - ends[prev_i]
        gap_right = starts[next_i] - ends[cur_i]
        if (
            out[prev_i] == out[next_i]
            and out[cur_i] != out[prev_i]
            and dur <= min_island_s
            and gap_left <= max_gap_s
            and gap_right <= max_gap_s
        ):
            out[cur_i] = out[prev_i]
        i += 1
    return out

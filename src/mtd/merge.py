"""把每窗各自的局部标签归并成全程说话人。

MTD 的标签是**匿名局部标签**：每窗从 ``S01`` 重新数，学生每换一个人也可能
开新号。实测两个 5 分钟窗口分别出 14 / 15 个标签，而现场只有两个人。所以
"标签"不能直接当角色用，必须归并。

归并办法（本文档的 P1 结论之一：**用声纹聚类，不要用时长**）：

1. 对每个段取 CAM++ 嵌入；
2. 全段做余弦二聚类（k=2，最远点初始化）；
3. 每个 ``(窗, 局部标签)`` 取它所有段按**时长加权**的多数簇，作为该标签的归属；
4. 簇按累计时长降序命名为 ``spk1`` / ``spk2``（``spk1`` 最长，沿用主流水线的
   命名约定，评测脚本默认 ``--teacher spk1``）。

第 3 步用"标签级多数"而不是"逐段独立判定"，是因为短段（<1.5 s）的嵌入本身
方差大；一次判定会影响整串段，反而稳。若某标签的多数份额 < 0.7，说明这个标签
内部就混了两个人（极少见），退回逐段判定。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parse import MTDSegment


def _l2(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-9)


def embed_segments(embedder, audio: np.ndarray, sample_rate: int,
                   segs: list[MTDSegment]) -> np.ndarray:
    """批量取声纹；过短/越界的段返回零向量（后续按无效处理）。"""
    spans = [(s.start, s.end) for s in segs]
    embs = np.asarray(embedder.embed(audio, sample_rate, spans), dtype=np.float64)
    if embs.ndim != 2 or embs.shape[0] != len(segs):
        raise ValueError(f"嵌入形状异常：{embs.shape}，期望 ({len(segs)}, d)")
    return _l2(embs)


def cluster_two(embs: np.ndarray, *, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """余弦二聚类，返回 (labels, centroids[2, d])；无效段标 -1。

    最远点初始化比随机稳：两人课堂的嵌入分布就是两团，取最远的一对当种子
    几乎总能落在两团里。
    """
    n = len(embs)
    valid = np.linalg.norm(embs, axis=1) > 1e-6
    labels = np.full(n, -1, dtype=int)
    if valid.sum() < 2:
        labels[valid] = 0
        c = embs[valid].mean(0, keepdims=True) if valid.any() else np.zeros((1, embs.shape[1]))
        return labels, np.repeat(c, 2, axis=0)

    idx = np.where(valid)[0]
    x = embs[idx]
    sim = x @ x.T
    # 最远点：与全体最不相似的那个，再找离它最远的
    first = int(np.argmin(sim.mean(1)))
    second = int(np.argmin(sim[first]))
    centers = np.stack([x[first], x[second]])

    for _ in range(iters):
        s = x @ centers.T
        lab = s.argmax(1)
        if len(set(lab.tolist())) < 2:
            break
        new = np.stack([_l2(x[lab == k].mean(0)) for k in (0, 1)])
        if np.allclose(new, centers, atol=1e-6):
            centers = new
            break
        centers = new
    s = x @ centers.T
    lab = s.argmax(1)
    labels[idx] = lab
    return labels, centers


@dataclass
class MergeReport:
    n_local_labels: int
    n_segments: int
    mapping: dict
    agreement: float          # 段级：与"标签多数"一致的份额（按时长加权）
    durations: dict
    centroid_cos: float
    method: str

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "n_local_labels": self.n_local_labels,
            "n_segments": self.n_segments,
            "agreement": round(float(self.agreement), 4),
            "centroid_cos": round(float(self.centroid_cos), 4),
            "durations": {k: round(float(v), 3) for k, v in self.durations.items()},
            "mapping": {f"w{w}:{lab}": f"c{c}" for (w, lab), c in sorted(self.mapping.items())},
        }


def _by_duration(segs: list[MTDSegment]) -> MergeReport:
    """兜底：没有声纹时按标签累计时长切成两半（只在两人场景下勉强成立）。"""
    dur: dict[tuple[int, str], float] = {}
    for s in segs:
        dur[(s.window, s.local_label)] = dur.get((s.window, s.local_label), 0.0) + s.duration
    ordered = sorted(dur.items(), key=lambda kv: -kv[1])
    if len(ordered) < 2:
        for s in segs:
            s.label = "spk1"
        return MergeReport(len(dur), len(segs), {}, 1.0, {"spk1": sum(dur.values())}, 1.0, "duration")
    half = sum(dur.values()) / 2
    acc = 0.0
    mapping: dict[tuple[int, str], int] = {}
    for key, d in ordered:
        mapping[key] = 0 if acc < half else 1
        acc += d
    # 保证两个簇都非空
    if len(set(mapping.values())) < 2:
        mapping[ordered[-1][0]] = 1
    for s in segs:
        s.label = "spk1" if mapping[(s.window, s.local_label)] == 0 else "spk2"
    durations = {
        "spk1": sum(d for k, d in dur.items() if mapping[k] == 0),
        "spk2": sum(d for k, d in dur.items() if mapping[k] == 1),
    }
    return MergeReport(len(dur), len(segs), mapping, 1.0, durations, 0.0, "duration")


def merge_speaker_labels(
    segs: list[MTDSegment],
    embs: np.ndarray | None = None,
    *,
    unknown_max_cos: float = 0.0,
) -> MergeReport:
    """就地写 ``seg.label``，返回归并报告。"""
    if not segs:
        return MergeReport(0, 0, {}, 1.0, {}, 0.0, "empty")
    if embs is None or len(embs) != len(segs) or np.linalg.norm(embs, axis=1).max() < 1e-6:
        return _by_duration(segs)

    labels, centers = cluster_two(embs)
    valid = labels >= 0
    if valid.sum() < len(segs) * 0.5 or len(set(labels[valid].tolist())) < 2:
        return _by_duration(segs)

    # 簇按累计时长命名：时长最大 = spk1
    dur_c = {0: 0.0, 1: 0.0}
    for s, l in zip(segs, labels):
        if l >= 0:
            dur_c[int(l)] += s.duration
    order = sorted(dur_c, key=lambda k: -dur_c[k])
    rename = {order[0]: "spk1", order[1]: "spk2"}

    # 标签级多数（时长加权）
    per: dict[tuple[int, str], dict[int, float]] = {}
    for s, l in zip(segs, labels):
        if l < 0:
            continue
        key = (s.window, s.local_label)
        per.setdefault(key, {0: 0.0, 1: 0.0})[int(l)] += s.duration

    mapping: dict[tuple[int, str], int] = {}
    for key, votes in per.items():
        tot = votes[0] + votes[1]
        if tot <= 0:
            mapping[key] = 0
            continue
        best = max(votes, key=votes.get)
        share = votes[best] / tot
        mapping[key] = best if share >= 0.7 else -1   # -1 → 逐段判定

    agree_num = agree_den = 0.0
    for s, l in zip(segs, labels):
        key = (s.window, s.local_label)
        if s.duration <= 0:
            continue
        agree_den += s.duration
        if l >= 0 and mapping.get(key, -1) == int(l):
            agree_num += s.duration

    for s, l in zip(segs, labels):
        key = (s.window, s.local_label)
        pick = mapping.get(key, -1)
        if pick < 0:
            pick = int(l) if l >= 0 else 0
        s.label = rename[pick]

    # 第三类声音（片尾访谈、旁白）不该塞进两位主角。判据用"到最近簇心的余弦"：
    # 实测尾部访谈段 0.11–0.16，正常段中位 0.66、P5 0.35，区分度足够。
    n_unknown = 0
    if unknown_max_cos > 0:
        best_cos = (embs @ np.stack([centers[order[0]], centers[order[1]]]).T).max(axis=1)
        for s, b in zip(segs, best_cos):
            if b < unknown_max_cos:
                s.label = "unknown"
                n_unknown += 1

    durations = {"spk1": dur_c[order[0]], "spk2": dur_c[order[1]]}
    cos = float(centers[0] @ centers[1])
    return MergeReport(
        n_local_labels=len(per),
        n_segments=len(segs),
        mapping={k: v for k, v in mapping.items() if v >= 0},
        agreement=(agree_num / agree_den) if agree_den > 0 else 0.0,
        durations=durations,
        centroid_cos=cos,
        method="embed" + (f"+unknown{n_unknown}" if n_unknown else ""),
    )


def segment_margins(embs: np.ndarray, segs: list[MTDSegment]) -> np.ndarray:
    """每段到两簇心的余弦差，用作 ``speaker_conf``（与旧记录同口径统计量）。"""
    labels, centers = cluster_two(embs)
    if len(centers) < 2:
        return np.ones(len(embs), dtype=float)
    s = embs @ centers.T
    return np.abs(s[:, 0] - s[:, 1])

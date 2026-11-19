"""跨角色句拆分（speaker change detection inside an utterance）。

## 为什么需要它

L5 上还有 28 条句子（14.9%）"一句话里含两个人"，合计 286 s，中位 9.4 s。
典型形态是**老师布置任务、学生接着朗读**：VAD 只按静音切分块，师生之间
没有静音就不切，于是"他想起了师傅说过的话，读他想起了师傅说过的话"
被当成一个人说的。

这种句子在段落级评测上必然判错一边：按"覆盖最多的系统句"配对，一条横跨
两人的句子只能对一边。`scripts/diag_ceiling.py` 做过上限诊断——**把标签
直接换成真源角色，分段级正确率也只有 90.5%**，剩下 18 段全是这类边界损失。
所以 86.8% → 90% 的最后一段路，只能靠切句。

## 怎么切

句子内部按 `win_s` 滑窗（`hop_s` 步长）重算声纹，与各说话人质心比余弦，
得到每个窗"更像谁"。再找切点 t，使左右两段的主导说话人不同且各自证据足够：

    score(t) = (左段 A 优势) + (右段 B 优势)

取最大者，超过 `switch_margin` 才真的切。文本用 **词级时间戳**分配
（Paraformer 带 words），跨界词按中点归属。

## 保守规则

- 只处理 ≥ `min_split_s`（3.5 s）的句子：短句切完两段都太短，声纹不可靠；
- 每段 ≥ `min_part_s`（0.9 s）且至少 2 个词，避免切出"啊""嗯"这种碎片；
- 切完两段的文本都必须非空。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-9


@dataclass
class ResegResult:
    n_scanned: int = 0
    n_split: int = 0
    n_skipped_short: int = 0
    n_no_switch: int = 0
    splits: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "scanned": self.n_scanned,
            "split": self.n_split,
            "skipped_short": self.n_skipped_short,
            "no_switch": self.n_no_switch,
        }


def _l2(mat: np.ndarray) -> np.ndarray:
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), EPS)


def speaker_centroids(audio, sample_rate, utterances, embedder, *, min_seg_s: float = 3.0,
                      emb_cache: dict | None = None) -> dict[str, np.ndarray]:
    """按时长加权求每个说话人的质心（只用足够长的句子，避免噪声拉偏）。"""
    buckets: dict[str, list[tuple[int, float]]] = {}
    spans: list[tuple[float, float]] = []
    owners: list[tuple[str, int]] = []
    for i, u in enumerate(utterances):
        d = float(u.end) - float(u.start)
        if d < min_seg_s or u.speaker == "unknown":
            continue
        spans.append((float(u.start), float(u.end)))
        owners.append((u.speaker, len(spans) - 1))
    if not spans:
        return {}
    keys = [(round(s, 3), round(e, 3)) for s, e in spans]
    if emb_cache is None:
        emb = _l2(np.asarray(embedder.embed(audio, sample_rate, spans), dtype=np.float64))
    else:
        missing = [k for k in keys if k not in emb_cache]
        if missing:
            vecs = embedder.embed(audio, sample_rate, [k for k in missing])
            for k, v in zip(missing, np.asarray(vecs, dtype=np.float64)):
                emb_cache[k] = v
        emb = _l2(np.asarray([emb_cache[k] for k in keys], dtype=np.float64))
    for spk, row in owners:
        buckets.setdefault(spk, []).append((row, float(spans[row][1] - spans[row][0])))
    out: dict[str, np.ndarray] = {}
    for spk, items in buckets.items():
        rows = np.array([r for r, _ in items])
        w = np.array([d for _, d in items], dtype=np.float64)
        c = (emb[rows] * w[:, None]).sum(0)
        n = float(np.linalg.norm(c))
        if n > EPS:
            out[spk] = c / n
    return out


def _window_embeddings(audio, sr, start: float, end: float, win_s: float, hop_s: float):
    starts, spans = [], []
    t = start
    while t + win_s <= end + 1e-6:
        spans.append((t, t + win_s))
        starts.append(t)
        t += hop_s
    if not spans:                      # 句子比窗还短：整句当一个窗
        return np.array([0.5 * (start + end)]), [(start, end)]
    return np.array(starts), spans


def resegment_by_speaker(
    audio: np.ndarray,
    sample_rate: int,
    utterances: list,
    embedder,
    centroids: dict[str, np.ndarray] | None = None,
    *,
    win_s: float = 2.0,
    hop_s: float = 0.4,
    min_split_s: float = 3.5,
    min_part_s: float = 0.9,
    switch_margin: float = 0.10,
) -> ResegResult:
    """对跨角色句做句内说话人变更点检测并原地拆分 `utterances`。

    返回结果里的 `splits` 可审计（切点、左右段标签、两侧证据强度）。
    """
    from ..metrics.teaching import Utterance

    result = ResegResult()
    if not utterances:
        return result
    if centroids is None:
        centroids = speaker_centroids(audio, sample_rate, utterances, embedder)
    names = list(centroids)
    if len(names) < 2:
        return result
    mat = np.vstack([centroids[s] for s in names])

    new_list: list = []
    span_s = len(audio) / float(sample_rate)
    for u in utterances:
        dur = float(u.end) - float(u.start)
        if dur < min_split_s or u.speaker == "unknown":
            if dur < min_split_s:
                result.n_skipped_short += 1
            new_list.append(u)
            continue
        result.n_scanned += 1

        win_starts, spans = _window_embeddings(audio, sample_rate, float(u.start),
                                              float(u.end), win_s, hop_s)
        if len(spans) < 2:
            new_list.append(u)
            continue
        spans = [(max(0.0, s), min(span_s, e)) for s, e in spans]
        emb = _l2(np.asarray(embedder.embed(audio, sample_rate, spans), dtype=np.float64))
        sims = emb @ mat.T                     # (n_win, n_spk)

        best = None
        n = len(spans)
        for k in range(1, n):
            left = sims[:k].mean(0)
            right = sims[k:].mean(0)
            for a in range(len(names)):
                for b in range(len(names)):
                    if a == b:
                        continue
                    score = float((left[a] - left[b]) + (right[b] - right[a]))
                    if best is None or score > best[0]:
                        best = (score, k, a, b)
        if best is None:
            new_list.append(u)
            continue
        score, k, a, b = best
        # 切点取第一个"右段窗"的中心：窗起点会系统性偏早半个窗（2 s 窗偏 1 s）
        cut = float(0.5 * (spans[k][0] + spans[k][1]))
        left_lab, right_lab = names[a], names[b]
        if (score < switch_margin or cut - u.start < min_part_s
                or u.end - cut < min_part_s or right_lab == u.speaker and left_lab == u.speaker):
            result.n_no_switch += 1
            new_list.append(u)
            continue

        words = list(getattr(u, "words", []) or [])
        left_words = [w for w in words
                      if (0.5 * (w.get("start", 0) + w.get("end", 0))) < cut]
        right_words = [w for w in words
                       if (0.5 * (w.get("start", 0) + w.get("end", 0))) >= cut]
        left_text = "".join(w.get("text", "") for w in left_words)
        right_text = "".join(w.get("text", "") for w in right_words)
        if len(left_words) < 2 or len(right_words) < 2 or not left_text or not right_text:
            result.n_no_switch += 1
            new_list.append(u)
            continue

        left_end = float(left_words[-1].get("end", cut))
        right_start = float(right_words[0].get("start", cut))
        new_list.append(Utterance(
            index=int(getattr(u, "index", len(new_list))),
            start=float(u.start), end=left_end, text=left_text,
            speaker=left_lab, confidence=float(getattr(u, "confidence", 1.0)),
            is_question=bool(getattr(u, "is_question", False)),
            self_question=bool(getattr(u, "self_question", False)),
            speaker_conf=float(getattr(u, "speaker_conf", 1.0)),
            words=left_words,
        ))
        new_list.append(Utterance(
            index=int(getattr(u, "index", len(new_list))) + 10000,
            start=right_start, end=float(u.end), text=right_text,
            speaker=right_lab, confidence=float(getattr(u, "confidence", 1.0)),
            is_question=bool(getattr(u, "is_question", False)),
            self_question=bool(getattr(u, "self_question", False)),
            speaker_conf=float(getattr(u, "speaker_conf", 1.0)),
            words=right_words,
        ))
        result.n_split += 1
        result.splits.append({
            "start": round(float(u.start), 2),
            "end": round(float(u.end), 2),
            "cut": round(cut, 2),
            "old": u.speaker,
            "left": left_lab,
            "right": right_lab,
            "score": round(score, 4),
            "left_text": left_text[:40],
            "right_text": right_text[:40],
        })

    if result.n_split:
        # 切分改变了句数，index 必须重排：右半段临时用 +10000 只是为了避免
        # 与左半段撞号，落到产物里就该是 0..N-1 的连续编号。
        new_list.sort(key=lambda u: float(u.start))
        for i, u in enumerate(new_list):
            try:
                u.index = i
            except Exception:      # pragma: no cover - 只读实现不该出现
                pass
        utterances[:] = new_list
    return result

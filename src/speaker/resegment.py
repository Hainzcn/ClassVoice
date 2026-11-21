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
得到每个窗的候选说话人。两侧各自需要有足够多的窗口支持不同说话人，
随后在靠近变更点的字词边界上，对两侧音频再做一次声纹核对。

## 保守规则

- 只处理 ≥ `min_split_s`（3.5 s）的句子：短句切完两段都太短，声纹不可靠；
- 每段 ≥ `min_part_s`（0.9 s）且至少 2 个词，避免切出"啊""嗯"这种碎片；
- 切完两段的文本都必须非空。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

EPS = 1e-9


@dataclass
class ResegResult:
    n_scanned: int = 0
    n_split: int = 0
    n_skipped_short: int = 0
    n_no_switch: int = 0
    splits: list[dict] = field(default_factory=list)
    split_spans: set[tuple[float, float]] = field(default_factory=set)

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


def _windows(start: float, end: float, win_s: float, hop_s: float) -> list[tuple[float, float]]:
    spans = []
    t = start
    while t + win_s <= end + 1e-6:
        spans.append((t, t + win_s))
        t += hop_s
    return spans


def _pause_parts(words, embedder, audio, sample_rate, centroids, *,
                 pause_s, min_part_s, min_similarity, margin):
    """Classify pause-delimited groups together, allowing A → B → A."""
    from ..metrics.teaching import PUNCT_LEADING, count_chars

    cuts = [0]
    for i in range(1, len(words)):
        if (words[i]["text"].strip().lstrip(PUNCT_LEADING)
                and words[i]["start"] - words[i - 1]["end"] >= pause_s):
            cuts.append(i)
    if len(cuts) < 2:
        return []
    cuts.append(len(words))
    groups = [words[lo:hi] for lo, hi in zip(cuts, cuts[1:])]
    spans = [(part[0]["start"], part[-1]["end"]) for part in groups]
    if any(hi - lo < min_part_s or count_chars("".join(w["text"] for w in part)) < 2
           for (lo, hi), part in zip(spans, groups)):
        return []

    sims = _l2(np.asarray(embedder.embed(audio, sample_rate, spans), dtype=np.float64)) @ centroids.T
    winners = sims.argmax(axis=1)
    top = sims[np.arange(len(winners)), winners]
    second = np.partition(sims, -2, axis=1)[:, -2]
    if len(set(winners)) < 2:
        return []

    confident = (top >= min_similarity) & (top - second >= margin)
    if not confident.all():
        # A reliable return to the same voice can separate an intervening turn
        # even if two other clusters compete for its identity.
        if len(winners) != 3 or winners[0] != winners[2] or not (confident[0] and confident[2]):
            return []
        if (winners[1] == winners[0] or top[1] < min_similarity
                or top[1] - sims[1, winners[0]] < 2 * margin):
            return []
        if top[1] - second[1] < margin / 2:
            winners[1], top[1] = -1, 0.0

    merged: list[tuple[list[dict], int, float]] = []
    for group, winner, sim in zip(groups, winners, top):
        if merged and merged[-1][1] == winner:
            previous, _, previous_sim = merged.pop()
            merged.append((previous + group, int(winner), float(min(previous_sim, sim))))
        else:
            merged.append((group, int(winner), float(sim)))
    return merged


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
    min_similarity: float = 0.45,
    pause_s: float = 0.65,
    min_pause_part_s: float = 0.60,
    pause_margin: float = 0.10,
    question_particles: list[str] | None = None,
    question_prefixes: list[str] | None = None,
) -> ResegResult:
    """对跨角色句做句内说话人变更点检测并原地拆分 `utterances`。

    返回结果里的 `splits` 可审计（切点、左右段标签、两侧证据强度）。
    """
    from ..metrics.teaching import PUNCT_LEADING, count_chars, is_question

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
    audio_end = len(audio) / float(sample_rate)
    side_margin = switch_margin / 2

    def append_part(u, words, speaker, similarity, start, end):
        text = "".join(w["text"] for w in words).strip()
        new_list.append(replace(
            u, start=start, end=end, speaker=speaker, text=text, words=words,
            speaker_conf=round(float(np.clip(similarity, 0.0, 1.0)), 4),
            is_question=is_question(text, question_particles, question_prefixes),
            self_question=False,
            word_spans=[w for w in u.word_spans if start <= w["start"] and w["end"] <= end],
        ))
        result.split_spans.add((start, end))

    for u in utterances:
        dur = u.end - u.start
        if dur < min_split_s:
            result.n_skipped_short += 1
            new_list.append(u)
            continue

        words = u.words
        if len(words) < 4 or "".join(w["text"] for w in words).strip() != u.text:
            new_list.append(u)
            continue

        result.n_scanned += 1
        groups = _pause_parts(words, embedder, audio, sample_rate, mat,
                              pause_s=pause_s, min_part_s=min_pause_part_s,
                              min_similarity=min_similarity, margin=pause_margin)
        if groups:
            for part, winner, similarity in groups:
                speaker = names[winner] if winner >= 0 else "unknown"
                append_part(u, part, speaker, similarity, part[0]["start"], part[-1]["end"])
            result.n_split += 1
            result.splits.append({
                "start": round(u.start, 3), "end": round(u.end, 3), "old": u.speaker,
                "method": "pause",
                "parts": [
                    {"start": round(part[0]["start"], 3), "end": round(part[-1]["end"], 3),
                     "speaker": names[winner] if winner >= 0 else "unknown",
                     "similarity": round(similarity, 4),
                     "text": "".join(w["text"] for w in part).strip()}
                    for part, winner, similarity in groups
                ],
            })
            continue

        spans = _windows(max(0.0, u.start), min(audio_end, u.end), win_s, hop_s)
        if len(spans) < 4:
            result.n_no_switch += 1
            new_list.append(u)
            continue
        sims = _l2(np.asarray(embedder.embed(audio, sample_rate, spans), dtype=np.float64)) @ mat.T
        winners = sims.argmax(axis=1)
        best = None
        for k in range(2, len(spans) - 1):
            left = sims[:k].mean(0)
            right = sims[k:].mean(0)
            a, b = int(left.argmax()), int(right.argmax())
            if a == b or min(left[a], right[b]) < min_similarity:
                continue
            if (np.count_nonzero(winners[:k] == a) <= k / 2
                    or np.count_nonzero(winners[k:] == b) <= (len(spans) - k) / 2):
                continue
            left_gain = left[a] - np.partition(left, -2)[-2]
            right_gain = right[b] - np.partition(right, -2)[-2]
            if min(left_gain, right_gain) < side_margin:
                continue
            cut = 0.25 * sum((*spans[k - 1], *spans[k]))
            if min(cut - u.start, u.end - cut) < min_part_s:
                continue
            score = float(left_gain + right_gain)
            if best is None or score > best[0]:
                best = (score, cut, a, b)

        if best is None:
            result.n_no_switch += 1
            new_list.append(u)
            continue

        score, cut, a, b = best
        boundaries = []
        for i in range(1, len(words)):
            if not words[i]["text"].strip() or words[i]["text"].lstrip()[0] in PUNCT_LEADING:
                continue
            left_end, right_start = float(words[i - 1]["end"]), float(words[i]["start"])
            gap = right_start - left_end
            distance = abs(cut - (left_end + right_start) / 2)
            if gap < -EPS or distance > max(0.4, hop_s):
                continue
            if min(left_end - u.start, u.end - right_start) < min_part_s:
                continue
            boundaries.append((distance - min(gap, hop_s) / 2, i))

        if not boundaries:
            result.n_no_switch += 1
            new_list.append(u)
            continue

        _, i = min(boundaries)
        left_words, right_words = words[:i], words[i:]
        left_text = "".join(w["text"] for w in left_words).strip()
        right_text = "".join(w["text"] for w in right_words).strip()
        left_end, right_start = float(left_words[-1]["end"]), float(right_words[0]["start"])
        if min(count_chars(left_text), count_chars(right_text)) < 2:
            result.n_no_switch += 1
            new_list.append(u)
            continue

        check_spans = [(max(0.0, u.start, left_end - win_s), left_end),
                       (right_start, min(audio_end, u.end, right_start + win_s))]
        check = _l2(np.asarray(embedder.embed(audio, sample_rate, check_spans), dtype=np.float64)) @ mat.T
        if (tuple(check.argmax(axis=1)) != (a, b) or min(check[0, a], check[1, b]) < min_similarity
                or np.min(np.diff(np.partition(check, -2, axis=1)[:, -2:], axis=1)) < side_margin):
            result.n_no_switch += 1
            new_list.append(u)
            continue

        append_part(u, left_words, names[a], check[0, a], u.start, left_end)
        append_part(u, right_words, names[b], check[1, b], right_start, u.end)
        result.n_split += 1
        result.splits.append({
            "start": round(u.start, 3),
            "end": round(u.end, 3),
            "cut": round((left_end + right_start) / 2, 3),
            "old": u.speaker,
            "left": names[a],
            "right": names[b],
            "score": round(score, 4),
            "left_similarity": round(float(check[0, a]), 4),
            "right_similarity": round(float(check[1, b]), 4),
            "left_text": left_text[:40],
            "right_text": right_text[:40],
        })

    if result.n_split:
        new_list.sort(key=lambda u: u.start)
        for i, u in enumerate(new_list):
            u.index = i
        utterances[:] = new_list
    return result

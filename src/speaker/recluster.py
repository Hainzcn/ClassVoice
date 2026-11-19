"""句级重聚（sentence-level relabeling）。

## 为什么需要它

现在聚类发生在 **VAD 分块单元**上（≤10 s）。单元嵌入一错，它覆盖的那十几秒
时间轴就整段"翻面"——L5《二泉映月》1197 s 前后 36 s 整段被判给学生，就是这么来的。
句级重聚不再相信单元标签，改为**逐句重算嵌入**、与各簇心比余弦，只对
"离谁都近"或"离谁都远"的句子重新赋标签。

## 判定规则

对每条时长 ≥ `min_seg_s` 的句子：

    top1 - top2 < margin      -> 两个簇分不开，按 top1 重判（默认 0.08）
    top1 < sim_floor          -> 与本簇也不像，按 top1 重判（默认 0.45）

短句（< `min_seg_s`，默认 1.5 s）嵌入不稳，不参与重判，沿用它所在时间邻域的
标签——这正是"短句嵌入方差本身就有 0.4 上下假距离"那条教训。

## 可审计

所有改动写进 `recluster_log.json`（句 id、原标签、新标签、top1/top2 相似度），
报告里能写"共修正 N 句"而不是"整体变好了"。

另外两条保守规则，防止"改得更糟"：

1. **不消灭说话人**：重判后若某个说话人的总时长跌到 `min_cluster_s` 以下，
   撤销把他改走的那些句子（课堂上"学生只说了 20 秒"是合理的，直接改没不合理）。
2. **只改低置信**：margin 足够大且 top1 够像的句子一概不动，宁可漏改。

## 与时间轴的一致性

句级重判改了标签，`turns`（由分块单元合并而来）就和句子对不上了。
`turns_from_utterances()` 用重判后的句子重建时间轴，保证 RTTM、时长占比、
静音统计和转写用的是同一套标签。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..speaker.rttm import Turn

EPS = 1e-9
UNKNOWN = "unknown"


@dataclass
class ReclusterResult:
    n_checked: int = 0
    n_changed: int = 0
    n_skipped_short: int = 0
    n_reverted: int = 0
    n_guarded: int = 0      # 因"孤立交替"证据不足而放弃的改动
    changes: list[dict] = field(default_factory=list)
    centroids: dict[str, list[float]] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "checked": self.n_checked,
            "changed": self.n_changed,
            "skipped_short": self.n_skipped_short,
            "reverted": self.n_reverted,
            "guarded": self.n_guarded,
        }


def turns_from_utterances(
    utterances,
    *,
    max_gap_s: float = 0.35,
    min_turn_s: float = 0.15,
) -> list[Turn]:
    """用（重判后的）句子重建回合时间轴。

    相邻句子同标签且间隔 ≤ max_gap_s 时合并。之所以不沿用分块单元的回合：
    重判改的就是单元标签，两者混用会让 RTTM 与转写互相矛盾。
    """
    turns: list[Turn] = []
    cur: Turn | None = None
    for utt in sorted(utterances, key=lambda u: u.start):
        if utt.speaker == UNKNOWN:
            continue
        if cur is not None and cur.speaker == utt.speaker and utt.start - cur.end <= max_gap_s:
            cur.end = max(cur.end, utt.end)
        else:
            if cur is not None:
                turns.append(cur)
            cur = Turn(start=float(utt.start), end=float(utt.end), speaker=utt.speaker)
    if cur is not None:
        turns.append(cur)
    return [t for t in turns if t.duration >= min_turn_s]


def _l2(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norm, EPS)


def relabel_by_centroid(
    audio: np.ndarray,
    sample_rate: int,
    utterances,
    embedder,
    *,
    margin: float = 0.08,
    sim_floor: float = 0.45,
    switch_margin: float = 0.10,
    min_seg_s: float = 1.5,
    centroid_min_seg_s: float = 3.0,
    min_cluster_s: float = 10.0,
    guard_isolated: bool = True,
    isolated_switch_margin: float = 0.25,
    isolated_sim_cur: float = 0.50,
) -> ReclusterResult:
    """逐句重算嵌入并与簇心比较，对低置信句重赋标签（原地修改 utterances）。"""
    result = ReclusterResult()
    if not utterances:
        return result

    speakers = sorted({u.speaker for u in utterances if u.speaker != UNKNOWN})
    if len(speakers) < 2:
        return result

    # --- 1. 逐句取音频切片 ---
    idx: list[int] = []
    durations: list[float] = []
    for i, utt in enumerate(utterances):
        if utt.speaker == UNKNOWN:
            continue
        lo = max(0, int(round(utt.start * sample_rate)))
        hi = min(len(audio), int(round(utt.end * sample_rate)))
        if hi - lo < int(0.2 * sample_rate):
            continue
        idx.append(i)
        durations.append((hi - lo) / float(sample_rate))
    if not idx:
        return result

    emb = np.asarray(embedder.embed(audio, sample_rate, [
        (max(0.0, utterances[i].start), min(len(audio) / sample_rate, utterances[i].end)) for i in idx
    ]), dtype=np.float64)
    emb = _l2(emb)
    durations_arr = np.asarray(durations, dtype=np.float64)

    # --- 2. 簇心：只用长句、按时长加权 ---
    name_to_col = {s: k for k, s in enumerate(speakers)}
    centroids = np.zeros((len(speakers), emb.shape[1]), dtype=np.float64)
    used = np.zeros(len(speakers), dtype=np.float64)
    for row, i in enumerate(idx):
        utt = utterances[i]
        if durations_arr[row] < centroid_min_seg_s:
            continue
        col = name_to_col.get(utt.speaker)
        if col is None:
            continue
        centroids[col] += emb[row] * durations_arr[row]
        used[col] += durations_arr[row]
    keep = used >= min_cluster_s
    if keep.sum() < 2:
        # 少于两个"够长"的簇，无从比较，直接放弃（不猜）
        return result
    centroids = _l2(centroids[keep])
    kept_names = [s for s, k in zip(speakers, keep) if k]
    kept_col = {name: k for k, name in enumerate(kept_names)}
    result.centroids = {
        name: [round(float(v), 5) for v in centroids[k]] for k, name in enumerate(kept_names)
    }

    # --- 3. 逐句判定 ---
    before = {u.speaker for u in utterances}
    ordered = sorted(range(len(utterances)), key=lambda k: utterances[k].start)
    pos_of = {k: p for p, k in enumerate(ordered)}
    sims = emb @ centroids.T
    pending: list[tuple[int, int, str, float, float, str]] = []
    for row, i in enumerate(idx):
        utt = utterances[i]
        if durations_arr[row] < min_seg_s:
            result.n_skipped_short += 1
            continue
        result.n_checked += 1
        order = np.argsort(sims[row])[::-1]
        top1, top2 = int(order[0]), int(order[1])
        s1, s2 = float(sims[row][top1]), float(sims[row][top2])
        best = kept_names[top1]
        col_cur = kept_col.get(utt.speaker)
        s_cur = float(sims[row][col_cur]) if col_cur is not None else 0.0

        reason = ""
        if best != utt.speaker:
            if s1 < sim_floor:
                reason = "low_similarity"          # 与本簇都不像，只能取最近的
            elif (s1 - s2) < margin:
                reason = "ambiguous"               # 两个簇分不开
            elif (s1 - s_cur) > switch_margin:
                # 最有判别力的一条：与"自己那一簇"明显不像、与另一簇明显更像。
                # 声纹局部翻面就是这种形态——原规则只救模糊句，救不了它。
                reason = "label_mismatch"
        if not reason:
            continue

        # 邻域一致性：把一句"夹在同类句子中间、自己也自成一类"的话翻面，
        # 等于抹平一次真实的师生交替。这种孤立翻面要更强证据：
        #   与本簇相似度已低到 < isolated_sim_cur，且新簇优势 > isolated_switch_margin。
        if guard_isolated:
            p = pos_of[i]
            prev_lab = utterances[ordered[p - 1]].speaker if p > 0 else None
            next_lab = utterances[ordered[p + 1]].speaker if p + 1 < len(ordered) else None
            isolated = (prev_lab == best and next_lab == best and utt.speaker != best)
            if isolated and not (s_cur < isolated_sim_cur and (s1 - s_cur) > isolated_switch_margin):
                result.n_guarded += 1
                continue

        pending.append((i, row, best, s1, s2, reason))

    # --- 4. 保护：不让某个说话人被改到消失 ---
    def _totals(labels: dict[int, str]) -> dict[str, float]:
        acc: dict[str, float] = {}
        for row, i in enumerate(idx):
            name = labels.get(i, utterances[i].speaker)
            acc[name] = acc.get(name, 0.0) + durations_arr[row]
        return acc

    provisional = {i: new for i, _, new, _, _, _ in pending}
    totals = _totals(provisional)
    lost = {name for name in before if name != UNKNOWN and totals.get(name, 0.0) < min_cluster_s}
    reverted = []
    if lost:
        keep_changes = []
        for item in pending:
            if utterances[item[0]].speaker in lost:
                reverted.append(item)
            else:
                keep_changes.append(item)
        pending = keep_changes
        result.n_reverted = len(reverted)

    # --- 5. 落地 + 留痕 ---
    for i, row, new, s1, s2, reason in pending:
        utt = utterances[i]
        old = utt.speaker
        utt.speaker = new
        result.n_changed += 1
        result.changes.append({
            "index": int(getattr(utt, "index", i)),
            "start": round(float(utt.start), 3),
            "end": round(float(utt.end), 3),
            "old": old,
            "new": new,
            "sim_top1": round(s1, 4),
            "sim_top2": round(s2, 4),
            "sim_cur": round(float(sims[row][kept_col[old]]) if old in kept_col else 0.0, 4),
            "reason": reason,
            "text": (utt.text or "")[:40],
        })
    return result

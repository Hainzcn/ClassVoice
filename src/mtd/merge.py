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

import re
from dataclasses import dataclass, field

import numpy as np

from .parse import MTDSegment

_CJK_ONLY = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]")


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


def merge_labeled(
    segs: list[MTDSegment],
    *,
    gap_s: float = 0.35,
    max_utterance_s: float = 25.0,
    embs: np.ndarray | None = None,
    same_voice_cos: float = 0.0,
    same_voice_min_s: float = 0.6,
) -> tuple[list[MTDSegment], list[list[int]]]:
    """在**已经打好标签**的段上合并：同角色、且间隔 ≤ ``gap_s`` 才并。

    这是 P1c 的第一层。``parse.merge_adjacent`` 在标签赋值之前跑，那时两边
    ``label`` 都是空串，判断恒真，于是跨说话人的相邻段也被并成一句——实测 382 个
    原始接缝里有 **111 个是"跨 local_label 且 gap ≤0.35 s"**，MTD 已经给出的人
    边界就这么被丢掉了，之后再靠声纹四道门去猜（P1b 的 25 处并句错全部落在这些
    被丢掉的位置上）。

    这里改成"先判人、再并句"：返回 (合并后的段, 每个合并段对应的原始下标)。

    ``same_voice_cos`` 是第二道回收：MTD 会把同一个人重新编号（每窗从 S01 起），
    两个标签都被映射成不同角色时就会在中间切一刀。若两段嵌入余弦 ≥ 该值、且都
    不短于 ``same_voice_min_s``，说明是**同一个嗓子的假换人**，并回前一段。
    0 表示关闭（默认，保持可 A/B）。

    ``label`` 为空（归并降级）时退回"全并"，与旧行为一致。
    """
    if not segs:
        return [], []
    order = sorted(range(len(segs)), key=lambda k: (segs[k].start, segs[k].end))
    vecs = np.asarray(embs, dtype=float) if embs is not None else None
    out: list[MTDSegment] = []
    groups: list[list[int]] = []
    cur_vec: np.ndarray | None = None
    for k in order:
        seg = segs[k]
        cur = out[-1] if out else None
        same_role = cur is not None and cur.label == seg.label
        same_voice = False
        if (
            cur is not None and not same_role and vecs is not None
            and same_voice_cos > 0 and cur_vec is not None
            and seg.duration >= same_voice_min_s
            and segs[groups[-1][-1]].duration >= same_voice_min_s
        ):
            v = vecs[k]
            nv = float(np.linalg.norm(v)) * float(np.linalg.norm(cur_vec))
            same_voice = nv > 1e-9 and float(v @ cur_vec) / nv >= same_voice_cos
        if (
            cur is not None
            and (same_role or same_voice)
            and abs(seg.start - cur.end) <= gap_s
            and (max(cur.end, seg.end) - cur.start) <= max_utterance_s
        ):
            cur.text = f"{cur.text}{seg.text}"
            cur.end = max(cur.end, seg.end)
            cur.confidence = min(cur.confidence, seg.confidence)
            cur.split_depth = max(cur.split_depth, seg.split_depth)
            groups[-1].append(k)
            cur_vec = vecs[k] if vecs is not None else None
        else:
            out.append(
                MTDSegment(
                    start=seg.start, end=seg.end, text=seg.text, label=seg.label,
                    local_label=seg.local_label, window=seg.window,
                    confidence=seg.confidence, split_depth=seg.split_depth,
                )
            )
            groups.append([k])
            cur_vec = vecs[k] if vecs is not None else None
    for s in out:
        s.n_chars = len(_CJK_ONLY.sub("", s.text))
    return out, groups


def aggregate(
    segs: list[MTDSegment],
    embs: np.ndarray,
    margins: np.ndarray | None,
    groups: list[list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """把段级嵌入/置信聚合到合并后的段。

    嵌入按**时长加权**再 L2 归一（长片贡献大，与 ``merge_speaker_labels`` 的口径一致）；
    置信取组内最小值（最不确定的那片代表整段）。
    """
    vecs = np.asarray(embs, dtype=float)
    n = len(groups)
    out_e = np.zeros((n, vecs.shape[1]), dtype=float)
    out_m = np.zeros(n, dtype=float)
    for i, idxs in enumerate(groups):
        w = np.asarray([max(1e-3, segs[j].duration) for j in idxs], dtype=float)
        out_e[i] = _l2((vecs[idxs] * w[:, None]).sum(0))
        out_m[i] = float(np.min(margins[idxs])) if margins is not None else 1.0
    return out_e, out_m


_PUNCT = "，。！？；、：,.!?;:…—"


def absorb_punct_fragments(segs: list[MTDSegment]) -> list[MTDSegment]:
    """把"纯标点"或"标点开头"的碎片并回相邻句。

    为什么需要：raw 原子的人边界切在字与字之间，``align`` 会把标点当成独立的一个
    "字"落进某个原子，于是出现只有「，」「？」的一行。评测口径里这类行算"系统多
    说的"，字幕里更难看。这里只搬字符、不改顺序，所以字符流与 CER 都不变。

    规则（保守）：
      1. 去标点后为空 → 整段并入**前**一句（没有前一句则并入后一句）；
      2. 以标点开头 → 把开头的标点串挪到前一句末尾；
      3. 合并不看角色（标点本身没有说话人），时间轴按并后的跨度取。
    """
    if len(segs) < 2:
        return list(segs)
    out = [
        MTDSegment(
            start=s.start, end=s.end, text=s.text, label=s.label,
            local_label=s.local_label, window=s.window, confidence=s.confidence,
            n_chars=s.n_chars, split_depth=s.split_depth,
        )
        for s in segs
    ]

    def _bare(t: str) -> str:
        return "".join(ch for ch in (t or "") if ch not in _PUNCT).strip()

    merged: list[MTDSegment] = []
    for s in out:
        if not s.text.strip():
            continue
        bare = _bare(s.text)
        if not bare and merged:
            # 纯标点：并到前一句（前一句可能也是纯标点，那就继续挂在它后面）
            merged[-1].text = merged[-1].text.rstrip() + s.text.strip()
            merged[-1].end = max(merged[-1].end, s.end)
            continue
        if not bare and not merged:
            merged.append(s)   # 首句就是标点：留着，下一句会把它当前缀
            continue
        # 标点开头：剥出来补到前一句末尾
        k = 0
        while k < len(s.text) and s.text[k] in _PUNCT:
            k += 1
        if k and k < len(s.text) and merged:
            merged[-1].text = merged[-1].text.rstrip() + s.text[:k]
            s.text = s.text[k:]
        merged.append(s)
    for s in merged:
        s.n_chars = len(_CJK_ONLY.sub("", s.text))
    return merged


def segment_margins(embs: np.ndarray, segs: list[MTDSegment]) -> np.ndarray:
    """每段到两簇心的余弦差，用作 ``speaker_conf``（与旧记录同口径统计量）。"""
    labels, centers = cluster_two(embs)
    if len(centers) < 2:
        return np.ones(len(embs), dtype=float)
    s = embs @ centers.T
    return np.abs(s[:, 0] - s[:, 1])

def tighten_to_words(segs: list[MTDSegment], seg_words: list[list[dict]]) -> int:
    """段边界按字级时间收紧，返回改动的段数。

    MTD 吐的段边界与主链字级时间戳常差 0.3–2 s：段说 108.4 s 才开始，字却在
    107.0 s 就发了。不收紧的话，并句用的 gap 是"MTD 边界之间的距离"，同一个
    人的一句话会被拆成两句（实测「孩子」+「们，匆什么意思？」按 MTD 边界隔
    1.5 s，字级真停顿是 0）；收紧后 gap 才是真停顿。

    相邻段的旧边界做钳制，防止收紧后两段交叉。
    """
    moved = 0
    for i, ws in enumerate(seg_words):
        if not ws:
            continue
        seg = segs[i]
        lo = min(float(w["start"]) for w in ws)
        hi = max(float(w["end"]) for w in ws)
        left = segs[i - 1].end if i > 0 else 0.0
        right = segs[i + 1].start if i + 1 < len(segs) else hi + 1.0
        new_start = min(max(lo, left), seg.end - 0.05)
        new_end = max(min(hi, right), new_start + 0.05)
        if abs(new_start - seg.start) > 0.02 or abs(new_end - seg.end) > 0.02:
            moved += 1
        seg.start = round(new_start, 3)
        seg.end = round(new_end, 3)
    return moved


# --------------------------------------------------------------------------- #
# 换人边界按停顿重对齐（P2 切分修正③）
# --------------------------------------------------------------------------- #
@dataclass
class SnapStats:
    """``snap_label_boundaries`` 的审计数据。

    - ``boundaries``  检查过的换人边界数（两侧都有字、标签都非空）
    - ``at_gap``      边界本来就落在 ≥ boundary_gap_s 的停顿上，无需动
    - ``moved``       真正滑动边界并重新分发字的次数
    - ``words_moved`` 移动的字数（含标点）
    - ``no_gap``      窗口内找不到合规停顿，弃权（真无缝接读，保持原状）
    - ``interleaved`` 两侧字时间交错（边界本来就乱），弃权
    """

    boundaries: int = 0
    at_gap: int = 0
    moved: int = 0
    words_moved: int = 0
    no_gap: int = 0
    interleaved: int = 0
    agree: int = 0            # 帧级投票与当前分发一致，无需动（Nemotron 层）
    no_evidence: int = 0      # 帧级证据不足（slot 指派失败/复核区无字），弃权
    detail: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "boundaries": self.boundaries,
            "at_gap": self.at_gap,
            "moved": self.moved,
            "words_moved": self.words_moved,
            "no_gap": self.no_gap,
            "interleaved": self.interleaved,
            "agree": self.agree,
            "no_evidence": self.no_evidence,
            "detail": self.detail[:60],
        }


def snap_label_boundaries(
    segs: list[MTDSegment],
    seg_words: list[list[dict]],
    *,
    window_s: float = 0.8,
    min_gap_s: float = 0.15,
    boundary_gap_s: float = 0.05,
    max_move_words: int = 4,
) -> SnapStats:
    """把落在连续语音里的换人边界滑到最近的字级停顿上，并重新分发边界字。

    根因：align 模式按"字中点落进哪个 MTD 原子"分发文本，而 MTD 的换人边界
    时间有 ±0.1–0.5 s 误差。边界切在连续语音中间时，边界处的 1–2 个字就漏给
    对面说话人（实测「男同|学」「非|常棒」「请|你」）。``tighten_to_words``
    只收紧段边界、不重分发字，修不了这一类。

    处方只依赖已有的字级时间戳（纯逻辑，零推理成本）：

    1. 对每个换人边界（相邻原子标签不同），看跨边界的字间停顿 ``g0``；
    2. ``g0 ≥ boundary_gap_s`` 说明边界已落在真实停顿上，不动；
    3. 否则在 ±``window_s`` 内找最近的字间停顿 ≥ ``min_gap_s``（同一个人说话
       时字间停顿 P95 ≈ 0.3 s，换人几乎必然伴随 ≥0.15 s 的停顿），把边界滑
       过去：左侧段拿停顿前的字，右侧段拿停顿后的字，文本按字重建；
    4. 最多滑 ``max_move_words`` 个字——要滑更远说明不是边界误差而是段级
       错标，本层不处理，弃权并留痕。

    弃权是安全行为：找不到合规停顿（无缝接读）或两侧字序交错时保持原状，
    与关闭本层等价。只动边界、不改标签判定，CER 逐字不变。
    """
    stats = SnapStats()
    order = sorted(range(len(segs)), key=lambda k: (segs[k].start, segs[k].end))
    for a, b in zip(order, order[1:]):
        if not segs[a].label or not segs[b].label or segs[a].label == segs[b].label:
            continue
        wa, wb = seg_words[a] if a < len(seg_words) else [], seg_words[b] if b < len(seg_words) else []
        if not wa or not wb:
            continue
        stats.boundaries += 1
        W = [(w, 0) for w in wa] + [(w, 1) for w in wb]
        W.sort(key=lambda x: float(x[0].get("start", 0.0)))
        sides = [s for _, s in W]
        if sides != sorted(sides):      # 只处理"左段在前、右段在后"的单调情形
            stats.interleaved += 1
            continue
        k = sides.count(0)              # 右侧第一个字在合并序列里的下标
        if k == 0 or k == len(W):
            continue
        g0 = float(W[k][0].get("start", 0.0)) - float(W[k - 1][0].get("end", 0.0))
        if g0 + 1e-6 >= boundary_gap_s:
            stats.at_gap += 1
            continue
        # 当前边界落在连续语音里 → 在窗口内找最近的可信停顿
        c = 0.5 * (float(W[k - 1][0].get("end", 0.0)) + float(W[k][0].get("start", 0.0)))
        best: tuple[float, int, float] | None = None
        lo = max(1, k - max_move_words)
        hi = min(len(W) - 1, k + max_move_words)
        for j in range(lo, hi):
            gs = float(W[j + 1][0].get("start", 0.0)) - float(W[j][0].get("end", 0.0))
            if gs + 1e-6 < min_gap_s:
                continue
            mid = 0.5 * (float(W[j][0].get("end", 0.0)) + float(W[j + 1][0].get("start", 0.0)))
            if abs(mid - c) > window_s:
                continue
            d = abs(mid - c)
            if best is None or d < best[0]:
                best = (d, j, gs)
        if best is None:
            stats.no_gap += 1
            continue
        j = best[1]
        gap = best[2]
        left = [w for w, _ in W[: j + 1]]
        right = [w for w, _ in W[j + 1:]]
        text_a = "".join(str(w.get("text", "")) for w in left).strip()
        text_b = "".join(str(w.get("text", "")) for w in right).strip()
        if not text_a or not text_b:
            stats.no_gap += 1
            continue
        stats.moved += 1
        stats.words_moved += abs((j + 1) - k)
        seg_words[a] = left
        seg_words[b] = right
        segs[a].text = text_a
        segs[b].text = text_b
        # 边界随字走：两端直接收到停顿两侧（不会交叉：left[-1].end < right[0].start）
        segs[a].end = round(float(left[-1].get("end", segs[a].end)), 3)
        segs[b].start = round(float(right[0].get("start", segs[b].start)), 3)
        stats.detail.append({
            "t": round(c, 2),
            "left": {"label": segs[a].label, "text": text_a[:20]},
            "right": {"label": segs[b].label, "text": text_b[:20]},
            "gap_s": round(gap, 3),
            "words_moved": abs((j + 1) - k),
        })
    return stats


def snap_label_boundaries_nemotron(
    segs: list[MTDSegment],
    seg_words: list[list[dict]],
    probs: np.ndarray,
    *,
    frame_step: float = 0.01,
    window_s: float = 1.0,
    ref_s: float = 1.5,
    guard_s: float = 0.15,
    min_conf: float = 0.10,
    max_move_words: int = 4,
    ref_ext_s: float = 1.5,
    active_thresh: float = 0.5,
    prox_s: float = 0.5,
    max_absorb: int = 2,
) -> SnapStats:
    """停顿证据不够时，用帧级分人概率裁决边界字归属（P2 切分修正④）。

    ``snap_label_boundaries`` 依赖字间停顿，但接读场景里 ForcedAligner 的字级
    时间常常首尾相接（同 1086.50 结束、学 1086.50 开始），根本没有可滑的停顿。
    本层改用 Nemotron 的 8 路帧级概率（10 ms 帧）直接问"这个字是谁在说"：

    1. 对每个换人边界，取两侧各自的稳定区（离边界 ``guard_s`` 之外、``ref_s``
       之内）求 8 路 slot 均值，指派 A/B 各自的 slot（与 ``nemotron.assign_slots``
       同思路，但参照区来自 MTD 已判好的标签段，不依赖 turns）；
    2. 复核区（±``window_s``）内的字逐个投票：``probs[帧][slotA] − probs[帧][slotB]``
       超过 ``min_conf`` 判 A、低于 −``min_conf`` 判 B，中间不表态；
    3. 在 ±``max_move_words`` 内找一个切点使"投错边的字"最少，平手取离当前位置
       最近者；只有错边字数严格变少才移动——投票与现状一致时不动。
    """
    stats = SnapStats()
    n_frames = len(probs)
    order = sorted(range(len(segs)), key=lambda k2: (segs[k2].start, segs[k2].end))
    for a, b in zip(order, order[1:]):
        if not segs[a].label or not segs[b].label or segs[a].label == segs[b].label:
            continue
        wa = seg_words[a] if a < len(seg_words) else []
        wb = seg_words[b] if b < len(seg_words) else []
        if not wa or not wb:
            continue
        stats.boundaries += 1
        W = [(w, 0) for w in wa] + [(w, 1) for w in wb]
        W.sort(key=lambda x: float(x[0].get("start", 0.0)))
        sides = [s for _, s in W]
        if sides != sorted(sides):
            stats.interleaved += 1
            continue
        k = sides.count(0)
        if k == 0 or k == len(W):
            continue
        c = 0.5 * (float(W[k - 1][0].get("end", 0.0)) + float(W[k][0].get("start", 0.0)))
        # 两侧稳定区做 slot 指派
        a0, a1 = max(0, int((c - ref_s) / frame_step)), int((c - guard_s) / frame_step)
        b0, b1 = int((c + guard_s) / frame_step), min(n_frames, int((c + ref_s) / frame_step))
        if a1 <= a0 or b0 >= b1 or a1 > n_frames or b0 < 0:
            stats.no_evidence += 1
            continue
        mA = probs[a0:a1].mean(0)
        mB = probs[b0:b1].mean(0)
        # 一侧参照区全静（轻声跟读整段被 Nemotron 失明，实测 1086.65–1088.00 s
        # 八路 ≈0）时，把该侧参照区沿自己的方向向外扩展再找活动；扩展后仍无
        # 活动才弃权。（A 侧向前、B 侧向后扩展，不能跨过边界染到对面。）
        if float(mA.max()) < active_thresh:
            e0 = max(0, int((c - ref_s - ref_ext_s) / frame_step))
            if e0 < a0:
                mA = probs[e0:a1].mean(0)
        if float(mB.max()) < active_thresh:
            e1 = min(n_frames, int((c + ref_s + ref_ext_s) / frame_step))
            if e1 > b1:
                mB = probs[b0:e1].mean(0)
        i, j = int(np.argmax(mA)), int(np.argmax(mB))
        if i == j or (mA[i] + mB[j] - mA[j] - mB[i]) <= 0:
            stats.no_evidence += 1
            continue

        def _wrong(m: int) -> int:
            """边界切在 W[m-1]|W[m] 时，复核区内投错边的字数（不表态的不计）。"""
            wrong = 0
            for t, v in zset.items():
                if v < 0:
                    continue
                if (t < m) != (v == 0):
                    wrong += 1
            return wrong

        # 复核区内的字逐个投票
        zset: dict[int, int] = {}
        for t, (w, _s) in enumerate(W):
            mid = 0.5 * (float(w.get("start", 0.0)) + float(w.get("end", 0.0)))
            if abs(mid - c) > window_s:
                continue
            f = int(mid / frame_step)
            if not (0 <= f < n_frames):
                continue
            v = float(probs[f][i] - probs[f][j])
            zset[t] = 0 if v > min_conf else (1 if v < -min_conf else -1)
        if not zset:
            stats.no_evidence += 1
            continue

        # 死区兜底：复核区内不表态、且紧贴边界的字，按"最近的活动语音"归属。
        # 接读场景里 Nemotron 对轻声跟读常整段失明（实测 1086.5–1088.4 s 八路
        # 全部 ≈0），但字级时间戳说明那里确实有人说话——把这类字交给时间上离得
        # 最近的活动区。每侧最多吸收 ``max_absorb`` 个字、活动区必须在 ``prox_s``
        # 内，防止长死区被整体吸到一侧。
        prox_s = min(prox_s, window_s)

        def _nearest_active(f_center: int, slot: int) -> float | None:
            span = int(prox_s / frame_step)
            best: float | None = None
            for f in range(max(0, f_center - span), min(n_frames, f_center + span + 1)):
                if probs[f][slot] >= active_thresh:
                    d = abs(f - f_center) * frame_step
                    if best is None or d < best:
                        best = d
            return best

        for side in (0, 1):
            idxs = range(k - 1, -1, -1) if side == 0 else range(k, len(W))
            absorbed = 0
            for t in idxs:
                if t not in zset or zset[t] != -1:
                    break          # 只吸收紧贴边界的连续"不表态"字
                w = W[t][0]
                mid = 0.5 * (float(w.get("start", 0.0)) + float(w.get("end", 0.0)))
                f = int(mid / frame_step)
                if not (0 <= f < n_frames):
                    break
                di = _nearest_active(f, i)
                dj = _nearest_active(f, j)
                if di is not None and (dj is None or di < dj):
                    zset[t] = 0
                elif dj is not None and (di is None or dj < di):
                    zset[t] = 1
                else:
                    break          # 周围真没有活动语音，保持不表态
                absorbed += 1
                if absorbed >= max_absorb:
                    break

        lo = max(1, k - max_move_words)
        hi = min(len(W) - 1, k + max_move_words)
        wrong_k = _wrong(k)
        best: tuple[int, int, int] | None = None   # (错边字数, 距离, 切点)
        for m in range(lo, hi + 1):
            w_m = _wrong(m)
            d = abs(m - k)
            if best is None or w_m < best[0] or (w_m == best[0] and d < best[1]):
                best = (w_m, d, m)
        if best is None or best[2] == k or best[0] >= wrong_k:
            stats.agree += 1
            continue
        m = best[2]
        left = [w for w, _ in W[:m]]
        right = [w for w, _ in W[m:]]
        text_a = "".join(str(w.get("text", "")) for w in left).strip()
        text_b = "".join(str(w.get("text", "")) for w in right).strip()
        if not text_a or not text_b:
            stats.no_evidence += 1
            continue
        stats.moved += 1
        stats.words_moved += abs(m - k)
        seg_words[a] = left
        seg_words[b] = right
        segs[a].text = text_a
        segs[b].text = text_b
        segs[a].end = round(float(left[-1].get("end", segs[a].end)), 3)
        segs[b].start = round(float(right[0].get("start", segs[b].start)), 3)
        stats.detail.append({
            "t": round(c, 2),
            "left": {"label": segs[a].label, "text": text_a[:20]},
            "right": {"label": segs[b].label, "text": text_b[:20]},
            "wrong_before": wrong_k,
            "wrong_after": best[0],
            "words_moved": abs(m - k),
        })
    return stats


@dataclass
class WordRepairStats:
    boundaries: int = 0
    repaired: int = 0
    chars_moved: int = 0
    no_split: int = 0      # 边界没切在词中间
    skipped: int = 0       # 切在词中间但守卫不过（碎片超限/含标点/不成句）
    detail: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "boundaries": self.boundaries,
            "repaired": self.repaired,
            "chars_moved": self.chars_moved,
            "no_split": self.no_split,
            "skipped": self.skipped,
            "detail": self.detail[:60],
        }


_PUNCT = "。！？；，、：…—\"'」』）】【《》"


def repair_split_words(
    segs: list[MTDSegment],
    seg_words: list[list[dict]],
    *,
    max_move_chars: int = 2,
    window_chars: int = 8,
) -> WordRepairStats:
    """换人边界词完整性修复（P2 切分修正⑤）。

    前两层（停顿 ③ / 帧级 ④）都救不了的场景：边界把一个**完整的词**切成
    两半——「非|常棒」（非常/棒）、「老|师好」（老师/好）。这类边界本来就
    落在停顿上（③ 不动），帧级证据又被轻声/拖尾带偏（④ 判不了），唯一可靠
    的信号是**词典**：课堂换人不可能共享一个词，边界切在词内部 ⇒ 必有一侧
    是漏字。

    修复规则（全部保守）：
    1. jieba（HMM 关，纯词典）分边界两侧 ±``window_chars`` 字的窗口，边界
       恰落在某词条内部才处理；
    2. 只支持「左尾碎片 → 右头」方向（实测漏字全是后一人的起读字漏给前一人）；
    3. 左碎片 ≤ ``max_move_chars`` 字、不含标点；
    4. 前一人去掉碎片后句子以标点收尾（漏字总发生在前一人句子说完之后——
       这一条挡掉真换人时的同形相邻字，如「好|好」）；
    5. 碎片的字数必须与字级 word 列表整词对齐（word 可能是多字 token，
       切在 token 中间说明窗口文本与字表错位，弃权）。
    """
    import jieba

    stats = WordRepairStats()
    order = sorted(range(len(segs)), key=lambda k2: (segs[k2].start, segs[k2].end))
    for a, b in zip(order, order[1:]):
        if not segs[a].label or not segs[b].label or segs[a].label == segs[b].label:
            continue
        wa = seg_words[a] if a < len(seg_words) else []
        wb = seg_words[b] if b < len(seg_words) else []
        if not wa or not wb:
            continue
        stats.boundaries += 1
        W = [(w, 0) for w in wa] + [(w, 1) for w in wb]
        W.sort(key=lambda x: float(x[0].get("start", 0.0)))
        sides = [s for _, s in W]
        if sides != sorted(sides):
            continue
        k = sides.count(0)
        if k == 0 or k == len(W):
            continue

        text_a = "".join(str(w.get("text", "")) for w in wa)
        text_b = "".join(str(w.get("text", "")) for w in wb)
        n_l = min(window_chars, len(text_a))
        n_r = min(window_chars, len(text_b))
        win = text_a[-n_l:] + text_b[:n_r]
        off = n_l
        # 边界必须落在某个词条内部（HMM 关掉，纯词典切分，结果确定）
        pos = 0
        hit: tuple[int, int, str] | None = None  # (start, end, token)
        for tok in jieba.cut(win, HMM=False):
            t0, t1 = pos, pos + len(tok)
            if t0 < off < t1:
                hit = (t0, t1, tok)
                break
            pos = t1
        if hit is None:
            stats.no_split += 1
            continue
        t0, t1, _tok = hit
        left_frag = win[t0:off]
        # 词被窗口边缘截断 → 碎片不完整，弃权
        if t0 == 0 and len(text_a) > window_chars:
            stats.skipped += 1
            continue
        if t1 == len(win) and len(text_b) > window_chars:
            stats.skipped += 1
            continue
        # 碎片必须是纯字词（标点被切不管；含标点的碎片不是漏字）
        if not left_frag or any(ch in _PUNCT for ch in left_frag):
            stats.skipped += 1
            continue
        if len(left_frag) > max_move_chars:
            stats.skipped += 1
            continue
        # 前一人去掉碎片后须以标点收尾（挡「好|好」式真换人同形字）
        rest = text_a[: len(text_a) - len(left_frag)]
        if rest and rest[-1] not in _PUNCT:
            stats.skipped += 1
            continue
        # 碎片字数须与 word 列表整词对齐
        need = len(left_frag)
        m = len(wa)
        acc = 0
        while m > 0 and acc < need:
            acc += len(str(wa[m - 1].get("text", "")))
            m -= 1
        if acc != need:
            stats.skipped += 1
            continue

        c = 0.5 * (float(W[k - 1][0].get("end", 0.0)) + float(W[k][0].get("start", 0.0)))
        left = wa[:m]
        right = wa[m:] + wb
        text_l = "".join(str(w.get("text", "")) for w in left).strip()
        text_r = "".join(str(w.get("text", "")) for w in right).strip()
        if not text_l or not text_r:
            stats.skipped += 1
            continue
        stats.repaired += 1
        stats.chars_moved += need
        seg_words[a] = left
        seg_words[b] = right
        segs[a].text = text_l
        segs[b].text = text_r
        segs[a].end = round(float(left[-1].get("end", segs[a].end)), 3)
        segs[b].start = round(float(right[0].get("start", segs[b].start)), 3)
        stats.detail.append({
            "t": round(c, 2),
            "before": [text_a[-14:], text_b[:14]],
            "after": [text_l[-14:], text_r[:14]],
            "chars_moved": need,
        })
    return stats


@dataclass
class RestoreStats:
    utts_cross: int = 0       # 触发回退的主链句数
    regions: int = 0          # 合并后的恢复区域数
    atoms_restored: int = 0   # 恢复为 MTD 原子文本的原子数
    atoms_cleared: int = 0    # 区域内但无原文/无语音能量、只能清空的原子数
    detail: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "utts_cross": self.utts_cross,
            "regions": self.regions,
            "atoms_restored": self.atoms_restored,
            "atoms_cleared": self.atoms_cleared,
            "detail": self.detail[:40],
        }


def _span_silent_frac(
    frame_db: np.ndarray, hop_s: float, start: float, end: float,
    thresh_db: float,
) -> float | None:
    """字跨度内低于 ``thresh_db`` 的能量帧占比；跨度覆盖不到帧时返回 None（不表态）。"""
    n = len(frame_db)
    f0, f1 = int(start / hop_s), int(-(-end // hop_s))  # ceil
    f0, f1 = max(0, f0), min(n, f1)
    if f1 <= f0:
        return None
    return float((frame_db[f0:f1] < thresh_db).mean())


def restore_cross_atom_utterances(
    segs: list[MTDSegment],
    seg_words: list[list[dict]],
    orig_texts: list[str],
    word_atom: list[int],
    word_utt: list[int],
    *,
    frame_db: np.ndarray,
    floor_db: float,
    hop_s: float = 0.1,
    min_group_words: int = 2,
    silence_margin_db: float = 8.0,
    silent_frac: float = 0.5,
    min_speech_db: float = 10.0,
) -> RestoreStats:
    """跨原子句回退（P2 切分修正⑥）：主链长句碾碎快速师生交替时，恢复 MTD 原子文本。

    病理签名（实测 120–133 s「连起来读一读/匆匆/再读/匆匆」）：主链 diarization
    没分开快速交替，把多条对话合成一条长句；其字级时间由能量铺设，会把字铺进
    **纯静音区**（实测「读一读」铺在 122.4–124.5，原始能量与帧级概率都证明
    122.0–123.1 无人说话）。align 按字中点分发，整句文本就分错了原子——而 MTD
    原子的时间、标签、文本（同配置 ASR 按原子音频整段解码）全是对的。

    触发（三个条件同时满足，宁缺勿滥）：
    1. 一条主链句的字落进 ≥2 个**标签不同**的原子（主链没分开交替的直接证据）；
    2. 少数派标签组 ≥ ``min_group_words`` 字（挡"句尾称呼斜出 1 字"的正常边界斜出）；
    3. 该句里有字**铺在能量静音里**（跨度内 ≥``silent_frac`` 的帧低于
       floor+``silence_margin_db``）——铺错的直接物证；轻声但有能量的字不算
       （避免误伤 ④ 层修好的轻声接读区）。铺错不挑标签组：实测「匆匆再读。
       匆匆。」的「读」铺在静音里但落在多数派组。

    动作：把被这类句污染的原子区间（相邻合并）恢复为 ``orig_texts`` 里的 MTD
    原子文本；原子峰值能量 ≥ floor+``min_speech_db`` 才恢复（MTD 的 ASR 会在
    静音原子上幻觉，如 305 s「天黑时我躺在床上」，能量守卫挡住它），否则清空。
    恢复的原子不带字级时间（seg_words 清空），下游边界层在无证据处自动弃权。
    """
    stats = RestoreStats()
    utt_atoms: dict[int, dict[int, int]] = {}
    for a, u in zip(word_atom, word_utt):
        if a is None or a < 0:
            continue
        m = utt_atoms.setdefault(int(u), {})
        m[a] = m.get(a, 0) + 1

    silenced_thresh = float(floor_db) + silence_margin_db
    ranges: list[list[int]] = []
    for u in sorted(utt_atoms):
        amap = utt_atoms[u]
        groups: dict[str, int] = {}
        for a, n in amap.items():
            lab = segs[a].label or ""
            if lab:
                groups[lab] = groups.get(lab, 0) + n
        if len(groups) < 2:
            continue
        if min(groups.values()) < min_group_words:
            continue
        # 全组扫"铺进静音"的字：铺错不挑组——实测 utt「匆匆再读。匆匆。」的「读」
        # 铺在静音里但落在多数派组（126.04–126.45 纯静音，真语音 126.5 才开始）
        has_silent = False
        for a, n in amap.items():
            for w in seg_words[a]:
                # 标点字不是语音（零宽、铺在哪都是静音），不作物证
                if not _CJK_ONLY.sub("", str(w.get("text", ""))):
                    continue
                frac = _span_silent_frac(frame_db, hop_s,
                                         float(w.get("start", 0.0)), float(w.get("end", 0.0)),
                                         silenced_thresh)
                if frac is not None and frac >= silent_frac:
                    has_silent = True
                    break
            if has_silent:
                break
        if not has_silent:
            continue
        stats.utts_cross += 1
        ranges.append([min(amap), max(amap)])

    if not ranges:
        return stats
    ranges.sort()
    merged = [ranges[0]]
    for lo, hi in ranges[1:]:
        if lo <= merged[-1][1] + 1:   # 相邻原子也并进同一混乱区
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    stats.regions = len(merged)

    for lo, hi in merged:
        atoms_info = []
        for k in range(lo, hi + 1):
            orig = (orig_texts[k] if k < len(orig_texts) else "").strip()
            n = len(frame_db)
            f0, f1 = max(0, int(segs[k].start / hop_s)), min(n, int(-(-segs[k].end // hop_s)))
            peak = float(frame_db[f0:f1].max()) if f1 > f0 else -120.0
            if orig and peak >= float(floor_db) + min_speech_db:
                segs[k].text = orig
                seg_words[k] = []
                stats.atoms_restored += 1
                atoms_info.append({"i": k, "label": segs[k].label, "text": orig[:20]})
            else:
                segs[k].text = ""
                seg_words[k] = []
                stats.atoms_cleared += 1
        stats.detail.append({
            "range": [lo, hi],
            "atoms": atoms_info,
        })
    return stats

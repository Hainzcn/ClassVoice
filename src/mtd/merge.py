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
from dataclasses import dataclass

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

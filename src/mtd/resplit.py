"""P1b：段内二次切分——把"老师问 + 学生答"从同一个 MTD 段里拆开。

为什么需要这一层：P1 实测（L6 精校真源）行级角色 85.9%，但**学生一侧从主链的
83.7% 掉到 76.8%**，缺口的形状很具体——MTD 常把"老师提问 + 学生短答"吐成一段
（两者间隔不到 0.35 s，``merge_adjacent`` 也把它们并成一句），整段只能给一个
角色，于是学生那句被判成老师。这类错误在 cpCER 上尤其致命：行级配对没对上，
整行都算错。

处方只依赖已经有的东西，不引入新模型：

1. ``align`` 模式已经把主链的**字级时间戳**落进每个段，所以段内字与字之间有
   真实的停顿信息；
2. 段内 ≥ ``min_pause_s``（默认 0.3 s）的停顿就是天然的换人边界——同一人连续
   说话时，实测字间停顿的 P95 只有 0.3 s 上下，真正靠得住的是第 3 步的声纹判定；
3. 在最大的那个停顿处对半切开，两半各取一次声纹，跟**两个角色的锚点**比余弦；
4. 只有"两半分属不同角色、且两半都够笃定"才真切。否则一律保持原段——乱切会把
   一行真源拆成两行系统输出，覆盖率与 CER 都会掉；
5. 切出来的半段还可以再切一刀（``max_depth``）：课堂上"生-师-生-师"四句挤进
   一段很常见，只切一刀会剩下"师+生"的混合段。

切完之后文本按字边界分开（不重新识别），时间取停顿中点，所以 CER 不受影响：
切分只是在同一批字上重画了边界。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .parse import MTDSegment

_CJK = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]")


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _chars(text: str) -> int:
    return len(_CJK.sub("", text or ""))


# --------------------------------------------------------------------------- #
# 纯逻辑（可单测，不需要 torch / 音频）
# --------------------------------------------------------------------------- #
def pick_pause(
    words: list[dict],
    *,
    min_pause_s: float = 0.4,
    max_pause_s: float = 4.0,
    min_half_s: float = 0.5,
    min_half_chars: int = 3,
) -> int | None:
    """在段内找最长的合规停顿，返回"切在 words[j] 之后"的 j；没有则 None。

    合规 = 停顿落在 [min_pause_s, max_pause_s]，且**两侧都够长**：各自至少
    ``min_half_s`` 秒语音、``min_half_chars`` 个字。两侧长度约束是防"切出一句
    '对。'"这种碎片——碎片单独成行会在行级评测里算作多出来的句子。
    """
    if not words or len(words) < 3:
        return None
    ws = sorted(words, key=lambda w: float(w.get("start", 0.0)))
    best: tuple[float, int] | None = None
    for j in range(len(ws) - 1):
        gap = float(ws[j + 1].get("start", 0.0)) - float(ws[j].get("end", 0.0))
        # 用 1e-6 容差：2.0-1.6 在浮点里是 0.3999999999999999，用严格 >= 会把
        # 恰好 0.4 s 的停顿判成不合格
        if gap + 1e-6 < min_pause_s or gap > max_pause_s:
            continue
        left_span = float(ws[j].get("end", 0.0)) - float(ws[0].get("start", 0.0))
        right_span = float(ws[-1].get("end", 0.0)) - float(ws[j + 1].get("start", 0.0))
        if left_span < min_half_s or right_span < min_half_s:
            continue
        left_chars = sum(_chars(w.get("text", "")) for w in ws[: j + 1])
        right_chars = sum(_chars(w.get("text", "")) for w in ws[j + 1:])
        if left_chars < min_half_chars or right_chars < min_half_chars:
            continue
        if best is None or gap > best[0]:
            best = (gap, j)
    return None if best is None else best[1]


def role_anchors(segs: list[MTDSegment], embs: np.ndarray) -> dict[str, np.ndarray]:
    """用已归并好的标签取每个角色的声纹锚点（按段求均值后 L2 归一）。"""
    out: dict[str, np.ndarray] = {}
    for role in ("spk1", "spk2"):
        idx = [i for i, s in enumerate(segs) if s.label == role and i < len(embs)]
        if not idx:
            continue
        v = np.asarray(embs)[idx].mean(0)
        if float(np.linalg.norm(v)) > 1e-9:
            out[role] = _l2(v)
    return out


def score_half(vec: np.ndarray, anchors: dict[str, np.ndarray]) -> tuple[str, float, float]:
    """返回 (最近角色, 到两锚点的余弦差, 最近锚点余弦)。"""
    cos = {k: float(_l2(vec) @ v) for k, v in anchors.items()}
    best = max(cos, key=cos.get)
    second = min(cos.values())
    return best, cos[best] - second, cos[best]


def decide_split(
    va: np.ndarray,
    vb: np.ndarray,
    anchors: dict[str, np.ndarray],
    *,
    min_cos: float = 0.30,
    min_margin: float = 0.08,
    current: str | None = None,
) -> tuple[str, str] | None:
    """两半是否该拆成两个人。返回 (label_a, label_b) 或 None。

    三个条件同时满足才拆：
    - 两半的最近角色不同（同一个人不用拆）；
    - 两半各自的余弦差都 ≥ ``min_margin``（都够笃定，不靠掷硬币）；
    - 两半到最近锚点的余弦都 ≥ ``min_cos``（没有跑出两人之外）；
    - 若给了 ``current``，至少有一半仍是它——两半都属于"另一个人"说明整段标错，
      那是归并层的问题，切一刀解决不了。
    """
    if len(anchors) < 2:
        return None
    la, ma, ca = score_half(va, anchors)
    lb, mb, cb = score_half(vb, anchors)
    if la == lb:
        return None
    if min(ma, mb) < min_margin:
        return None
    if min(ca, cb) < min_cos:
        return None
    if current is not None and current not in (la, lb):
        return None
    return la, lb


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
@dataclass
class ResplitStats:
    candidates: int = 0          # 段内有合规停顿的段数
    split: int = 0               # 真正切开的段数
    flipped: int = 0             # 第二半换了人的次数（典型：老师问 + 学生答）
    no_words: int = 0
    no_pause: int = 0
    same_speaker: int = 0
    low_conf: int = 0
    both_other: int = 0
    pairs: dict = field(default_factory=dict)   # "spk1->spk2": n
    detail: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "candidates": self.candidates,
            "split": self.split,
            "flipped": self.flipped,
            "skipped": {
                "no_words": self.no_words,
                "no_pause": self.no_pause,
                "same_speaker": self.same_speaker,
                "low_conf": self.low_conf,
                "both_other": self.both_other,
            },
            "pairs": dict(self.pairs),
            "detail": self.detail[:40],
        }


@dataclass
class _Item:
    """队列里的一段：带自己的字表、声纹和已切刀数。"""

    seg: MTDSegment
    words: list[dict]
    emb: np.ndarray
    margin: float
    depth: int


@dataclass
class ResplitResult:
    segs: list[MTDSegment]
    embs: np.ndarray
    margins: np.ndarray
    stats: ResplitStats


def _embed_spans(embedder, audio: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> np.ndarray:
    embs = np.asarray(embedder.embed(audio, sr, spans), dtype=np.float64)
    if embs.ndim != 2 or embs.shape[0] != len(spans):
        raise ValueError(f"嵌入形状异常：{embs.shape}，期望 ({len(spans)}, d)")
    n = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / np.maximum(n, 1e-9)


def resplit_on_pause(
    segs: list[MTDSegment],
    seg_words: list[list[dict]],
    audio: np.ndarray,
    sample_rate: int,
    embedder,
    *,
    anchors: dict[str, np.ndarray],
    embs: np.ndarray,
    margins: np.ndarray | None = None,
    min_pause_s: float = 0.4,
    max_pause_s: float = 4.0,
    min_half_s: float = 0.5,
    min_half_chars: int = 3,
    min_cos: float = 0.30,
    min_margin: float = 0.08,
    max_depth: int = 2,
) -> ResplitResult:
    """逐段检查，只在"两半判成不同人"处下刀；允许对半段再切一刀（多轮交替）。

    ``max_depth`` 是单个原始段最多能被切几刀。实测课堂上「生-师-生-师」四句挤在
    一段很常见，只切一刀会剩下"师+生"的混合段，档位停在 7 处；放到 2 刀才够。
    """
    stats = ResplitStats()
    if not segs or len(anchors) < 2:
        return ResplitResult(list(segs), np.asarray(embs), np.asarray(margins), stats)
    if margins is None:
        margins = np.ones(len(segs), dtype=float)
    embs = np.asarray(embs)

    def _mk(seg, words, emb, margin, depth):
        return _Item(seg=seg, words=words, emb=emb, margin=margin, depth=depth)

    pending = [
        _mk(seg, list(seg_words[i]) if i < len(seg_words) else [],
            embs[i] if i < len(embs) else np.zeros(1),
            float(margins[i]) if i < len(margins) else 1.0, 0)
        for i, seg in enumerate(segs)
    ]
    done: list[_Item] = []

    for _ in range(max_depth + 1):
        if not pending:
            break
        plans: dict[int, tuple] = {}
        for k, it in enumerate(pending):
            if len(it.words) < 3:
                stats.no_words += 1
                continue
            ws = sorted(it.words, key=lambda w: float(w.get("start", 0.0)))
            j = pick_pause(
                ws, min_pause_s=min_pause_s, max_pause_s=max_pause_s,
                min_half_s=min_half_s, min_half_chars=min_half_chars,
            )
            if j is None:
                stats.no_pause += 1
                continue
            stats.candidates += 1
            seg = it.seg
            cut = 0.5 * (float(ws[j].get("end", 0.0)) + float(ws[j + 1].get("start", 0.0)))
            cut = min(max(cut, seg.start + 0.1), seg.end - 0.1)
            span_a = (max(seg.start, float(ws[0].get("start", seg.start))),
                      min(seg.end, float(ws[j].get("end", cut))))
            span_b = (max(seg.start, float(ws[j + 1].get("start", cut))),
                      min(seg.end, float(ws[-1].get("end", seg.end))))
            if span_a[1] - span_a[0] < 0.2 or span_b[1] - span_b[0] < 0.2:
                stats.no_pause += 1
                continue
            text_a = "".join(str(w.get("text", "")) for w in ws[: j + 1]).strip()
            text_b = "".join(str(w.get("text", "")) for w in ws[j + 1:]).strip()
            if not text_a or not text_b:
                stats.no_pause += 1
                continue
            plans[k] = (j, cut, span_a, span_b, text_a, text_b, ws)

        if not plans:
            done.extend(pending)
            break

        keys = list(plans)
        spans = [plans[k][2] for k in keys] + [plans[k][3] for k in keys]
        vecs = _embed_spans(embedder, audio, sample_rate, spans)
        next_pending: list[_Item] = []
        for idx, k in enumerate(keys):
            it = pending[k]
            j, cut, span_a, span_b, text_a, text_b, ws = plans[k]
            va, vb = vecs[idx], vecs[idx + len(keys)]
            if float(np.linalg.norm(va)) < 1e-6 or float(np.linalg.norm(vb)) < 1e-6:
                stats.low_conf += 1
                done.append(it)
                continue
            la, ma, ca = score_half(va, anchors)
            lb, mb, cb = score_half(vb, anchors)
            if la == lb:
                stats.same_speaker += 1
                done.append(it)
                continue
            if min(ma, mb) < min_margin or min(ca, cb) < min_cos:
                stats.low_conf += 1
                done.append(it)
                continue
            cur = it.seg.label
            if cur not in (la, lb):
                stats.both_other += 1
                done.append(it)
                continue
            seg = it.seg
            a = MTDSegment(
                start=seg.start, end=round(cut, 3), text=text_a, label=la,
                local_label=seg.local_label, window=seg.window, confidence=seg.confidence,
                n_chars=_chars(text_a), split_depth=seg.split_depth + 1,
            )
            b = MTDSegment(
                start=round(cut, 3), end=seg.end, text=text_b, label=lb,
                local_label=seg.local_label, window=seg.window, confidence=seg.confidence,
                n_chars=_chars(text_b), split_depth=seg.split_depth + 1,
            )
            stats.split += 1
            if la == cur and lb != cur:
                stats.flipped += 1      # 典型"老师问 + 学生答"：尾巴换人
            key = f"{la}->{lb}" if la == cur else f"{cur}->{la}"
            stats.pairs[key] = stats.pairs.get(key, 0) + 1
            stats.detail.append({
                "t": round(float(seg.start), 2),
                "cut": round(float(cut), 2),
                "was": cur,
                "now": [la, lb],
                "chars": [a.n_chars, b.n_chars],
                "depth": it.depth + 1,
            })
            if it.depth + 1 < max_depth:
                next_pending.append(_mk(a, ws[: j + 1], va, _margin(va, anchors), it.depth + 1))
                next_pending.append(_mk(b, ws[j + 1:], vb, _margin(vb, anchors), it.depth + 1))
            else:
                done.append(_mk(a, ws[: j + 1], va, _margin(va, anchors), it.depth + 1))
                done.append(_mk(b, ws[j + 1:], vb, _margin(vb, anchors), it.depth + 1))

        used = set(keys)
        done.extend(it for k2, it in enumerate(pending) if k2 not in used)
        pending = next_pending

    done.sort(key=lambda it: (it.seg.start, it.seg.end))
    return ResplitResult(
        [it.seg for it in done],
        np.vstack([np.asarray(it.emb) for it in done]) if done else np.zeros((0, 1)),
        np.asarray([it.margin for it in done], dtype=float),
        stats,
    )


def _margin(vec: np.ndarray, anchors: dict[str, np.ndarray]) -> float:
    _, m, _ = score_half(vec, anchors)
    return float(min(1.0, max(0.0, m)))


__all__ = [
    "ResplitResult",
    "ResplitStats",
    "decide_split",
    "pick_pause",
    "resplit_on_pause",
    "role_anchors",
    "score_half",
]

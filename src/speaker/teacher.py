"""教师声纹模板：把"谁是老师"从**簇级投票**改成**逐句二分类**。

## 为什么要换问法

原做法是先聚成 N 个簇，再用时长/字数/称呼语的加权分挑出一个"教师簇"，其余
一律算学生。两个结构性弱点：

1. **稀释**：学生簇一多，教师簇在总分里的相对权重被摊薄（L5 上 `role_scores`
   教师 0.88 vs 学生 0.78，``teacher_role_margin`` 只有 0.10）；
2. **株连**：簇级映射一旦错，整簇十几分钟全错。而聚类是在 ≤10 s 的 VAD 单元上做的，
   教师被拆成两簇（L5：spk1 822 s / spk2 671 s，真教师约 1100 s）非常常见。

改成"先立教师模板、再逐句判"：模板是教师最长的一段声音，直接回答
"这句话像不像老师"，不经过簇。

## 上限诊断（`scripts/teacher_probe.py`，L5）

用真源的教师句做神谕模板，逐句比余弦：

    teacher n=103 mean=0.813   p5=0.647
    student n= 87 mean=0.469   p95=0.675

最佳单阈值 0.61 时**句级角色准确率 94.2%**；只看 ≥2 s 的句子是 96.6%，
≥3 s 是 97.5%。同期系统是 86.8%（分段级）。所以瓶颈确实不在声纹分辨率，
而在"簇级投票"这个决策结构本身。

## 流程

1. 播种：取现有教师簇（`metrics.summary.teacher`）里 ≥3 s 的句子，按时长加权
   求质心，作为初始模板；
2. 自洽迭代 2 轮：全库打分 -> 用 **Otsu 双峰阈值**切出"像老师的那一群" ->
   只用这群重建模板。Otsu 是自适应的，不写死 0.61 这种单课数字；
3. 定稿：逐句 sim 与最终阈值比，灰区（`±gray_margin`）不动，避免边界抖动；
4. 应用：sim 高 -> 改名为教师簇；原教师簇里 sim 低的 -> 改归"最像的非教师簇"
   （保留学生内部结构，DER 不被拖垮）。

三条保守规则（沿用句级重聚的教训）：短句不判、不消灭说话人、教师占比越界即回滚。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-9
UNKNOWN = "unknown"


@dataclass
class TeacherResult:
    teacher_label: str = ""
    threshold: float = 0.0
    n_checked: int = 0
    n_to_teacher: int = 0       # 非教师簇 -> 教师
    n_from_teacher: int = 0     # 教师簇 -> 非教师
    n_skipped_short: int = 0
    n_reverted: int = 0
    n_iter: int = 0
    similarity: float = 0.0     # 迭代收敛度（末轮模板余弦）
    teacher_ratio: float = 0.0  # 判定后教师占语音时长的比例
    changes: list[dict] = field(default_factory=list)
    template: np.ndarray | None = None       # 收敛后的教师声纹模板（便于诊断/复用）
    sims: dict[int, float] = field(default_factory=dict)   # 句 index -> 与模板余弦

    def summary(self) -> dict:
        return {
            "teacher": self.teacher_label,
            "threshold": round(self.threshold, 4),
            "checked": self.n_checked,
            "to_teacher": self.n_to_teacher,
            "from_teacher": self.n_from_teacher,
            "skipped_short": self.n_skipped_short,
            "reverted": self.n_reverted,
            "iters": self.n_iter,
            "template_stability": round(self.similarity, 4),
            "teacher_ratio": round(self.teacher_ratio, 4),
        }


def _l2(mat: np.ndarray) -> np.ndarray:
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), EPS)


def otsu_threshold(values: np.ndarray, bins: int = 64) -> float:
    """一维 Otsu：在双峰分布上找类间方差最大的切点。

    相似度是天然的"学生一群 / 教师一群"，比写死绝对阈值更能跨课迁移。
    样本太少（<12）或分布退化为单峰时返回 nan，由调用方走兜底常数。
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 12 or float(x.max() - x.min()) < 0.05:
        return float("nan")
    hist, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w = hist.astype(np.float64)
    if w.sum() <= 0:
        return float("nan")
    p = w / w.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    sigma = np.where(denom > 1e-12, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0.0)
    k = int(np.argmax(sigma))
    return float(centers[min(k, len(centers) - 1)])


def _weighted_centroid(emb: np.ndarray, durs: np.ndarray, sel: np.ndarray) -> np.ndarray | None:
    if not np.any(sel):
        return None
    w = durs[sel]
    if float(w.sum()) <= 0:
        return None
    c = (emb[sel] * w[:, None]).sum(0)
    n = float(np.linalg.norm(c))
    return None if n < EPS else c / n


def refine_teacher(
    audio: np.ndarray,
    sample_rate: int,
    utterances,
    embedder,
    *,
    seed_label: str | None = None,
    min_seg_s: float = 1.0,
    template_min_seg_s: float = 3.0,
    iters: int = 2,
    gray_margin: float = 0.05,
    thr_lo: float = 0.42,
    thr_hi: float = 0.86,
    fallback_thr: float = 0.60,
    min_cluster_s: float = 10.0,
    teacher_ratio_lo: float = 0.35,
    threshold: float | None = None,
    emb_cache: dict | None = None,
) -> TeacherResult:
    """逐句判定 teacher / 非 teacher 并原地改写 `utterances[i].speaker`。

    返回的 `TeacherResult.teacher_label` 是最终教师簇名（沿用播种簇名，
    以便下游 `metrics.summary.teacher` 与 RTTM 不需要额外对齐）。
    """
    result = TeacherResult()
    if not utterances:
        return result

    # --- 0. 播种 ---
    durs_all: dict[str, float] = {}
    for u in utterances:
        if u.speaker == UNKNOWN:
            continue
        durs_all[u.speaker] = durs_all.get(u.speaker, 0.0) + max(0.0, u.end - u.start)
    labels = sorted(durs_all, key=lambda s: durs_all[s], reverse=True)
    seed = seed_label if seed_label in durs_all else (labels[0] if labels else None)
    if seed is None:
        return result
    result.teacher_label = seed
    if len(labels) < 2:
        result.teacher_ratio = 1.0
        return result

    # --- 1. 逐句嵌入（只对 ≥min_seg_s 的句子，短句沿用原标签） ---
    spans: list[tuple[float, float]] = []
    idx: list[int] = []
    for i, u in enumerate(utterances):
        if u.speaker == UNKNOWN:
            continue
        lo = max(0.0, float(u.start))
        hi = min(len(audio) / float(sample_rate), float(u.end))
        if hi - lo < min_seg_s:
            result.n_skipped_short += 1
            continue
        spans.append((lo, hi))
        idx.append(i)
    if len(idx) < 6:
        return result

    # 嵌入缓存：调参扫网格时同一句要算十几遍，CAM++ 单段虽快（GPU ~60 ms），
    # 十几遍也要好几分钟。key 用 (起, 止) 三元组，跨调用复用。
    keys = [(round(lo, 3), round(hi, 3)) for lo, hi in spans]
    if emb_cache is None:
        emb = _l2(np.asarray(embedder.embed(audio, sample_rate, spans), dtype=np.float64))
    else:
        missing = [k for k in keys if k not in emb_cache]
        if missing:
            vecs = embedder.embed(audio, sample_rate, [k for k in missing])
            for k, v in zip(missing, np.asarray(vecs, dtype=np.float64)):
                emb_cache[k] = v
        emb = _l2(np.asarray([emb_cache[k] for k in keys], dtype=np.float64))
    durs = np.array([hi - lo for lo, hi in spans], dtype=np.float64)
    cur = np.array([utterances[i].speaker for i in idx])

    # --- 2. 自洽迭代：打分 -> Otsu 切 -> 重建模板 ---
    tmpl = _weighted_centroid(emb, durs, (cur == seed) & (durs >= template_min_seg_s))
    if tmpl is None:
        tmpl = _weighted_centroid(emb, durs, cur == seed)
    if tmpl is None:
        return result

    thr = fallback_thr
    prev = tmpl
    for it in range(max(1, iters)):
        sims = emb @ tmpl
        auto = otsu_threshold(sims)
        thr = float(np.clip(auto if np.isfinite(auto) else fallback_thr, thr_lo, thr_hi))
        sel = sims >= thr
        # 保护：切出来的"教师群"必须占足够时长，否则本轮不更新
        if float(durs[sel].sum()) < 0.15 * float(durs.sum()):
            sel = sims >= np.quantile(sims, 0.5)
        new = _weighted_centroid(emb, durs, sel)
        if new is None:
            break
        stability = float(new @ tmpl)
        tmpl, prev = new, tmpl
        result.n_iter = it + 1
        result.similarity = stability
        if stability > 0.9995:
            break

    sims = emb @ tmpl
    if threshold is not None:
        result.threshold = float(threshold)
    else:
        auto = otsu_threshold(sims)
        result.threshold = float(np.clip(auto if np.isfinite(auto) else fallback_thr, thr_lo, thr_hi))
    thr = result.threshold

    # --- 3. 非教师簇的质心（用于"从教师踢出去"的句子找归属） ---
    others = [s for s in labels if s != seed]
    other_cent = {}
    for s in others:
        c = _weighted_centroid(emb, durs, (cur == s) & (durs >= template_min_seg_s))
        if c is None:
            c = _weighted_centroid(emb, durs, cur == s)
        if c is not None:
            other_cent[s] = c
    other_names = list(other_cent)
    other_mat = (np.vstack([other_cent[s] for s in other_names])
                 if other_names else np.zeros((0, emb.shape[1])))

    # --- 4. 逐句判定（灰区不动） ---
    planned: list[tuple[int, str, str, float]] = []
    for row, i in enumerate(idx):
        utt = utterances[i]
        s = float(sims[row])
        if s >= thr + gray_margin:
            new = seed
        elif s <= thr - gray_margin:
            if utt.speaker != seed:
                continue
            if other_mat.shape[0] == 0:
                continue
            new = other_names[int(np.argmax(other_mat @ emb[row]))]
        else:
            continue
        if new == utt.speaker:
            continue
        planned.append((i, utt.speaker, new, s))

    # --- 5. 不消灭说话人：某簇被改到 < min_cluster_s 就撤回 ---
    planned_by_idx = {i: new for i, _, new, _ in planned}
    after: dict[str, float] = {}
    for k, u in enumerate(utterances):
        lab = planned_by_idx.get(k, u.speaker)
        if lab != UNKNOWN:
            after[lab] = after.get(lab, 0.0) + max(0.0, u.end - u.start)
    doomed = {s for s in labels if after.get(s, 0.0) < min_cluster_s}
    kept: list[tuple[int, str, str, float]] = []
    for item in planned:
        i, old, new, s = item
        if new in doomed and new != seed:
            result.n_reverted += 1
            continue
        kept.append(item)

    # --- 6. 教师占比越界 -> 整体回滚（模板大概率立错了） ---
    total_s = sum(max(0.0, u.end - u.start) for u in utterances if u.speaker != UNKNOWN)
    gain = sum(utterances[i].end - utterances[i].start for i, _, new, _ in kept if new == seed)
    loss = sum(utterances[i].end - utterances[i].start for i, old, new, _ in kept
               if old == seed and new != seed)
    base_teacher = durs_all.get(seed, 0.0)
    teacher_s = base_teacher + gain - loss
    result.teacher_ratio = teacher_s / total_s if total_s > 0 else 0.0
    if result.teacher_ratio < teacher_ratio_lo:
        result.n_reverted += len(kept)
        result.teacher_ratio = base_teacher / total_s if total_s > 0 else 0.0
        kept = []

    for i, old, new, s in kept:
        utterances[i].speaker = new
        if new == seed:
            result.n_to_teacher += 1
        else:
            result.n_from_teacher += 1
        u = utterances[i]
        result.changes.append({
            "index": int(getattr(u, "index", i)),
            "start": round(float(u.start), 2),
            "end": round(float(u.end), 2),
            "old": old,
            "new": new,
            "sim": round(s, 4),
            "threshold": round(thr, 4),
            "text": (u.text or "")[:40],
        })
    result.n_checked = len(idx)
    result.template = tmpl
    result.sims = {int(getattr(utterances[i], "index", i)): round(float(sims[row]), 4)
                   for row, i in enumerate(idx)}
    return result

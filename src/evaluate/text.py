"""识别评测：字错率 CER、拼接字错率 cpCER（说话人归属联合评测）。

cpCER 的定义与 cpWER 一致：先按说话人把参考与假设文本分别拼接，
在最优说话人映射下计算编辑距离之和与参考总字数之比。它同时惩罚
识别错误与说话人归属错误，因此适合评价分块策略对长音频拼接的影响（E1）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

CJK = r"\u4e00-\u9fff"
_KEEP_RE = re.compile(f"[{CJK}A-Za-z0-9]")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """只保留汉字与字母数字，统一小写，去掉标点与空白。"""
    if not text:
        return ""
    text = _SPACE_RE.sub("", text)
    return "".join(_KEEP_RE.findall(text)).lower()


def edit_distance(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """字符级 Levenshtein 距离，返回 (距离, 替换, 删除, 插入)。"""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m, 0, 0, m
    if m == 0:
        return n, 0, n, 0

    # 记录操作回溯需要的方向，内存 O(n*m)，课堂录音句子长度可接受
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)

    i, j = n, m
    sub = dele = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                sub += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return sub + dele + ins, sub, dele, ins


def compute_cer(ref_text: str, hyp_text: str) -> dict:
    """字错率。"""
    ref = normalize_text(ref_text)
    hyp = normalize_text(hyp_text)
    if not ref:
        return {"cer": None, "n_ref_chars": 0, "errors": None}
    dist, sub, dele, ins = edit_distance(ref, hyp)
    return {
        "cer": round(100.0 * dist / len(ref), 3),
        "n_ref_chars": len(ref),
        "n_hyp_chars": len(hyp),
        "errors": {"sub": sub, "del": dele, "ins": ins, "total": dist},
    }


@dataclass
class TextUnit:
    """参与 cpCER 计算的最小单元。"""

    speaker: str
    text: str
    start: float = 0.0
    end: float = 0.0


def _concat_by_speaker(units: list[TextUnit]) -> dict[str, str]:
    grouped: dict[str, list[tuple[float, str]]] = {}
    for u in units:
        grouped.setdefault(u.speaker, []).append((u.start, u.text))
    return {spk: "".join(t for _, t in sorted(items, key=lambda kv: kv[0])) for spk, items in grouped.items()}


def compute_cpcer(ref_units: list[TextUnit], hyp_units: list[TextUnit]) -> dict:
    """拼接字错率：最优说话人映射后按说话人拼接再算编辑距离。"""
    ref_by = _concat_by_speaker(ref_units)
    hyp_by = _concat_by_speaker(hyp_units)
    if not ref_by:
        return {"cpcer": None, "n_ref_chars": 0}

    ref_spks = list(ref_by)
    hyp_spks = list(hyp_by)
    if not hyp_spks:
        # 参考有内容但假设为空：全部按删除计
        total_ref = sum(len(normalize_text(v)) for v in ref_by.values())
        return {"cpcer": 100.0 if total_ref else None, "n_ref_chars": int(total_ref),
                "errors_total": int(total_ref), "mapping": {}}

    # 距离矩阵（归一化到参考字数），用匈牙利算法求最小总代价映射
    cost = np.full((len(ref_spks), len(hyp_spks)), 1e6, dtype=np.float64)
    dist = np.zeros_like(cost)
    for i, rs in enumerate(ref_spks):
        for j, hs in enumerate(hyp_spks):
            d, *_ = edit_distance(normalize_text(ref_by[rs]), normalize_text(hyp_by[hs]))
            dist[i, j] = d
            cost[i, j] = d / max(1, len(normalize_text(ref_by[rs])))

    from scipy.optimize import linear_sum_assignment

    row, col = linear_sum_assignment(cost)
    total_err = 0.0
    total_ref = 0
    mapping = {}
    matched_rows = set()
    for i, j in zip(row, col):
        total_err += dist[i, j]
        total_ref += len(normalize_text(ref_by[ref_spks[i]]))
        mapping[ref_spks[i]] = hyp_spks[j]
        matched_rows.add(int(i))

    # 未匹配的参考说话人全部按删除计（这些字一个都没被识别到）
    for i, rs in enumerate(ref_spks):
        if i not in matched_rows:
            n_chars = len(normalize_text(ref_by[rs]))
            total_ref += n_chars
            total_err += n_chars

    if total_ref == 0:
        return {"cpcer": None, "n_ref_chars": 0, "mapping": mapping}
    return {
        "cpcer": round(100.0 * total_err / total_ref, 3),
        "n_ref_chars": int(total_ref),
        "mapping": mapping,
        "errors_total": int(total_err),
    }


def compute_utterance_cer(ref_units: list[TextUnit], hyp_units: list[TextUnit]) -> dict:
    """按时间顺序做句子级配对估计 CER（简化口径：按时间重叠配对）。

    当参考标注是逐句文本而非逐句时间轴时，用它做粗粒度监控；
    正式结果应以 cpCER 为准。
    """
    ref_text = "".join(u.text for u in sorted(ref_units, key=lambda x: x.start))
    hyp_text = "".join(u.text for u in sorted(hyp_units, key=lambda x: x.start))
    return compute_cer(ref_text, hyp_text)

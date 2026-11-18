"""块间接缝（seam）去重。

背景
----
长段连续讲授的录音里，很多位置找不到 ≥0.15 s 的静音，改进点 A 只能在
``max_chunk_s`` 处硬切。切点若落在词中间（普通话三字词的音节间能量凹陷
很容易被选中），前后两块会各自识别出半个词：

    块 0 尾部： ``…这个d啊就是它的定义域包。``
    块 1 头部： ``含于r这个r啊就是那个实数集r了哈。``

解决思路是「带重叠的切分 + 接缝文本去重」：
    1. 若块起点落在语音区间内部，向前多取 ``boundary_overlap_s`` 秒作为
       左上下文（块内 ``lead_s``），使后一块能完整听到被切断的词；
    2. 相邻两块都识别完后，比较前一块尾句与后一块首句的最长公共子串：
       若重叠足够长且时间上紧邻，就删掉前一块里已被后一块更完整覆盖的部分，
       保留后一块的版本。

这样既不改变时间轴（块边界仍是原边界），也不给识别器喂重复的完整句子。
"""

from __future__ import annotations

import re

from .base import ASRSegment

_PUNCT = re.compile(r"[\s，。、？！；：,.?!;:\"'“”‘’（）()《》\-—]")


def _strip(text: str) -> tuple[str, list[int]]:
    """去掉标点与空白，返回（净文本, 净文本每个字符在原文中的下标）。"""
    chars: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if _PUNCT.match(ch):
            continue
        chars.append(ch)
        idx.append(i)
    return "".join(chars), idx


def longest_common_substring(a: str, b: str) -> tuple[int, int, int]:
    """返回 (a 中起始下标, b 中起始下标, 长度)。"""
    if not a or not b:
        return 0, 0, 0
    best = (0, 0, 0)
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best[2]:
                    best = (i - cur[j], j - cur[j], cur[j])
        prev = cur
    return best


def stitch_seam(
    prev: ASRSegment | None,
    cur_segments: list[ASRSegment],
    *,
    min_match: int = 4,
    max_gap_s: float = 0.35,
    window: int = 40,
) -> dict:
    """在块接缝处去重：必要时截断 ``prev`` 的文本，返回处理记录。

    Args:
        prev: 前一块的最后一个片段（会被就地修改）。
        cur_segments: 后一块（带左上下文的）片段列表，第 0 条参与比较。
        min_match: 视为「重复」的最短公共子串长度（净字符数）。
        max_gap_s: 两条片段的时间间隔超过该值则认为是真实停顿，不做处理。
        window: 只在 prev 尾部 / cur 头部各 window 个字符内搜索。

    Returns:
        dict: ``{"action": "none"|"trim"|"drop", "match_len": int}`` 供审计。
    """
    if prev is None or not cur_segments or not prev.text or not cur_segments[0].text:
        return {"action": "none", "match_len": 0}

    cur = cur_segments[0]
    gap = cur.start - prev.end
    if gap > max_gap_s:
        return {"action": "none", "match_len": 0, "gap_s": round(gap, 3)}

    prev_clean, prev_idx = _strip(prev.text)
    cur_clean, _ = _strip(cur.text)
    if not prev_clean or not cur_clean:
        return {"action": "none", "match_len": 0}

    a = prev_clean[-window:]
    b = cur_clean[:window]
    a_off = len(prev_clean) - len(a)
    i, _j, n = longest_common_substring(a, b)
    if n < min_match:
        return {"action": "none", "match_len": n, "gap_s": round(gap, 3)}

    # 公共子串在前一块中的起始位置（净文本下标 -> 原文本下标）
    cut_clean = a_off + i
    cut_raw = prev_idx[cut_clean] if cut_clean < len(prev_idx) else len(prev.text)
    head = prev.text[:cut_raw].rstrip("，。、；：,. ")
    info = {"action": "trim", "match_len": n, "gap_s": round(gap, 3),
            "matched": a[i:i + n]}
    if not head:
        prev.text = ""
        info["action"] = "drop"
    else:
        prev.text = head
    return info

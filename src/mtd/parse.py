"""MTD 原始输出的解析与段落合并。

模型输出形如::

    [0.03][S01]日子为什么一去不复返呢？[2.65][2.98][S02]好，谢谢…[7.22]

三点必须容忍，否则整段文字会丢：

1. 时间戳可能是 ``12.26`` 也可能是 ``00:12``；
2. 段末结束时间戳**可能缺失**（长尾、截断），此时用下一段起点补；
3. 说话人标签可能不带方括号（``[1.2]S02文本``）。

合并规则只有一条：同一人、间隔 ≤ ``gap_s`` 的相邻段合成一句。合并是必要的——
评测真源是**行（句）级**，若把一句拆成两三段，多出来的片段会被判成"系统多说的"，
白白拉低覆盖率与 CER。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# 段头：[起始][Sxx] ；正文到下一个段头为止
_TS = r"\d+(?:\.\d+)?|\d+(?::\d+)+"
_SEG = re.compile(
    rf"\[(?P<start>{_TS})\]\s*"
    r"\[?(?P<spk>S\d+)\]?\s*"
    r"(?P<text>.*?)"
    rf"(?=\[(?:{_TS})\]\s*\[?S\d+\]?|\Z)",
    re.S,
)
_END = re.compile(rf"\[(?P<end>{_TS})\]\s*$")


def to_sec(tok: str) -> float:
    """``12.26`` 或 ``00:12`` / ``1:02:03`` → 秒。"""
    if ":" in tok:
        acc = 0.0
        for part in tok.split(":"):
            acc = acc * 60 + float(part)
        return acc
    return float(tok)


@dataclass
class MTDSegment:
    """模型给出的一段语音。``window`` / ``local_label`` 保留原始溯源信息。"""

    start: float
    end: float
    text: str
    label: str = ""            # 全局说话人（merge 后写 spk1/spk2…）
    local_label: str = ""      # 本窗内的 Sxx
    window: int = 0
    confidence: float = 1.0
    n_chars: int = 0
    split_depth: int = 0       # 段内二次切分的次数（0 = MTD 原始段）

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.start + self.end)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "label": self.label,
            "local_label": self.local_label,
            "window": self.window,
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "split_depth": int(self.split_depth),
        }


def parse_mtd_text(raw: str, *, window: int = 0, offset: float = 0.0) -> list[MTDSegment]:
    """解析一段模型输出；时间戳统一加上 ``offset``（窗口在整课里的起点）。"""
    out: list[MTDSegment] = []
    for m in _SEG.finditer(raw or ""):
        body = (m.group("text") or "").strip()
        end: float | None = None
        tail = _END.search(body)
        if tail:
            end = to_sec(tail.group("end"))
            body = body[: tail.start()].strip()
        start = to_sec(m.group("start"))
        text = re.sub(r"\s+", " ", body).strip()
        if not text:
            continue
        # 结束时间缺失或倒挂时先记成起点，合并阶段用下一段补
        if end is None or end <= start:
            end = start
        out.append(
            MTDSegment(
                start=start + offset,
                end=end + offset,
                text=text,
                local_label=m.group("spk"),
                window=window,
            )
        )
    _repair_ends(out, offset)
    return out


def _repair_ends(segs: list[MTDSegment], offset: float) -> None:
    """缺失的结束时间：优先用下一段起点，其次按语速估。"""
    for i, s in enumerate(segs):
        if s.end > s.start:
            continue
        nxt = segs[i + 1].start if i + 1 < len(segs) else None
        if nxt is not None and nxt > s.start:
            s.end = min(nxt, s.start + max(2.0, 0.22 * max(1, len(s.text))))
        else:
            # 末段没有下一段可参照：按每字 0.22 s 估，并留一点余量
            s.end = s.start + max(1.0, 0.22 * max(1, len(s.text)))


def merge_adjacent(
    segs: list[MTDSegment],
    *,
    gap_s: float = 0.35,
    max_utterance_s: float = 25.0,
) -> list[MTDSegment]:
    """同一人、间隔 ≤ gap_s 的相邻段合并成一句。

    ``max_utterance_s`` 防止极端情况（一人连讲两分钟、中间只有短停顿）把整段
    独白合成一句——那会让行级评测失真，也会让字幕一行塞满。
    """
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: (s.start, s.end))
    out: list[MTDSegment] = []
    for seg in ordered:
        cur = out[-1] if out else None
        if (
            cur is not None
            and cur.label == seg.label
            and abs(seg.start - cur.end) <= gap_s
            and (max(cur.end, seg.end) - cur.start) <= max_utterance_s
        ):
            cur.text = f"{cur.text}{seg.text}"
            cur.end = max(cur.end, seg.end)
            cur.confidence = min(cur.confidence, seg.confidence)
        else:
            out.append(
                MTDSegment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    label=seg.label,
                    local_label=seg.local_label,
                    window=seg.window,
                    confidence=seg.confidence,
                    split_depth=seg.split_depth,
                )
            )
    for s in out:
        s.n_chars = len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s.text))
    return out

_SENT_END = "。！？；…"
_CLAUSE_END = "，、：,"


def split_long_segments(
    segs: list[MTDSegment],
    *,
    max_chars: int = 40,
    soft_min_chars: int = 8,
) -> list[MTDSegment]:
    """把过长段按标点切成句级，时间按字数比例分配。

    为什么必须切：MTD 会把一段连续独白整体吐成一条（实测最长 120 字），而真源是
    句级的。评测的单调对齐允许"多行真源 → 同一系统句"，于是一条 100 字的系统句
    会让它覆盖的每一行真源都记一次长编辑距离，CER 被放大数倍；字幕也会一行塞满。
    切句用模型自己的标点，不引入额外模型。
    """
    out: list[MTDSegment] = []
    for seg in segs:
        n = len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", seg.text))
        if n <= max_chars:
            out.append(seg)
            continue
        pieces = _split_text(seg.text, max_chars, soft_min_chars)
        if len(pieces) <= 1:
            out.append(seg)
            continue
        total = sum(max(1, len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", t))) for t in pieces)
        cursor = seg.start
        span = max(0.2, seg.duration)
        for k, text in enumerate(pieces):
            chars = max(1, len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text)))
            dur = span * chars / total
            end = seg.end if k == len(pieces) - 1 else min(seg.end, cursor + dur)
            out.append(
                MTDSegment(
                    start=round(cursor, 3), end=round(max(end, cursor + 0.12), 3),
                    text=text.strip(), label=seg.label, local_label=seg.local_label,
                    window=seg.window, confidence=seg.confidence,
                    split_depth=seg.split_depth,
                )
            )
            cursor = end
    return out


def _split_text(text: str, max_chars: int, soft_min: int) -> list[str]:
    """优先在句末标点切；超长且无句号的，退到逗号；再不行硬切。"""
    for marks in (_SENT_END, _CLAUSE_END):
        buf, pieces = "", []
        for ch in text:
            buf += ch
            n = len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", buf))
            if ch in marks and n >= soft_min:
                pieces.append(buf); buf = ""
            elif n >= max_chars * 2:      # 兜底：一直没有标点
                pieces.append(buf); buf = ""
        if buf:
            pieces.append(buf)
        if pieces and max(len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", p)) for p in pieces) <= max_chars * 2:
            merged: list[str] = []
            for p in pieces:
                if merged and len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", merged[-1] + p)) <= max_chars:
                    merged[-1] += p
                else:
                    merged.append(p)
            return merged
    # 硬切
    step = max(1, max_chars)
    return [text[i:i + step] for i in range(0, len(text), step)]


"""M5 指标层：把带说话人的转写映射为可用于教学复盘的结构化指标。

设计原则是"规则透明、可复核"：所有指标都能由转写与时间轴重算，
不引入不可解释的模型输出（PLAN 4.2 M5）。

指标分四组：
    时长结构   各说话人时长占比、教师讲授占比、静音分布
    节奏       语速（字/分钟）、语速曲线、最长独白
    互动       提问次数与密度、话轮切换、应答延迟
    质量       平均识别置信度、低置信句占比
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

import numpy as np

from ..asr.base import ASRSegment
from ..speaker.rttm import Turn

EPS = 1e-9
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ALNUM_RE = re.compile(r"[A-Za-z0-9]")
PUNCT = "，。？！、；：“”‘’（）《》…—,.?!;:\"'()<>[]{} \t\n"
PUNCT_LEADING = "，、。？！；：…—,;:"


@dataclass
class Utterance:
    """一条带说话人与时间的语句，是全部指标的最小单位。"""

    index: int
    start: float
    end: float
    text: str
    speaker: str
    confidence: float = 1.0
    is_question: bool = False
    self_question: bool = False   # 设问（自问自答）：形式是疑问，实质不是提问
    speaker_conf: float = 1.0     # 当前归属的时间覆盖比例或声纹匹配分数
    words: list[dict] = field(default_factory=list)  # 逐字时间戳（有则在 transcript.json 里导出）
    # ---- 强制对齐层（src/alignment）写入的溯源字段 ---- #
    word_spans: list[dict] = field(default_factory=list)  # 词组级时间戳
    timestamp_source: str = ""
    alignment_confidence: float | None = None
    alignment_fallback: bool = False
    # ---- 重叠语音层写入的归属字段（三.7–三.9） ---- #
    speakers: list[str] = field(default_factory=list)  # 允许一个区间对应多个说话人
    overlap_unresolved: bool = False                     # ASR 只给了一份文本时的显式标记
    attribution_confidence: float | None = None           # 重叠越多，归属置信度越低
    # ---- 语义校正层（src/semantic）写入的字段 ---- #
    # 默认全为空：semantic.enabled=false 时 to_dict() 不会多出任何键，
    # 产物与改造前逐位一致（这条有单测兜底）。
    segment_id: str = ""              # 稳定标识 s0001，语义层引用句子的唯一入口
    original: str = ""                # 声学原始文本（被改动时才填）
    cleaned: str = ""                 # 语义整理后的文本（只允许删除与标点调整）
    decision_source: str = ""         # acoustic / semantic / manual
    needs_review: bool = False        # 需要人工确认（回退、低置信、uncertain）
    semantic_action: str = ""         # keep/relabel/split/clean/uncertain/reverted:*
    semantic_confidence: float | None = None
    semantic_reason: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def display_speaker(self) -> str:
        """字幕/表格里的说话人写法；重叠区写成 ``spk1|spk2``。"""
        names = [s for s in (self.speakers or [self.speaker]) if s]
        if len(names) > 1:
            return "|".join(names)
        return self.speaker

    @property
    def n_chars(self) -> int:
        return count_chars(self.text)

    def to_dict(self) -> dict:
        payload = {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "speaker": self.speaker,
            "text": self.text,
            "n_chars": self.n_chars,
            "confidence": round(self.confidence, 4),
            "speaker_conf": round(self.speaker_conf, 4),
            "is_question": self.is_question,
            "self_question": self.self_question,
        }
        if self.speakers and len(self.speakers) > 1:
            payload["speakers"] = list(self.speakers)
            payload["overlap_unresolved"] = bool(self.overlap_unresolved)
        if self.attribution_confidence is not None:
            payload["attribution_confidence"] = round(float(self.attribution_confidence), 4)
        if self.timestamp_source:
            payload["timestamp_source"] = self.timestamp_source
            payload["alignment_confidence"] = self.alignment_confidence
            payload["alignment_fallback"] = bool(self.alignment_fallback)
        if self.words:
            payload["words"] = self.words
        if self.word_spans:
            payload["word_spans"] = self.word_spans
        # 语义校正字段只在真正参与过校正时出现（关闭时产物保持不变）
        if self.original or self.decision_source:
            payload["segment_id"] = self.segment_id
            payload["original"] = self.original or self.text
            payload["cleaned"] = self.cleaned or self.text
            payload["decision_source"] = self.decision_source or "acoustic"
            payload["needs_review"] = bool(self.needs_review)
            if self.semantic_action:
                payload["semantic_action"] = self.semantic_action
            if self.semantic_confidence is not None:
                payload["semantic_confidence"] = round(float(self.semantic_confidence), 4)
            if self.semantic_reason:
                payload["semantic_reason"] = self.semantic_reason
        return payload


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def count_chars(text: str) -> int:
    """有效字数：汉字 + 字母数字，不含标点与空白。"""
    if not text:
        return 0
    return len(CJK_RE.findall(text)) + len(ALNUM_RE.findall(text))


def is_question(text: str, particles: list[str] | None = None, prefixes: list[str] | None = None) -> bool:
    """启发式提问检测：问号结尾、疑问语气词结尾，或疑问词开头且句末有停顿。"""
    if not text:
        return False
    stripped = text.strip()
    if stripped.endswith(("？", "?")):
        return True
    body = stripped.rstrip("。！，、；：…— ")
    particles = particles or ["吗", "呢", "吧", "么"]
    prefixes = prefixes or ["什么", "为什么", "怎么", "如何", "哪", "谁", "多少", "几"]
    if any(body.endswith(p) for p in particles):
        return True
    # 疑问词出现在句中（如"这个公式怎么推导"），且句子不长时判为提问；
    # 长句多为陈述性讲授，容易误判，故设长度上限。
    if len(body) <= 40 and any(p in body for p in prefixes):
        return True
    return False


def suppress_self_questions(
    utterances: list["Utterance"],
    *,
    gap_s: float = 1.0,
    drop: bool = True,
) -> int:
    """标记课堂里的「设问」（自问自答），可选是否从提问计数中剔除。

    真实录课的讲授式设问密度极高（"那么它的结构什么样呢？我们来看一看"），
    任何标点模型都会给它补问号。规则：

        判为疑问 + 同一说话人在 gap_s 内还有后续语音 -> 标记 self_question，
        drop=True 时同时从 is_question 中剔除。

    关键点是**不看后续那句是不是疑问句**：课堂设问常常连着两三个短问句才接
    陈述，只看紧邻一句会把整串都留下。

    **默认改为只打标不剔除（drop=False）**。人工精校 L5 全课 179 句后的核算
    证明：设问过滤在互动课堂上召回只有 36.4%（22 条真提问只留 10 条），而
    {提问 ∪ 设问} 覆盖 22/22——即识别没漏，是过滤在删真提问。根因是学生短
    应答被并进教师句，教师看起来"问完马上接着说"，于是被判定为自问自答。
    现在把判定结果作为 `self_question` 字段留给下游（报告里可以写"其中 N 次
    为设问式追问"），而不是替使用者做减法。

    单向讲授场景仍可显式打开 drop：`metrics.self_question_filter: true`。
    返回被标记的条数。
    """
    n = 0
    for i, cur in enumerate(utterances):
        if not cur.is_question or cur.speaker == "unknown":
            continue
        nxt = utterances[i + 1] if i + 1 < len(utterances) else None
        if nxt is None or nxt.speaker != cur.speaker:
            continue
        if nxt.start - cur.end > gap_s:
            continue
        cur.self_question = True
        if drop:
            cur.is_question = False
        n += 1
    return n


def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _speaker_coverage(start: float, end: float, turns: list[Turn]) -> dict[str, float]:
    """累计各说话人与区间的交集，避免同一人的重叠回合重复计时。"""
    coverage: dict[str, float] = {}
    covered_until: dict[str, float] = {}
    for turn in sorted(turns, key=lambda t: t.start):
        if turn.speaker == "unknown":
            continue
        lo, hi = max(start, turn.start), min(end, turn.end)
        added = hi - max(lo, covered_until.get(turn.speaker, start))
        if added > 0:
            coverage[turn.speaker] = coverage.get(turn.speaker, 0.0) + added
            covered_until[turn.speaker] = hi
    return coverage


def _dominant_speaker(coverage: dict[str, float], duration: float) -> str | None:
    ranked = sorted(coverage, key=coverage.__getitem__, reverse=True)
    if not ranked:
        return None
    best = ranked[0]
    second = coverage[ranked[1]] if len(ranked) > 1 else 0.0
    if coverage[best] < 0.35 * duration or coverage[best] - second <= 0.05 * duration:
        return None
    return best


def assign_speaker(segment: ASRSegment, turns: list[Turn], fallback: str = "unknown") -> str:
    """按说话人累计时间覆盖，仅在覆盖和领先幅度足够时归属。"""
    coverage = _speaker_coverage(segment.start, segment.end, turns)
    return _dominant_speaker(coverage, segment.duration) or fallback


def _turn_speaker_overlap(start: float, end: float, turns: list[Turn]) -> str | None:
    """逐字归属可跨越短空档，较远或相持的回合保持未确定。"""
    coverage = _speaker_coverage(start, end, turns)
    if coverage:
        return _dominant_speaker(coverage, end - start)
    candidates = [
        (max(start - turn.end, turn.start - end, 0.0), turn.speaker)
        for turn in turns if turn.speaker != "unknown"
    ]
    if not candidates:
        return None
    distance = min(gap for gap, _ in candidates)
    nearest = {speaker for gap, speaker in candidates if abs(gap - distance) <= EPS}
    return nearest.pop() if distance <= 0.35 and len(nearest) == 1 else None


def _speaker_confidence(seg: ASRSegment, speaker: str, turns: list[Turn]) -> float:
    """时间轴对当前标签的覆盖比例。"""
    if seg.duration <= EPS:
        return 0.0
    own = _speaker_coverage(seg.start, seg.end, turns).get(speaker, 0.0)
    return round(min(1.0, own / seg.duration), 4)


def split_segments_by_turns(
    segments: list[ASRSegment],
    turns: list[Turn],
    *,
    min_part_s: float = 2.0,
    min_part_chars: int = 4,
    min_turn_s: float = 0.8,
    max_depth: int = 2,
    verify_sim=None,
    max_sim: float = 0.6,
) -> tuple[list[ASRSegment], int]:
    """把跨越说话人换人边界的识别句按逐字时间戳拆开。

    互动课堂里 ASR 拿到的一"句"经常横跨两个人：教师问完学生立刻接话，
    中间停顿不足以触发切句，于是整段被归到一个说话人名下。实测两节公开课
    有 16% 的句子内含他人 >=1 s 的语音（每课时约 110 s / 800 字归错人），
    连带把"学生回答"算成"教师陈述"，使设问过滤把真提问当真设问删掉。

    实现上有两个关键约束，都是被实测打出来的：

    1. **每轮只在有连续话轮证据的候选中选一个切点**，最多递归 max_depth 层。
    2. **两侧都要够长**（>= min_part_s 且 >= min_part_chars），否则不拆。
       宁可漏拆，不可拆出"嗯/啊/什么？"这类不成句的片段。
    3. 短于 min_turn_s 的回合视为噪声，不产生换人点。
    4. **声纹复核**（verify_sim 非空时）：把拟拆的两侧各算一次嵌入，余弦相似度
       >= max_sim 说明是同一人、只是回合标签错了，不拆。实测同人相邻句 0.71~0.85、
       异人 0.32~0.37，0.6 有很宽的安全带。这一步是必需的——只靠回合标签，会把
       「听完这首曲子，你们的第一感受是什么？」从「你的 / 第一感受」中间切断。

    返回 (新片段列表, 被拆开的句数)。
    """
    if not turns or not segments:
        return segments, 0

    usable = [t for t in turns if t.duration >= min_turn_s and t.speaker != "unknown"]

    def _labels(seg: ASRSegment) -> list[str | None]:
        labels = []
        for word in seg.words:
            if labels and not str(word["text"]).strip(PUNCT):
                labels.append(labels[-1])
            else:
                labels.append(_turn_speaker_overlap(float(word["start"]), float(word["end"]), usable))
        return labels

    def _split_once(seg: ASRSegment, depth: int, acc: list[ASRSegment]) -> bool:
        if (depth >= max_depth or len(seg.words) < 4
                or "".join(str(w["text"]) for w in seg.words).strip() != seg.text.strip()):
            return False
        labels = _labels(seg)
        best: tuple[float, int, str, str, tuple[float, float, float, float]] | None = None
        for i in range(1, len(seg.words)):
            spk_l, spk_r = labels[i - 1], labels[i]
            if spk_l is None or spk_r is None or spk_l == spk_r:
                continue
            l0, l1 = float(seg.words[0]["start"]), float(seg.words[i - 1]["end"])
            r0, r1 = float(seg.words[i]["start"]), float(seg.words[-1]["end"])
            score = min(l1 - l0, r1 - r0)
            if score < min_part_s or i < min_part_chars or len(seg.words) - i < min_part_chars:
                continue
            left_start, right_end = i - 1, i
            while left_start > 0 and labels[left_start - 1] == spk_l:
                left_start -= 1
            while right_end + 1 < len(labels) and labels[right_end + 1] == spk_r:
                right_end += 1
            l0 = float(seg.words[left_start]["start"])
            r1 = float(seg.words[right_end]["end"])
            cover_l = _speaker_coverage(l0, l1, usable).get(spk_l, 0.0)
            cover_r = _speaker_coverage(r0, r1, usable).get(spk_r, 0.0)
            if min(cover_l, cover_r) + EPS < min_part_s:
                continue
            if best is None or score > best[0]:
                best = (score, i, spk_l, spk_r, (l0, l1, r0, r1))
        if best is None:
            return False
        _, cut, spk_l, spk_r, verify_spans = best
        if verify_sim is not None:
            try:
                sim = float(verify_sim(*verify_spans))
            except Exception:
                sim = 1.0
            if sim >= max_sim:
                return False

        left_words = list(seg.words[:cut])
        right_words = list(seg.words[cut:])
        # 拆点常落在换气处，右侧会以逗号开头（"，他瑟瑟发抖。"）。把前导标点
        # 挪回左句末尾：报告里不再出现残句，且一个字都不丢。
        # 注意要连着 words 一起挪——子句还可能再拆一次，文本是由 words 重建的，
        # 只改 text 的话标点会在下一层丢失。
        moved = ""
        first = str(right_words[0]["text"])
        while first and first[0] in PUNCT_LEADING:
            moved += first[0]
            first = first[1:]
        if moved:
            right_words[0] = {**right_words[0], "text": first}
            last = left_words[-1]
            left_words[-1] = {**last, "text": str(last["text"]) + moved}

        left_text = "".join(str(w["text"]) for w in left_words).strip()
        right_text = "".join(str(w["text"]) for w in right_words).strip()

        sub: list[ASRSegment] = []
        for ws, spk, text in ((left_words, spk_l, left_text), (right_words, spk_r, right_text)):
            if not text:
                continue
            sub.append(
                ASRSegment(
                    start=float(ws[0]["start"]),
                    end=float(ws[-1]["end"]),
                    text=text,
                    confidence=float(seg.confidence),
                    speaker=spk or seg.speaker,
                    words=ws,
                    timestamp_source=getattr(seg, "timestamp_source", "") or "",
                    alignment_confidence=getattr(seg, "alignment_confidence", None),
                    alignment_fallback=bool(getattr(seg, "alignment_fallback", False)),
                    word_spans=[
                        w for w in (getattr(seg, "word_spans", []) or [])
                        if float(w.get("end", 0)) > float(ws[0]["start"])
                        and float(w.get("start", 0)) < float(ws[-1]["end"])
                    ],
                )
            )
        if len(sub) < 2:
            return False
        for piece in sub:
            if not _split_once(piece, depth + 1, acc):
                acc.append(piece)
        return True

    out: list[ASRSegment] = []
    n_split = 0
    for seg in segments:
        acc: list[ASRSegment] = []
        if _split_once(seg, 0, acc):
            n_split += 1
            out.extend(acc)
        else:
            out.append(seg)

    out.sort(key=lambda s: s.start)
    return out, n_split


def merge_short_segments(
    segments: list[ASRSegment],
    turns: list[Turn],
    *,
    min_chars: int = 4,
    max_gap_s: float = 1.5,
) -> tuple[list[ASRSegment], int]:
    """把过短的识别片段并回上一句，**但只在同一说话人时并**。

    这修的是个真实缺陷。`tokens_to_segments` 里"短于 min_chars 就并回上一句"
    只看字数、看不到说话人（切句发生在日志之前），于是互动课堂里学生两三个字
    的应答被并进了教师那句话：

        「…这是乐曲的什么？」+ 学生「高潮」   ->  「…这是乐曲的什么高来，谁来读…」

    人工精校 L5 后发现 18 处、123 字被这样吞掉，而且并进去的字落在教师名下，
    连带把「学生」判成「教师」、把真提问判成设问。现在的规则：

        过短片段 + 与上一句同一说话人 + 间隔 <= max_gap_s  -> 并回（保留旧行为）
        过短片段 + 换了人                                  -> 独立成句（学生应答要留下）

    不丢任何片段：即使不并，也照样输出，最多是句子里多了"嗯""对"。
    """
    if not segments:
        return segments, 0

    out: list[ASRSegment] = []
    n_merged = 0
    for seg in sorted(segments, key=lambda s: s.start):
        text = (seg.text or "").strip()
        if not text:
            continue
        if out and len(text) < min_chars:
            prev = out[-1]
            spk_cur = seg.speaker or assign_speaker(seg, turns)
            spk_prev = prev.speaker or assign_speaker(prev, turns)
            gap = seg.start - prev.end
            if spk_cur == spk_prev and spk_cur != "unknown" and gap <= max_gap_s:
                prev.text = (prev.text + text).strip()
                prev.end = round(max(prev.end, seg.end), 3)
                prev.words.extend(seg.words)
                prev.word_spans.extend(seg.word_spans)
                n_merged += 1
                continue
        out.append(seg)
    return out, n_merged


def build_utterances(
    segments: list[ASRSegment],
    turns: list[Turn],
    *,
    min_duration: float = 0.3,
    particles: list[str] | None = None,
    prefixes: list[str] | None = None,
    filter_self_questions: bool = False,
    mark_self_questions: bool = True,
    self_question_gap_s: float = 3.0,
    split_at_turn: bool = True,
    split_stats: dict | None = None,
    split_verify=None,
    min_sentence_chars: int = 0,
) -> list[Utterance]:
    """识别片段 -> Utterance 列表（合并短句、补说话人、过滤过短、标记提问）。

    顺序有讲究，三步不能换：

        1. merge_short_segments：先把"同一人被停顿切开"的碎片合回去；
        2. split_segments_by_turns：再按说话人把"一句横跨两人"的拆开；
        3. 标提问/设问。

    颠倒 1、2 会让拆句去处理本可以靠合并解决的碎片，产生「嗯/对」这类残句。
    """
    merged_stats: dict = {}
    if min_sentence_chars > 0:
        segments, n_merged = merge_short_segments(
            segments, turns, min_chars=min_sentence_chars
        )
        merged_stats["short_merged"] = n_merged
    if split_at_turn:
        segments, n_split = split_segments_by_turns(segments, turns, verify_sim=split_verify)
        merged_stats["segments_split"] = n_split
        merged_stats["segments_in"] = len(segments)
    if split_stats is not None:
        split_stats.update(merged_stats)
    out: list[Utterance] = []
    for seg in sorted(segments, key=lambda s: s.start):
        if seg.duration < min_duration or not seg.text.strip():
            continue
        speaker = seg.speaker or assign_speaker(seg, turns)
        out.append(
            Utterance(
                index=len(out),
                start=float(seg.start),
                end=float(seg.end),
                text=seg.text.strip(),
                speaker=speaker,
                confidence=float(seg.confidence),
                is_question=is_question(seg.text, particles, prefixes),
                speaker_conf=_speaker_confidence(seg, speaker, turns),
                words=list(seg.words),
                word_spans=list(getattr(seg, "word_spans", []) or []),
                timestamp_source=getattr(seg, "timestamp_source", "") or "",
                alignment_confidence=getattr(seg, "alignment_confidence", None),
                alignment_fallback=bool(getattr(seg, "alignment_fallback", False)),
            )
        )
    # 设问永远打标，是否剔除由 filter_self_questions 决定（默认只打标）。
    if out and mark_self_questions:
        n_self = suppress_self_questions(
            out, gap_s=self_question_gap_s, drop=filter_self_questions
        )
        if split_stats is not None:
            split_stats["self_question_marked"] = n_self
    return out


# --------------------------------------------------------------------------- #
# 静音统计
# --------------------------------------------------------------------------- #
def silence_stats(turns: list[Turn], total_s: float, min_silence_s: float = 0.5) -> dict:
    """静音分布：语音并集的补集，按最小时长过滤。"""
    if total_s <= 0:
        return {"count": 0, "total_s": 0.0, "ratio": 0.0}
    intervals = sorted((max(0.0, t.start), min(total_s, t.end)) for t in turns)
    merged: list[list[float]] = []
    for start, end in intervals:
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in merged:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < total_s:
        gaps.append((cursor, total_s))

    durations = [e - s for s, e in gaps]
    counted = [d for d in durations if d >= min_silence_s]
    return {
        "count": len(counted),
        "total_s": round(float(sum(counted)), 3),
        "ratio": round(float(sum(counted) / total_s), 4),
        "longest_s": round(float(max(durations)) if durations else 0.0, 3),
        "mean_s": round(float(np.mean(counted)) if counted else 0.0, 3),
        "longest_gaps": [
            {"start": round(s, 3), "end": round(e, 3), "duration": round(e - s, 3)}
            for s, e in sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[:5]
        ],
    }


# --------------------------------------------------------------------------- #
# 角色推断
# --------------------------------------------------------------------------- #
DEFAULT_ROLE_WEIGHTS = {
    "duration": 0.30,        # 累计说话时长
    "chars": 0.20,           # 累计字数
    "mean_utterance": 0.20,  # 平均单句时长
    "long_monologue": 0.15,  # 长独白占比
    "question_density": 0.10,  # 提问密度
    "continuity": 0.05,      # 话轮连续度
}
DEFAULT_TEACHER_LEXICON = [
    "同学们", "大家", "我们来看", "请看", "注意", "一起来", "谁能", "谁来",
    "对不对", "是不是", "下面我们", "接下来", "这节课", "请大家", "一起看",
]


def score_speaker_roles(
    utterances: list["Utterance"],
    per_speaker: dict[str, dict],
    turns: list[Turn],
    cfg,
) -> dict:
    """多信号给每个说话人打"是教师"的分，取最高者。

    仅用"说话时长最长"判教师，在互动课堂里会翻车：小组活动时某学生可能
    讲到 40% 以上，而说话人标签本身还有 10% 量级的错分。这里改为一组
    互补特征加权（权重沿用公开实现 EEND-teaching-quality 的默认值）：

        时长 0.30 / 字数 0.20 / 平均句长 0.20 / 长独白占比 0.15
        提问密度 0.10 / 话轮连续度 0.05

    再叠加一条中文课堂特有明显、且与声学特征正交的线索——称呼与组织语
    （"同学们""我们来看""请大家"）。它只作为加分项单独记录，不挤占上述
    权重，便于在报告里说明教师判定到底靠的是哪几条证据。

    单个说话人时直接返回，不参与打分（单声道单人素材不该被这套逻辑搅动）。
    """
    speakers = list(per_speaker)
    if not speakers:
        return {"teacher": None, "students": [], "scores": {}, "features": {}}
    if len(speakers) == 1:
        only = speakers[0]
        return {
            "teacher": only,
            "students": [],
            "scores": {only: 1.0},
            "features": {},
            "method": "single_speaker",
        }

    weights = {**DEFAULT_ROLE_WEIGHTS, **(cfg.get_path("metrics.role_weights", {}) or {})}
    lexicon = list(cfg.get_path("metrics.teacher_lexicon", DEFAULT_TEACHER_LEXICON) or [])
    bonus_w = float(cfg.get_path("metrics.teacher_lexicon_bonus", 0.10))
    long_s = float(cfg.get_path("metrics.long_monologue_s", 8.0))

    feats: dict[str, dict] = {}
    for spk in speakers:
        stats = per_speaker[spk]
        uts = [u for u in utterances if u.speaker == spk]
        spk_turns = sorted((t for t in turns if t.speaker == spk), key=lambda t: t.start)

        long_ratio = (
            sum(1 for t in spk_turns if t.duration >= long_s) / len(spk_turns)
            if spk_turns else 0.0
        )
        gaps = [
            spk_turns[i + 1].start - spk_turns[i].end
            for i in range(len(spk_turns) - 1)
            if spk_turns[i + 1].start >= spk_turns[i].end
        ]
        mean_gap = float(np.mean(gaps)) if gaps else 0.0
        continuity = 1.0 / (1.0 + max(0.0, mean_gap))

        hits = sum(1 for u in uts if any(w in u.text for w in lexicon))
        feats[spk] = {
            "duration_s": stats["duration_s"],
            "chars": stats["n_chars"],
            "mean_utterance_s": stats["mean_utterance_s"],
            "long_monologue_ratio": round(long_ratio, 4),
            "questions_per_min": stats["questions_per_min"],
            "mean_turn_gap_s": round(mean_gap, 3),
            "continuity": round(continuity, 4),
            "lexicon_ratio": round(hits / len(uts), 4) if uts else 0.0,
        }

    def _norm(key: str) -> dict[str, float]:
        top = max((f[key] for f in feats.values()), default=0.0)
        return {s: (f[key] / top if top > 0 else 0.0) for s, f in feats.items()}

    n_dur, n_chars, n_utt = _norm("duration_s"), _norm("chars"), _norm("mean_utterance_s")
    # 称呼语按相对值归一：绝对命中率取决于课堂类型（讲授课天然更高），
    # 而"谁更常说'同学们/请大家'"才是判别教师的有效信息。实测《二泉映月》
    # 上教师 6.8% vs 学生 1.3%，若按绝对值只差 0.0055 分，几乎不影响排序；
    # 归一后差距进入 0.09 量级，与时长等特征的量纲一致。
    n_lex = _norm("lexicon_ratio")

    scores: dict[str, float] = {}
    for spk, f in feats.items():
        score = (
            weights["duration"] * n_dur[spk]
            + weights["chars"] * n_chars[spk]
            + weights["mean_utterance"] * n_utt[spk]
            + weights["long_monologue"] * f["long_monologue_ratio"]
            + weights["question_density"] * min(f["questions_per_min"] / 5.0, 1.0)
            + weights["continuity"] * f["continuity"]
            + bonus_w * n_lex[spk]
        )
        scores[spk] = round(float(score), 4)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    teacher = ranked[0][0]
    margin = round(ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0), 4)
    return {
        "teacher": teacher,
        "students": [s for s in speakers if s != teacher],
        "scores": scores,
        "features": feats,
        "margin": margin,
        "method": "weighted_features",
    }


# --------------------------------------------------------------------------- #
# 主指标
# --------------------------------------------------------------------------- #
def compute_metrics(
    utterances: list[Utterance],
    turns: list[Turn],
    total_s: float,
    cfg,
) -> dict:
    """计算全部结构化教学指标。"""
    min_silence = float(cfg.get_path("metrics.silence_min_s", 0.5))
    bins = float(cfg.get_path("metrics.timeline_bins_s", 30.0))

    speakers = sorted({u.speaker for u in utterances} | {t.speaker for t in turns})
    known_speakers = [speaker for speaker in speakers if speaker != "unknown"]
    speech_total = sum(t.duration for t in turns) or EPS

    per_speaker: dict[str, dict] = {}
    for spk in speakers:
        uts = [u for u in utterances if u.speaker == spk]
        spk_turns = [t for t in turns if t.speaker == spk]
        dur = sum(t.duration for t in spk_turns)
        chars = sum(u.n_chars for u in uts)
        speech_min = dur / 60.0
        questions = [u for u in uts if u.is_question]
        per_speaker[spk] = {
            "duration_s": round(dur, 3),
            "ratio_of_speech": round(dur / speech_total, 4),
            "ratio_of_total": round(dur / max(total_s, EPS), 4),
            "n_turns": len(spk_turns),
            "n_utterances": len(uts),
            "n_chars": chars,
            "speaking_rate_cpm": round(chars / speech_min, 2) if speech_min > 0.05 else 0.0,
            "n_questions": len(questions),
            "questions_per_min": round(len(questions) / speech_min, 2) if speech_min > 0.05 else 0.0,
            "mean_utterance_s": round(float(np.mean([u.duration for u in uts])), 3) if uts else 0.0,
            "longest_monologue_s": round(max((t.duration for t in spk_turns), default=0.0), 3),
            "mean_confidence": round(float(np.mean([u.confidence for u in uts])), 4) if uts else 0.0,
        }

    # --- 角色推断：多信号加权打分（见 score_speaker_roles 的说明） ---
    role_cfg = cfg.get_path("metrics.teacher_role", "auto")
    role_info: dict = {"method": "disabled", "teacher": None, "students": known_speakers}
    fixed_teacher = cfg.get_path("metrics.teacher_speaker", None)
    if fixed_teacher in known_speakers:
        teacher = fixed_teacher
        students = [s for s in known_speakers if s != teacher]
        role_info = {"method": "manual_teacher", "teacher": teacher, "students": students}
    elif role_cfg == "none" or not known_speakers:
        teacher, students = None, known_speakers
    elif role_cfg == "spk1":
        teacher = "spk1"
        students = [s for s in known_speakers if s != teacher]
        role_info = {"method": "fixed_spk1", "teacher": teacher, "students": students}
    else:
        known_stats = {speaker: per_speaker[speaker] for speaker in known_speakers}
        role_info = score_speaker_roles(utterances, known_stats, turns, cfg)
        teacher = role_info.get("teacher")
        students = role_info["students"]

    teacher_stats = per_speaker.get(teacher, {}) if teacher else {}
    student_ratio = sum(per_speaker[s]["ratio_of_speech"] for s in students) if students else 0.0

    # --- 话轮与互动 ---
    ordered = sorted(utterances, key=lambda u: u.start)
    switches = sum(
        1 for a, b in zip(ordered, ordered[1:])
        if a.speaker != b.speaker and "unknown" not in (a.speaker, b.speaker)
    )
    student_turns = sum(1 for u in ordered if u.speaker in students)

    # 教师提问 -> 学生开口的应答延迟
    latencies: list[float] = []
    for i, u in enumerate(ordered):
        if not u.is_question or u.speaker != teacher:
            continue
        for nxt in ordered[i + 1: i + 4]:
            if nxt.speaker in students:
                latencies.append(max(0.0, nxt.start - u.end))
                break

    questions_total = sum(1 for u in ordered if u.is_question)
    teacher_questions = sum(1 for u in ordered if u.is_question and u.speaker == teacher)
    # 设问（自问自答）不再从提问里剔除，而是在旁边给一个"有效提问"口径：
    # 报告里可以写"提问 26 次，其中 17 次为设问式自问，有效留白提问 9 次"，
    # 既不丢真提问，又保留原来的可解释性。
    self_questions = sum(1 for u in ordered if u.self_question)
    questions_effective = sum(1 for u in ordered if u.is_question and not u.self_question)

    # --- 语速曲线 ---
    n_bins = max(1, int(np.ceil(total_s / bins))) if total_s > 0 else 1
    rate_series = []
    for b in range(n_bins):
        lo, hi = b * bins, min(total_s, (b + 1) * bins)
        in_bin = [u for u in ordered if u.start < hi and u.end > lo]
        chars = sum(u.n_chars for u in in_bin)
        talk = sum(overlap(u.start, u.end, lo, hi) for u in in_bin)
        rate_series.append(
            {
                "bin_start": round(lo, 1),
                "bin_end": round(hi, 1),
                "talk_s": round(talk, 2),
                "chars": chars,
                "cpm": round(chars / (talk / 60.0), 2) if talk > 1.0 else 0.0,
            }
        )

    confidences = [u.confidence for u in ordered]
    low_conf = sum(1 for c in confidences if c < 0.6)
    spk_confs = [u.speaker_conf for u in ordered]
    low_spk = sum(1 for c in spk_confs if c < 0.6)

    return {
        "summary": {
            "total_duration_s": round(total_s, 3),
            "speech_duration_s": round(speech_total, 3),
            "speech_ratio": round(speech_total / max(total_s, EPS), 4),
            "n_utterances": len(ordered),
            "n_speakers": len(known_speakers),
            "teacher": teacher,
            "students": students,
            "teacher_talk_ratio_of_speech": round(teacher_stats.get("ratio_of_speech", 0.0), 4),
            "student_talk_ratio_of_speech": round(student_ratio, 4),
            "teacher_speaking_rate_cpm": teacher_stats.get("speaking_rate_cpm", 0.0),
            "questions_total": questions_total,
            "questions_effective": questions_effective,
            "self_questions": self_questions,
            "teacher_questions": teacher_questions,
            "questions_per_min": round(questions_total / (total_s / 60.0), 2) if total_s > 0 else 0.0,
            "turn_switches": switches,
            "student_turns": student_turns,
            "mean_response_latency_s": round(float(np.mean(latencies)), 2) if latencies else None,
            "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
            "low_confidence_ratio": round(low_conf / len(confidences), 4) if confidences else 0.0,
            "speaker_conf_mean": round(float(np.mean(spk_confs)), 4) if spk_confs else 0.0,
            "low_speaker_conf_ratio": round(low_spk / len(spk_confs), 4) if spk_confs else 0.0,
            "teacher_role_method": role_info.get("method"),
            "teacher_role_margin": role_info.get("margin"),
        },
        "per_speaker": per_speaker,
        "role_scores": role_info.get("scores", {}),
        "role_features": role_info.get("features", {}),
        "silence": silence_stats(turns, total_s, min_silence),
        "speaking_rate_series": rate_series,
        "utterance_count_by_speaker": {s: per_speaker[s]["n_utterances"] for s in speakers},
    }


def timeline_matrix(
    turns: list[Turn],
    total_s: float,
    bin_s: float = 1.0,
) -> dict:
    """时间轴矩阵：每个说话人在各 bin 的发音秒数，供可视化使用。"""
    speakers = sorted({t.speaker for t in turns})
    n_bins = max(1, int(np.ceil(total_s / bin_s)))
    mat = {spk: np.zeros(n_bins, dtype=np.float32) for spk in speakers}
    for turn in turns:
        for b in range(n_bins):
            lo, hi = b * bin_s, (b + 1) * bin_s
            ov = overlap(turn.start, turn.end, lo, hi)
            if ov > 0:
                mat[turn.speaker][b] += ov
    return {
        "bin_s": bin_s,
        "starts": [round(b * bin_s, 2) for b in range(n_bins)],
        "speakers": speakers,
        "values": {spk: np.round(v, 3).tolist() for spk, v in mat.items()},
    }

"""语义校正层的公共数据结构。

两轮校正共享同一套词汇表：第一轮的 :class:`Issue`（问题区间与建议），
第二轮的 :class:`Correction`（局部动作），以及给 LLM 看的 :class:`SegmentView`。

术语约定：

- ``segment_id`` 是句子的**稳定标识**（``s0001``），不随重新编号变化；
  LLM 只能通过它引用句子，避免"第 37 句"在分窗后错位。
- ``issue_types`` 取值受 :data:`ISSUE_TYPES` 约束，第一轮不得自造类型。
- ``candidate_speakers`` 只能来自声学已有说话人集合，允许使用角色别名
  teacher / student / other，但别名必须在本地解析回已有说话人。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 第一轮允许提出的问题类型（与需求逐条对应）
ISSUE_TYPES: tuple[str, ...] = (
    "speaker_conflict",        # 说话人标签与语义冲突（教师句判给学生）
    "cross_role_sentence",     # 一句话横跨两个角色（师问生答粘在一起）
    "qa_mismatch",             # 教师提问与学生回答错配
    "narration_or_reading",    # 朗读/旁白被当成课堂对话
    "low_confidence",          # 低置信片段（识别或声纹）
    "segmentation",            # 明显断句问题（句子被切断或粘连）
)

PRIORITIES: tuple[str, ...] = ("high", "medium", "low")

# 第二轮允许的动作。旧动作保留兼容已有 review_log，新协议使用语义化工具。
ACTIONS: tuple[str, ...] = ("keep", "relabel", "split", "clean", "uncertain", "rewrite_text", "merge_lines", "split_line", "reassign_speaker", "replace_range")

# 第一轮的建议动作：允许 none，表示"仅提示、无需改动"
SUGGESTED_ACTIONS: tuple[str, ...] = ACTIONS + ("none",)

# 角色别名：LLM 可以直接说 teacher/student/other，本地负责解析成真实说话人
ROLE_ALIASES: tuple[str, ...] = ("teacher", "student", "other")

DECISION_ACOUSTIC = "acoustic"
DECISION_SEMANTIC = "semantic"
DECISION_MANUAL = "manual"


def segment_id_of(index: int) -> str:
    """句子序号 -> 稳定标识（``s0001``）。"""
    return f"s{int(index) + 1:04d}"


@dataclass
class SegmentView:
    """给 LLM 看的句子视图（只读快照，不回写声学链路）。"""

    segment_id: str
    index: int
    start: float
    end: float
    speaker: str
    text: str
    confidence: float = 1.0
    speaker_conf: float = 1.0
    is_question: bool = False
    words: list[dict] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def n_words(self) -> int:
        return len(self.words)

    @property
    def word_boundaries(self) -> list[float]:
        """词与词之间的全部可用切分时刻（split 只能落在这些点上）。"""
        return [round(float(w["end"]), 3) for w in self.words[:-1]]

    def to_prompt(self, *, include_words: bool = True) -> dict:
        payload = {
            "segment_id": self.segment_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
            "text": self.text,
            "confidence": round(float(self.confidence), 3),
            "speaker_confidence": round(float(self.speaker_conf), 3),
            "is_question": bool(self.is_question),
        }
        if self.words and include_words:
            # 词级时间戳是第二轮 split 的唯一合法边界，必须一并给出；
            # 第一轮只做语义审查，不带词表（长课整篇会白白多几倍 token）
            payload["words"] = [
                {"text": str(w.get("text", "")), "start": round(float(w["start"]), 3),
                 "end": round(float(w["end"]), 3)}
                for w in self.words
            ]
        return payload

    def to_line(self) -> str:
        """第一轮用的紧凑语料格式；时间、置信度和内部 id 不进入模型上下文。"""
        return f"{self.index + 1} {self.text_role}:{self.text}"

    @property
    def text_role(self) -> str:
        """保守角色占位；编排层会在发送前按 role_map 映射真实角色。"""
        return self.speaker if self.speaker in ("老师", "学生") else self.speaker


@dataclass
class Issue:
    """第一轮输出的一个问题区间。"""

    segment_id: str
    issue_types: list[str]
    priority: str = "medium"
    suggested_action: str = "none"
    evidence: str = ""
    candidate_speakers: list[str] = field(default_factory=list)
    # 本地补的字段：所属窗口、句子序号（用于相邻合并）
    index: int = -1

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "issue_types": list(self.issue_types),
            "priority": self.priority,
            "suggested_action": self.suggested_action,
            "evidence": self.evidence,
            "candidate_speakers": list(self.candidate_speakers),
        }

    @property
    def has_role_signal(self) -> bool:
        """是否含"角色/说话人"类冲突（这类问题即使置信度高也要复核）。"""
        return bool(
            {"speaker_conflict", "cross_role_sentence", "qa_mismatch", "narration_or_reading"}
            & set(self.issue_types)
        )


@dataclass
class Correction:
    """第二轮输出的一个局部动作。"""

    segment_id: str
    action: str
    confidence: float = 0.0
    reason: str = ""
    speaker: str | None = None
    split_word_index: int | None = None
    original: str = ""
    cleaned: str = ""

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "action": self.action,
            "speaker": self.speaker,
            "split_word_index": self.split_word_index,
            "original": self.original,
            "cleaned": self.cleaned,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
        }

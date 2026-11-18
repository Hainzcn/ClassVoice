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

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def n_chars(self) -> int:
        return count_chars(self.text)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "speaker": self.speaker,
            "text": self.text,
            "n_chars": self.n_chars,
            "confidence": round(self.confidence, 4),
            "is_question": self.is_question,
            "self_question": self.self_question,
        }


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
) -> int:
    """过滤课堂里的「设问」：自问自答不算提问。

    真实录课的讲授式设问密度极高（"那么它的结构什么样呢？我们来看一看"），
    任何标点模型都会给它补问号；把这种句子算进提问次数会让指标彻底失真
    （实测不过滤时 5~6 次/分，是正常课堂的 3~10 倍）。规则：

        判为疑问 + 同一说话人在 gap_s 内还有后续语音 -> 标记 self_question，
        并从 is_question 中剔除。

    关键点是**不看后续那句是不是疑问句**：课堂设问常常连着两三个短问句
    （"基区怎么样呢？/ 多子是什么啊？/ 空穴对不对？"）才接陈述，只看紧邻
    一句会把整串都留下。

    gap_s 的物理含义是「让出话轮的最短停顿」：1 s 略高于人的应答反应时间，
    教师若在 1 s 内接着说，说明根本没给回答机会，只能是设问。放宽该值会连带
    吞掉互动课堂里的真提问——实测 12 片素材上 1.0 s 保留 31 次（0.28 次/分），
    3.0 s 只剩 14 次，过严。

    学生作答（换人）与留白提问不受影响。返回被剔除的条数。
    """
    n = 0
    for i, cur in enumerate(utterances):
        if not cur.is_question:
            continue
        nxt = utterances[i + 1] if i + 1 < len(utterances) else None
        if nxt is None or nxt.speaker != cur.speaker:
            continue
        if nxt.start - cur.end > gap_s:
            continue
        cur.is_question = False
        cur.self_question = True
        n += 1
    return n


def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def assign_speaker(segment: ASRSegment, turns: list[Turn], fallback: str = "unknown") -> str:
    """按最大时间重叠把识别句归到说话人回合。"""
    if not turns:
        return fallback
    best, best_overlap = fallback, 0.0
    for turn in turns:
        ov = overlap(segment.start, segment.end, turn.start, turn.end)
        if ov > best_overlap:
            best, best_overlap = turn.speaker, ov
    if best_overlap <= 0:
        # 无重叠时取最近回合，避免产生孤立的 unknown
        nearest = min(turns, key=lambda t: min(abs(t.start - segment.end), abs(segment.start - t.end)))
        return nearest.speaker
    return best


def build_utterances(
    segments: list[ASRSegment],
    turns: list[Turn],
    *,
    min_duration: float = 0.3,
    particles: list[str] | None = None,
    prefixes: list[str] | None = None,
    filter_self_questions: bool = True,
    self_question_gap_s: float = 3.0,
) -> list[Utterance]:
    """识别片段 -> Utterance 列表（补说话人、过滤过短、标记提问）。"""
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
            )
        )
    if filter_self_questions:
        suppress_self_questions(out, gap_s=self_question_gap_s)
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

    # --- 角色推断：说话时长最长者为教师 ---
    role_cfg = cfg.get_path("metrics.teacher_role", "auto")
    if role_cfg == "none" or not per_speaker:
        teacher, students = None, speakers
    elif role_cfg == "spk1":
        teacher = "spk1"
        students = [s for s in speakers if s != teacher]
    else:
        teacher = max(per_speaker, key=lambda s: per_speaker[s]["duration_s"])
        students = [s for s in speakers if s != teacher]

    teacher_stats = per_speaker.get(teacher, {}) if teacher else {}
    student_ratio = sum(per_speaker[s]["ratio_of_speech"] for s in students) if students else 0.0

    # --- 话轮与互动 ---
    ordered = sorted(utterances, key=lambda u: u.start)
    switches = sum(1 for a, b in zip(ordered, ordered[1:]) if a.speaker != b.speaker)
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

    return {
        "summary": {
            "total_duration_s": round(total_s, 3),
            "speech_duration_s": round(speech_total, 3),
            "speech_ratio": round(speech_total / max(total_s, EPS), 4),
            "n_utterances": len(ordered),
            "n_speakers": len(speakers),
            "teacher": teacher,
            "students": students,
            "teacher_talk_ratio_of_speech": round(teacher_stats.get("ratio_of_speech", 0.0), 4),
            "student_talk_ratio_of_speech": round(student_ratio, 4),
            "teacher_speaking_rate_cpm": teacher_stats.get("speaking_rate_cpm", 0.0),
            "questions_total": questions_total,
            "teacher_questions": teacher_questions,
            "questions_per_min": round(questions_total / (total_s / 60.0), 2) if total_s > 0 else 0.0,
            "turn_switches": switches,
            "student_turns": student_turns,
            "mean_response_latency_s": round(float(np.mean(latencies)), 2) if latencies else None,
            "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
            "low_confidence_ratio": round(low_conf / len(confidences), 4) if confidences else 0.0,
        },
        "per_speaker": per_speaker,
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

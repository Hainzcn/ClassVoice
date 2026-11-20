"""把通过校验的第二轮动作写回转写，并重建句子序列。

这里只做"应用"，不做判断——校验在 :mod:`constraints`，筛选在 :mod:`select`。
两条硬约束：

- **原始文本永不丢失**：每个被改动的句子都保留 ``original``，最终文本放在
  ``cleaned``；``text`` 用哪一份由 ``semantic.text_mode`` 决定。
- **时间轴不由模型提供**：split 的起止时间直接取自词级时间戳；relabel/clean
  不改 start/end，一个字都不动。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..metrics.teaching import Utterance, is_question
from .constraints import check_correction
from .types import DECISION_ACOUSTIC, DECISION_SEMANTIC, Correction, SegmentView


@dataclass
class ApplyResult:
    utterances: list[Utterance] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    n_applied: int = 0
    n_reverted: int = 0
    n_pending: int = 0
    n_kept: int = 0
    n_uncertain: int = 0
    changed: bool = False
    action_counts: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "n_applied": self.n_applied,
            "n_reverted": self.n_reverted,
            "n_pending": self.n_pending,
            "n_kept": self.n_kept,
            "n_uncertain": self.n_uncertain,
            "changed": self.changed,
            "action_counts": dict(self.action_counts),
        }


def _bump(counts: dict, key: str) -> None:
    counts[key] = counts.get(key, 0) + 1


def apply_corrections(
    utterances: list[Utterance],
    corrections: dict[str, Correction],
    views: dict[str, SegmentView],
    *,
    allowed_speakers: list[str],
    role_map: dict[str, str],
    auto_apply_threshold: float = 0.75,
    text_mode: str = "cleaned",
    split_min_part_s: float = 0.4,
    split_min_part_chars: int = 2,
    max_clean_delete_ratio: float = 0.3,
    particles: list[str] | None = None,
    prefixes: list[str] | None = None,
) -> ApplyResult:
    """逐句应用动作，返回新句子列表与逐条留痕。"""
    out: list[Utterance] = []
    records: list[dict] = []
    result = ApplyResult(action_counts={})

    for utt in utterances:
        sid = getattr(utt, "segment_id", "") or ""
        corr = corrections.get(sid)
        if corr is None:
            out.append(utt)
            continue

        view = views.get(sid)
        if view is None:  # 理论上不会发生：views 由同一批句子构建
            out.append(utt)
            continue

        check = check_correction(
            corr, view,
            allowed_speakers=allowed_speakers,
            role_map=role_map,
            split_min_part_s=split_min_part_s,
            split_min_part_chars=split_min_part_chars,
            max_clean_delete_ratio=max_clean_delete_ratio,
        )

        base_record = {
            "segment_id": sid,
            "action": corr.action,
            "confidence": round(float(corr.confidence), 4),
            "reason": corr.reason,
            "speaker_before": utt.speaker,
        }

        if not check.ok:
            # 校验失败 -> 回退原始声学结果，但保留"待人工确认"标记
            utt.needs_review = True
            utt.semantic_action = f"reverted:{corr.action}"
            utt.semantic_reason = check.error
            out.append(utt)
            result.n_reverted += 1
            _bump(result.action_counts, "reverted")
            records.append({**base_record, "status": "reverted", "error": check.error})
            continue

        if corr.action == "keep" or (corr.action != "uncertain" and check.noop):
            utt.needs_review = False
            utt.decision_source = DECISION_ACOUSTIC
            utt.semantic_action = "keep"
            utt.semantic_confidence = round(float(corr.confidence), 4)
            utt.semantic_reason = corr.reason
            out.append(utt)
            result.n_kept += 1
            _bump(result.action_counts, "keep")
            records.append({**base_record, "status": "kept"})
            continue

        if corr.action == "uncertain":
            utt.needs_review = True
            utt.decision_source = DECISION_ACOUSTIC
            utt.semantic_action = "uncertain"
            utt.semantic_confidence = round(float(corr.confidence), 4)
            utt.semantic_reason = corr.reason
            out.append(utt)
            result.n_uncertain += 1
            _bump(result.action_counts, "uncertain")
            records.append({**base_record, "status": "uncertain"})
            continue

        if float(corr.confidence) < float(auto_apply_threshold):
            # 置信度不够：只记录、不改写，交人工复核
            utt.needs_review = True
            utt.decision_source = DECISION_ACOUSTIC
            utt.semantic_action = f"pending:{corr.action}"
            utt.semantic_confidence = round(float(corr.confidence), 4)
            utt.semantic_reason = corr.reason
            utt.cleaned = check.cleaned or utt.text
            out.append(utt)
            result.n_pending += 1
            _bump(result.action_counts, "pending")
            records.append({
                **base_record, "status": "pending",
                "error": f"置信度 {corr.confidence:.2f} < auto_apply_threshold {auto_apply_threshold:.2f}",
            })
            continue

        if corr.action == "relabel":
            speaker = check.speaker or utt.speaker
            utt.original = utt.text
            utt.cleaned = utt.text
            utt.speaker = speaker
            utt.speakers = [speaker]
            utt.needs_review = False
            utt.decision_source = DECISION_SEMANTIC
            utt.semantic_action = "relabel"
            utt.semantic_confidence = round(float(corr.confidence), 4)
            utt.semantic_reason = corr.reason
            out.append(utt)
            result.n_applied += 1
            result.changed = True
            _bump(result.action_counts, "relabel")
            records.append({**base_record, "status": "applied",
                            "speaker_after": speaker, "decision_source": DECISION_SEMANTIC})
            continue

        if corr.action == "clean":
            cleaned = check.cleaned or utt.text
            utt.original = utt.text
            utt.cleaned = cleaned
            if text_mode == "cleaned":
                utt.text = cleaned
            utt.needs_review = False
            utt.decision_source = DECISION_SEMANTIC
            utt.semantic_action = "clean"
            utt.semantic_confidence = round(float(corr.confidence), 4)
            utt.semantic_reason = corr.reason
            out.append(utt)
            result.n_applied += 1
            result.changed = True
            _bump(result.action_counts, "clean")
            records.append({**base_record, "status": "applied",
                            "text_after": cleaned, "decision_source": DECISION_SEMANTIC})
            continue

        if corr.action == "split":
            pieces = _split_utterance(
                utt, check.split_word_index or 0,
                confidence=float(corr.confidence), reason=corr.reason,
                particles=particles, prefixes=prefixes,
            )
            if len(pieces) < 2:
                utt.needs_review = True
                utt.semantic_action = "reverted:split"
                utt.semantic_reason = "拆分产物不足两段"
                out.append(utt)
                result.n_reverted += 1
                _bump(result.action_counts, "reverted")
                records.append({**base_record, "status": "reverted",
                                "error": "拆分产物不足两段"})
                continue
            out.extend(pieces)
            result.n_applied += 1
            result.changed = True
            _bump(result.action_counts, "split")
            records.append({**base_record, "status": "applied",
                            "split_at": check.split_word_index,
                            "decision_source": DECISION_SEMANTIC})
            continue

        # 不应到达：check_correction 已覆盖全部动作
        out.append(utt)
        records.append({**base_record, "status": "reverted", "error": "未处理的动作"})

    out.sort(key=lambda u: (u.start, u.end))
    for i, utt in enumerate(out):
        utt.index = i
    result.utterances = out
    result.records = records
    return result


def _split_utterance(
    utt: Utterance,
    k: int,
    *,
    confidence: float,
    reason: str,
    particles: list[str] | None,
    prefixes: list[str] | None,
) -> list[Utterance]:
    """按词级下标把一句拆成两句（标点跟随各自侧，时间取自词级时间戳）。

    注意：split 必然重排文本结构，因此 ``text_mode`` 对它不生效——
    两段的文本只能由各自那半的词重建，模型给的 cleaned 不能用在拆分结果上。
    """
    words = list(utt.words or [])
    if not 0 < k < len(words):
        return [utt]
    left, right = words[:k], words[k:]
    pieces: list[Utterance] = []
    for ws in (left, right):
        text = "".join(str(w.get("text", "")) for w in ws).strip()
        if not text:
            return [utt]
        start, end = float(ws[0]["start"]), float(ws[-1]["end"])
        spans = [
            w for w in (utt.word_spans or [])
            if float(w.get("end", 0)) > start and float(w.get("start", 0)) < end
        ]
        pieces.append(replace(
            utt,
            start=start,
            end=end,
            text=text,
            words=list(ws),
            word_spans=spans,
            is_question=is_question(text, particles, prefixes),
            self_question=False,
            original=utt.text,
            cleaned=text,
            decision_source=DECISION_SEMANTIC,
            needs_review=False,
            semantic_action="split",
            semantic_confidence=round(confidence, 4),
            semantic_reason=reason,
        ))
    return pieces

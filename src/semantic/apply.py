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


def _resolve_operation_speaker(value: object, role_map: dict[str, str] | None, fallback: str = "") -> str:
    """Resolve Chinese role aliases to the original acoustic speaker id."""
    raw = str(value or "")
    aliases = {"老师": "teacher", "teacher": "teacher", "学生": "student", "student": "student"}
    if raw in aliases:
        return str((role_map or {}).get(aliases[raw]) or fallback)
    return str((role_map or {}).get(raw) or raw or fallback)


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


def apply_tool_operations(utterances: list[Utterance], operations: list[dict], *,
                          auto_apply_threshold: float = 0.75,
                          role_map: dict[str, str] | None = None) -> ApplyResult:
    """应用新协议工具操作。行号仍指向原始输入，时间轴由本地对象保留。"""
    out = list(utterances)
    for u in out:
        setattr(u, "_semantic_source_line", int(getattr(u, "index", 0)) + 1)
    result = ApplyResult(action_counts={})
    for op in operations:
        try:
            tool = str(op.get("tool", "keep")); start = int(op.get("line_start")); end = int(op.get("line_end", start))
            confidence = float(op.get("confidence", 0.0))
        except (TypeError, ValueError):
            result.n_reverted += 1; _bump(result.action_counts, "reverted"); continue
        if tool == "keep" or confidence < auto_apply_threshold:
            result.n_pending += 1; _bump(result.action_counts, "pending"); continue
        targets = [u for u in out if start <= int(getattr(u, "_semantic_source_line", getattr(u, "index", -1) + 1)) <= end]
        if not targets:
            result.n_reverted += 1; _bump(result.action_counts, "reverted"); continue
        speaker = op.get("speaker")
        resolved_speaker = _resolve_operation_speaker(speaker, role_map, targets[0].speaker)
        if tool == "reassign_speaker":
            if speaker not in ("老师", "学生", "teacher", "student") or not resolved_speaker:
                result.n_reverted += 1; _bump(result.action_counts, "reverted"); continue
            for u in targets:
                u.original = u.text; u.cleaned = u.text; u.speaker = resolved_speaker; u.speakers = [resolved_speaker]
                u.semantic_action = "reassign_speaker"; u.semantic_confidence = confidence; u.decision_source = DECISION_SEMANTIC
            result.n_applied += 1; result.changed = True; _bump(result.action_counts, tool); continue
        if tool in ("rewrite_text", "replace_range"):
            pieces = op.get("segments") or []
            if tool == "rewrite_text":
                text = str(op.get("text") or (pieces[0].get("text") if pieces else ""))
                pieces = [{"speaker": speaker or targets[0].speaker, "text": text}]
            if tool == "replace_range" and len(pieces) != len(targets):
                # 范围替换允许一变多、多变一或删除；时间轴按原范围均匀切分，
                # 词级数据只在一对一改写时保留，避免伪造词边界。
                base, last = targets[0], targets[-1]
                span_start, span_end = float(base.start), float(last.end)
                duration = max(0.001, span_end - span_start)
                old = list(targets)
                created: list[Utterance] = []
                if pieces:
                    for i, piece in enumerate(pieces):
                        text = str(piece.get("text", "")).strip()
                        if not text:
                            continue
                        a = span_start + duration * i / len(pieces)
                        b = span_start + duration * (i + 1) / len(pieces)
                        speaker_name = _resolve_operation_speaker(piece.get("speaker"), role_map, base.speaker)
                        created.append(replace(base, start=a, end=b, text=text,
                                               speaker=speaker_name, speakers=[speaker_name], words=[], word_spans=[],
                                               original=base.text, cleaned=text,
                                               semantic_action=tool, semantic_confidence=confidence,
                                               decision_source=DECISION_SEMANTIC, needs_review=False))
                out = [u for u in out if u not in old] + created
                result.n_applied += 1; result.changed = True; _bump(result.action_counts, tool); continue
            for u, piece in zip(targets, pieces):
                text = str(piece.get("text", "")).strip()
                if not text: continue
                u.original = u.text; u.cleaned = text; u.text = text
                if piece.get("speaker") in ("老师", "学生", "teacher", "student"):
                    u.speaker = _resolve_operation_speaker(piece["speaker"], role_map, u.speaker); u.speakers = [u.speaker]
                u.semantic_action = tool; u.semantic_confidence = confidence; u.decision_source = DECISION_SEMANTIC
            result.n_applied += 1; result.changed = True; _bump(result.action_counts, tool); continue
        if tool == "merge_lines":
            text = str(op.get("text") or "" ).strip() or "".join(u.text for u in targets)
            base = targets[0]; base.original = base.text; base.cleaned = text; base.text = text
            if speaker in ("老师", "学生", "teacher", "student") and resolved_speaker: base.speaker = resolved_speaker; base.speakers = [base.speaker]
            base.end = targets[-1].end; base.words = [w for u in targets for w in (u.words or [])]
            setattr(base, "_semantic_source_line", start)
            out = [u for u in out if u not in targets or u is base]
            base.semantic_action = tool; base.semantic_confidence = confidence; base.decision_source = DECISION_SEMANTIC
            result.n_applied += 1; result.changed = True; _bump(result.action_counts, tool); continue
        if tool == "split_line" and len(targets) == 1:
            indices = op.get("split_word_indices") or []
            if len(indices) == 1:
                pieces = _split_utterance(targets[0], int(indices[0]), confidence=confidence, reason=str(op.get("reason", "")), particles=None, prefixes=None)
                if len(pieces) == 2:
                    for piece in pieces:
                        setattr(piece, "_semantic_source_line", start)
                    out = [p for u in out for p in (pieces if u is targets[0] else [u])]
                    result.n_applied += 1; result.changed = True; _bump(result.action_counts, tool); continue
        result.n_reverted += 1; _bump(result.action_counts, "reverted")
    for i, u in enumerate(sorted(out, key=lambda x: (x.start, x.end))): u.index = i
    result.utterances = sorted(out, key=lambda x: (x.start, x.end))
    result.records = [{"tool": op.get("tool"), "line_start": op.get("line_start"), "line_end": op.get("line_end"), "status": "processed"} for op in operations]
    return result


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

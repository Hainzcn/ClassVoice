"""两轮语义校正的编排。

    第一轮（全局审查） -> 本地筛选合并 -> 第二轮（局部校正） -> 本地约束 -> 重组

设计上刻意"重本地、轻模型"：

- 第一轮之后所有决策都在本地可见（合并、打分、保留、批量），
  模型只负责"指认可疑"，不负责"决定改不改"；
- 第二轮只拿到嫌疑区间，动作被限制在 keep/relabel/split/clean/uncertain；
- 每一个动作都要过 :mod:`constraints` 的校验，失败即回退；
- 任何异常（provider 不可用、JSON 不合法、schema 不符）都整体降级回原始
  声学结果，并写进 ``review_log.json``——语义层坏了不能拖垮主链路。

统计口径写进 ``metrics.semantic``，逐条留痕写进 ``review_log.json``。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..speaker.recluster import turns_from_utterances
from ..speaker.rttm import Turn
from ..metrics.teaching import Utterance
from .apply import ApplyResult, apply_corrections, apply_tool_operations
from .prompts import (
    FIRST_PASS_SYSTEM,
    second_pass_system,
    first_pass_payload,
    first_pass_user,
    second_pass_payload,
    second_pass_user,
    MAXIMAL_SYSTEMS,
    maximal_user,
)
from .providers import ProviderError, get_provider
from .schema import (SCHEMA_FIRST_PASS, SCHEMA_SECOND_PASS, SCHEMA_MAXIMAL_TEXT,
                      SCHEMA_MAXIMAL_SPLIT, SCHEMA_MAXIMAL_SPEAKER, SchemaError, require)
from .select import batch_regions, merge_issues, select_regions
from .types import Correction, Issue, SegmentView, segment_id_of
from ..app.events import TaskCancelled

MOCK_NOTE = (
    "provider=mock 的输出仅用于验证代码路径，不得作为实验结果；"
    "正式实验必须接入真实模型并人工抽查 review_log.json"
)


@dataclass
class SemanticOutcome:
    """语义层产出：校正后的句子、时间轴、统计与完整审查日志。"""

    utterances: list[Utterance]
    turns: list[Turn]
    stats: dict = field(default_factory=dict)
    log: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def ensure_segment_ids(utterances: list[Utterance]) -> dict[str, int]:
    """补齐稳定 id 并返回 ``id -> 句序号`` 映射（幂等）。"""
    index_of: dict[str, int] = {}
    for i, utt in enumerate(utterances):
        if not getattr(utt, "segment_id", ""):
            utt.segment_id = segment_id_of(i)
        index_of[utt.segment_id] = i
    return index_of


def build_views(utterances: list[Utterance]) -> dict[str, SegmentView]:
    views: dict[str, SegmentView] = {}
    for utt in utterances:
        sid = utt.segment_id
        views[sid] = SegmentView(
            segment_id=sid,
            index=utt.index,
            start=float(utt.start),
            end=float(utt.end),
            speaker=str(utt.speaker),
            text=str(utt.text),
            confidence=float(utt.confidence),
            speaker_conf=float(utt.speaker_conf),
            is_question=bool(utt.is_question),
            words=list(utt.words or []),
        )
    return views


def build_role_map(utterances: list[Utterance]) -> dict[str, str]:
    """把 teacher/student/other 解析成真实说话人。

    只用"累计说话时长最长者为教师"这一条**保守先验**（与 metrics 的角色推断
    方向一致，但不参与指标计算）。它只影响 relabel 的候选解析：
    解析不出来就当非法动作回退，绝不新造说话人。
    """
    totals: dict[str, float] = {}
    for utt in utterances:
        if not utt.speaker or utt.speaker == "unknown":
            continue
        totals[utt.speaker] = totals.get(utt.speaker, 0.0) + max(0.0, utt.end - utt.start)
    if not totals:
        return {"teacher": "", "student": "", "other": "unknown"}
    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    teacher = ranked[0][0]
    student = ranked[1][0] if len(ranked) > 1 else ""
    return {"teacher": teacher, "student": student, "other": "unknown"}


def _pass1_windows(n: int, size: int, ctx: int) -> list[tuple[int, int, int, int]]:
    """返回 (review_start, review_end, payload_start, payload_end)。"""
    size = max(1, int(size))
    if n <= size:
        return [(0, n, 0, n)]
    out: list[tuple[int, int, int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + size)
        out.append((start, end, max(0, start - ctx), min(n, end + ctx)))
        start = end
    return out


def _parse_issues(payload: dict, known: set[str], *, line_to_sid: dict[int, str] | None = None) -> tuple[list[Issue], int]:
    issues: list[Issue] = []
    invalid = 0
    # 新协议：区间按数字行号引用；转换为内部稳定 segment id，后续应用层仍只认 id。
    for raw in payload.get("regions") or []:
        try:
            start, end = int(raw.get("start_line")), int(raw.get("end_line"))
        except (TypeError, ValueError):
            invalid += 1
            continue
        if line_to_sid is None or start > end:
            invalid += 1
            continue
        ids = [line_to_sid[n] for n in range(start, end + 1) if n in line_to_sid]
        if not ids:
            invalid += 1
            continue
        types = [str(t) for t in raw.get("issue_types") or ["cross_role_sentence"]]
        for sid in ids:
            issues.append(Issue(segment_id=sid, issue_types=types,
                                priority=str(raw.get("priority", "medium")),
                                suggested_action="none", evidence=str(raw.get("problem", "")),
                                candidate_speakers=[str(s) for s in raw.get("candidate_speakers") or []]))
    for raw in payload.get("segments") or []:
        sid = str(raw.get("segment_id", ""))
        if sid not in known:
            invalid += 1
            continue
        issues.append(Issue(
            segment_id=sid,
            issue_types=[str(t) for t in raw.get("issue_types") or []],
            priority=str(raw.get("priority", "medium")),
            suggested_action=str(raw.get("suggested_action", "none")),
            evidence=str(raw.get("evidence", "")),
            candidate_speakers=[str(s) for s in raw.get("candidate_speakers") or []],
        ))
    return issues, invalid


def _acoustic_fallback_issues(views: dict[str, SegmentView], min_confidence: float) -> list[Issue]:
    """第一轮关闭时的替代嫌疑池：只看声学置信度，不猜语义。"""
    out: list[Issue] = []
    for sid, view in views.items():
        if view.speaker_conf < min_confidence or view.confidence < min_confidence:
            out.append(Issue(
                segment_id=sid,
                issue_types=["low_confidence"],
                priority="medium",
                suggested_action="uncertain",
                evidence=(f"声纹归属 {view.speaker_conf:.2f} / 识别置信度 "
                          f"{view.confidence:.2f} 低于 {min_confidence:.2f}"),
            ))
    return out


def _context_lines(ordered: list[SegmentView], index_of: dict[str, int], sid: str,
                   ctx: int, role_map: dict[str, str] | None = None) -> tuple[list[str], list[str]]:
    i = index_of.get(sid)
    if i is None or ctx <= 0:
        return [], []
    def line(v: SegmentView) -> str:
        role = "老师" if role_map and role_map.get("teacher") == v.speaker else "学生"
        return f"{v.index + 1} {role}:{v.text}"
    before = [line(ordered[j]) for j in range(max(0, i - ctx), i)]
    after = [line(ordered[j]) for j in range(i + 1, min(len(ordered), i + 1 + ctx))]
    return before, after


def _parse_corrections(payload: dict, allowed_ids: set[str]) -> tuple[dict[str, Correction], int]:
    out: dict[str, Correction] = {}
    ignored = 0
    for raw in payload.get("segments") or []:
        sid = str(raw.get("segment_id", ""))
        if sid not in allowed_ids:
            ignored += 1
            continue
        out[sid] = Correction(
            segment_id=sid,
            action=str(raw.get("action", "")),
            confidence=float(raw.get("confidence", 0.0)),
            reason=str(raw.get("reason", "")),
            speaker=(None if raw.get("speaker") in (None, "") else str(raw.get("speaker"))),
            split_word_index=(None if raw.get("split_word_index") in (None, "")
                              else int(raw.get("split_word_index"))),
            original=str(raw.get("original", "") or ""),
            cleaned=str(raw.get("cleaned", "") or ""),
        )
    return out, ignored


def _parse_operations(payload: dict, n_lines: int, allowed_tools: set[str] | None = None) -> tuple[list[dict], int]:
    """解析第二轮工具协议；范围越界的操作只计数并回退。"""
    out, ignored = [], 0
    for raw in payload.get("operations") or []:
        try:
            start, end = int(raw.get("line_start")), int(raw.get("line_end", raw.get("line_start")))
        except (TypeError, ValueError):
            ignored += 1; continue
        if start < 1 or end < start or end > n_lines:
            ignored += 1; continue
        if allowed_tools is not None and str(raw.get("tool", "keep")) not in allowed_tools:
            ignored += 1; continue
        out.append(dict(raw))
    return out, ignored


def _normalize_maximal_operations(payload: dict, stage: str) -> dict:
    """兼容部分网关把操作字段命名成 action/start/end 或 corrected_text。"""
    if not isinstance(payload, dict):
        return {"operations": []}
    raw_ops = payload.get("operations")
    if not isinstance(raw_ops, list):
        return {"operations": []}
    normalized = []
    tool_aliases = {"rewrite": "rewrite_text", "rewrite_text": "rewrite_text",
                    "merge": "merge_lines", "merge_lines": "merge_lines",
                    "split": "split_line", "split_line": "split_line",
                    "speaker": "reassign_speaker", "reassign": "reassign_speaker",
                    "reassign_speaker": "reassign_speaker", "replace": "replace_range",
                    "replace_range": "replace_range", "keep": "keep"}
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        op = dict(item)
        single_line = op.get("line")
        op["line_start"] = op.get("line_start", op.get("start_line", op.get("start", single_line)))
        op["line_end"] = op.get("line_end", op.get("end_line", op.get("end", single_line if single_line is not None else op["line_start"])))
        tool = op.get("tool", op.get("action"))
        if not tool:
            if stage == "text" and any(k in op for k in ("text", "corrected_text", "new_text", "replacement")):
                tool = "rewrite_text"
            elif stage == "speaker" and op.get("speaker"):
                tool = "reassign_speaker"
            else:
                tool = "keep"
        op["tool"] = tool_aliases.get(str(tool).lower(), str(tool))
        if "text" not in op:
            for key in ("corrected_text", "new_text", "replacement"):
                if key in op:
                    op["text"] = op[key]
                    break
        if "confidence" not in op:
            op["confidence"] = 0.9 if op["tool"] != "keep" else 1.0
        # Keep the wire contract phase-local. The common second-pass schema
        # used to make models echo line_start/line_end or speaker fields in
        # the text phase, so strip those fields before validation and logging.
        if stage == "text":
            line = op.get("line", op.get("line_start"))
            op = {"tool": op["tool"], "line": line, "line_start": line,
                  "line_end": line, "text": op.get("text", ""),
                  "confidence": op["confidence"]}
        elif stage == "split":
            op = {k: op[k] for k in ("tool", "line_start", "line_end", "text",
                                     "confidence", "split_word_indices") if k in op}
        elif stage == "speaker":
            op = {k: op[k] for k in ("tool", "line", "line_start", "line_end",
                                     "speaker", "confidence") if k in op}
        normalized.append(op)
    return {"operations": normalized}


def _validate_maximal_operations(operations: list[dict], stage: str) -> tuple[list[dict], int]:
    """Enforce each maximal phase's locality contract before applying edits."""
    valid: list[dict] = []
    ignored = 0
    for op in operations:
        tool = str(op.get("tool", "keep"))
        try:
            start = int(op.get("line_start"))
            end = int(op.get("line_end", start))
        except (TypeError, ValueError):
            ignored += 1
            continue
        span = end - start + 1
        if stage == "text":
            ok = tool in {"rewrite_text", "keep"} and span == 1
        elif stage == "split":
            ok = ((tool == "merge_lines" and 2 <= span <= 4) or
                  (tool == "split_line" and span == 1) or
                  (tool == "keep" and span >= 1))
        else:
            ok = tool in {"reassign_speaker", "keep"} and span == 1
        if not ok:
            ignored += 1
            continue
        valid.append(op)
    return valid, ignored


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
class SemanticAgent:
    """两轮校正的对象式封装（脚本/测试可直接注入 provider）。"""

    def __init__(self, cfg, *, provider: Any = None, logger=None):
        self.cfg = cfg
        self.provider = provider
        self.logger = logger

    def run(self, utterances: list[Utterance], turns: list[Turn]) -> SemanticOutcome:
        return run_semantic_correction(
            utterances, turns, self.cfg, logger=self.logger, provider=self.provider
        )


def _dump_prompt(dump_dir: str, tag: str, serial: int, system: str,
                 user: str, payload: dict) -> None:
    """把真正发给模型的内容落盘，便于复核"到底给了模型什么"。

    三类文件成对出现（同一 ``stem``）：

    - ``<stem>.system.txt``  系统提示词（角色与硬性约束）
    - ``<stem>.user.txt``    **真实 provider 实际发送的上下文**（纯文本）
    - ``<stem>.payload.json`` 同一份输入的结构化等价形式（mock 直接消费它）

    写盘失败不得影响校正主流程，因此整体 try/except 吞掉。
    """
    if not dump_dir:
        return
    try:
        out = Path(dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{tag}_{serial:03d}"
        (out / f"{stem}.system.txt").write_text(system, encoding="utf-8")
        (out / f"{stem}.user.txt").write_text(user, encoding="utf-8")
        (out / f"{stem}.payload.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:  # pragma: no cover - 落盘失败不影响主流程
        pass


def run_semantic_correction(
    utterances: list[Utterance],
    turns: list[Turn],
    cfg,
    *,
    logger=None,
    provider: Any = None,
    progress=None,
    event_sink=None,
) -> SemanticOutcome:
    """跑完两轮语义校正；任何异常都回退到原始声学结果。"""
    enabled = bool(cfg.get_path("semantic.enabled", False))
    if not enabled or not utterances:
        return SemanticOutcome(
            utterances=utterances,
            turns=turns,
            stats={"enabled": False, "reason": "semantic.enabled=false 或转写为空"},
            log={"enabled": False, "reason": "semantic.enabled=false 或转写为空"},
        )

    log = logger
    def report(value: float, desc: str) -> None:
        if progress is not None:
            progress(value, desc=desc)

    def event(kind: str, message: str, value: float | None = None,
              level: str = "info", payload: dict | None = None) -> None:
        if event_sink is None:
            return
        if hasattr(event_sink, "emit"):
            event_sink.emit(kind, stage="llm", progress=value, level=level,
                            message=message, payload=payload or {})
        else:
            event_sink(kind=kind, stage="llm", progress=value, level=level,
                       message=message, payload=payload or {})

    def check_cancel() -> None:
        if event_sink is not None and hasattr(event_sink, "raise_if_cancelled"):
            event_sink.raise_if_cancelled()
    min_conf = float(cfg.get_path("semantic.min_confidence", 0.6))
    first_on = bool(cfg.get_path("semantic.first_pass_enabled", True))
    second_on = bool(cfg.get_path("semantic.second_pass_enabled", True))
    max_ctx = int(cfg.get_path("semantic.max_context_segments", 180))
    merge_gap = int(cfg.get_path("semantic.merge_gap_segments", 1))
    ctx_segs = int(cfg.get_path("semantic.context_segments", 2))
    auto_thresh = float(cfg.get_path("semantic.auto_apply_threshold", 0.75))
    correction_strength = str(cfg.get_path("semantic.correction_strength", "balanced"))
    strength_defaults = {
        "conservative": (max(min_conf, 0.70), max(auto_thresh, 0.88)),
        "balanced": (min_conf, auto_thresh),
        "aggressive": (min(min_conf, 0.50), min(auto_thresh, 0.65)),
        "maximal": (min(min_conf, 0.40), min(auto_thresh, 0.55)),
    }
    min_conf, auto_thresh = strength_defaults.get(correction_strength, (min_conf, auto_thresh))
    text_mode = str(cfg.get_path("semantic.text_mode", "cleaned"))
    split_min_s = float(cfg.get_path("semantic.split_min_part_s", 0.4))
    split_min_chars = int(cfg.get_path("semantic.split_min_part_chars", 2))
    max_del = float(cfg.get_path("semantic.max_clean_delete_ratio", 0.3))
    dump_dir = str(cfg.get_path("semantic.prompt_dump_dir", "") or "").strip()

    index_of = ensure_segment_ids(utterances)
    views = build_views(utterances)
    ordered = [views[s] for s in sorted(views, key=lambda x: index_of[x])]
    speakers = sorted({v.speaker for v in ordered if v.speaker} | {t.speaker for t in turns})
    role_map = build_role_map(utterances)

    review_log: dict = {
        "enabled": True,
        "config": {
            "provider": cfg.get_path("semantic.provider", "mock"),
            "model": cfg.get_path("semantic.model", ""),
            "first_pass_enabled": first_on,
            "second_pass_enabled": second_on,
            "min_confidence": min_conf,
            "max_context_segments": max_ctx,
            "auto_apply_threshold": auto_thresh,
            "correction_strength": correction_strength,
            "text_mode": text_mode,
            "reasoning_effort": cfg.get_path("semantic.reasoning_effort", "off"),
            "reasoning_style": cfg.get_path("semantic.reasoning_style", "auto"),
            "response_format": cfg.get_path("semantic.response_format", "json_object"),
        },
        "speakers": speakers,
        "role_map": role_map,
        "pass1": {"enabled": first_on, "calls": 0, "issues": [], "n_invalid": 0},
        "selection": {},
        "pass2": {"enabled": second_on, "calls": 0, "corrections": [], "n_ignored": 0},
        "apply": {"records": []},
        "degraded": False,
        "degrade_reason": "",
        "topic": "",
        "topics": [],
    }

    if not (first_on or second_on):
        review_log["note"] = "两轮均关闭：未调用任何模型，结果与声学流水线完全一致"
        stats = {
            "enabled": True,
            "skipped": True,
            "reason": "first_pass_enabled=false 且 second_pass_enabled=false",
            "provider": str(cfg.get_path("semantic.provider", "mock")),
            "simulated": False,
        }
        return SemanticOutcome(utterances=utterances, turns=turns, stats=stats, log=review_log)

    def _degrade(reason: str) -> SemanticOutcome:
        event("semantic_failed", f"LLM 校正失败，已保留原始转写：{reason}", 0.9,
              level="error", payload={"fallback": "original", "degrade_reason": reason,
                                      "provider": review_log.get("provider") or review_log["config"].get("provider"),
                                      "model": review_log["config"].get("model", "")})
        review_log["degraded"] = True
        review_log["degrade_reason"] = reason
        if log is not None:
            log.warning("语义校正降级，保留原始声学结果: %s", reason)
        stats = {
            "enabled": True,
            "degraded": True,
            "degrade_reason": reason,
            "provider": review_log["config"]["provider"],
            "simulated": False,
            "pass1": {"calls": review_log["pass1"]["calls"],
                      "n_issues": len(review_log["pass1"]["issues"])},
            "n_applied": 0, "n_reverted": 0, "n_needs_review": 0,
        }
        return SemanticOutcome(utterances=utterances, turns=turns, stats=stats, log=review_log)

    # ---------------- provider ---------------- #
    try:
        llm = provider or get_provider(cfg, min_confidence=min_conf)
    except Exception as exc:  # 未知 provider / 缺依赖
        return _degrade(f"provider 构造失败: {exc}")
    review_log["provider"] = getattr(llm, "name", "unknown")
    review_log["simulated"] = bool(getattr(llm, "simulated", False))
    # provider 自述（模型/端点/思考强度/密钥变量名，**不含密钥本身**），
    # 便于复查"这次到底用了哪个模型、开没开思考"。
    if hasattr(llm, "describe"):
        try:
            review_log["provider_spec"] = llm.describe()
        except Exception:  # pragma: no cover - 自述失败不应影响校正
            pass
    if getattr(llm, "simulated", False):
        review_log["note"] = MOCK_NOTE

    # ---------------- 极致模式：三阶段顺序修复 ---------------- #
    if correction_strength == "maximal":
        stages = [("text", "文字纠错"), ("split", "断句重组"), ("speaker", "说话人重分配")]
        stage_tools = {
            "text": {"keep", "rewrite_text"},
            "split": {"keep", "merge_lines", "split_line"},
            "speaker": {"keep", "reassign_speaker"},
        }
        stage_schemas = {"text": SCHEMA_MAXIMAL_TEXT, "split": SCHEMA_MAXIMAL_SPLIT,
                         "speaker": SCHEMA_MAXIMAL_SPEAKER}
        working = list(utterances)
        stage_records: list[dict] = []
        try:
            for pass_no, (stage, label) in enumerate(stages, start=1):
                check_cancel()
                rows = []
                for i, utt in enumerate(sorted(working, key=lambda x: (x.start, x.end)), start=1):
                    role = "老师" if role_map.get("teacher") == utt.speaker else "学生"
                    rows.append({"text": str(utt.text), "role": role})
                system = MAXIMAL_SYSTEMS[stage]
                user = maximal_user(rows, stage, str(review_log.get("topic", "")))
                request = {"system": system, "user": user}
                event("semantic_maximal_call_started", f"极致修复第{pass_no}阶段：{label}开始", (pass_no - 1) / 3,
                      payload={"pass": pass_no, "phase": stage, "call_index": 1, "total_calls": 1,
                               "provider": review_log.get("provider", ""),
                               "model": str(cfg.get_path("semantic.model", "")), "request": request})
                payload = {"task": "maximal_pass", "phase": stage, "correction_strength": correction_strength,
                           "topic": str(review_log.get("topic", "")), "rows": rows}
                if hasattr(llm, "complete_json"):
                    raw = llm.complete_json(system=system, user=user, schema=stage_schemas[stage],
                                            payload=payload, tag=f"maximal_{stage}")
                else:  # pragma: no cover
                    raise ProviderError("provider 不支持 JSON 调用")
                check_cancel()
                # 极致模式对网关返回做轻量字段归一化；严格检查范围和工具仍由本地完成。
                parsed = _normalize_maximal_operations(raw, stage)
                ops, ignored = _parse_operations(parsed, len(working), stage_tools[stage])
                ops, phase_ignored = _validate_maximal_operations(ops, stage)
                ignored += phase_ignored
                review_log.setdefault("maximal", {}).setdefault("phases", []).append({
                    "phase": stage, "ignored": ignored, "operations": ops,
                })
                result = apply_tool_operations(working, ops, auto_apply_threshold=auto_thresh,
                                               role_map=role_map)
                working = result.utterances
                stage_records.extend(result.records)
                event("semantic_maximal_call_completed", f"极致修复第{pass_no}阶段：{label}完成", pass_no / 3,
                      payload={"pass": pass_no, "phase": stage, "call_index": 1, "total_calls": 1,
                               "provider": review_log.get("provider", ""),
                               "model": str(cfg.get_path("semantic.model", "")),
                               "request": request, "response": parsed,
                               "operation_count": len(ops), "ignored": ignored})
            review_log["pass1"]["enabled"] = False
            review_log["pass2"]["enabled"] = False
            review_log["maximal"]["calls"] = 3
            review_log["apply"] = {"records": stage_records, **result.summary()}
            review_log["topic"] = review_log.get("topic", "")
            new_turns = turns_from_utterances(working)
            stats = {"enabled": True, "degraded": False, "provider": review_log.get("provider", ""),
                     "model": str(cfg.get_path("semantic.model", "")), "correction_strength": correction_strength,
                     "mode": "maximal_three_stage", "pass1": {"calls": 0},
                     "pass2": {"calls": 0}, "maximal": {"calls": 3},
                     "n_applied": result.n_applied, "n_reverted": result.n_reverted,
                     "n_needs_review": result.n_pending}
            event("semantic_selection_completed", "极致三阶段修复完成，进入导出", 0.95,
                  payload={"pass1_calls": 0, "pass2_calls": 0, "maximal_calls": 3,
                           "correction_count": result.n_applied})
            return SemanticOutcome(utterances=working, turns=new_turns, stats=stats, log=review_log)
        except TaskCancelled:
            raise
        except (ProviderError, SchemaError) as exc:
            return _degrade(f"极致三阶段失败: {exc}")
        except Exception as exc:  # noqa: BLE001
            return _degrade(f"极致三阶段异常: {type(exc).__name__}: {exc}")

    # ---------------- 第一轮：全局审查 ---------------- #
    issues: list[Issue] = []
    if first_on:
        try:
            report(0.0, "LLM 第一轮：全局审查开始")
            pass1_windows = _pass1_windows(len(ordered), max_ctx, ctx_segs)
            event("semantic_pass1_started", "LLM 第一轮：全局审查开始", 0.0,
                  payload={"total_calls": len(pass1_windows), "provider": review_log.get("provider", "")})
            for start, end, p_start, p_end in pass1_windows:
                check_cancel()
                window = ordered[p_start:p_end]
                reviewable = [v.segment_id for v in ordered[start:end]]
                line_payload = []
                for v in window:
                    item = v.to_prompt(include_words=False)
                    item["line_number"] = v.index + 1
                    item["role"] = ("老师" if role_map.get("teacher") == v.speaker else
                                     "学生" if role_map.get("student") == v.speaker else "学生")
                    line_payload.append(item)
                payload = first_pass_payload(
                    line_payload,
                    reviewable=reviewable,
                )
                _dump_prompt(dump_dir, "pass1", review_log["pass1"]["calls"] + 1,
                             FIRST_PASS_SYSTEM, first_pass_user(payload), payload)
                call_index = review_log["pass1"]["calls"] + 1
                request = {"system": FIRST_PASS_SYSTEM, "user": first_pass_user(payload)}
                event("semantic_pass1_call_started",
                      f"第一轮全局审查开始第 {call_index}/{len(pass1_windows)} 次调用", None,
                      payload={"pass": 1, "call_index": call_index,
                               "total_calls": len(pass1_windows),
                               "input_segment_count": len(window),
                               "provider": review_log.get("provider", ""),
                               "model": str(cfg.get_path("semantic.model", "")),
                               "request": request})
                raw = llm.complete_json(
                    system=request["system"], user=request["user"],
                    schema=SCHEMA_FIRST_PASS,
                    payload=payload,
                    tag="first_pass",
                )
                check_cancel()
                review_log["pass1"]["calls"] += 1
                parsed = require(raw, SCHEMA_FIRST_PASS, "第一轮")
                if not (parsed.get("segments") is not None or parsed.get("regions") is not None):
                    raise SchemaError("第一轮输出必须包含 segments 或 regions")
                got, invalid = _parse_issues(parsed, set(views),
                                             line_to_sid={v.index + 1: v.segment_id for v in window})
                if parsed.get("topic"):
                    review_log["topics"].append(str(parsed["topic"]))
                    review_log["topic"] = "；".join(dict.fromkeys(review_log["topics"]))
                review_log["pass1"]["n_invalid"] += invalid
                issues.extend(got)
                event("semantic_pass1_call_completed",
                      f"第一轮全局审查完成第 {review_log['pass1']['calls']}/{len(pass1_windows)} 次调用",
                      min(0.45, review_log["pass1"]["calls"] / max(1, len(pass1_windows)) * 0.45),
                      payload={"pass": 1, "call_index": review_log["pass1"]["calls"],
                               "total_calls": len(pass1_windows), "input_segment_count": len(window),
                               "issue_count": len(got), "provider": review_log.get("provider", ""),
                               "model": str(cfg.get_path("semantic.model", "")),
                               "response_valid": True,
                               "request": {"system": FIRST_PASS_SYSTEM,
                                           "user": first_pass_user(payload)},
                               "response": parsed})
                report(min(0.45, review_log["pass1"]["calls"] / max(1, len(_pass1_windows(len(ordered), max_ctx, ctx_segs))) * 0.45),
                       f"LLM 第一轮：已完成第 {review_log['pass1']['calls']} 次调用")
        except TaskCancelled:
            raise
        except (ProviderError, SchemaError) as exc:
            return _degrade(f"第一轮失败: {exc}")
        except Exception as exc:  # noqa: BLE001  网络/解析的任意异常都只降级
            return _degrade(f"第一轮异常: {type(exc).__name__}: {exc}")
    else:
        issues = _acoustic_fallback_issues(views, min_conf)
        review_log["pass1"]["fallback"] = "acoustic_confidence_only"

    # 同一句被相邻窗口重复报告时只留第一条
    deduped: list[Issue] = []
    seen: set[str] = set()
    for issue in issues:
        if issue.segment_id in seen:
            continue
        seen.add(issue.segment_id)
        deduped.append(issue)
    issues = deduped
    review_log["pass1"]["issues"] = [i.to_dict() for i in issues]
    review_log["pass1"]["n_issues"] = len(issues)
    if log is not None:
        log.info("语义校正 第一轮: %d 次调用, %d 个问题区间, 丢弃 %d 条非法引用",
                 review_log["pass1"]["calls"], len(issues), review_log["pass1"]["n_invalid"])

    # ---------------- 本地筛选 ---------------- #
    regions = merge_issues(
        [i.to_dict() for i in issues], index_of, merge_gap=merge_gap
    )
    selected, kept = select_regions(regions, views, min_confidence=min_conf)
    review_log["selection"] = {
        "n_regions": len(regions),
        "n_selected": len(selected),
        "n_kept_acoustic": len(kept),
        "regions": [r.to_dict() for r in regions],
        "kept": kept,
    }

    # ---------------- 第二轮：局部校正 ---------------- #
    corrections: dict[str, Correction] = {}
    tool_operations: list[dict] = []
    if second_on and selected:
        try:
            report(0.5, "LLM 第二轮：局部校正开始")
            # 第二轮采用一个会话、一个区段一个回合；避免把所有区段挤成一个巨大 user。
            pass2_batches = [[region] for region in sorted(selected, key=lambda r: index_of.get(r.segment_ids[0], 0))]
            pass2_system = second_pass_system(correction_strength)
            # 保守档位限制高风险的大范围重排；均衡和积极档位开放全部工具。
            allowed_tools = {"keep", "rewrite_text", "split_line", "reassign_speaker"}
            if correction_strength in {"balanced", "aggressive"}:
                allowed_tools.update({"merge_lines", "replace_range"})
            conversation: list[dict] = [{"role": "system", "content": pass2_system}]
            event("semantic_pass2_started", "LLM 第二轮：局部校正开始", 0.5,
                  payload={"total_calls": len(pass2_batches), "selected_regions": len(selected),
                           "provider": review_log.get("provider", "")})
            for batch in pass2_batches:
                check_cancel()
                payload_regions: list[dict] = []
                allowed_ids: set[str] = set()
                for region in batch:
                    before, _ = _context_lines(ordered, index_of, region.segment_ids[0], ctx_segs, role_map)
                    _, after = _context_lines(ordered, index_of, region.segment_ids[-1], ctx_segs, role_map)
                    seg_payload = []
                    for s in region.segment_ids:
                        if s not in views:
                            continue
                        item = {"line_number": views[s].index + 1, "role":
                                ("老师" if role_map.get("teacher") == views[s].speaker else "学生"),
                                "text": views[s].text}
                        seg_payload.append(item)
                    evidence = []
                    for issue in region.issues:
                        text = str(issue.get("evidence", "")).strip()
                        if text and text not in evidence:
                            evidence.append(text)
                    payload_regions.append({
                        "line_start": views[region.segment_ids[0]].index + 1,
                        "line_end": views[region.segment_ids[-1]].index + 1,
                        "problem": "；".join(evidence),
                        "segments": seg_payload,
                        "context_before": before,
                        "context_after": after,
                    })
                    allowed_ids.update(region.segment_ids)
                payload = second_pass_payload(
                    payload_regions, speakers=speakers, role_map=role_map,
                    topic=str(review_log.get("topic", "")),
                    repair_history=review_log.get("repair_history", []),
                    correction_strength=correction_strength,
                )
                _dump_prompt(dump_dir, "pass2", review_log["pass2"]["calls"] + 1,
                             pass2_system, second_pass_user(payload), payload)
                call_index = review_log["pass2"]["calls"] + 1
                user_text = second_pass_user(payload)
                request = {"system": pass2_system, "user": user_text}
                event("semantic_pass2_call_started",
                      f"第二轮局部校正开始第 {call_index}/{len(pass2_batches)} 次调用", None,
                      payload={"pass": 2, "call_index": call_index,
                               "total_calls": len(pass2_batches),
                               "input_segment_count": sum(len(r.segment_ids) for r in batch),
                               "provider": review_log.get("provider", ""),
                               "model": str(cfg.get_path("semantic.model", "")),
                               "request": request})
                messages = conversation + [{"role": "user", "content": user_text}]
                if hasattr(llm, "complete_json_messages"):
                    raw = llm.complete_json_messages(messages=messages, schema=SCHEMA_SECOND_PASS,
                                                     payload=payload, tag="second_pass")
                else:
                    raw = llm.complete_json(system=pass2_system, user=user_text,
                                            schema=SCHEMA_SECOND_PASS, payload=payload,
                                            tag="second_pass")
                check_cancel()
                review_log["pass2"]["calls"] += 1
                parsed = require(raw, SCHEMA_SECOND_PASS, "第二轮")
                if not (parsed.get("segments") is not None or parsed.get("operations") is not None):
                    raise SchemaError("第二轮输出必须包含 segments 或 operations")
                got, ignored = _parse_corrections(parsed, allowed_ids)
                ops, op_ignored = _parse_operations(parsed, len(utterances), allowed_tools)
                ignored += op_ignored
                tool_operations.extend(ops)
                if ops:
                    review_log.setdefault("repair_history", []).extend(ops)
                conversation.extend([
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)},
                ])
                review_log["pass2"]["n_ignored"] += ignored
                for sid, corr in got.items():
                    corrections[sid] = corr
                event("semantic_pass2_call_completed",
                      f"第二轮局部校正完成第 {review_log['pass2']['calls']}/{len(pass2_batches)} 次调用",
                      0.5 + min(0.4, review_log["pass2"]["calls"] / max(1, len(pass2_batches)) * 0.4),
                      payload={"pass": 2, "call_index": review_log["pass2"]["calls"],
                               "total_calls": len(pass2_batches), "input_segment_count": sum(len(r.segment_ids) for r in batch),
                               "correction_count": len(got) + len(ops), "provider": review_log.get("provider", ""),
                               "model": str(cfg.get_path("semantic.model", "")), "response_valid": True,
                               "request": {"system": pass2_system,
                                           "user": user_text,
                                           "messages": messages},
                               "response": parsed})
                report(0.5 + min(0.4, review_log["pass2"]["calls"] / max(1, len(selected)) * 0.4),
                       f"LLM 第二轮：已完成第 {review_log['pass2']['calls']} 次调用")
        except TaskCancelled:
            raise
        except (ProviderError, SchemaError) as exc:
            return _degrade(f"第二轮失败: {exc}")
        except Exception as exc:  # noqa: BLE001
            return _degrade(f"第二轮异常: {type(exc).__name__}: {exc}")

    review_log["pass2"]["corrections"] = [c.to_dict() for c in corrections.values()]
    review_log["pass2"]["operations"] = list(tool_operations)
    check_cancel()
    report(1.0, "LLM 校正完成")
    event("semantic_selection_completed", "LLM 两轮调用完成，进入约束校验与应用", 0.9,
          payload={"pass1_calls": review_log["pass1"]["calls"],
                   "pass2_calls": review_log["pass2"]["calls"],
                   "correction_count": len(corrections)})

    # ---------------- 本地约束 + 重组 ---------------- #
    tool_applied = apply_tool_operations(utterances, tool_operations,
                                         auto_apply_threshold=auto_thresh,
                                         role_map=role_map) if tool_operations else None
    applied: ApplyResult = apply_corrections(
        tool_applied.utterances if tool_applied else utterances,
        corrections,
        views,
        allowed_speakers=speakers,
        role_map=role_map,
        auto_apply_threshold=auto_thresh,
        text_mode=text_mode,
        split_min_part_s=split_min_s,
        split_min_part_chars=split_min_chars,
        max_clean_delete_ratio=max_del,
        particles=list(cfg.get_path("metrics.question_particles", []) or []),
        prefixes=list(cfg.get_path("metrics.question_prefixes", []) or []),
    )
    if tool_applied:
        applied.n_applied += tool_applied.n_applied
        applied.n_pending += tool_applied.n_pending
        applied.n_reverted += tool_applied.n_reverted
        applied.changed = applied.changed or tool_applied.changed
        for key, value in tool_applied.action_counts.items():
            applied.action_counts[key] = applied.action_counts.get(key, 0) + value
        applied.records = tool_applied.records + applied.records
    new_utterances = applied.utterances
    new_turns = turns_from_utterances(new_utterances) if applied.changed else turns
    review_log["apply"] = {
        "records": applied.records,
        **applied.summary(),
    }

    n_review = sum(1 for u in new_utterances if getattr(u, "needs_review", False))
    simulated = bool(review_log.get("simulated"))
    stats = {
        "enabled": True,
        "degraded": False,
        "provider": review_log.get("provider", ""),
        "model": str(cfg.get_path("semantic.model", "")),
        "topic": review_log.get("topic", ""),
        "reasoning_effort": str(cfg.get_path("semantic.reasoning_effort", "off")),
        "reasoning_style": str(
            (review_log.get("provider_spec") or {}).get("reasoning_style")
            or cfg.get_path("semantic.reasoning_style", "auto")
        ),
        "simulated": simulated,
        "first_pass_enabled": first_on,
        "second_pass_enabled": second_on,
        "text_mode": text_mode,
        "auto_apply_threshold": auto_thresh,
        "pass1": {
            "calls": review_log["pass1"]["calls"],
            "n_issues": len(issues),
            "n_invalid": review_log["pass1"]["n_invalid"],
            "issue_counts": _issue_counts(issues),
        },
        "selection": {
            "n_regions": len(regions),
            "n_selected": len(selected),
            "n_kept_acoustic": len(kept),
        },
        "pass2": {
            "calls": review_log["pass2"]["calls"],
            "n_corrections": len(corrections),
            "n_ignored": review_log["pass2"]["n_ignored"],
        },
        "n_applied": applied.n_applied,
        "n_reverted": applied.n_reverted,
        "n_pending": applied.n_pending,
        "n_kept": applied.n_kept,
        "n_uncertain": applied.n_uncertain,
        "n_needs_review": n_review,
        "changed": applied.changed,
        "action_counts": dict(applied.action_counts),
        "turns_rebuilt": bool(applied.changed),
    }
    review_log["summary"] = stats
    event("semantic_completed", "LLM 校正完成", 0.93, level="success",
          payload={"pass1_calls": review_log["pass1"]["calls"],
                   "pass2_calls": review_log["pass2"]["calls"],
                   "applied": applied.n_applied, "reverted": applied.n_reverted,
                   "needs_review": n_review})
    if dump_dir:
        try:
            Path(dump_dir, "_manifest.json").write_text(json.dumps({
                "provider": review_log.get("provider"),
                "provider_spec": review_log.get("provider_spec", {}),
                "files_per_call": ["system.txt", "user.txt", "payload.json"],
                "pass1_calls": review_log["pass1"]["calls"],
                "pass2_calls": review_log["pass2"]["calls"],
                "note": "user.txt 是真实 provider 收到的上下文；payload.json 是等价结构化形式",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # pragma: no cover
            pass
    if log is not None:
        log.info(
            "语义校正 第二轮: %d 段入选 / %d 段按声学保留, 应用 %d 条（relabel %d, split %d, clean %d）, "
            "回退 %d, 待复核 %d%s",
            len(selected), len(kept), applied.n_applied,
            applied.action_counts.get("relabel", 0), applied.action_counts.get("split", 0),
            applied.action_counts.get("clean", 0), applied.n_reverted, n_review,
            "（mock provider，非实验结果）" if simulated else "",
        )
    return SemanticOutcome(
        utterances=new_utterances, turns=new_turns, stats=stats, log=review_log
    )


def _issue_counts(issues: list[Issue]) -> dict:
    counts: dict[str, int] = {}
    for issue in issues:
        for t in issue.issue_types:
            counts[t] = counts.get(t, 0) + 1
    return counts

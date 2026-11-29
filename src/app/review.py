"""可审计的人工复核和音频定位；原始实验产物始终保留。"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import tempfile
import os
from datetime import datetime, timezone
from pathlib import Path

from ..config import load_config
from ..metrics.export import export_all
from ..metrics.teaching import Utterance, compute_metrics, is_question, timeline_matrix
from ..speaker.rttm import write_rttm
from .runs import _UTT_FIELDS, _merge_turns, load_run

REVIEW_LOCK = threading.RLock()
VARIANTS = {"original": "", "optimized": "_optimized", "manual": "_manual"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg", ".aac", ".webm"}


def transcript_path(path: Path, variant: str) -> Path:
    if variant not in VARIANTS:
        raise ValueError("未知转写版本")
    target = path / f"transcript{VARIANTS[variant]}.json"
    if not target.is_file():
        raise FileNotFoundError("所选转写版本不存在")
    return target


def revision(path: Path) -> str:
    payload = path.read_bytes()
    manual = path.parent / "transcript_manual.json"
    if manual.exists() and manual != path:
        payload += b"\0manual\0" + manual.read_bytes()
    return hashlib.sha256(payload).hexdigest()


def resolve_audio(path: Path, project_root: Path) -> Path | None:
    """优先归档音频；旧机器绝对路径仅在受控目录内按文件名迁移。"""
    for item in sorted(path.glob("audio.*")):
        if item.is_file() and item.suffix.lower() in AUDIO_SUFFIXES:
            return item
    meta = load_run(path).meta
    source_audio = meta.get("audio")
    if not source_audio:
        # 早期 MTD 未记录音频路径，用单独的可追溯侧记补充回听来源。
        # 原转写、指标和配置保持原始字节；仍仅在项目受控音频目录查找。
        try:
            sidecar = json.loads((path / "audio_source.json").read_text(encoding="utf-8-sig"))
            source_audio = sidecar.get("audio") if isinstance(sidecar, dict) else None
        except (OSError, ValueError, TypeError):
            source_audio = None
    name = Path(str(source_audio or "").replace("\\", "/")).name
    if not name or Path(name).suffix.lower() not in AUDIO_SUFFIXES:
        return None
    for parent in (project_root / "data" / "lecture", project_root / "data" / "real", project_root / "data", project_root / "work" / "audio"):
        candidate = parent / name
        if candidate.is_file():
            return candidate
    return None


def interaction_pairs(utterances: list[dict], teacher: str | None, max_wait_s: float = 20.0) -> list[dict]:
    """候选问答配对：下一次教师提问截断搜索，最长等待 20 秒。"""
    ordered = sorted(utterances, key=lambda u: (u["start"], u["end"]))
    result = []
    used = set()
    for i, question in enumerate(ordered):
        if question.get("speaker") != teacher or not question.get("is_question"):
            continue
        answer = None
        for nxt in ordered[i + 1:]:
            gap = float(nxt["start"]) - float(question["end"])
            if gap > max_wait_s:
                break
            if nxt.get("speaker") == teacher and nxt.get("is_question"):
                break
            if nxt.get("speaker") not in (teacher, "unknown", "", None) and nxt["index"] not in used:
                answer = nxt
                used.add(nxt["index"])
                break
        result.append({"question": question, "answer": answer,
                       "latency_s": round(max(0.0, answer["start"] - question["end"]), 2) if answer else None})
    return result


def save_review(path: Path, changes: list[dict], base_variant: str, expected_revision: str,
                teacher: str | None = None) -> dict:
    """带版本冲突检测的复核快照；只修改显式提交的行。"""
    with REVIEW_LOCK:
        source = transcript_path(path, base_variant)
        current = revision(source)
        if expected_revision != current:
            raise RuntimeError("转写已更新，请刷新后重新复核，避免覆盖他人的修改")
        raw = json.loads(source.read_text(encoding="utf-8"))
        items = copy.deepcopy(raw.get("utterances", []))
        index = {int(u["index"]): u for u in items}
        if len(index) != len(items):
            raise ValueError("原转写含重复行号，无法安全复核")
        view = load_run(path)
        total = view.info.duration_s
        known = {str(u.get("speaker", "unknown")) for u in items} | {"unknown"}
        if teacher and teacher not in known - {"unknown"}:
            raise ValueError("教师标签必须来自已有说话人")
        seen, audit = set(), []
        for change in changes:
            row_id = int(change.get("index", -1))
            if row_id in seen or row_id not in index:
                raise ValueError("复核行号重复或不存在")
            seen.add(row_id)
            item = index[row_id]
            before = copy.deepcopy(item)
            for key in ("start", "end", "text", "speaker"):
                if key in change and change[key] is not None:
                    item[key] = change[key]
            start, end = float(item["start"]), float(item["end"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= total + 0.05):
                raise ValueError("句子时间须满足 0 ≤ 开始 < 结束 ≤ 音频总长")
            if item["speaker"] not in known:
                raise ValueError("只能选择已有说话人或未确定")
            text = str(item["text"]).strip()
            if not text or len(text) > 10000:
                raise ValueError("复核文本不能为空或超过 10000 字")
            item.update(start=start, end=end, text=text, original=before.get("original") or before["text"],
                        cleaned=text, decision_source="manual", needs_review=False, semantic_action="manual_review")
            item["is_question"] = is_question(text)
            if any(item.get(k) != before.get(k) for k in ("text", "start", "end")):
                # 人工改字或时间后不能保留已经失效的字级声学对齐。
                item.update(words=[], word_spans=[], timestamp_source="manual", alignment_confidence=None)
            item["speakers"] = [item["speaker"]]
            item["overlap_unresolved"] = False
            audit.append({"index": row_id, "before": before, "after": copy.deepcopy(item)})
        if not audit and not teacher:
            raise ValueError("没有需要保存的修改")
        utterances = [Utterance(**{k: v for k, v in u.items() if k in _UTT_FIELDS})
                      for u in sorted(items, key=lambda u: (u["start"], u["end"]))]
        turns = _merge_turns(utterances)
        cfg_path = path / "config_used.json"
        cfg = load_config()
        if cfg_path.exists():
            from ..config import Cfg, deep_merge
            cfg = Cfg(deep_merge(cfg.to_dict(), json.loads(cfg_path.read_text(encoding="utf-8"))))
        teacher = teacher or view.metrics.get("summary", {}).get("teacher")
        if teacher:
            cfg.setdefault("metrics", {})["teacher_speaker"] = teacher
        metrics = compute_metrics(utterances, turns, total, cfg)
        stamp = datetime.now(timezone.utc).isoformat()
        meta = {**view.meta, "reviewed_at": stamp, "review_base_variant": base_variant,
                "review_base_revision": current, "manual_review": True}
        log_path = path / "manual_review_log.json"
        history = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
        history.append({"at": stamp, "base_variant": base_variant, "base_revision": current,
                        "teacher": teacher, "changes": audit})
        # 全部产物先写入同盘临时目录，成功后再逐文件原子替换；不触碰原始和语义版。
        with tempfile.TemporaryDirectory(prefix=".review-", dir=path) as temp:
            staging = Path(temp)
            export_all(staging, utterances, metrics, meta, timeline_matrix(turns, total), variant="manual")
            write_rttm(staging / "diarization_manual.rttm", turns, file_id=path.name)
            (staging / log_path.name).write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            for artifact in staging.iterdir():
                os.replace(artifact, path / artifact.name)
        return {"saved": len(audit), "revision": revision(path / "transcript_manual.json"), "variant": "manual"}

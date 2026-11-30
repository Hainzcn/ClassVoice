"""历史运行结果的离线浏览。

网页端原本只支持"上传音频 → 重跑整条流水线"，一节课要等三分钟，也看不到
以前跑过的结果。这里把 ``outputs/`` 下已有运行重新读出来渲染成页面组件：
指标卡、四张图、转写表与产物下载，全部来自磁盘上的 ``metrics.json`` /
``transcript.json``，不重新推理、不占显存。

契约：本模块只读磁盘，不写任何文件；缺文件时给出可读的异常信息，
而不是抛一个 KeyError。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..metrics.teaching import Utterance
from ..speaker.rttm import Turn

#: 判定"这次运行算数"的依据
METRICS_FILE = "metrics.json"

#: 允许在页面上直接下载的产物（按重要性排序；不列 chunks/units 这类中间大文件）
DOWNLOADABLE = (
    "transcript.srt",
    "transcript.txt",
    "utterances.csv",
    "speakers.csv",
    "diarization.rttm",
    "metrics.json",
    "timeline.json",
    "overlap.json",
    "alignment.json",
    "config_used.json",
    "transcript_optimized.srt",
    "transcript_optimized.txt",
    "utterances_optimized.csv",
    "speakers_optimized.csv",
    "metrics_optimized.json",
    "timeline_optimized.json",
    "alignment_optimized.json",
    "review_log.json",
    "review_log_optimized.json",
)

#: ``Utterance`` 接受、且 transcript.json 里可能出现的键；其余（如 duration）由属性算出
_UTT_FIELDS = {
    "index", "start", "end", "text", "speaker", "confidence", "is_question",
    "self_question", "speaker_conf", "words", "word_spans", "timestamp_source",
    "alignment_confidence", "alignment_fallback", "speakers",
    "overlap_unresolved", "attribution_confidence",
    "decision_source", "needs_review", "semantic_action", "semantic_confidence",
    "semantic_reason", "original", "cleaned",
    "segment_id",
}


@dataclass(frozen=True)
class RunInfo:
    """一次已有运行的摘要，用于列表展示与排序。"""

    path: Path
    rel: str
    label: str
    lesson: str
    duration_s: float
    n_utterances: int
    n_speakers: int
    teacher: str | None
    rtf: float | None
    mtime: float
    kind: str = "main"

    @property
    def minutes(self) -> float:
        return round(self.duration_s / 60.0, 1)

    @property
    def complete(self) -> bool:
        """是否像"一整节课"的运行（≥20 分钟）。

        低于这个值的基本都是当初按 10 分钟切片做的对照实验，拿来当课程
        结果展示会误导，所以列表里默认藏起来。
        """
        return self.duration_s >= 20 * 60

    @property
    def primary(self) -> bool:
        """主结果（非 E1–E5 对照、非临时调试）。

        演示和复查时默认只看这一类，否则 36 条实验运行会把最终结果埋掉。
        """
        return self.kind == "main" and self.complete


@dataclass
class RunView:
    """页面上渲染一次运行所需的全部数据。"""

    info: RunInfo
    metrics: dict[str, Any]
    meta: dict[str, Any]
    utterances: list[Utterance]
    turns: list[Turn]
    files: list[str] = field(default_factory=list)
    optimized_utterances: list[Utterance] = field(default_factory=list)
    optimized_turns: list[Turn] = field(default_factory=list)
    optimized_metrics: dict[str, Any] = field(default_factory=dict)


def _basename(value: str) -> str:
    """取文件名，同时认 ``/`` 和 ``\\``。

    Windows 下生成的 ``outputs/*/meta.json`` 里 ``audio`` 可能是
    ``C:\\...\\L6.mp3``；同一份目录被 Linux 容器挂载后，``pathlib`` 只认
    ``/``，会把整串当成一个文件名，课程号因此变成 ``C:\\Users``。
    """
    return re.split(r"[\\/]", str(value))[-1]


def _lesson_of(audio: str | None) -> str:
    """从音频路径取出课程编号（L1…L6）。

    有些运行用的是中文名音频（公开课视频转的），取不到编号就退回文件名
    前 8 个字，至少让人能认出是哪节课。
    """
    if not audio:
        return "未知"
    stem = Path(_basename(audio)).stem
    match = re.search(r"L(\d)", stem, flags=re.IGNORECASE)
    if match:
        return f"L{match.group(1)}"
    return stem[:8] or "未知"


def _lesson_of_run(audio: str | None, dir_name: str) -> str:
    """一次运行的课程号：优先取音频文件名，取不到时退回结果目录名。

    两类运行需要兜底：旧上传接口把音频存成 ``csr_<uuid>.mp3`` 并随任务结束
    删除；早期 MTD 实验根本没有把 ``audio`` 写进 ``meta``。这两种情况的课程号
    只留在目录名上（``L2_...``、``l6_mtd_p1c``），从目录名里认。
    """
    lesson = _lesson_of(audio)
    if lesson != "未知" and not lesson.startswith("csr_"):
        return lesson
    fallback = _lesson_of(dir_name)
    return fallback if fallback.startswith("L") and len(fallback) == 2 else lesson


#: 目录前缀 → 运行性质。用于把"主结果"和"当初的对照实验"分开。
_KIND_PREFIXES = (
    ("debug", ("chk_", "smoke", "repro_check", "tune_")),
    ("experiment", ("exp_", "ab_", "interact")),
)


def _kind_of(rel_parts: tuple[str, ...]) -> str:
    for name in rel_parts:
        for kind, prefixes in _KIND_PREFIXES:
            if name.startswith(prefixes):
                return kind
    return "main"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} 不是合法 JSON：{exc}") from exc


def discover_runs(root: str | Path = "outputs", *, max_depth: int = 3,
                  skip_dirs: tuple[str, ...] = ("app",)) -> list[RunInfo]:
    """扫描 ``root`` 下所有含 ``metrics.json`` 的目录，按结束时间倒序返回。

    深度限制是必要的：``outputs/`` 下既有 ``L5_reseg/`` 这种一层目录，
    也有 ``lecture/L1_xxx_c00/`` 这种两层，再深就只是噪声。

    两条排除规则，都是为了不让列表骗人：

    1. ``skip_dirs``（默认 ``outputs/app``）是网页端即时上传的产物，音频还指向
       gradio 的临时目录，关闭页面就失效；
    2. ``simulated=true`` 的运行用的是 mock 识别后端，数字不代表真实性能，
       放进"结果浏览"里迟早被当成结论。
    """
    root = Path(root)
    if not root.exists():
        return []

    runs: list[RunInfo] = []
    for metrics_path in root.rglob(METRICS_FILE):
        rel_parts = metrics_path.parent.relative_to(root).parts
        if "asr_source" in rel_parts:
            continue  # 精细分析的内部字源，不是另一份用户课堂记录
        if len(rel_parts) > max_depth or (rel_parts and rel_parts[0] in skip_dirs):
            continue
        try:
            metrics = _read_json(metrics_path)
        except (ValueError, OSError):
            continue  # 坏掉的运行不该让整个列表崩掉
        summary = metrics.get("summary") or {}
        meta = metrics.get("meta") or {}
        if meta.get("simulated"):
            continue
        audio = meta.get("audio")
        lesson = _lesson_of_run(audio, metrics_path.parent.name)
        duration = float(summary.get("total_duration_s") or meta.get("duration_s") or 0.0)
        rel = metrics_path.parent.relative_to(root).as_posix()
        label = (
            f"{lesson} · {duration / 60:.1f} min · "
            f"{summary.get('n_utterances', 0)} 句 · {summary.get('n_speakers', 0)} 人"
            f"  〔{rel}〕"
        )
        runs.append(
            RunInfo(
                path=metrics_path.parent,
                rel=rel,
                label=label,
                lesson=lesson,
                duration_s=duration,
                n_utterances=int(summary.get("n_utterances") or 0),
                n_speakers=int(summary.get("n_speakers") or 0),
                teacher=summary.get("teacher"),
                rtf=meta.get("rtf"),
                mtime=metrics_path.stat().st_mtime,
                kind=_kind_of(rel_parts),
            )
        )
    return sorted(runs, key=lambda r: r.mtime, reverse=True)


def _merge_turns(utterances: list[Utterance]) -> list[Turn]:
    """把连续同说话人的句子并成一个 turn。

    不合并的话时间轴会碎成两百多根小条，看不出"谁在什么时候说话"这个
    真正想看的东西；跨角色句里 ``display_speaker`` 的写法（``spk1|spk2``）
    不参与合并，避免把重叠区误并进某一个人。
    """
    turns: list[Turn] = []
    for utt in utterances:
        speaker = utt.display_speaker or utt.speaker
        if turns and turns[-1].speaker == speaker and utt.start - turns[-1].end <= 0.5:
            turns[-1] = Turn(turns[-1].start, max(turns[-1].end, utt.end), speaker)
        else:
            turns.append(Turn(utt.start, utt.end, speaker))
    return turns


def load_run(path: str | Path) -> RunView:
    """读取一次运行的全部可展示数据。"""
    path = Path(path)
    metrics_path = path / METRICS_FILE
    if not metrics_path.exists():
        raise FileNotFoundError(f"{path} 下没有 {METRICS_FILE}，不是一次完整运行")

    metrics = _read_json(metrics_path)
    meta = metrics.get("meta") or {}
    summary = metrics.get("summary") or {}

    transcript_path = path / "transcript.json"
    raw_utterances: list[dict[str, Any]] = []
    if transcript_path.exists():
        raw_utterances = _read_json(transcript_path).get("utterances") or []

    utterances = [
        Utterance(**{k: v for k, v in item.items() if k in _UTT_FIELDS})
        for item in raw_utterances
        if isinstance(item, dict) and "start" in item and "end" in item
    ]

    optimized_path = path / "transcript_optimized.json"
    optimized_raw = []
    if optimized_path.exists():
        optimized_raw = _read_json(optimized_path).get("utterances") or []
    optimized_utterances = [
        Utterance(**{k: v for k, v in item.items() if k in _UTT_FIELDS})
        for item in optimized_raw
        if isinstance(item, dict) and "start" in item and "end" in item
    ]
    optimized_metrics = {}
    optimized_metrics_path = path / "metrics_optimized.json"
    if optimized_metrics_path.exists():
        optimized_metrics = _read_json(optimized_metrics_path)

    files = [str(path / name) for name in DOWNLOADABLE if (path / name).exists()]
    info = RunInfo(
        path=path,
        rel=path.name,
        label=path.name,
        lesson=_lesson_of_run(meta.get("audio"), path.name),
        duration_s=float(summary.get("total_duration_s") or meta.get("duration_s") or 0.0),
        n_utterances=int(summary.get("n_utterances") or len(utterances)),
        n_speakers=int(summary.get("n_speakers") or 0),
        teacher=summary.get("teacher"),
        rtf=meta.get("rtf"),
        mtime=metrics_path.stat().st_mtime,
        kind=_kind_of((path.name,)),
    )
    return RunView(
        info=info,
        metrics=metrics,
        meta=meta,
        utterances=utterances,
        turns=_merge_turns(utterances),
        files=files,
        optimized_utterances=optimized_utterances,
        optimized_turns=_merge_turns(optimized_utterances),
        optimized_metrics=optimized_metrics,
    )


def transcript_rows(view: RunView) -> list[list[Any]]:
    """转写表的数据行；重叠区把说话人写成 ``spk1|spk2`` 并标注。"""
    rows: list[list[Any]] = []
    for utt in sorted(view.utterances, key=lambda u: u.start):
        rows.append([
            utt.index + 1,
            f"{utt.start:.1f}",
            f"{utt.end:.1f}",
            utt.display_speaker,
            utt.text,
            "是" if utt.is_question else "",
            f"{utt.confidence:.2f}",
            "重叠" if utt.overlap_unresolved else "",
        ])
    return rows


def describe_run(view: RunView) -> str:
    """指标卡下方的"这次运行是什么"说明，避免把不同运行的图混着看。"""
    meta = view.meta
    backends = meta.get("backends") or {}

    def backend_name(key: str) -> str:
        value = backends.get(key)
        if isinstance(value, dict):
            return str(value.get("name") or "—")
        return str(value or "—")

    lines = [
        "",
        "| 运行信息 | 值 |",
        "| --- | --- |",
        f"| 音频 | {meta.get('audio') or '—'} |",
        f"| 后端 | VAD {backend_name('vad')} / ASR {backend_name('asr')} / "
        f"声纹 {backend_name('speaker')} / 重叠 {backend_name('overlap')} |",
        f"| 运行耗时 | {meta.get('rtf') if meta.get('rtf') is not None else '—'} RTF，"
        f"峰值显存 {meta.get('gpu_peak_mb') or '—'} MB |",
        f"| 输出目录 | `{view.info.path}` |",
    ]
    if meta.get("simulated"):
        lines.append("| ⚠️ 注意 | 本次使用 **mock 识别后端**，数值不代表真实性能 |")
    if not view.utterances:
        lines.append("| ⚠️ 注意 | 缺少 transcript.json，转写表与时间轴为空 |")
    return "\n".join(lines)

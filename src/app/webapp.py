"""M6 呈现层：Gradio 单页应用。

页面结构（对应需求 R4）：
    历史结果   直接浏览 outputs/ 下已有运行（指标卡 / 四张图 / 转写表 / 下载），秒开
    新分析     上传 20–90 分钟课堂录音，现场跑完整流水线
    指标卡     时长结构 / 节奏 / 互动 / 质量四组关键指标
    时间轴     说话人时间轴 + 语速曲线 + 时长占比 + 互动密度
    转写表     逐句表格，可按说话人筛选
    下载区   SRT / JSON / CSV / RTTM / metrics.json

运行：
    python -m src.app.webapp --config configs/base.yaml --port 7860
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.app.runs import (  # noqa: E402
    describe_run,
    discover_runs,
    load_run,
    transcript_rows,
)
from src.config import load_config  # noqa: E402
from src.pipeline import load_script, run_pipeline  # noqa: E402
from src.utils import get_logger  # noqa: E402
from src.app.events import EventSink, TaskCancelled  # noqa: E402
from src.app.task_runner import iter_task_events  # noqa: E402
from src.semantic.providers import resolve_reasoning_style  # noqa: E402

#: 历史结果下拉框的 label → 运行目录。label 里带了相对路径，保证唯一。
_RUN_INDEX: dict[str, Path] = {}

# --------------------------------------------------------------------------- #
# 界面模型配置 → 配置覆盖项
#
# 密钥安全约定（重要）：
#   1. 界面上填的 API Key **只**写进本进程的环境变量 ``UI_KEY_ENV``，
#      配置里永远只出现变量名；run 结束立即 `os.environ.pop` 清掉。
#   2. 不写 yaml、不写 `.env`、不进 `config_used.json` / `metrics.json` /
#      `review_log.json`，也不回显到页面（页面上只显示"已填写/来自环境变量"）。
#   3. 因此测试时随便填也能放心：哪怕跑完看产物，里面也没有这个字符串。
# --------------------------------------------------------------------------- #
UI_KEY_ENV = "CSR_WEBAPP_SEMANTIC_KEY"
MASK = "••••••"

REAL_PROVIDERS = ("openai", "openai_compatible")
PROVIDER_CHOICES = ["mock", "openai_compatible", "openai"]
EFFORT_CHOICES = ["off", "low", "medium", "high"]
STYLE_CHOICES = ["auto", "openai", "deepseek", "qwen", "vllm", "none"]


def _q(value: str) -> str:
    """把字符串写成 YAML 也认的带引号标量，避免 ``001`` 被解析成整数。"""
    return json.dumps(str(value), ensure_ascii=False)


def build_model_overrides(model: dict | None) -> list[str]:
    """把界面上的模型设置翻译成 ``--set`` 形式的覆盖项。

    空值一律跳过，让 base.yaml 的默认值生效；返回的列表**不含密钥**。
    """
    if not model:
        return []
    out: list[str] = [f"semantic.enabled={'true' if model.get('enabled') else 'false'}"]
    provider = str(model.get("provider") or "").strip()
    if provider:
        out.append(f"semantic.provider={provider}")
    base_url = str(model.get("base_url") or "").strip()
    if base_url:
        out.append(f"semantic.base_url={_q(base_url)}")
    name = str(model.get("model") or "").strip()
    if name:
        out.append(f"semantic.model={_q(name)}")
    effort = str(model.get("effort") or "off").strip()
    out.append(f"semantic.reasoning_effort={_q(effort)}")
    style = str(model.get("style") or "auto").strip()
    out.append(f"semantic.reasoning_style={style}")
    strength = str(model.get("correction_strength") or "balanced").strip()
    out.append(f"semantic.correction_strength={strength}")
    temperature = model.get("temperature")
    if temperature not in (None, ""):
        out.append(f"semantic.temperature={float(temperature)}")
    if model.get("first_pass") is not None:
        out.append(f"semantic.first_pass_enabled={'true' if model['first_pass'] else 'false'}")
    if model.get("second_pass") is not None:
        out.append(f"semantic.second_pass_enabled={'true' if model['second_pass'] else 'false'}")
    threshold = model.get("auto_apply")
    if threshold not in (None, ""):
        out.append(f"semantic.auto_apply_threshold={float(threshold)}")
    if model.get("json_mode") is not None:
        mode = "json_object" if model["json_mode"] else "none"
        out.append(f"semantic.response_format={mode}")
    return out


def stage_ui_key(api_key: str | None) -> str | None:
    """把界面密钥放进进程环境变量，返回变量名；未填写返回 None。"""
    key = (api_key or "").strip()
    if not key:
        return None
    os.environ[UI_KEY_ENV] = key
    return UI_KEY_ENV


def clear_ui_key() -> None:
    """跑完即清，缩短密钥在进程里的存活时间。"""
    os.environ.pop(UI_KEY_ENV, None)


def key_source(model: dict | None, cfg) -> str:
    """只描述密钥来源，不返回密钥本身。"""
    if (model or {}).get("api_key"):
        return "已填写（仅本次运行内存，不落盘）"
    env_name = str(cfg.get_path("semantic.api_key_env", "OPENAI_API_KEY"))
    if os.environ.get(env_name, "").strip():
        return f"来自环境变量 {env_name}"
    return f"未提供（缺少 {env_name}）"


def describe_model_config(model: dict | None, cfg_path: str | None = None) -> str:
    """「检查配置」按钮：本地拼装 + 校验，不发任何网络请求、不花 token。"""
    cfg = load_config(cfg_path, build_model_overrides(model))
    model = model or {}
    provider = str(cfg.get_path("semantic.provider", "mock"))
    enabled = bool(cfg.get_path("semantic.enabled", False))
    effort = str(cfg.get_path("semantic.reasoning_effort", "off"))
    style = str(cfg.get_path("semantic.reasoning_style", "auto"))
    effective_style = resolve_reasoning_style(
        style,
        str(cfg.get_path("semantic.base_url", "")),
        str(cfg.get_path("semantic.model", "")),
    )

    lines = [
        "| 项 | 值 |",
        "| --- | --- |",
        f"| 语义校正 | {'开启' if enabled else '关闭（不会调用任何模型）'} |",
        f"| 接口协议 | `{provider}` |",
        f"| Base URL | `{cfg.get_path('semantic.base_url', '')}` |",
        f"| 模型 | `{cfg.get_path('semantic.model', '')}` |",
        f"| 思考强度 | `{effort}` / 风格 `{style}`（实际 `{effective_style}`） |",
        f"| 两轮 | 审查 {bool(cfg.get_path('semantic.first_pass_enabled', True))} / "
        f"校正 {bool(cfg.get_path('semantic.second_pass_enabled', True))} |",
        f"| API Key | {key_source(model, cfg)} |",
    ]
    notes: list[str] = []
    if enabled and provider == "mock":
        notes.append("`mock` 只用规则替身跑通代码路径，输出**不得作为实验结果**。")
    if enabled and provider in REAL_PROVIDERS and "未提供" in key_source(model, cfg):
        notes.append("缺少密钥，运行时会立即报错（不会静默降级成 mock）。")
    if enabled and effort != "off" and provider == "mock":
        notes.append("`mock` 不读思考强度，该设置只在真实 provider 下生效。")
    if enabled and provider in REAL_PROVIDERS and effort != "off" and style == "deepseek":
        notes.append("DeepSeek 只有开/关，`low/medium/high` 都会被映射成开启思考。")
    if style == "auto":
        notes.append(f"思考字段风格已按模型和 Base URL 自动判断为 `{effective_style}`。")
    if not enabled:
        notes.append("关闭时产物与声学流水线完全一致，不生成 `review_log.json`。")
    body = "\n".join(lines)
    return body + ("\n\n" + "\n".join(f"> ⚠️ {n}" for n in notes) if notes else "")



def _summary_markdown(metrics: dict, meta: dict) -> str:
    s = metrics.get("summary", {})
    sil = metrics.get("silence", {})
    rows = [
        ("音频时长", f"{s.get('total_duration_s', 0) / 60:.1f} 分钟"),
        ("语音占比", f"{s.get('speech_ratio', 0) * 100:.1f}%"),
        ("说话人数", f"{s.get('n_speakers', 0)}"),
        ("教师（推断）", f"{s.get('teacher') or '未推断'}"),
        ("教师讲授占比", f"{s.get('teacher_talk_ratio_of_speech', 0) * 100:.1f}%"),
        ("学生发言占比", f"{s.get('student_talk_ratio_of_speech', 0) * 100:.1f}%"),
        ("教师语速", f"{s.get('teacher_speaking_rate_cpm', 0):.0f} 字/分"),
        ("提问次数", f"{s.get('teacher_questions', 0)}（全部 {s.get('questions_total', 0)}）"),
        ("话轮切换", f"{s.get('turn_switches', 0)} 次"),
        ("平均应答延迟", f"{s.get('mean_response_latency_s') or '—'} s"),
        ("静音总时长", f"{sil.get('total_s', 0) / 60:.1f} 分钟（{sil.get('ratio', 0) * 100:.1f}%）"),
        ("最长静音", f"{sil.get('longest_s', 0):.1f} s"),
        ("识别平均置信度", f"{s.get('mean_confidence', 0):.2f}"),
        ("端到端 RTF", f"{meta.get('rtf', 0):.3f}"),
    ]
    table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    head = "| 指标 | 数值 |\n| --- | --- |\n"
    note = ""
    if meta.get("simulated"):
        note = ("\n\n> ⚠️ 本次运行使用 **mock 识别后端**（台词脚本模拟），"
                "仅用于流程演示，数值不代表真实识别性能。")
    sem = metrics.get("semantic") or {}
    if sem.get("enabled"):
        line = (f"\n\n> 语义校正：应用 {sem.get('n_applied', 0)} 句 / "
                f"回退 {sem.get('n_reverted', 0)} 句 / 待复核 {sem.get('n_needs_review', 0)} 句")
        if sem.get("simulated"):
            line += "（**mock provider**，仅验证流程，不是实验结果）"
        elif sem.get("degraded"):
            line += f"（已整体降级：{sem.get('degrade_reason', '调用失败')}）"
        else:
            line += f"（{sem.get('provider', '')} / {sem.get('model', '')}"
            if sem.get("reasoning_effort") and sem["reasoning_effort"] != "off":
                line += f" / 思考强度 {sem['reasoning_effort']}"
            line += "）"
        note += line
    return head + table + note


def _llm_status_markdown(semantic: dict | None, *, variant: str = "original") -> str:
    """LLM 独立状态栏，避免把模型状态埋在总指标里。"""
    sem = semantic or {}
    if not sem.get("enabled"):
        return "**LLM 转译优化**：未启用，本次未调用模型。"
    state = "已完成"
    if sem.get("degraded"):
        state = "已降级到原始转写"
    elif sem.get("simulated"):
        state = "已完成（mock，仅联调）"
    p1 = sem.get("pass1") or {}
    p2 = sem.get("pass2") or {}
    return (
        f"**LLM 转译优化**：{state} · 当前显示 `{variant}` · "
        f"第一轮 {p1.get('calls', 0)} 次 / 第二轮 {p2.get('calls', 0)} 次 · "
        f"应用 {sem.get('n_applied', 0)} 句 · 回退 {sem.get('n_reverted', 0)} 句 · "
        f"待复核 {sem.get('n_needs_review', 0)} 句 · "
        f"模型 `{sem.get('model') or 'mock-semantic-v1'}` · "
        "报文见 `review_log.json`，优化文本见 `transcript_optimized.*`"
    )


def _event_log_markdown(events) -> str:
    """把事件时间线压缩成适合页面实时刷新的 Markdown。"""
    if not events:
        return "等待任务事件…"
    rows = ["| 时间 | 阶段 | 状态 | 信息 |", "| --- | --- | --- | --- |"]
    for event in events[-40:]:
        ts = event.timestamp[11:19] if event.timestamp else ""
        icon = {"success": "✅", "warning": "⚠️", "error": "❌"}.get(event.level, "⏳")
        rows.append(f"| {ts} | `{event.stage}` | {icon} | {event.message} |")
    return "\n".join(rows)


def _llm_events_markdown(events) -> str:
    calls = [e for e in events if e.kind.endswith("call_completed")]
    starts = [e for e in events if e.kind.endswith("_started") and e.stage == "llm"]
    if not calls and not starts:
        return "**LLM 调用信息**：尚未调用模型。"
    p1 = [e for e in calls if e.payload.get("pass") == 1]
    p2 = [e for e in calls if e.payload.get("pass") == 2]
    provider = (calls[-1].payload.get("provider") if calls else "") or "—"
    model = (calls[-1].payload.get("model") if calls else "") or "—"
    return (f"**LLM 调用信息**：`{provider}` / `{model}` · "
            f"第一轮 {len(p1)} 次 · 第二轮 {len(p2)} 次 · "
            f"最近事件：{events[-1].message}")


def _task_progress_markdown(event) -> str:
    pct = "—" if event.progress is None else f"{event.progress * 100:.0f}%"
    return f"**任务进度**：{pct} · 当前阶段 `{event.stage}` · {event.message}"


def _transcript_rows(result) -> list[list]:
    return [
        [u.index + 1, f"{u.start:.1f}", f"{u.end:.1f}", u.speaker, u.text,
         "是" if u.is_question else "", f"{u.confidence:.2f}"]
        for u in sorted(result.utterances, key=lambda x: x.start)
    ]


def _rows_for_utterances(utterances, *, include_overlap: bool = False) -> list[list]:
    rows = [[u.index + 1, f"{u.start:.1f}", f"{u.end:.1f}", u.display_speaker,
             u.text, "是" if u.is_question else "", f"{u.confidence:.2f}"]
            for u in sorted(utterances, key=lambda x: x.start)]
    if include_overlap:
        for row, utt in zip(rows, sorted(utterances, key=lambda x: x.start)):
            row.append("重叠" if utt.overlap_unresolved else "")
    return rows


def process_request(
    audio_file: str | Path,
    teacher_mode: str = "auto",
    cfg_path: str | None = None,
    progress=None,
    model: dict | None = None,
    variant: str = "original",
    event_sink=None,
    pipeline_mode: str = "fast",
    defer_completion: bool = False,
) -> tuple:
    """处理一次上传请求，返回页面所需的全部组件值。

    独立成模块级函数，便于不启动 UI 直接做集成测试。
    ``model`` 是界面上的模型设置（含 ``api_key``），密钥只进环境变量。
    """
    from src.app.plots import (
        plot_speaking_rate,
        plot_talk_ratio,
        plot_timeline,
        plot_utterance_density,
    )

    if not audio_file:
        raise ValueError("请先上传音频文件")

    def event(kind, stage, message, progress_value=None, level="info", payload=None):
        if event_sink is None:
            return
        if hasattr(event_sink, "emit"):
            event_sink.emit(kind, stage=stage, progress=progress_value, level=level,
                            message=message, payload=payload or {})
        else:
            event_sink(kind=kind, stage=stage, progress=progress_value, level=level,
                       message=message, payload=payload or {})

    event("task_created", "task", "新分析任务已创建", 0.0,
          payload={"task_type": "new_analysis"})
    event("config_validating", "config", "正在校验模型与流水线配置", 0.01)

    def tick(value: float, desc: str = "") -> None:
        if progress is not None:
            progress(value, desc=desc)
        if event_sink is not None and desc:
            event("progress", "pipeline", desc, value)

    # 页面归档原录音，保留片头时间才能让逐句回听与字幕坐标一致。
    overrides = [f"metrics.teacher_role={teacher_mode}", "preprocess.trim_silence=false"] + build_model_overrides(model)
    if pipeline_mode in ("precise", "enhanced"):
        filename = "E14_mtd_p2.yaml" if pipeline_mode == "enhanced" else "E13_mtd_p1c.yaml"
        cfg_path = str(Path(__file__).resolve().parents[2] / "configs" / filename)
        overrides += ["mtd.align_run=", "mtd.overlap_stats=false"]
    elif pipeline_mode != "fast":
        raise ValueError("未知分析模式")
    env_name = stage_ui_key((model or {}).get("api_key"))
    if env_name:
        # 页面填了密钥就让它接管 api_key_env；只覆盖变量名，不碰密钥内容
        overrides = [o for o in overrides if not o.startswith("semantic.api_key_env=")]
        overrides.append(f"semantic.api_key_env={env_name}")
    try:
        cfg_local = load_config(cfg_path, overrides)
        _fail_fast_on_missing_key(cfg_local)
        event("config_validated", "config", "配置校验完成", 0.03,
              payload={"provider": cfg_local.get_path("semantic.provider", "mock"),
                       "model": cfg_local.get_path("semantic.model", "")})
        out_root = Path(cfg_local.get_path("io.out_dir", "outputs")) / "app"
        script = load_script(Path(audio_file).with_suffix(".script.json"))

        tick(0.1, "解码与预处理")
        result = run_pipeline(
            Path(audio_file), cfg_local, out_dir=out_root / Path(audio_file).stem,
            script=script, logger=get_logger("csr.app"), save_intermediate=False,
            progress=lambda value, desc="": tick(0.1 + value * 0.75, desc),
            event_sink=event_sink,
        )
    finally:
        clear_ui_key()

    tick(0.85, "生成图表")
    optimized = variant == "optimized" and bool(result.optimized_utterances)
    shown_utterances = result.optimized_utterances if optimized else result.original_utterances
    shown_turns = result.optimized_turns if optimized else result.original_turns
    shown_metrics = result.metrics
    if optimized and result.paths.get("optimized_metrics"):
        try:
            shown_metrics = json.loads(Path(result.paths["optimized_metrics"]).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    figures = (
        plot_timeline(shown_turns, result.duration_s),
        plot_speaking_rate(shown_metrics.get("speaking_rate_series", [])),
        plot_talk_ratio(shown_metrics.get("per_speaker", {})),
        plot_utterance_density(shown_utterances, result.duration_s),
    )
    files = [p for p in result.paths.values() if Path(p).exists()]
    tick(1.0, "完成")
    event("export_started", "export", "图表与导出文件已生成", 0.95)
    if not defer_completion:
        event("task_completed", "task", "新分析任务完成", 1.0, level="success",
              payload={"output_dir": str(result.out_dir),
                       "optimized_available": bool(result.optimized_utterances)})
    return (
        _summary_markdown(shown_metrics, result.meta),
        _rows_for_utterances(shown_utterances),
        *figures,
        files,
        str(result.out_dir),
        _llm_status_markdown(result.semantic, variant=variant if optimized else "original"),
    )


def _fail_fast_on_missing_key(cfg) -> None:
    """真 provider 缺密钥时在跑长任务前就报错，别让用户等半小时才知道。

    注意：宁可显式失败，也不静默降级成 mock——那会把"没配置"伪装成"跑通了"。
    """
    if not bool(cfg.get_path("semantic.enabled", False)):
        return
    provider = str(cfg.get_path("semantic.provider", "mock"))
    if provider not in REAL_PROVIDERS:
        return
    env_name = str(cfg.get_path("semantic.api_key_env", "OPENAI_API_KEY"))
    if not os.environ.get(env_name, "").strip():
        raise ValueError(
            f"已选择 {provider} 接口，但环境变量 {env_name} 为空："
            "请在「高级设置」里填 API Key，或先 export 该变量。"
        )


SCOPES = ("主结果", "完整课程", "全部运行")


def _refresh_runs(scope: str = "主结果") -> list[str]:
    """重建下拉列表，并刷新 label → 目录 的索引。

    默认只列"主结果"：`outputs/` 里有 36 套完整时长的运行，其中大部分是
    E1–E5 的对照配置，全列出来反而找不到最终版。
    """
    runs = discover_runs("outputs")
    if scope == "主结果":
        runs = [r for r in runs if r.primary]
    elif scope == "完整课程":
        runs = [r for r in runs if r.complete]
    _RUN_INDEX.clear()
    labels: list[str] = []
    for run in runs:
        _RUN_INDEX[run.label] = run.path
        labels.append(run.label)
    return labels


def _load_default(scope: str = "主结果"):
    """页面加载时选中最新一次运行，省掉一次点击。"""
    import gradio as gr

    labels = _refresh_runs(scope)
    if not labels:
        return gr.update(choices=[], value=None)
    return gr.update(choices=labels, value=labels[0])


def render_run(label: str | None, variant: str = "original"):
    """把一次已有运行渲染成页面组件值（不重新推理）。"""
    from src.app.plots import (
        plot_speaking_rate,
        plot_talk_ratio,
        plot_timeline,
        plot_utterance_density,
    )

    if not label:
        return ("在左侧选择一次已有运行。若列表为空，说明 `outputs/` 下还没有"
                "带 `metrics.json` 的运行结果。", None, None, None, None, [], [], "")

    path = _RUN_INDEX.get(label)
    if path is None:
        # 索引只在刷新列表时建立；直接调用（或索引过期）时现扫一遍，
        # 免得页面明明有数据却显示"请选择"。
        _refresh_runs("全部运行")
        path = _RUN_INDEX.get(label)
    if path is None:
        return (f"`{label}` 已不在 `outputs/` 下（可能被清理了），请点「刷新列表」。",
                None, None, None, None, [], [], "")

    view = load_run(path)
    optimized = variant == "optimized" and bool(view.optimized_utterances)
    shown_utterances = view.optimized_utterances if optimized else view.utterances
    shown_turns = view.optimized_turns if optimized else view.turns
    shown_metrics = view.optimized_metrics if optimized else view.metrics
    figures = (
        plot_timeline(shown_turns, view.info.duration_s),
        plot_speaking_rate(shown_metrics.get("speaking_rate_series", [])),
        plot_talk_ratio(shown_metrics.get("per_speaker", {})),
        plot_utterance_density(shown_utterances, view.info.duration_s),
    )
    return (
        _summary_markdown(shown_metrics, view.meta) + describe_run(view),
        *figures,
        _rows_for_utterances(shown_utterances, include_overlap=True),
        view.files,
        str(view.info.path),
    )


def optimize_historical_run(
    label: str | None,
    sem_on: bool,
    provider: str,
    base_url: str,
    model_name: str,
    api_key: str,
    effort: str,
    style: str,
    first_pass: bool,
    second_pass: bool,
    threshold: float,
    correction_strength: str = "balanced",
    cfg_path: str | None = None,
    event_sink=None,
) -> str:
    """在已有 transcript.json 上运行语义校正并写入独立优化版文件。"""
    def event(kind, stage, message, progress_value=None, level="info", payload=None):
        if event_sink is None:
            return
        if hasattr(event_sink, "emit"):
            event_sink.emit(kind, stage=stage, progress=progress_value, level=level,
                            message=message, payload=payload or {})
        else:
            event_sink(kind=kind, stage=stage, progress=progress_value, level=level,
                       message=message, payload=payload or {})

    if not label:
        event("task_failed", "task", "请选择一条历史运行。", level="error")
        return "请选择一条历史运行。"
    # React API passes a concrete run path because its history index is kept
    # separately from the legacy Gradio label index. Accept both forms.
    direct_path = Path(label)
    path = direct_path if direct_path.exists() else _RUN_INDEX.get(label)
    if path is None:
        _refresh_runs("全部运行")
        path = _RUN_INDEX.get(label)
    if path is None:
        event("task_failed", "task", "历史运行已不存在，请刷新列表。", level="error")
        return "历史运行已不存在，请刷新列表。"
    if not sem_on:
        event("task_failed", "config", "LLM 转译优化未启用。", level="error")
        return "请先在“新分析”的模型设置中启用 LLM 转译优化。"

    event("task_created", "task", "历史优化任务已创建", 0.0,
          payload={"task_type": "historical_optimization"})
    event("input_loaded", "input", "已读取历史 transcript.json", 0.05,
          payload={"source": "transcript.json"})

    from src.metrics.export import export_all
    from src.metrics.teaching import compute_metrics, timeline_matrix
    from src.semantic.agent import run_semantic_correction

    model = {
        "enabled": sem_on, "provider": provider, "base_url": base_url,
        "model": model_name, "api_key": api_key, "effort": effort,
        "style": style, "first_pass": first_pass,
        "second_pass": second_pass, "auto_apply": threshold,
        "correction_strength": correction_strength,
    }
    overrides = build_model_overrides(model)
    env_name = stage_ui_key(api_key)
    if env_name:
        overrides = [o for o in overrides if not o.startswith("semantic.api_key_env=")]
        overrides.append(f"semantic.api_key_env={env_name}")
    try:
        cfg = load_config(cfg_path, overrides)
        _fail_fast_on_missing_key(cfg)
        event("config_validated", "config", "配置校验完成", 0.1,
              payload={"provider": cfg.get_path("semantic.provider", "mock"),
                       "model": cfg.get_path("semantic.model", "")})
        view = load_run(path)
        if not view.utterances:
            event("task_failed", "input", "该运行缺少 transcript.json，无法优化。", level="error")
            return "该运行缺少 transcript.json，无法优化。"
        sem = run_semantic_correction(
            copy.deepcopy(view.utterances), copy.deepcopy(view.turns), cfg,
            logger=get_logger("csr.app"),
            event_sink=event_sink,
        )
        metrics = compute_metrics(sem.utterances, sem.turns, view.info.duration_s, cfg)
        metrics["semantic"] = sem.stats
        meta = {**view.meta, "transcript_variant": "optimized", "semantic": sem.stats}
        paths = export_all(
            path, sem.utterances, metrics, meta,
            timeline=timeline_matrix(sem.turns, view.info.duration_s,
                                     float(cfg.get_path("metrics.timeline_bins_s", 30.0))),
            variant="optimized",
        )
        log_name = Path(str(cfg.get_path("semantic.log_name", "review_log.json")))
        optimized_log_name = f"{log_name.stem}_optimized{log_name.suffix or '.json'}"
        (Path(path) / optimized_log_name).write_text(
            json.dumps(sem.log, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        event("export_variant_completed", "export", "历史优化版文件已生成", 0.95,
              level="success", payload={"variant": "optimized", "files": list(paths.values())})
        event("task_completed", "task", "历史优化任务完成", 1.0, level="success",
              payload={"result_dir": str(path), "variant": "optimized"})
        return f"已生成优化版：{Path(paths['json']).name}。切换“显示版本”为 optimized 即可查看。"
    except TaskCancelled:
        raise
    except Exception as exc:  # 页面应显示可读错误
        event("task_failed", "task", f"历史优化失败：{exc}", None, "error",
              {"fallback": "original", "error_type": type(exc).__name__})
        return f"历史优化失败：{exc}"
    finally:
        clear_ui_key()


def build_app(cfg_path: str | None = None):
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要 gradio：pip install gradio") from exc

    cfg = load_config(cfg_path)

    def process(audio_file, teacher_mode, sem_on, provider, base_url, model_name,
                api_key, effort, style, first_pass, second_pass,
                threshold, variant, progress=gr.Progress()):
        if not audio_file:
            raise gr.Error("请先上传音频文件")
        model = {
            "enabled": sem_on, "provider": provider, "base_url": base_url,
            "model": model_name, "api_key": api_key, "effort": effort,
            "style": style, "first_pass": first_pass, 
            "second_pass": second_pass, "auto_apply": threshold,
        }
        def execute(sink):
            return process_request(audio_file, teacher_mode, cfg_path, progress, model, variant,
                                   event_sink=sink)

        events = []
        for event, value in iter_task_events("new_analysis", execute):
            if not events or events[-1].seq != event.seq:
                events.append(event)
            yield (None, None, None, None, None, None, None, None,
                   _llm_events_markdown(events), _task_progress_markdown(event),
                   _event_log_markdown(events))
            if value is not None:
                yield (*value, _task_progress_markdown(event), _event_log_markdown(events))

    def check(sem_on, provider, base_url, model_name, api_key, effort, style,
              first_pass, second_pass, threshold):
        model = {
            "enabled": sem_on, "provider": provider, "base_url": base_url,
            "model": model_name, "api_key": api_key, "effort": effort,
            "style": style, "first_pass": first_pass,
            "second_pass": second_pass, "auto_apply": threshold,
        }
        try:
            return describe_model_config(model, cfg_path)
        except Exception as exc:
            return f"配置有误：{exc}"

    with gr.Blocks(title="课堂录音自动分段与结构化标注") as demo:
        gr.Markdown(
            "## 课堂录音自动分段与结构化标注\n"
            "左边是已经跑过的运行结果（读磁盘，秒开）；右边页签可以上传新录音现场处理。"
        )
        with gr.Accordion("LLM 转译优化（统一配置入口）", open=False):
            gr.Markdown(
                "这里的配置同时用于新分析和历史分析。启用后保留原始转写，并额外生成 "
                "transcript_optimized.* 优化版；API Key 只在本次请求内存中使用。"
            )
            sem_on = gr.Checkbox(
                value=bool(cfg.get_path("semantic.enabled", False)),
                label="启用两轮 LLM 转译优化",
            )
            with gr.Row():
                provider = gr.Dropdown(
                    PROVIDER_CHOICES,
                    value=str(cfg.get_path("semantic.provider", "mock")),
                    label="接口协议", info="mock＝不联网的规则替身",
                )
                base_url = gr.Textbox(
                    value=str(cfg.get_path("semantic.base_url", "https://api.openai.com/v1")),
                    label="Base URL（OpenAI 兼容 /chat/completions）",
                )
                model_name = gr.Textbox(
                    value=str(cfg.get_path("semantic.model", "")),
                    label="模型名", placeholder="如 gpt-4o-mini / deepseek-chat / qwen-plus",
                )
            with gr.Row():
                api_key = gr.Textbox(
                    value="", type="password", label="API Key",
                    placeholder="留空则读环境变量；填写后仅存于内存",
                )
                effort = gr.Dropdown(
                    EFFORT_CHOICES,
                    value=str(cfg.get_path("semantic.reasoning_effort", "off")),
                    label="思考强度",
                    info="off 不发送推理字段",
                )
                style = gr.Dropdown(
                    STYLE_CHOICES,
                    value=str(cfg.get_path("semantic.reasoning_style", "auto")),
                    label="思考字段风格",
                )
            with gr.Row():
                first_pass = gr.Checkbox(
                    value=bool(cfg.get_path("semantic.first_pass_enabled", True)),
                    label="第一轮：全局审查",
                )
                second_pass = gr.Checkbox(
                    value=bool(cfg.get_path("semantic.second_pass_enabled", True)),
                    label="第二轮：局部校正",
                )
                threshold = gr.Slider(
                    0.0, 1.0, step=0.05,
                    value=float(cfg.get_path("semantic.auto_apply_threshold", 0.75)),
                    label="自动应用阈值",
                    info="低于该置信度只留提案，不改写",
                )
                check_btn = gr.Button("检查配置（不联网）", size="sm")
            config_status = gr.Markdown()
        with gr.Tabs():

            with gr.Tab("历史结果"):
                with gr.Row():
                    hist_scope = gr.Radio(
                        list(SCOPES), value="主结果", label="范围", scale=2,
                        info="主结果＝最终运行（排除 E1–E5 对照与切片实验）",
                    )
                    hist_refresh = gr.Button("刷新列表", scale=0)
                hist_dd = gr.Dropdown(
                    label="选择一次已有运行（按结束时间倒序）",
                    choices=[], value=None, interactive=True, filterable=True,
                    allow_custom_value=True,
                )
                hist_variant = gr.Radio(
                    ["original", "optimized"], value="original", label="显示版本",
                    info="optimized 仅在该运行已生成 LLM 优化版时可用",
                )
                hist_optimize_btn = gr.Button("为历史结果生成/刷新 LLM 优化版", size="sm")
                hist_optimize_status = gr.Markdown()
                hist_progress = gr.Markdown("**任务进度**：等待历史优化任务。")
                hist_llm_status = gr.Markdown("**LLM 调用信息**：尚未调用模型。")
                hist_event_log = gr.Markdown("等待任务事件…")
                hist_md = gr.Markdown("正在读取 `outputs/` …")
                with gr.Tabs():
                    with gr.Tab("时间轴"):
                        hist_tl = gr.Plot(label="说话人时间轴")
                        with gr.Row():
                            hist_rate = gr.Plot(label="语速曲线")
                            hist_ratio = gr.Plot(label="时长占比")
                        hist_density = gr.Plot(label="互动密度")
                    with gr.Tab("转写"):
                        hist_table = gr.Dataframe(
                            headers=["#", "开始(s)", "结束(s)", "说话人", "文本",
                                     "提问", "置信度", "标记"],
                            datatype=["number", "str", "str", "str", "str",
                                      "str", "str", "str"],
                            wrap=True, label="逐句转写",
                        )
                    with gr.Tab("导出"):
                        hist_dir = gr.Textbox(label="输出目录", interactive=False)
                        hist_files = gr.File(label="下载产物", file_count="multiple")

                _hist_outputs = [hist_md, hist_tl, hist_rate, hist_ratio, hist_density,
                                 hist_table, hist_files, hist_dir]
                demo.load(_load_default, inputs=hist_scope, outputs=hist_dd).then(
                    render_run, inputs=[hist_dd, hist_variant], outputs=_hist_outputs)
                hist_refresh.click(_load_default, inputs=hist_scope, outputs=hist_dd).then(
                    render_run, inputs=[hist_dd, hist_variant], outputs=_hist_outputs)
                hist_scope.change(_load_default, inputs=hist_scope, outputs=hist_dd).then(
                    render_run, inputs=[hist_dd, hist_variant], outputs=_hist_outputs)
                hist_dd.change(render_run, inputs=[hist_dd, hist_variant], outputs=_hist_outputs)
                hist_variant.change(render_run, inputs=[hist_dd, hist_variant], outputs=_hist_outputs)

            with gr.Tab("新分析（上传音频）"):
                gr.Markdown(
                    "上传一段课堂录音（20–90 分钟，单通道），系统自动完成端点检测、"
                    "说话人日志、语音识别与教学指标计算。首段处理会自动加载模型，"
                    "40 分钟音频约需 3 分钟。"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        audio_in = gr.File(label="音频文件（wav / mp3 / m4a / mp4 / flac）", file_types=["audio", "video"])
                        teacher_mode = gr.Radio(
                            ["auto", "spk1", "none"], value="auto",
                            label="教师角色", info="auto：说话时长最长者视为教师",
                        )
                        run_btn = gr.Button("开始处理", variant="primary")
                    with gr.Column(scale=2):
                        summary_out = gr.Markdown("等待处理…")
                        llm_status_out = gr.Markdown("**LLM 转译优化**：等待分析。")
                        task_progress_out = gr.Markdown("**任务进度**：等待开始。")
                        task_event_log_out = gr.Markdown("等待任务事件…")
                        result_variant = gr.Radio(
                            ["original", "optimized"], value="original", label="显示版本",
                            info="optimized 仅在启用并成功完成 LLM 校正时可用",
                        )

                with gr.Tabs():
                    with gr.Tab("时间轴"):
                        tl_plot = gr.Plot(label="说话人时间轴")
                        with gr.Row():
                            rate_plot = gr.Plot(label="语速曲线")
                            ratio_plot = gr.Plot(label="时长占比")
                        density_plot = gr.Plot(label="互动密度")
                    with gr.Tab("转写"):
                        table_out = gr.Dataframe(
                            headers=["#", "开始(s)", "结束(s)", "说话人", "文本", "提问", "置信度"],
                            datatype=["number", "str", "str", "str", "str", "str", "str"],
                            wrap=True, label="逐句转写",
                        )
                    with gr.Tab("导出"):
                        out_dir_box = gr.Textbox(label="输出目录", interactive=False)
                        files_out = gr.File(label="下载产物", file_count="multiple")

                _model_inputs = [sem_on, provider, base_url, model_name, api_key,
                                 effort, style, first_pass, second_pass, threshold]
                check_btn.click(check, inputs=_model_inputs, outputs=config_status)
                def optimize_history_stream(label, *values):
                    def execute(sink):
                        return optimize_historical_run(label, *values, event_sink=sink)
                    events = []
                    for event, value in iter_task_events("historical_optimization", execute):
                        if not events or events[-1].seq != event.seq:
                            events.append(event)
                        yield (value or "处理中…", _llm_events_markdown(events),
                               _task_progress_markdown(event), _event_log_markdown(events))

                hist_optimize_btn.click(
                    optimize_history_stream,
                    inputs=[hist_dd, *_model_inputs],
                    outputs=[hist_optimize_status, hist_llm_status, hist_progress, hist_event_log],
                ).then(
                    render_run, inputs=[hist_dd, hist_variant], outputs=_hist_outputs
                )
                run_btn.click(
                    process,
                    inputs=[audio_in, teacher_mode, *_model_inputs, result_variant],
                    outputs=[summary_out, table_out, tl_plot, rate_plot, ratio_plot, density_plot,
                             files_out, out_dir_box, llm_status_out, task_progress_out,
                             task_event_log_out],
                )
        gr.Markdown(
            "指标口径与局限性见 `docs/ARCHITECTURE.md`；所有数字均可由输出目录下的 "
            "`metrics.json` 与 `transcript.json` 复算。"
        )
    return demo


def find_free_port(host: str, preferred: int, *, span: int = 20) -> int:
    """从 preferred 往后找第一个能 bind 的端口。

    Windows 上端口可能被旧进程占着（本项目最常见的情况就是上次的 webapp
    还没退），也可能落在 Hyper-V/WSL 的保留区间里——两种都会让 Gradio 直接
    抛 ``Cannot find empty port``。这里先自己 bind 一次探明，再交给 Gradio，
    避免它只在"范围只有 1 个端口"时失败。
    """
    import socket

    for port in range(int(preferred), int(preferred) + max(1, span)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host or "127.0.0.1", port))
            except OSError:
                continue
            return port
    return int(preferred)


def main() -> None:
    parser = argparse.ArgumentParser(description="启动课堂录音标注系统的网页端")
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None,
                       help="首选端口；被占用时自动顺延（见 --strict-port）")
    parser.add_argument("--strict-port", action="store_true",
                       help="端口被占用时直接报错，不自动顺延")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    host = args.host or str(cfg.get_path("app.host", "127.0.0.1"))
    wanted = int(args.port or cfg.get_path("app.port", 7860))
    port = wanted if args.strict_port else find_free_port(host, wanted)
    if port != wanted:
        print(f"[webapp] 端口 {wanted} 不可用（可能被旧进程或 Windows 保留区间占用），"
              f"改用 {port}。要强制用 {wanted} 请先释放该端口，或加 --strict-port。")
        print(f"[webapp] Windows 查看占用：netstat -ano | findstr :{wanted}")

    app = build_app(args.config)
    launch_kwargs = dict(
        server_name=host,
        server_port=port,
        share=args.share,
        show_error=True,
    )
    print(f"[webapp] 打开 http://{host}:{port}")
    try:
        # Gradio 6 起 theme 改由 launch() 接收；5.x 不接受该参数，做兼容回退
        import gradio as gr

        try:
            app.launch(theme=gr.themes.Soft(), **launch_kwargs)
        except TypeError:
            app.launch(**launch_kwargs)
    except Exception:  # pragma: no cover
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()

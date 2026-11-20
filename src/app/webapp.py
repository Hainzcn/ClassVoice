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

#: 历史结果下拉框的 label → 运行目录。label 里带了相对路径，保证唯一。
_RUN_INDEX: dict[str, Path] = {}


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
    return head + table + note


def _transcript_rows(result) -> list[list]:
    return [
        [u.index + 1, f"{u.start:.1f}", f"{u.end:.1f}", u.speaker, u.text,
         "是" if u.is_question else "", f"{u.confidence:.2f}"]
        for u in sorted(result.utterances, key=lambda x: x.start)
    ]


def process_request(
    audio_file: str | Path,
    teacher_mode: str = "auto",
    cfg_path: str | None = None,
    progress=None,
) -> tuple:
    """处理一次上传请求，返回页面所需的全部组件值。

    独立成模块级函数，便于不启动 UI 直接做集成测试。
    """
    from src.app.plots import (
        plot_speaking_rate,
        plot_talk_ratio,
        plot_timeline,
        plot_utterance_density,
    )

    if not audio_file:
        raise ValueError("请先上传音频文件")

    def tick(value: float, desc: str = "") -> None:
        if progress is not None:
            progress(value, desc=desc)

    cfg_local = load_config(cfg_path, [f"metrics.teacher_role={teacher_mode}"])
    out_root = Path(cfg_local.get_path("io.out_dir", "outputs")) / "app"
    script = load_script(Path(audio_file).with_suffix(".script.json"))

    tick(0.1, "解码与预处理")
    result = run_pipeline(
        Path(audio_file), cfg_local, out_dir=out_root / Path(audio_file).stem,
        script=script, logger=get_logger("csr.app"), save_intermediate=False,
    )
    tick(0.85, "生成图表")
    figures = (
        plot_timeline(result.turns, result.duration_s),
        plot_speaking_rate(result.metrics.get("speaking_rate_series", [])),
        plot_talk_ratio(result.metrics.get("per_speaker", {})),
        plot_utterance_density(result.utterances, result.duration_s),
    )
    files = [p for p in result.paths.values() if Path(p).exists()]
    tick(1.0, "完成")
    return (
        _summary_markdown(result.metrics, result.meta),
        _transcript_rows(result),
        *figures,
        files,
        str(result.out_dir),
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


def render_run(label: str | None):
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
    figures = (
        plot_timeline(view.turns, view.info.duration_s),
        plot_speaking_rate(view.metrics.get("speaking_rate_series", [])),
        plot_talk_ratio(view.metrics.get("per_speaker", {})),
        plot_utterance_density(view.utterances, view.info.duration_s),
    )
    return (
        _summary_markdown(view.metrics, view.meta) + describe_run(view),
        *figures,
        transcript_rows(view),
        view.files,
        str(view.info.path),
    )


def build_app(cfg_path: str | None = None):
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要 gradio：pip install gradio") from exc

    def process(audio_file, teacher_mode, progress=gr.Progress()):
        if not audio_file:
            raise gr.Error("请先上传音频文件")
        try:
            return process_request(audio_file, teacher_mode, cfg_path, progress)
        except Exception as exc:  # 把异常呈现给用户，而不是静默失败
            raise gr.Error(f"处理失败：{exc}") from exc

    with gr.Blocks(title="课堂录音自动分段与结构化标注") as demo:
        gr.Markdown(
            "## 课堂录音自动分段与结构化标注\n"
            "左边是已经跑过的运行结果（读磁盘，秒开）；右边页签可以上传新录音现场处理。"
        )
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
                    render_run, inputs=hist_dd, outputs=_hist_outputs)
                hist_refresh.click(_load_default, inputs=hist_scope, outputs=hist_dd).then(
                    render_run, inputs=hist_dd, outputs=_hist_outputs)
                hist_scope.change(_load_default, inputs=hist_scope, outputs=hist_dd).then(
                    render_run, inputs=hist_dd, outputs=_hist_outputs)
                hist_dd.change(render_run, inputs=hist_dd, outputs=_hist_outputs)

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

                run_btn.click(
                    process,
                    inputs=[audio_in, teacher_mode],
                    outputs=[summary_out, table_out, tl_plot, rate_plot, ratio_plot, density_plot, files_out, out_dir_box],
                )
        gr.Markdown(
            "指标口径与局限性见 `docs/ARCHITECTURE.md`；所有数字均可由输出目录下的 "
            "`metrics.json` 与 `transcript.json` 复算。"
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="启动课堂录音标注系统的网页端")
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    app = build_app(args.config)
    launch_kwargs = dict(
        server_name=args.host or cfg.get_path("app.host", "127.0.0.1"),
        server_port=args.port or int(cfg.get_path("app.port", 7860)),
        share=args.share,
        show_error=True,
    )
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

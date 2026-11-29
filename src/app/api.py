"""React 工作台的轻量 HTTP/SSE 适配层。

计算仍由 Python pipeline 完成；本模块只负责任务生命周期、JSON 序列化和文件读取。
启动：``conda run -n torch uvicorn src.app.api:app --reload``。
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import uuid
import os
import importlib.util
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .events import EventSink
from .runs import discover_runs, load_run
from .task_runner import iter_task_events
from .webapp import optimize_historical_run, process_request
from .review import (VARIANTS, resolve_audio, transcript_path, revision, save_review, interaction_pairs)
from .runs import DOWNLOADABLE

app = FastAPI(title="Classroom Signal API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
_TASKS: dict[str, EventSink] = {}
_RESULTS: dict[str, Any] = {}
_LOCK = threading.RLock()
_INFERENCE_LOCK = threading.Lock()
PROJECT_ROOT = Path(os.environ.get("CSR_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def _run_path(run_id: str) -> Path:
    root = OUTPUT_ROOT.resolve()
    path = (root / run_id).resolve()
    if root not in path.parents or not (path / "metrics.json").is_file():
        raise HTTPException(404, "运行记录不存在")
    return path


def _task_json(sink: EventSink) -> dict[str, Any]:
    state = sink.snapshot()
    return {**state.__dict__, "events": [e.to_dict() for e in sink.events()]}


def _model(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        raise HTTPException(400, "model 必须是合法 JSON")


@app.post("/api/models")
def list_models(model: dict[str, Any]) -> dict[str, Any]:
    """按用户点击显式读取模型列表；密钥只存在当前请求栈，不进入任务注册表。"""
    provider = str(model.get("provider") or "mock")
    if provider == "mock":
        return {"models": ["mock-semantic-v1"]}
    base_url = str(model.get("base_url") or "").strip().rstrip("/")
    api_key = str(model.get("api_key") or "").strip()
    if not base_url or not api_key:
        raise HTTPException(400, "读取真实模型列表需要 Base URL 和 API Key")
    request = urllib.request.Request(
        f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPException(exc.code, "模型列表请求被服务商拒绝") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(502, f"模型列表请求失败：{type(exc).__name__}") from exc
    values = payload.get("data", []) if isinstance(payload, dict) else []
    return {"models": [str(item.get("id")) for item in values if isinstance(item, dict) and item.get("id")]}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": "0.2.0", "inference_ready": all(
        importlib.util.find_spec(m) is not None for m in ("torch", "funasr", "modelscope")),
        "ffmpeg_ready": shutil.which("ffmpeg") is not None}


@app.get("/api/runs")
def runs() -> list[dict[str, Any]]:
    out = []
    # React 工作台把新上传的结果写入 outputs/app；这里必须纳入扫描，
    # 否则任务虽已完成，历史列表永远看不到刚生成的运行。
    for run in discover_runs(OUTPUT_ROOT, skip_dirs=()):
        # ``app/csr_<uuid>`` 是旧上传接口的临时目录（音频随任务结束即删、名字里也
        # 没有课程号），只可能是历史遗留，继续藏起来；新上传的运行按
        # ``<原文件名>_<任务号>`` 命名并留档音频，正常出现在列表里。
        if run.rel.startswith("app/csr_"):
            continue
        out.append({"id": run.rel, "label": run.label, "lesson": run.lesson,
                    "duration_s": run.duration_s, "n_utterances": run.n_utterances,
                    "n_speakers": run.n_speakers,
                    "has_optimized": (run.path / "transcript_optimized.json").exists(),
                    "has_manual": (run.path / "transcript_manual.json").exists(),
                    "kind": run.kind,
                    "path": str(run.path)})
    return out


@app.get("/api/runs/{run_id:path}")
def run_detail(run_id: str, variant: str = "original") -> dict[str, Any]:
    path = _run_path(run_id)
    if variant not in VARIANTS:
        raise HTTPException(400, "未知转写版本")
    try:
        view = load_run(path)
    except (OSError, ValueError) as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        source = transcript_path(path, variant)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    raw = json.loads(source.read_text(encoding="utf-8"))
    suffix = VARIANTS[variant]
    metric_path = path / f"metrics{suffix}.json"
    metrics = json.loads(metric_path.read_text(encoding="utf-8")) if metric_path.exists() else view.metrics
    utterances = raw.get("utterances", [])
    audio = resolve_audio(path, PROJECT_ROOT)
    allowed = set(DOWNLOADABLE) | {f"{stem}_manual.{ext}" for stem, ext in (
        ("transcript", "json"), ("transcript", "srt"), ("transcript", "txt"),
        ("utterances", "csv"), ("speakers", "csv"), ("metrics", "json"),
        ("timeline", "json"), ("diarization", "rttm"))} | {"transcript.json", "transcript_optimized.json", "manual_review_log.json"}
    return {"id": run_id, "variant": variant, "revision": revision(source),
            "summary": metrics.get("summary", {}), "metrics": metrics,
            "meta": metrics.get("meta", view.meta), "utterances": utterances,
            "has_audio": audio is not None,
            "files": sorted(p.name for p in path.iterdir() if p.is_file() and p.name in allowed),
            "interactions": interaction_pairs(utterances, metrics.get("summary", {}).get("teacher"))}


@app.get("/api/audio/{run_id:path}")
def audio_file(run_id: str):
    target = resolve_audio(_run_path(run_id), PROJECT_ROOT)
    if target is None:
        raise HTTPException(404, "原始音频未找到，请将对应音频放入 data/lecture")
    return FileResponse(target)


@app.get("/api/files/{run_id:path}")
def download_file(run_id: str, name: str):
    path = _run_path(run_id)
    detail = run_detail(run_id)
    if name not in detail["files"] or Path(name).name != name:
        raise HTTPException(404, "导出文件不存在")
    target = (path / name).resolve()
    if target.parent != path:
        raise HTTPException(400, "非法文件路径")
    return FileResponse(target, filename=name)


class ReviewRequest(BaseModel):
    base_variant: str = "original"
    revision: str
    changes: list[dict[str, Any]] = Field(default_factory=list, max_length=2000)
    teacher: str | None = None


@app.post("/api/reviews/{run_id:path}")
def review_run(run_id: str, body: ReviewRequest):
    try:
        return save_review(_run_path(run_id), body.changes, body.base_variant, body.revision, body.teacher)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, FileNotFoundError, TypeError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _register(task_type: str) -> EventSink:
    sink = EventSink(task_type, uuid.uuid4().hex)
    with _LOCK:
        _TASKS[sink.task_id] = sink
    return sink


def _serialized(work):
    def execute(bus):
        with _INFERENCE_LOCK:
            bus.raise_if_cancelled()
            return work(bus)
    return execute


def _upload_stem(name: str | None, task_id: str) -> str:
    """上传文件的落盘名：原文件名 + 任务号前 8 位。

    这个名字同时决定临时文件与 ``outputs/app/<stem>/``（``process_request`` 用音频
    的 stem 作输出目录）。以前用 ``csr_<uuid>``：历史列表既认不出是哪节课，又要靠
    前缀把它当"临时目录"藏起来——结果网页跑出来的结果一条都看不见。
    """
    stem = Path(name or "upload").stem
    stem = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", stem).strip("._-")[:40] or "upload"
    return f"{stem}_{task_id[:8]}"


@app.post("/api/tasks/new")
async def create_new(audio: UploadFile = File(...), model: str | None = Form(None),
                     pipeline_mode: str = Form("fast")) -> dict[str, Any]:
    if pipeline_mode not in ("fast", "precise", "enhanced"):
        raise HTTPException(422, "分析模式只能是 fast、precise 或 enhanced")
    cfg = _model(model)
    if pipeline_mode in ("precise", "enhanced") and cfg.get("enabled"):
        raise HTTPException(422, "精细模式请先完成分析，再在历史结果中单独运行语义复核")
    sink = _register("new_analysis")
    suffix = Path(audio.filename or "upload.wav").suffix or ".wav"
    path = Path(tempfile.gettempdir()) / f"{_upload_stem(audio.filename, sink.task_id)}{suffix}"
    with path.open("wb") as target:
        shutil.copyfileobj(audio.file, target)

    def work(bus: EventSink):
        try:
            value = process_request(path, model=cfg, event_sink=bus, pipeline_mode=pipeline_mode, defer_completion=True)
            out_dir = Path(str(value[-2]))
            # 音频随运行留档：临时文件在任务结束时删除，不留副本的话这次运行
            # 就只剩文本，既不能复跑，列表里也无从定位是哪段录音。
            try:
                shutil.copy2(path, out_dir / f"audio{suffix}")
            except OSError:
                pass
            _RESULTS[bus.task_id] = {"output_dir": str(out_dir), "llm_status": value[-1]}
            bus.state.result_dir = str(out_dir)
            if not bus.is_cancelled():
                bus.emit("task_completed", stage="task", progress=1., message="分析完成，结果已保存", level="success")
            import matplotlib.pyplot as plt
            for figure in value[2:6]:
                plt.close(figure)
            return value
        finally:
            path.unlink(missing_ok=True)

    threading.Thread(target=lambda: list(iter_task_events("new_analysis", _serialized(work), sink=sink)), daemon=True).start()
    return {"task_id": sink.task_id, "task_type": sink.state.task_type, "status": sink.state.status}


@app.post("/api/tasks/historical/{run_id:path}")
def create_historical(run_id: str, model: dict[str, Any]) -> dict[str, Any]:
    sink = _register("historical_optimization")
    _run_path(run_id)
    matched = next((r for r in discover_runs(OUTPUT_ROOT, skip_dirs=()) if r.rel == run_id), None)
    # The optimizer's legacy entry point resolves Gradio labels through a
    # process-local index. The React client has its own run list, so pass the
    # concrete directory and let the entry point use it directly.
    target = str(matched.path) if matched else run_id
    values = [model.get(k) for k in ("enabled", "provider", "base_url", "model", "api_key", "effort", "style", "first_pass", "second_pass", "auto_apply", "correction_strength")]

    def work(bus: EventSink):
        result = optimize_historical_run(target, *values, event_sink=bus)
        _RESULTS[bus.task_id] = {"message": result, "result_dir": run_id}
        return result

    threading.Thread(target=lambda: list(iter_task_events("historical_optimization", _serialized(work), sink=sink)), daemon=True).start()
    return {"task_id": sink.task_id, "task_type": sink.state.task_type, "status": sink.state.status}


@app.get("/api/tasks/{task_id}")
def task(task_id: str) -> dict[str, Any]:
    sink = _TASKS.get(task_id)
    if sink is None: raise HTTPException(404, "任务不存在")
    result = _RESULTS.get(task_id)
    payload = _task_json(sink)
    if result: payload["result"] = result
    return payload


@app.post("/api/tasks/{task_id}/cancel")
def cancel_task(task_id: str) -> dict[str, Any]:
    sink = _TASKS.get(task_id)
    if sink is None:
        raise HTTPException(404, "任务不存在")
    sink.request_cancel()
    return _task_json(sink)


@app.get("/api/tasks/{task_id}/events")
def task_events(task_id: str) -> StreamingResponse:
    sink = _TASKS.get(task_id)
    if sink is None: raise HTTPException(404, "任务不存在")
    def stream():
        sent = 0
        while True:
            events = sink.events()
            for event in events[sent:]:
                sent += 1
                yield f"id: {event.seq}\ndata: {json.dumps(event.to_dict(), ensure_ascii=False)}\n\n"
            if sink.snapshot().status in ("completed", "failed", "cancelled") and sent >= len(events):
                break
            threading.Event().wait(.25)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# 打包后可由 Python 单端口提供网页，无需室友电脑另装 Node。
_DIST = PROJECT_ROOT / "frontend" / "dist"
if (_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    if not (_DIST / "index.html").is_file():
        raise HTTPException(503, "前端尚未构建，请先在 frontend 执行 npm ci 和 npm run build")
    return FileResponse(_DIST / "index.html")

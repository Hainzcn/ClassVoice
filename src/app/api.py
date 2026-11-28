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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .events import EventSink
from .runs import discover_runs, load_run
from .task_runner import iter_task_events
from .webapp import optimize_historical_run, process_request

app = FastAPI(title="Classroom Signal API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
_TASKS: dict[str, EventSink] = {}
_RESULTS: dict[str, Any] = {}
_LOCK = threading.RLock()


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
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/runs")
def runs() -> list[dict[str, Any]]:
    out = []
    # React 工作台把新上传的结果写入 outputs/app；这里必须纳入扫描，
    # 否则任务虽已完成，历史列表永远看不到刚生成的运行。
    for run in discover_runs("outputs", skip_dirs=()):
        # ``app/csr_<uuid>`` 是旧上传接口的临时目录（音频随任务结束即删、名字里也
        # 没有课程号），只可能是历史遗留，继续藏起来；新上传的运行按
        # ``<原文件名>_<任务号>`` 命名并留档音频，正常出现在列表里。
        if run.rel.startswith("app/csr_"):
            continue
        out.append({"id": run.rel, "label": run.label, "lesson": run.lesson,
                    "duration_s": run.duration_s, "n_utterances": run.n_utterances,
                    "n_speakers": run.n_speakers,
                    "has_optimized": (run.path / "transcript_optimized.json").exists(),
                    "path": str(run.path)})
    return out


@app.get("/api/runs/{run_id:path}")
def run_detail(run_id: str, variant: str = "original") -> dict[str, Any]:
    root = Path("outputs").resolve()
    path = (root / run_id).resolve()
    if root not in path.parents and path != root:
        raise HTTPException(400, "非法运行路径")
    try:
        view = load_run(path)
    except (OSError, ValueError) as exc:
        raise HTTPException(404, str(exc)) from exc
    optimized = variant == "optimized" and bool(view.optimized_utterances)
    metrics = view.optimized_metrics if optimized else view.metrics
    utterances = view.optimized_utterances if optimized else view.utterances
    return {"id": run_id, "variant": "optimized" if optimized else "original",
            "summary": metrics.get("summary", {}), "metrics": metrics,
            "meta": view.meta, "utterances": [u.to_dict() for u in utterances],
            "files": view.files}


def _register(task_type: str) -> EventSink:
    sink = EventSink(task_type, uuid.uuid4().hex)
    with _LOCK:
        _TASKS[sink.task_id] = sink
    return sink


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
async def create_new(audio: UploadFile = File(...), model: str | None = None) -> dict[str, Any]:
    sink = _register("new_analysis")
    suffix = Path(audio.filename or "upload.wav").suffix or ".wav"
    path = Path(tempfile.gettempdir()) / f"{_upload_stem(audio.filename, sink.task_id)}{suffix}"
    with path.open("wb") as target:
        shutil.copyfileobj(audio.file, target)
    cfg = _model(model)

    def work(bus: EventSink):
        try:
            value = process_request(path, model=cfg, event_sink=bus)
            out_dir = Path(str(value[-2]))
            # 音频随运行留档：临时文件在任务结束时删除，不留副本的话这次运行
            # 就只剩文本，既不能复跑，列表里也无从定位是哪段录音。
            try:
                shutil.copy2(path, out_dir / f"audio{suffix}")
            except OSError:
                pass
            _RESULTS[bus.task_id] = {"output_dir": str(out_dir), "llm_status": value[-1]}
            return value
        finally:
            path.unlink(missing_ok=True)

    threading.Thread(target=lambda: list(iter_task_events("new_analysis", work, sink=sink)), daemon=True).start()
    return {"task_id": sink.task_id, "task_type": sink.state.task_type, "status": sink.state.status}


@app.post("/api/tasks/historical/{run_id:path}")
def create_historical(run_id: str, model: dict[str, Any]) -> dict[str, Any]:
    sink = _register("historical_optimization")
    matched = next((r for r in discover_runs("outputs", skip_dirs=()) if r.rel == run_id), None)
    # The optimizer's legacy entry point resolves Gradio labels through a
    # process-local index. The React client has its own run list, so pass the
    # concrete directory and let the entry point use it directly.
    target = str(matched.path) if matched else run_id
    values = [model.get(k) for k in ("enabled", "provider", "base_url", "model", "api_key", "effort", "style", "first_pass", "second_pass", "auto_apply", "correction_strength")]

    def work(bus: EventSink):
        result = optimize_historical_run(target, *values, event_sink=bus)
        _RESULTS[bus.task_id] = {"message": result, "result_dir": run_id}
        return result

    threading.Thread(target=lambda: list(iter_task_events("historical_optimization", work, sink=sink)), daemon=True).start()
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

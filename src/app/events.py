"""任务状态与领域事件协议。

领域层只发这些事件，不依赖 Gradio。前端、命令行和后续 WebSocket
适配器都可以消费同一份事件流。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal
import threading
import uuid

EventLevel = Literal["info", "success", "warning", "error"]
TaskStatus = Literal[
    "queued", "validating", "preparing", "acoustic_processing", "llm_processing",
    "exporting", "completed", "failed", "cancelled",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class TaskState:
    task_id: str
    task_type: str
    status: TaskStatus = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "等待开始"
    started_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    finished_at: str | None = None
    error: str | None = None
    result_dir: str | None = None
    variant: str | None = None


@dataclass
class TaskEvent:
    task_id: str
    seq: int
    timestamp: str
    kind: str
    stage: str
    progress: float | None
    level: EventLevel
    message: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "seq": self.seq, "timestamp": self.timestamp,
            "kind": self.kind, "stage": self.stage, "progress": self.progress,
            "level": self.level, "message": self.message, "payload": self.payload,
        }


_STATUS_BY_STAGE = {
    "config": "validating", "input": "preparing", "preprocess": "acoustic_processing",
    "diarization": "acoustic_processing", "asr": "acoustic_processing",
    "llm": "llm_processing", "export": "exporting", "task": "queued",
}


class EventSink:
    """线程安全的内存事件总线；单机任务足够，未来可替换为 Redis。"""

    def __init__(self, task_type: str, task_id: str | None = None):
        self.state = TaskState(task_id or uuid.uuid4().hex, task_type)
        self._events: list[TaskEvent] = []
        self._lock = threading.RLock()
        self._listeners: list[Callable[[TaskEvent], None]] = []
        self._cancel = threading.Event()

    @property
    def task_id(self) -> str:
        return self.state.task_id

    def subscribe(self, listener: Callable[[TaskEvent], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def emit(self, kind: str, *, stage: str = "task", progress: float | None = None,
             level: EventLevel = "info", message: str = "", payload: dict[str, Any] | None = None) -> TaskEvent:
        with self._lock:
            if progress is not None:
                progress = max(0.0, min(1.0, float(progress)))
            event = TaskEvent(self.task_id, len(self._events) + 1, utc_now(), kind, stage,
                              progress, level, message, payload or {})
            self._events.append(event)
            self.state.updated_at = event.timestamp
            if progress is not None:
                self.state.progress = progress
            self.state.stage = stage
            self.state.message = message
            if kind == "task_created": self.state.status = "queued"
            elif kind == "task_cancelled":
                self.state.status, self.state.finished_at = "cancelled", event.timestamp
            elif self.state.status == "cancelled":
                # 取消已经对外生效；后台线程稍后返回时不能把状态改回处理中。
                pass
            elif kind == "task_failed":
                self.state.status, self.state.error = "failed", message
                self.state.finished_at = event.timestamp
            elif kind == "task_completed":
                self.state.status, self.state.finished_at = "completed", event.timestamp
                self.state.progress = 1.0
            elif stage in _STATUS_BY_STAGE:
                self.state.status = _STATUS_BY_STAGE[stage]  # type: ignore[assignment]
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                pass
        return event

    def request_cancel(self) -> bool:
        """请求停止任务，并立即向订阅者广播终态。"""
        with self._lock:
            if self.state.status in ("completed", "failed", "cancelled"):
                return False
            self._cancel.set()
        self.emit("task_cancelled", stage="task", level="warning", message="已请求停止，正在终止当前 LLM 调用",
                  payload={"requested": True})
        return True

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise TaskCancelled("任务已由用户停止")

    def snapshot(self) -> TaskState:
        with self._lock:
            return TaskState(**self.state.__dict__)

    def events(self) -> list[TaskEvent]:
        with self._lock:
            return list(self._events)


def emit_progress(sink: EventSink | Callable | None, value: float, message: str,
                  *, stage: str = "task", kind: str = "progress") -> None:
    if sink is None:
        return
    if isinstance(sink, EventSink):
        sink.emit(kind, stage=stage, progress=value, message=message)
    else:
        sink(value, desc=message)


class TaskCancelled(RuntimeError):
    """领域任务收到用户停止请求。"""

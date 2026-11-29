"""把阻塞任务转换为可消费的事件流。"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from .events import EventSink, TaskCancelled, TaskEvent


@dataclass
class TaskResult:
    value: Any = None
    error: BaseException | None = None


def iter_task_events(task_type: str, fn: Callable[[EventSink], Any], *, sink: EventSink | None = None
                     ) -> Iterator[tuple[TaskEvent, Any | None]]:
    """在后台执行阻塞函数，逐条转发事件，最后返回结果事件。"""
    bus = sink or EventSink(task_type)
    q: queue.Queue[TaskEvent | None] = queue.Queue()
    bus.subscribe(q.put)
    result = TaskResult()

    def worker() -> None:
        try:
            result.value = fn(bus)
        except TaskCancelled as exc:
            result.error = exc
            if bus.snapshot().status != "cancelled":
                bus.emit("task_cancelled", stage="task", level="warning", message=str(exc), payload={})
        except BaseException as exc:  # 交给调用方呈现
            result.error = exc
            bus.emit("task_failed", stage="task", level="error", message=str(exc),
                     payload={"error_type": type(exc).__name__})
        finally:
            q.put(None)

    thread = threading.Thread(target=worker, name=f"task-{bus.task_id[:8]}", daemon=True)
    thread.start()
    while True:
        event = q.get()
        if event is None:
            break
        yield event, None
    if result.error is not None and bus.snapshot().status == "cancelled":
        return
    if result.error is not None and bus.snapshot().status != "failed":
        yield bus.emit("task_failed", stage="task", level="error", message=str(result.error),
                       payload={"error_type": type(result.error).__name__}), None
    elif bus.snapshot().status == "cancelled":
        return
    elif result.error is None and bus.snapshot().status != "completed":
        yield bus.emit("task_completed", stage="task", level="success", progress=1.0,
                       message="任务完成", payload={}), result.value
    elif result.error is None:
        # 领域任务已经发出 task_completed；仍需把结果交给 generator。
        yield bus.events()[-1], result.value

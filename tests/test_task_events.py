import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app.events import EventSink
from src.app.task_runner import iter_task_events


def test_event_sink_updates_snapshot_and_keeps_sequence():
    sink = EventSink("new_analysis", task_id="task-test")
    sink.emit("task_created", stage="task", message="created")
    sink.emit("semantic_pass1_call_completed", stage="llm", progress=.4,
              message="call", payload={"pass": 1, "call_index": 1})
    sink.emit("task_completed", stage="task", progress=1, message="done", level="success")
    assert [e.seq for e in sink.events()] == [1, 2, 3]
    assert sink.snapshot().status == "completed"
    assert sink.snapshot().progress == 1


def test_blocking_task_is_streamed_and_result_is_returned():
    def work(sink):
        sink.emit("task_created", stage="task", message="created")
        sink.emit("task_completed", stage="task", progress=1, message="done", level="success")
        return 42

    updates = list(iter_task_events("new_analysis", work))
    assert updates[-1][1] == 42
    assert updates[-1][0].kind == "task_completed"

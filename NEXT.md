当前主要问题是：`process_request()` 和 `optimize_historical_run()` 都是同步阻塞函数，Gradio 只能在函数返回后一次性拿到结果；`gr.Progress` 只能显示一个通用进度条，无法持续更新独立的信息面板。

目标是让新分析和历史分析都经过同一条任务执行链：

```text
创建任务
  ↓
读取/校验配置
  ↓
准备输入
  ↓
声学分析
  ↓
LLM 第一轮
  ↓
本地筛选
  ↓
LLM 第二轮
  ↓
约束校验与应用
  ↓
生成原始版/优化版产物
  ↓
任务完成
```

建议新增一个独立的任务状态模块，例如：

```text
src/app/task_state.py
src/app/events.py
src/app/task_runner.py
```

不要继续把状态变量散落在 `webapp.py`、`pipeline.py` 和 `semantic/agent.py` 中。

任务状态可以定义成：

```python
@dataclass
class TaskState:
    task_id: str
    task_type: Literal["new_analysis", "historical_optimization"]
    status: Literal[
        "queued",
        "validating",
        "preparing",
        "acoustic_processing",
        "llm_processing",
        "exporting",
        "completed",
        "failed",
        "cancelled",
    ]
    stage: str
    progress: float
    message: str
    started_at: str
    updated_at: str
    finished_at: str | None
    error: str | None
    result_dir: str | None
    variant: str | None
```

状态和事件要分开：

- `TaskState` 表示当前快照；
- `TaskEvent` 表示发生过的具体事情；
- 页面首次加载时读取当前快照；
- 后续更新通过事件逐条刷新；
- 任务结束后仍然保留完整事件记录，方便排查。

事件结构建议统一为：

```python
@dataclass
class TaskEvent:
    task_id: str
    seq: int
    timestamp: str
    kind: str
    stage: str
    progress: float | None
    level: Literal["info", "success", "warning", "error"]
    message: str
    payload: dict[str, Any]
```

推荐的事件类型如下：

```text
task_created
config_validating
config_validated
input_loaded
preprocess_started
preprocess_completed
diarization_started
diarization_completed
asr_started
asr_completed
semantic_started
semantic_pass1_started
semantic_pass1_call_started
semantic_pass1_call_completed
semantic_selection_completed
semantic_pass2_started
semantic_pass2_call_started
semantic_pass2_call_completed
semantic_completed
export_started
export_variant_completed
task_completed
task_failed
```

LLM 事件必须单独建模，不能只复用普通进度：

```json
{
  "kind": "semantic_pass1_call_completed",
  "stage": "llm",
  "progress": 0.32,
  "message": "第一轮全局审查完成第 2/4 次调用",
  "payload": {
    "pass": 1,
    "call_index": 2,
    "total_calls": 4,
    "input_segments": 60,
    "issues_found": 7,
    "provider": "openai_compatible",
    "model": "gpt-4o-mini",
    "response_format": "json_object",
    "duration_s": 4.8
  }
}
```

不要在事件里记录 API Key，也不要默认记录完整 prompt 和完整模型响应。建议只记录：

```text
provider
model
pass
call_index
input_segment_count
input_char_count
response_char_count
duration
issue_count
correction_count
response_valid
```

如果启用了 prompt dump，再把文件路径写入 payload：

```json
{
  "prompt_dump": {
    "system": "prompts/pass1_001.system.txt",
    "user": "prompts/pass1_001.user.txt",
    "request": "prompts/request_pass1_001.json"
  }
}
```

这样页面可以显示“报文已保存”，但不会把大段提示词直接塞进页面。

流水线建议改成事件接收器，而不是让流水线直接依赖 Gradio：

```python
def run_pipeline(
    ...,
    event_sink: Callable[[TaskEvent], None] | None = None,
) -> PipelineResult:
```

LLM 层同样接收事件发送器：

```python
def run_semantic_correction(
    ...,
    event_sink: Callable[[TaskEvent], None] | None = None,
) -> SemanticOutcome:
```

内部统一调用：

```python
emit(
    kind="semantic_pass1_call_completed",
    stage="llm",
    progress=0.32,
    message="第一轮全局审查完成第 2/4 次调用",
    payload={...},
)
```

`run_semantic_correction()` 不应该知道 Gradio、WebSocket 或前端组件。它只负责发领域事件。这样以后改成 FastAPI、React 或命令行，都能复用同一套事件。

建议用一个简单的内存事件总线开始：

```python
class EventSink:
    def emit(self, event: TaskEvent) -> None: ...
    def snapshot(self) -> TaskState: ...
    def events(self) -> list[TaskEvent]: ...
```

当前是单机单用户，可以先用：

```python
_task_registry: dict[str, TaskContext]
```

但每次任务必须有唯一 `task_id`，不能再依赖模块级的单个当前任务变量。后续如果需要并发，再把它替换成线程安全队列或 Redis，不影响上层事件结构。

新分析的执行流程建议改成：

```python
def run_new_analysis_task(..., sink: EventSink):
    emit("task_created")
    emit("config_validating")
    validate_config()
    emit("config_validated")

    result = run_pipeline(
        ...,
        event_sink=sink.emit,
    )

    emit("task_completed", payload={
        "output_dir": result.out_dir,
        "original_available": True,
        "optimized_available": bool(result.optimized_utterances),
    })
```

历史分析也必须走同样的任务包装器：

```python
def run_historical_optimization_task(..., sink: EventSink):
    emit("task_created")
    emit("input_loaded", payload={"source": "transcript.json"})
    emit("semantic_started")

    result = run_semantic_correction(
        ...,
        event_sink=sink.emit,
    )

    emit("export_variant_completed", payload={
        "variant": "optimized",
        "files": [...]
    })
    emit("task_completed")
```

这样两种任务在前端只需要根据 `task_type` 显示不同的输入信息，LLM 状态面板完全共用。

前端组件建议拆成四个部分：

```text
TaskProgressPanel
TaskEventLog
LLMCallPanel
ResultVariantSelector
```

`TaskProgressPanel` 显示：

```text
整体进度 68%
当前阶段：LLM 第二轮局部校正
当前任务：历史结果优化
已运行：00:18
```

`TaskEventLog` 显示时间线：

```text
✓ 已读取历史 transcript.json
✓ 第一轮全局审查完成，4 次调用
✓ 筛选出 9 个局部区域
⟳ 第二轮局部校正，第 1/1 次调用
```

`LLMCallPanel` 显示模型专属信息：

```text
Provider: openai_compatible
模型: gpt-4o-mini
第一轮调用: 4
第二轮调用: 1
发现问题: 17
应用修正: 5
回退: 2
待人工复核: 1
报文: request_pass1_001.json
```

`ResultVariantSelector` 显示：

```text
原始转写
LLM 优化版
```

如果任务还在运行，版本选择器应禁用；任务完成后根据 `optimized_available` 自动启用。

Gradio 的实现建议优先使用生成器，而不是强行依赖普通同步返回：

```python
def process_new_analysis(...):
    task = create_task(...)
    for event in run_task_as_events(task):
        yield render_task_update(event)
```

但不要让领域流水线直接 `yield` Gradio 组件。建议中间层返回：

```python
TaskUpdate(
    summary_markdown=...,
    llm_status_markdown=...,
    event_rows=...,
    progress=...,
    final_outputs=...,
)
```

Gradio 只负责把 `TaskUpdate` 映射到组件。

如果 Gradio 版本对多输出 generator 支持不稳定，可以分两步：

1. 先让主回调以 generator 形式逐步更新；
2. 事件日志使用 `gr.Markdown` 或 `gr.Dataframe`；
3. 任务结束时再写入最终图表、表格和文件；
4. 后续需要更强实时能力时，再把同一事件总线接到 WebSocket。

不要继续使用一个单独的 `processing` 动画来代表所有状态。它可以保留，但应该降级为辅助提示：

```text
[processing 动画]
当前阶段：LLM 第一轮全局审查
第 2/4 次调用
```

错误处理也应该转为事件：

```json
{
  "kind": "task_failed",
  "level": "error",
  "message": "第二轮 LLM 返回 JSON 不符合 schema",
  "payload": {
    "stage": "llm_pass2",
    "fallback": "original",
    "degrade_reason": "SchemaError"
  }
}
```

页面应明确显示：

```text
任务失败，已保留原始转写。
优化版未生成。
```

不能只显示一个通用的“处理失败”。

重构顺序建议如下：

1. 新增 `TaskEvent`、`TaskState`、`EventSink`；
2. 给 `run_semantic_correction()` 增加事件发送；
3. 给 `run_pipeline()` 增加事件转发；
4. 把新分析和历史优化分别包装成任务 runner；
5. 把 `webapp.py` 中模型配置抽成统一组件；
6. 新增统一 `TaskProgressPanel`；
7. 新增统一 `LLMCallPanel`；
8. 将新分析回调改为 generator；
9. 将历史优化回调改为 generator；
10. 最后拆分 `webapp.py` 文件。

验收标准建议明确写成：

- 点击新分析后，页面在 1 秒内显示“准备输入”；
- 进入 LLM 后，能看到第一轮和第二轮的独立阶段；
- 每次模型调用都显示当前轮次和调用序号；
- 页面能显示 provider、模型、调用次数和耗时；
- 历史优化和新分析显示相同格式的 LLM 信息；
- 任务失败时显示具体阶段和降级结果；
- 默认原始转写始终可用；
- 优化版只在真正完成后启用；
- 关闭 LLM 时页面明确显示“未调用模型”；
- API Key 永远不进入事件、日志、页面文本和导出文件；
- 现有命令行流水线不依赖 Gradio；
- 语义校正单元测试、历史结果测试和前端回调测试都能独立运行。

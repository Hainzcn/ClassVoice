"""两轮 LLM 辅助语义校正层。

这一层**不改声学链路**：VAD / 声纹 / 聚类 / ASR / 时间戳全部沿用已有实现，
它只做一件事——在声学结果之上，用整篇转写的语义上下文去复核「说话人标签是否
与内容自洽」「一句话是否横跨两个角色」「是否把旁白/朗读误判成课堂对话」。

两轮的职责严格分离：

    第一轮（全局审查）  给全篇上下文，只输出问题区间与建议，不重写正文；
    本地筛选            合并相邻问题、按声纹置信度与优先级挑出第二轮输入；
    第二轮（局部校正）  只给嫌疑区间 + 有限上下文，只能 keep/relabel/split/clean/uncertain；
    本地约束            时间戳/候选说话人/词序/文本包含关系全量校验，失败即回退。

对外入口见 :func:`src.semantic.agent.run_semantic_correction`。

设计边界（与项目既有判断保持一致）：

1. **降级优先**：任何异常（provider 不可用、JSON 不合法、校验失败）都回到
   原始声学结果，并写进 `review_log.json`，绝不中断主链路。
2. **mock 不等于实验**：mock provider 的输出只用来验证代码路径，
   `metrics.semantic.simulated=true`，不得写入报告。
3. **不新增说话人**：relabel 的候选集合只能来自声学已有说话人与角色别名
   （teacher/student/other），角色别名也必须解析回已有说话人。
"""

from .agent import SemanticOutcome, SemanticAgent, run_semantic_correction
from .providers import MockProvider, OpenAICompatProvider, ProviderError, get_provider
from .types import (
    ACTIONS,
    ISSUE_TYPES,
    PRIORITIES,
    Correction,
    Issue,
    SegmentView,
)

__all__ = [
    "SemanticOutcome",
    "SemanticAgent",
    "run_semantic_correction",
    "MockProvider",
    "OpenAICompatProvider",
    "ProviderError",
    "get_provider",
    "ACTIONS",
    "ISSUE_TYPES",
    "PRIORITIES",
    "Correction",
    "Issue",
    "SegmentView",
]

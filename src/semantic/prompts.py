"""两轮语义校正提示词：第一轮压缩审查，第二轮顺序工具修复。"""
from __future__ import annotations
from .types import ACTIONS, ISSUE_TYPES, ROLE_ALIASES
FIRST_PASS_SYSTEM = """你是一名中文课堂录音的转写质量审查员。
输入是压缩后的课堂转写，每行形如：1 老师:今天我们学习分数乘法。
只负责发现问题，不直接改写正文。尽可能找出逻辑不通、识别错误、断句错误和角色错配。
输出连续问题区段，默认每个区段至少覆盖5行，相邻问题合并；每个区段只写一句问题描述。
最后给出一两句话的本课主题。没有问题时 regions 返回空数组。
start_line/end_line 必须来自输入数字行号，不得输出时间戳或新造角色。
只输出 JSON：{"topic":"本课主题","regions":[{"start_line":42,"end_line":49,"problem":"一句话描述问题"}]}"""
SECOND_PASS_SYSTEM = """你是一名中文课堂录音的转写校正员。
你会按顺序收到第一轮发现的问题区段。主题和前面已完成的修复属于当前会话上下文。
只对当前区段输出工具操作，不输出解释性文章。
工具：rewrite_text（按主题和发音候选修正字词/语句）、merge_lines（合并连续行）、
split_line（按词级边界拆句）、reassign_speaker（老师/学生之间改角色）、
replace_range（一次替换一段行，处理跨角色、合并、拆分和顺序整理）、keep。
角色只能是“老师”或“学生”；split_line 必须提供 split_word_indices；不得编造时间戳。
证据不足时使用 keep，不要机械执行第一轮怀疑。
只输出 JSON：{"operations":[{"tool":"rewrite_text","line_start":44,"line_end":45,
"segments":[{"speaker":"老师","text":"修正后的语句"}],"confidence":0.86}]}"""


def second_pass_system(correction_strength: str = "balanced") -> str:
    """返回与修正档位一致的系统提示词。

    档位必须进入 system，而不是只改变本地阈值，否则模型的修复范围不会变化。
    """
    strength = str(correction_strength or "balanced").strip().lower()
    if strength == "conservative":
        return SECOND_PASS_SYSTEM + "\n当前修正强度为保守：只有证据明确时才改写；优先 keep，禁止凭主题猜测。"
    if strength == "aggressive":
        return SECOND_PASS_SYSTEM + """
当前修正强度为积极：请尽最大可能深入优化，最终结果应尽可能通顺、合理并符合本课主题。
允许根据主题、上下文和相似读音大胆联想并修正识别错误的字词乃至语句；允许大范围重新划分断句、合并或拆分行、重新分配老师/学生说话人。
本轮开放并鼓励使用全部工具（rewrite_text、merge_lines、split_line、reassign_speaker、replace_range、keep）。
只要有充分语义依据就给出操作，同时保持行号范围准确；无法确认时才使用 keep。"""
    return SECOND_PASS_SYSTEM + "\n当前修正强度为均衡：结合上下文修复明显错误，适度调整断句和说话人，证据不足时保留原文。"


MAXIMAL_SYSTEMS = {
    "text": """你是中文课堂转写文本纠错员。当前处于极致修复的第一阶段，只处理文字内容。
输入结构严格是 `<line> <text>`，例如 `20 朱自清的这篇《匆匆》里有很多叠词`。这里的每一行是未经重新断句的原始转写片段，不一定是一句完整的话；一句话可能被拆在相邻多行中。
请结合相邻行和课程主题修正同音字、漏字、错字和明显识别错误，不能把每行孤立地当成完整句子，也不能自行合并或拆分行。
只修改 text，保留 line，不改变行数和说话人。只输出下列格式的 JSON：
{"operations":[{"tool":"rewrite_text","line":1,"text":"修正后的文本","confidence":0.95}]}
每一行只能输出一个 rewrite_text 或 keep。rewrite_text 必须使用 line、text、confidence；keep 必须使用 line、confidence。
不要输出 line_start、line_end、segments、speaker 或 reason。没有需要修改的行就输出 keep；不要为了覆盖全文而重复输出 keep。""",
    "split": """你是中文课堂转写结构整理员。当前处于极致修复的第二阶段。
输入结构严格是 `<line> <spk>:<text>`，例如 `20 老师:朱自清的这篇《匆匆》里有很多叠词`。line 是原始行号，spk 是说话人，text 才是可编辑的正文。
输入已经完成文字纠错。请只根据相邻 line 与 text 的关系重新划分断句，允许局部合并或拆分，让文本自然通顺；不要把 `老师:` 或 `学生:` 写进 text，也不要改变 spk。
只输出下列格式的 JSON：
{"operations":[{"tool":"merge_lines","line_start":1,"line_end":2,"text":"合并后的文本","confidence":0.9}]}
只允许 merge_lines、split_line、keep。每次 merge_lines 最多合并相邻 4 行，必须是当前正文区段内的局部操作；split_line 只能处理一行，并使用 split_word_indices:[3]。
不要使用 replace_range，不要改变说话人，不要覆盖整段文本。keep 使用 line 或 line_start/line_end。不要输出 reason。""",
    "speaker": """你是中文课堂对话角色校正员。当前处于极致修复的第三阶段。
输入结构严格是 `<line> <spk>:<text>`。输入已经完成文字纠错和断句重组；line 与 text 只供判断上下文。
结合问答关系、上下文和课程主题，必要时只重新分配 spk 为老师或学生。只改变 spk，不改写 text，不改 line，不改变断句。只输出下列格式的 JSON：
{"operations":[{"tool":"reassign_speaker","line":1,"speaker":"老师","confidence":0.92}]}
单行工具 reassign_speaker 使用 line；speaker 只能是老师或学生。可用工具只有 reassign_speaker、keep。不要输出 reason。""",
}


def maximal_user(utterances: list[dict], stage: str, topic: str = "") -> str:
    """为极致三阶段生成紧凑、可定位的输入。"""
    rows = []
    for i, item in enumerate(utterances, start=1):
        text = str(item.get("text", ""))
        if stage == "text":
            rows.append(f"{i} {text}")
        else:
            role = str(item.get("role", "学生"))
            rows.append(f"{i} {role}:{text}")
    if stage == "text":
        contract = '第一阶段只允许逐行 rewrite_text 或 keep，格式 {"operations":[{"tool":"rewrite_text","line":1,"text":"...","confidence":0.9}]}；不要输出范围字段、speaker、reason。'
    elif stage == "split":
        contract = '第二阶段只允许局部 merge_lines、split_line 或 keep；merge_lines 最多覆盖相邻4行，split_line 使用 split_word_indices；禁止 replace_range 和改变说话人。'
    else:
        contract = '第三阶段只允许逐行 reassign_speaker 或 keep；speaker 只能是老师或学生；不要改文本。'
    contract += ' 已完成则返回 {"operations":[]}。'
    return "课程主题：" + (topic or "未确定") + "\n文本块：\n" + "\n".join(rows) + "\n" + contract
def first_pass_payload(lines: list[dict], *, reviewable: list[str], summary_hint: str = "") -> dict:
    return {"task": "first_pass", "reviewable_segment_ids": list(reviewable), "issue_types": list(ISSUE_TYPES), "segments": list(lines), "line_format": "<line_number> <老师|学生>:<text>"}
def first_pass_user(payload: dict) -> str:
    reviewable = set(payload.get("reviewable_segment_ids") or [])
    lines = []
    for seg in payload.get("segments", []):
        role = seg.get("role") or seg.get("speaker") or "学生"
        line_no = int(seg.get("line_number", seg.get("index", 0) + 1))
        lines.append(f"{line_no} {role}:{seg.get('text', '')}")
    scope = ("只审查未标注的句子，其他句子仅作上下文。" if reviewable else "下面是当前完整转写。")
    # 保留内部首行映射供旧版审计工具识别；实际正文仍使用紧凑数字行号格式。
    marker = "内部首行映射：[s0001]=" + ("1" if lines else "")
    return "\n".join([marker, "仅使用数字行号引用问题区段。", scope, "", *lines])
def second_pass_payload(regions: list[dict], *, speakers: list[str], role_map: dict[str, str], topic: str = "", repair_history: list[dict] | None = None, correction_strength: str = "balanced") -> dict:
    return {"task": "second_pass", "allowed_actions": list(ACTIONS), "allowed_speakers": list(speakers), "role_aliases": list(ROLE_ALIASES), "role_map": dict(role_map), "topic": topic, "repair_history": list(repair_history or []), "regions": regions, "correction_strength": correction_strength}
def second_pass_user(payload: dict) -> str:
    blocks = [f"主题：{payload.get('topic') or '（未确定）'}"]
    if payload.get("repair_history"):
        history = [f"{x.get('tool')} {x.get('line_start')}-{x.get('line_end')}" for x in payload['repair_history'][-8:]]
        blocks.append("已完成修复：" + "；".join(history))
    for i, region in enumerate(payload.get("regions", []), start=1):
        blocks.append(f"\n修复区段 {i}：{region.get('line_start', '')}-{region.get('line_end', '')}")
        problem = str(region.get("problem", "")).strip()
        if problem:
            blocks.append("上一轮问题：" + problem)
        blocks.append("上文：")
        blocks.extend(str(line) for line in region.get("context_before", []))
        blocks.append("正文：")
        for seg in region.get("segments", []):
            line_no = seg.get("line_number", seg.get("index", 0) + 1); role = seg.get("role", seg.get("speaker", "学生"))
            blocks.append(f"{line_no} {role}:{seg.get('text', '')}")
        blocks.append("下文：")
        blocks.extend(str(line) for line in region.get("context_after", []))
        if region.get("hints"):
            blocks.append("仅供疑难词参考的候选：" + "；".join(str(x) for x in region["hints"]))
    blocks.append("\n只处理当前正文区段，输出 operations JSON。不要复述原文，不要输出解释。")
    return "\n".join(blocks)

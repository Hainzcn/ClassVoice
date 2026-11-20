"""两轮校正的提示词构造。

提示词与代码一起版本化，原因是它们直接决定模型输出的边界条件：

- 第一轮明确"只报问题、不改写"，并要求允许"无需修改"；
- 第二轮把动作集合、候选说话人、词级边界写进提示词，同时强调
  "若审查标记不成立就输出 keep"，防止模型机械执行第一轮的建议。

payload 与 user 文本同时生成：真实 provider 只看 user 文本，mock provider
直接消费结构化 payload——两条路径共享同一份输入契约，测试才有意义。
"""

from __future__ import annotations

from .types import ACTIONS, ISSUE_TYPES, ROLE_ALIASES

FIRST_PASS_SYSTEM = """你是一名中文课堂录音的转写质量审查员。
你会看到一段课堂录音的整篇自动转写，每行形如：
[段号] 起止秒 说话人(conf=识别置信度,spk=声纹归属置信度) 问: 文本

你的任务只是**发现问题**，不重写正文。

需要重点关注：
1. speaker_conflict：说话人标签与语义冲突（例如教师讲授内容被判给学生）；
2. cross_role_sentence：一句话横跨两个角色（师问与生答粘成一句）；
3. qa_mismatch：教师提问与学生回答错配（回答归到了提问者名下）；
4. narration_or_reading：朗读/旁白被误判为课堂对话；
5. low_confidence：识别或声纹置信度低且语义可疑的片段；
6. segmentation：明显断句错误（句子被切断或两句粘连）。

硬性约束：
- 只输出确实可疑的区间；**允许判定"无需修改"而返回空数组**，不要为了凑数
  把每条低置信片段都报上来；
- issue_types 只能取上面六个取值；
- 不得给出时间戳、不得改写文本、不得新造说话人；
- candidate_speakers 只能从本段出现过的说话人中选择，
  也允许用 teacher / student / other 表示角色；
- priority 取 high / medium / low：high 表示"不改就会错得很明显"；
- suggested_action 取 keep / relabel / split / clean / uncertain / none。

只输出 JSON，形如：
{"segments":[{"segment_id":"s0007","issue_types":["speaker_conflict"],
  "priority":"high","suggested_action":"relabel",
  "candidate_speakers":["spk1"],"evidence":"本句在讲解解题步骤，却标为 spk2"}],
 "summary":"可选的一句话说明"}
"""

SECOND_PASS_SYSTEM = """你是一名中文课堂录音的转写校正员。
你只会看到第一轮被标记为可疑的几个区间及其有限上下文。请逐段决定动作。

允许的动作只有五个：
- keep      审查标记不成立，保留原始声学结果（**证据不足或标记有误时必须选它**）；
- relabel   改说话人，只能从 allowed_speakers 里选；
- split     在词级时间戳边界处把一句拆成两句，split_word_index 是
            "前一句最后一个词的序号 + 1"（0 < index < 词数）；
- clean     只删除明显语气词（嗯/啊/呃/额/那个……）、修正标点、轻度整理，
            **不得增加原文没有的事实**，cleaned 必须是原始文本的子序列；
- uncertain 证据不足，保留原始结果并标记待人工复核。

硬性约束：
1. original 必须原样抄回该段的原始文本；
2. relabel 的目标必须属于 allowed_speakers，否则整条动作作废；
3. split 的切点必须落在给定 words 的边界上，不得自行编造时间戳；
4. clean 只能删字与改标点，cleaned 去掉标点后必须是 original 的去标点子序列；
5. 不要输出时间戳、不要合并句子、不要新造说话人；
6. 若第一轮的怀疑在你看来不成立，输出 keep 并说明理由——机械执行修改是本任务
   最严重的错误。

只输出 JSON：
{"segments":[{"segment_id":"s0007","action":"keep","confidence":0.8,
  "reason":"上下文显示教师连续讲授，标签无误"}]}
"""


def first_pass_payload(lines: list[dict], *, reviewable: list[str], summary_hint: str = "") -> dict:
    """第一轮的结构化输入（mock 与真实 provider 共用）。"""
    return {
        "task": "first_pass",
        "reviewable_segment_ids": list(reviewable),
        "issue_types": list(ISSUE_TYPES),
        "segments": list(lines),
    }


def first_pass_user(payload: dict) -> str:
    lines = []
    reviewable = set(payload.get("reviewable_segment_ids") or [])
    for seg in payload.get("segments", []):
        flag = " 问" if seg.get("is_question") else ""
        mark = "" if (not reviewable or seg["segment_id"] in reviewable) else " (仅上下文)"
        lines.append(
            f"[{seg['segment_id']}] {seg['start']:.1f}-{seg['end']:.1f}s "
            f"{seg['speaker']}(conf={seg['confidence']:.2f},spk={seg['speaker_confidence']:.2f})"
            f"{flag}{mark}: {seg['text']}"
        )
    scope = (
        "下面只对**未标注 (仅上下文)** 的句子负责，标注为上下文的句子仅作参考。"
        if reviewable else "下面是完整的转写。"
    )
    return "\n".join([scope, "", *lines])


def second_pass_payload(
    regions: list[dict],
    *,
    speakers: list[str],
    role_map: dict[str, str],
) -> dict:
    """第二轮的结构化输入：嫌疑区间 + 有限上下文。"""
    return {
        "task": "second_pass",
        "allowed_actions": list(ACTIONS),
        "allowed_speakers": list(speakers),
        "role_aliases": list(ROLE_ALIASES),
        "role_map": dict(role_map),
        "regions": regions,
    }


def second_pass_user(payload: dict) -> str:
    blocks: list[str] = []
    for i, region in enumerate(payload.get("regions", []), start=1):
        blocks.append(f"### 区间 {i}（主段 {region['primary']}）")
        for line in region.get("context_before", []):
            blocks.append(f"(上文) {line}")
        for seg in region.get("segments", []):
            blocks.append(f"[{seg['segment_id']}] {seg['start']:.2f}-{seg['end']:.2f}s "
                          f"{seg['speaker']}: {seg['text']}")
            if seg.get("words"):
                idx = " ".join(f"{k}:{w['text']}" for k, w in enumerate(seg["words"]))
                blocks.append(f"  words {idx}")
        for line in region.get("context_after", []):
            blocks.append(f"(下文) {line}")
        blocks.append("")
    head = (
        f"allowed_speakers = {payload['allowed_speakers']}\n"
        f"role_map = {payload['role_map']}\n"
        "请为每个主段输出一条动作；上下文段落不要输出。"
    )
    return "\n".join([head, "", *blocks])

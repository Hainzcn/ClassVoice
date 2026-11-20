"""本地约束校验：LLM 说什么都行，能不能落到转写上由这里决定。

原则是"宽进严出"——模型可以提出任何动作，但只要触碰以下任何一条，整条动作作废、
回退到声学结果并留痕：

1. **时间戳**：不得自带时间；split 的结果必须由已有词级时间戳直接推出，
   且两段的起止都在原句跨度内、单调不减；
2. **候选说话人**：relabel 只能落到"声学已有说话人 ∪ 本轮给出的候选"；
   teacher/student/other 这类角色别名必须能解析回已有说话人，
   否则视为"新造说话人"，直接作废（不得修改候选说话人集合）；
3. **词序**：split 的下标必须是真实的词边界（0 < k < 词数），
   两段都不能短于配置下限，避免切出"嗯/对"这类碎片；
4. **文本内容**：clean 的 cleaned 去掉标点后必须是 original 的去标点子序列
   （只许删、不许增），删除比例受 ``max_clean_delete_ratio`` 限制；
   original 必须与声学文本一致（允许忽略首尾空白）；
5. **切分长度**：split 两段都要满足最短时长与最短字数。

校验函数返回 :class:`CheckResult`，不抛异常——回退是正常路径，不是错误路径。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..metrics.teaching import count_chars
from .types import ACTIONS, ROLE_ALIASES, Correction, SegmentView

PUNCT_RE = re.compile(r"[\s，。？！、；：“”‘’（）《》…—,.?!;:\"'()<>\[\]{}]")


def strip_punct(text: str) -> str:
    return PUNCT_RE.sub("", text or "")


def is_subsequence(small: str, big: str) -> bool:
    """small 是否为 big 的子序列（只允许删除，不允许插入/替换/换序）。"""
    it = iter(big)
    return all(ch in it for ch in small)


@dataclass
class CheckResult:
    ok: bool
    error: str = ""
    noop: bool = False                 # 动作合法但不会改变任何东西
    speaker: str | None = None         # relabel 解析后的真实说话人
    split_word_index: int | None = None
    cleaned: str = ""

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "error": self.error,
            "noop": self.noop,
            "speaker": self.speaker,
            "split_word_index": self.split_word_index,
        }


def resolve_speaker(
    name: str | None,
    *,
    allowed_speakers: list[str],
    role_map: dict[str, str],
) -> tuple[str | None, str]:
    """把候选名解析成真实说话人；返回 (speaker, 错误信息)。"""
    if not name:
        return None, "relabel 缺少目标说话人"
    allowed = [s for s in allowed_speakers if s]
    if name in allowed:
        return name, ""
    if name in ROLE_ALIASES:
        target = role_map.get(name)
        if target and target in allowed:
            return target, ""
        return None, f"角色别名 {name!r} 无法解析到已有说话人（role_map={role_map}）"
    return None, f"非法说话人 {name!r}：只能取自 {allowed} 或 {list(ROLE_ALIASES)}"


def check_correction(
    corr: Correction,
    view: SegmentView,
    *,
    allowed_speakers: list[str],
    role_map: dict[str, str],
    split_min_part_s: float = 0.4,
    split_min_part_chars: int = 2,
    max_clean_delete_ratio: float = 0.3,
) -> CheckResult:
    """单条动作的完整校验。"""
    if corr.action not in ACTIONS:
        return CheckResult(False, f"非法动作 {corr.action!r}，允许 {list(ACTIONS)}")
    if not 0.0 <= float(corr.confidence) <= 1.0:
        return CheckResult(False, f"置信度越界：{corr.confidence}")

    if corr.action in ("keep", "uncertain"):
        return CheckResult(True, noop=True)

    # original 必须原样带回声学文本：模型改写 original 往往意味着它在"悄悄重写全句"
    if corr.original and corr.original.strip() != view.text.strip():
        return CheckResult(False, "original 与原始文本不一致（不允许多回传改写文本）")

    if corr.action == "relabel":
        speaker, err = resolve_speaker(
            corr.speaker, allowed_speakers=allowed_speakers, role_map=role_map
        )
        if err:
            return CheckResult(False, err)
        if speaker == view.speaker:
            return CheckResult(True, noop=True, speaker=speaker)
        return CheckResult(True, speaker=speaker)

    if corr.action == "split":
        return _check_split(
            corr, view,
            split_min_part_s=split_min_part_s,
            split_min_part_chars=split_min_part_chars,
        )

    if corr.action == "clean":
        return _check_clean(corr, view, max_clean_delete_ratio=max_clean_delete_ratio)

    return CheckResult(False, f"未处理的动作 {corr.action!r}")


def _check_split(corr: Correction, view: SegmentView, *, split_min_part_s: float,
                 split_min_part_chars: int) -> CheckResult:
    words = view.words or []
    if len(words) < 2:
        return CheckResult(False, "缺少词级时间戳，不能 split")
    k = corr.split_word_index
    if not isinstance(k, int) or isinstance(k, bool):
        return CheckResult(False, f"split_word_index 必须是整数，实际 {k!r}")
    if not 0 < k < len(words):
        return CheckResult(False, f"切点 {k} 不是词边界（词数 {len(words)}）")

    left, right = words[:k], words[k:]
    left_s = float(left[0]["start"])
    left_e = float(left[-1]["end"])
    right_s = float(right[0]["start"])
    right_e = float(right[-1]["end"])

    # 时间戳必须由词级时间直接推出、单调、且不越出原句跨度
    tol = 1e-3
    if left_e > right_s + tol:
        return CheckResult(False, f"切分后时间重叠：{left_e:.3f} > {right_s:.3f}")
    if left_s < view.start - tol or right_e > view.end + tol:
        return CheckResult(False, "切分结果越出原句时间跨度")
    if left_e - left_s < split_min_part_s:
        return CheckResult(False, f"左段过短（{left_e - left_s:.2f}s < {split_min_part_s}s）")
    if right_e - right_s < split_min_part_s:
        return CheckResult(False, f"右段过短（{right_e - right_s:.2f}s < {split_min_part_s}s）")

    left_text = "".join(str(w.get("text", "")) for w in left).strip()
    right_text = "".join(str(w.get("text", "")) for w in right).strip()
    if count_chars(left_text) < split_min_part_chars:
        return CheckResult(False, f"左段字数不足（{count_chars(left_text)}）")
    if count_chars(right_text) < split_min_part_chars:
        return CheckResult(False, f"右段字数不足（{count_chars(right_text)}）")
    # 词序：两段拼回去必须还原原始字符序列（忽略标点），防止模型"顺手改写"
    if strip_punct(left_text + right_text) != strip_punct(view.text):
        return CheckResult(False, "拆出的两段文本与原文词序不一致")
    return CheckResult(True, split_word_index=k)


def _check_clean(corr: Correction, view: SegmentView, *,
                 max_clean_delete_ratio: float) -> CheckResult:
    cleaned = (corr.cleaned or "").strip()
    if not cleaned:
        return CheckResult(False, "cleaned 为空")
    original = view.text
    if cleaned == original.strip():
        return CheckResult(True, noop=True, cleaned=cleaned)

    a, b = strip_punct(cleaned), strip_punct(original)
    if not a:
        return CheckResult(False, "cleaned 去标点后为空")
    if not is_subsequence(a, b):
        return CheckResult(False, "cleaned 不是原文的子序列（只允许删除，不允许新增或改写）")
    deleted = len(b) - len(a)
    ratio = deleted / max(1, len(b))
    if ratio > max_clean_delete_ratio:
        return CheckResult(
            False, f"删字比例 {ratio:.2f} 超过上限 {max_clean_delete_ratio:.2f}"
        )
    if count_chars(cleaned) < 1:
        return CheckResult(False, "cleaned 有效字数为 0")
    return CheckResult(True, cleaned=cleaned)

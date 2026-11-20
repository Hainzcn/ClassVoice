"""本地筛选：把第一轮的问题清单收敛成第二轮真正要看的几个区间。

这一步是"省 token"与"别乱改"的平衡点，规则全部可复核：

1. **相邻合并**：段号相差 ≤ ``merge_gap_segments`` 的问题并成一个区间。
   实际问题往往是"师问 + 生答"两句话一起被判错，分开送反而让模型看不到上下文。
2. **按信号打分**：优先级 > 角色类冲突 > 声纹/识别置信度低。
3. **高置信度且无语义冲突直接保留**：不送第二轮，也不改标签。
   这是防"机械改写"的第一道闸——声学结果在清晰段落上本来就对。
4. **区间内不丢句子**：合并后的区间整段送给模型，而不是只给被标记的那一句。
"""

from __future__ import annotations

from dataclasses import dataclass, field

PRIORITY_WEIGHT = {"high": 3.0, "medium": 2.0, "low": 1.0}
TYPE_WEIGHT = {
    "cross_role_sentence": 1.0,
    "qa_mismatch": 1.0,
    "speaker_conflict": 0.8,
    "narration_or_reading": 0.6,
    "segmentation": 0.5,
    "low_confidence": 0.2,
}


@dataclass
class Region:
    """第二轮的一个输入区间。"""

    segment_ids: list[str]
    primary: str
    issues: list[dict] = field(default_factory=list)
    score: float = 0.0
    reason: str = ""
    has_words: bool = False        # 区间内是否有词级时间戳（决定 split 是否可行）

    @property
    def issue_types(self) -> list[str]:
        out: list[str] = []
        for issue in self.issues:
            for t in issue.get("issue_types", []):
                if t not in out:
                    out.append(t)
        return out

    @property
    def candidate_speakers(self) -> list[str]:
        out: list[str] = []
        for issue in self.issues:
            for s in issue.get("candidate_speakers", []):
                if s not in out:
                    out.append(s)
        return out

    @property
    def has_role_signal(self) -> bool:
        return bool(
            {"speaker_conflict", "cross_role_sentence", "qa_mismatch", "narration_or_reading"}
            & set(self.issue_types)
        )

    def to_dict(self) -> dict:
        return {
            "segment_ids": list(self.segment_ids),
            "primary": self.primary,
            "issue_types": self.issue_types,
            "candidate_speakers": self.candidate_speakers,
            "score": round(self.score, 3),
            "reason": self.reason,
            "has_words": self.has_words,
            "issues": list(self.issues),
        }


def merge_issues(
    issues: list[dict],
    index_of: dict[str, int],
    *,
    merge_gap: int = 1,
) -> list[Region]:
    """按句序号排序并合并相邻问题，返回区间列表（已按 score 降序）。"""
    known = [i for i in issues if i.get("segment_id") in index_of]
    ordered = sorted(known, key=lambda i: index_of[i["segment_id"]])
    if not ordered:
        return []
    id_by_index = {int(v): k for k, v in index_of.items()}

    groups: list[list[dict]] = []
    for issue in ordered:
        if groups:
            last = groups[-1][-1]
            gap = index_of[issue["segment_id"]] - index_of[last["segment_id"]]
            if gap <= max(0, int(merge_gap)):
                groups[-1].append(issue)
                continue
        groups.append([issue])

    regions: list[Region] = []
    for group in groups:
        idxs = [index_of[i["segment_id"]] for i in group]
        # 只填补区间内部的空洞，不向外扩张：区间外的句子不该被连带审查
        ids = [id_by_index[k] for k in range(min(idxs), max(idxs) + 1) if k in id_by_index]
        score = 0.0
        for issue in group:
            score += PRIORITY_WEIGHT.get(issue.get("priority", "low"), 1.0)
            score += sum(TYPE_WEIGHT.get(t, 0.0) for t in issue.get("issue_types", []))
        primary = max(group, key=lambda i: (
            PRIORITY_WEIGHT.get(i.get("priority", "low"), 1.0),
            sum(TYPE_WEIGHT.get(t, 0.0) for t in i.get("issue_types", [])),
        ))["segment_id"]
        regions.append(Region(segment_ids=ids, primary=primary, issues=list(group), score=score))
    regions.sort(key=lambda r: r.score, reverse=True)
    return regions


def select_regions(
    regions: list[Region],
    views: dict,
    *,
    min_confidence: float,
) -> tuple[list[Region], list[dict]]:
    """把区间分成"送第二轮"与"直接保留声学结果"两堆。

    返回 ``(selected, kept)``，``kept`` 里逐条记录保留原因，写进 review_log。
    """
    selected: list[Region] = []
    kept: list[dict] = []
    for region in regions:
        confs = [float(views[s].speaker_conf) for s in region.segment_ids if s in views]
        asr_confs = [float(views[s].confidence) for s in region.segment_ids if s in views]
        max_spk = max(confs) if confs else 1.0
        max_asr = max(asr_confs) if asr_confs else 1.0
        region.has_words = any(bool(views[s].words) for s in region.segment_ids if s in views)
        # 只有"断句/低置信"类提示且没有词级时间戳时，第二轮能做的动作只剩 keep/uncertain，
        # 送进去只是浪费一次调用，直接留用声学切分。
        if not region.has_role_signal and not region.has_words:
            kept.append({
                "segment_ids": region.segment_ids,
                "reason": "no_word_boundaries",
                "issue_types": region.issue_types,
            })
            continue
        # 高置信 + 无角色类语义冲突 -> 声学结果直接留用
        if not region.has_role_signal and max_spk >= min_confidence and max_asr >= 0.5:
            kept.append({
                "segment_ids": region.segment_ids,
                "reason": "high_confidence_no_conflict",
                "speaker_confidence": round(max_spk, 4),
                "asr_confidence": round(max_asr, 4),
                "issue_types": region.issue_types,
            })
            continue
        region.reason = "role_conflict" if region.has_role_signal else "low_confidence"
        selected.append(region)
    return selected, kept


def batch_regions(regions: list[Region], max_segments: int) -> list[list[Region]]:
    """把区间按"单次请求最多携带多少段"打包，避免长课撑爆上下文。"""
    budget = max(1, int(max_segments))
    batches: list[list[Region]] = []
    cur: list[Region] = []
    used = 0
    for region in regions:
        n = len(region.segment_ids)
        if cur and used + n > budget:
            batches.append(cur)
            cur, used = [], 0
        cur.append(region)
        used += n
    if cur:
        batches.append(cur)
    return batches

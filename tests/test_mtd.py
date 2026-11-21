# -*- coding: utf-8 -*-
"""MTD 轨道的纯逻辑单测：解析、合并、标签归并。

刻意不碰 torch——权重推理由 ``scripts/run_mtd.py`` 的人工验收覆盖，单测只保证
"文本进来能不能正确地变成段"和"局部标签能不能正确归并成两个人"这两件确定性的事。
"""

from __future__ import annotations

import numpy as np

from src.mtd.merge import cluster_two, merge_speaker_labels
from src.mtd.parse import MTDSegment, merge_adjacent, parse_mtd_text, to_sec


def _seg(start: float, end: float, text: str, label: str, local: str = "", win: int = 0) -> MTDSegment:
    return MTDSegment(start=start, end=end, text=text, label=label,
                      local_label=local or label, window=win)


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def test_to_sec_handles_decimal_and_clock():
    assert to_sec("12.26") == 12.26
    assert to_sec("00:12") == 12.0
    assert to_sec("1:02:03") == 3723.0


def test_parse_basic_and_offset():
    raw = "[0.03][S01]日子为什么一去不复返呢？[2.65][2.98][S02]好，谢谢。[7.22]"
    segs = parse_mtd_text(raw, window=2, offset=100.0)
    assert [s.local_label for s in segs] == ["S01", "S02"]
    assert segs[0].start == 100.03 and segs[0].end == 102.65
    assert segs[1].start == 102.98
    assert segs[0].window == 2


def test_parse_missing_end_is_repaired_from_next_start():
    raw = "[1.00][S01]第一句[3.00][S02]第二句[5.00]"
    segs = parse_mtd_text(raw)
    assert segs[0].end == 3.0           # 用下一段起点补
    assert segs[1].end > segs[1].start  # 末段按字数估


def test_parse_tolerates_bare_label_and_colon_timestamp():
    raw = "[00:01]S01你好[00:02][00:03][S02]再见[00:04]"
    segs = parse_mtd_text(raw)
    assert len(segs) == 2
    assert segs[0].text == "你好" and segs[1].text == "再见"


def test_parse_drops_empty_text():
    raw = "[0.0][S01][1.0][1.0][S02]有字[2.0]"
    segs = parse_mtd_text(raw)
    assert [s.text for s in segs] == ["有字"]


# --------------------------------------------------------------------------- #
# 段落合并
# --------------------------------------------------------------------------- #
def test_merge_adjacent_same_speaker_within_gap():
    segs = [
        _seg(0.0, 1.0, "前半句，", "spk1"),
        _seg(1.2, 2.0, "后半句。", "spk1"),
        _seg(2.1, 3.0, "学生答。", "spk2"),
    ]
    out = merge_adjacent(segs, gap_s=0.35)
    assert len(out) == 2
    assert out[0].text == "前半句，后半句。"
    assert out[0].end == 2.0
    assert out[1].label == "spk2"


def test_merge_adjacent_keeps_turn_switch_even_if_gap_small():
    segs = [
        _seg(0.0, 1.0, "老师问。", "spk1"),
        _seg(1.05, 1.6, "学生答。", "spk2"),
    ]
    assert len(merge_adjacent(segs, gap_s=0.35)) == 2


def test_merge_adjacent_respects_max_utterance():
    segs = [_seg(0.0, 10.0, "一" * 10, "spk1"), _seg(10.1, 20.0, "二" * 10, "spk1")]
    out = merge_adjacent(segs, gap_s=0.35, max_utterance_s=15.0)
    assert len(out) == 2


# --------------------------------------------------------------------------- #
# 标签归并
# --------------------------------------------------------------------------- #
def test_cluster_two_separates_synthetic_speakers():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.02, size=(20, 8)) + np.array([1.0] + [0.0] * 7)
    b = rng.normal(0, 0.02, size=(20, 8)) + np.array([0.0, 1.0] + [0.0] * 6)
    embs = np.vstack([a, b])
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    labels, centers = cluster_two(embs)
    assert len(set(labels.tolist())) == 2
    assert labels[:20].std() == 0 and labels[20:].std() == 0
    assert labels[0] != labels[-1]


def test_merge_labels_maps_each_window_local_label_to_one_person():
    """两个窗口各有自己的 S01/S02，归并后全场只应剩两个人。"""
    rng = np.random.default_rng(1)
    teacher = np.array([1.0] + [0.0] * 7)
    student = np.array([0.0, 1.0] + [0.0] * 6)
    segs, vecs = [], []
    plan = [
        # (window, local_label, 真身)
        (0, "S01", teacher), (0, "S02", student), (0, "S03", student),
        (1, "S01", teacher), (1, "S02", student),
    ]
    t = 0.0
    for w, lab, who in plan:
        for _ in range(4):
            segs.append(_seg(t, t + 3.0, "字" * 6, "", local=lab, win=w))
            vecs.append(who + rng.normal(0, 0.02, size=8))
            t += 3.5
    embs = np.vstack(vecs)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    report = merge_speaker_labels(segs, embs)
    assert report.method == "embed"
    assert {s.label for s in segs} == {"spk1", "spk2"}
    # 同一真身跨窗必须落到同一标签
    by_plan: dict[str, set[str]] = {}
    i = 0
    for w, lab, who in plan:
        for _ in range(4):
            key = "T" if who is teacher else "S"
            by_plan.setdefault(key, set()).add(segs[i].label)
            i += 1
    assert all(len(v) == 1 for v in by_plan.values())
    assert by_plan["T"].isdisjoint(by_plan["S"])
    # spk1 是时长最大的那簇
    assert report.durations["spk1"] >= report.durations["spk2"]


def test_merge_labels_falls_back_to_duration_without_embeddings():
    segs = [
        _seg(0, 10, "老师说得长" * 3, "", local="S01", win=0),
        _seg(10, 11, "学生短", "", local="S02", win=0),
    ]
    report = merge_speaker_labels(segs, None)
    assert report.method == "duration"
    assert segs[0].label == "spk1" and segs[1].label == "spk2"

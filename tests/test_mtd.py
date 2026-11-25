# -*- coding: utf-8 -*-
"""MTD 轨道的纯逻辑单测：解析、合并、标签归并。

刻意不碰 torch——权重推理由 ``scripts/run_mtd.py`` 的人工验收覆盖，单测只保证
"文本进来能不能正确地变成段"和"局部标签能不能正确归并成两个人"这两件确定性的事。
"""

from __future__ import annotations

import numpy as np

from src.mtd.merge import cluster_two, merge_speaker_labels
from src.mtd.parse import MTDSegment, merge_adjacent, parse_mtd_text, to_sec
from src.mtd.resplit import decide_split, pick_pause, role_anchors, score_half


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


# --------------------------------------------------------------------------- #
# 段内二次切分（P1b）
# --------------------------------------------------------------------------- #
def _w(start: float, end: float, text: str) -> dict:
    return {"start": start, "end": end, "text": text}


def test_pick_pause_finds_longest_gap():
    words = [_w(0.0, 0.4, "他"), _w(0.4, 0.8, "读"), _w(0.9, 1.2, "得"),
             _w(2.0, 2.4, "很"), _w(2.4, 2.8, "好"), _w(2.8, 3.1, "啊")]
    assert pick_pause(words, min_pause_s=0.4) == 2      # 切在"得"之后，停顿 0.8 s


def test_pick_pause_rejects_short_gaps():
    words = [_w(0.0, 0.4, "一"), _w(0.5, 0.9, "二"), _w(1.0, 1.4, "三")]
    assert pick_pause(words, min_pause_s=0.4) is None


def test_pick_pause_rejects_fragment_pieces():
    """有长停顿，但右侧只剩两个字——切出来是碎片，不许切。"""
    words = [_w(0.0, 0.5, "老师问了一句话"), _w(2.0, 2.3, "对")]
    assert pick_pause(words, min_pause_s=0.4, min_half_chars=3) is None


def test_pick_pause_rejects_short_side_span():
    words = [_w(0.0, 0.3, "嗯"), _w(1.0, 2.5, "学生说了一长句话")]
    assert pick_pause(words, min_pause_s=0.4, min_half_s=0.5) is None


def test_role_anchors_average_per_label():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    segs = [_seg(0, 1, "x", "spk1"), _seg(1, 2, "y", "spk1"), _seg(2, 3, "z", "spk2")]
    embs = np.vstack([a, a * 0.5, b])
    anchors = role_anchors(segs, embs)
    assert set(anchors) == {"spk1", "spk2"}
    assert anchors["spk1"] @ a > 0.99 and anchors["spk2"] @ b > 0.99


def test_decide_split_two_speakers():
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    va = np.array([0.95, 0.31])   # 老师
    vb = np.array([0.2, 0.98])    # 学生
    assert decide_split(va, vb, anchors, min_cos=0.3, min_margin=0.1) == ("spk1", "spk2")


def test_decide_split_refuses_same_speaker():
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    assert decide_split(np.array([0.95, 0.2]), np.array([0.9, 0.3]), anchors) is None


def test_decide_split_refuses_low_margin_and_unknown_voice():
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    # 余弦差只有 0.04，判不准
    assert decide_split(np.array([0.75, 0.66]), np.array([0.70, 0.71]),
                        anchors, min_margin=0.2) is None
    # 两半都离锚点很远（第三个人/噪声）
    assert decide_split(np.array([0.1, 0.1, 0.99]), np.array([0.1, 0.1, 0.98]),
                        {"spk1": np.array([1.0, 0.0, 0.0]),
                         "spk2": np.array([0.0, 1.0, 0.0])}, min_cos=0.4) is None


def test_decide_split_refuses_when_whole_seg_belongs_to_other():
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    # 当前段标 spk1，两半却都是 spk2 —— 这是归并层的错，切一刀解决不了
    assert decide_split(np.array([0.05, 1.0]), np.array([0.1, 0.99]), anchors,
                        current="spk1") is None


def test_score_half_returns_best_and_margin():
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    lab, margin, cos = score_half(np.array([0.9, 0.44]), anchors)
    assert lab == "spk1" and cos > 0.8 and 0.0 < margin < 1.0


class _FakeEmb:
    """按 span 起点返回固定向量，绕开 torch 验证切分主流程。"""

    def __init__(self, table: dict):
        self.table = table

    def embed(self, audio, sample_rate, spans):
        return np.stack([self.table[round(float(s[0]), 1)] for s in spans])


def test_resplit_on_pause_splits_teacher_question_and_student_answer():
    from src.mtd.resplit import resplit_on_pause

    seg = _seg(0.0, 3.2, "老师问了学生答", "spk1")
    words = [_w(0.0, 0.4, "老"), _w(0.4, 0.8, "师"), _w(0.8, 1.2, "问"),
             _w(1.2, 1.6, "了"), _w(2.0, 2.4, "学"), _w(2.4, 2.8, "生"),
             _w(2.8, 3.0, "答")]
    emb = _FakeEmb({0.0: np.array([1.0, 0.0]), 2.0: np.array([0.0, 1.0])})
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    audio = np.zeros(16000 * 4, dtype=np.float32)

    rr = resplit_on_pause(
        [seg], [words], audio, 16000, emb,
        anchors=anchors, embs=np.array([[1.0, 0.0]]), margins=np.array([1.0]),
    )
    assert rr.stats.split == 1 and rr.stats.flipped == 1
    assert [s.label for s in rr.segs] == ["spk1", "spk2"]
    assert rr.segs[0].text == "老师问了" and rr.segs[1].text == "学生答"
    assert rr.segs[0].end == 1.8 and rr.segs[1].start == 1.8
    assert rr.segs[0].split_depth == 1 and rr.segs[1].split_depth == 1
    assert len(rr.embs) == 2 and len(rr.margins) == 2


def test_resplit_keeps_segment_when_halves_are_same_speaker():
    from src.mtd.resplit import resplit_on_pause

    seg = _seg(0.0, 3.2, "老师问了学生答", "spk1")
    words = [_w(0.0, 0.4, "老"), _w(0.4, 0.8, "师"), _w(0.8, 1.2, "问"),
             _w(1.2, 1.6, "了"), _w(2.0, 2.4, "学"), _w(2.4, 2.8, "生"),
             _w(2.8, 3.0, "答")]
    emb = _FakeEmb({0.0: np.array([1.0, 0.0]), 2.0: np.array([1.0, 0.01])})
    anchors = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    rr = resplit_on_pause(
        [seg], [words], np.zeros(16000 * 4, dtype=np.float32), 16000, emb,
        anchors=anchors, embs=np.array([[1.0, 0.0]]), margins=np.array([1.0]),
    )
    assert rr.stats.split == 0 and rr.stats.same_speaker == 1
    assert len(rr.segs) == 1 and rr.segs[0].label == "spk1"


# --------------------------------------------------------------------------- #
# P1c：raw 原子打标签后再并句（人边界来自 local_label，不靠声纹去猜）
# --------------------------------------------------------------------------- #
def test_merge_labeled_keeps_turn_change_between_roles():
    from src.mtd.merge import merge_labeled

    segs = [_seg(0.0, 1.6, "老师问了", "spk1"), _seg(1.7, 2.3, "学生答", "spk2")]
    merged, groups = merge_labeled(segs, gap_s=0.35)
    assert [s.text for s in merged] == ["老师问了", "学生答"]
    assert [s.label for s in merged] == ["spk1", "spk2"]
    assert groups == [[0], [1]]


def test_merge_labeled_merges_same_role_within_gap():
    from src.mtd.merge import merge_labeled

    segs = [_seg(0.0, 1.6, "前半句", "spk1"), _seg(1.8, 2.6, "后半句", "spk1")]
    merged, groups = merge_labeled(segs, gap_s=0.35)
    assert len(merged) == 1 and merged[0].text == "前半句后半句"
    assert merged[0].end == 2.6 and groups == [[0, 1]]


def test_merge_labeled_same_voice_recovers_spurious_relabel():
    """同一个人被 MTD 重新编号、标签映射成不同角色时，靠嵌入余弦并回去。"""
    from src.mtd.merge import merge_labeled

    segs = [_seg(0.0, 1.5, "同一个人的前半", "spk1"),
            _seg(1.6, 3.0, "同一个人的后半", "spk2")]
    embs = np.array([[1.0, 0.0], [0.999, 0.01]])
    merged, _ = merge_labeled(segs, gap_s=0.35, embs=embs, same_voice_cos=0.9)
    assert len(merged) == 1 and merged[0].text == "同一个人的前半同一个人的后半"
    # 关掉该开关时不应合并
    merged2, _ = merge_labeled(segs, gap_s=0.35, embs=embs, same_voice_cos=0.0)
    assert len(merged2) == 2


def test_merge_labeled_same_voice_needs_min_duration():
    """短段（学生 2–3 字）的嵌入不可信，不能用余弦并人。"""
    from src.mtd.merge import merge_labeled

    segs = [_seg(0.0, 1.5, "老师的长句", "spk1"), _seg(1.55, 1.9, "对", "spk2")]
    embs = np.array([[1.0, 0.0], [1.0, 0.0]])
    merged, _ = merge_labeled(segs, gap_s=0.35, embs=embs, same_voice_cos=0.9)
    assert len(merged) == 2


def test_absorb_punct_fragments_merges_pure_punct_line():
    from src.mtd.merge import absorb_punct_fragments

    segs = [_seg(0.0, 1.0, "同学们好", "spk1"), _seg(1.0, 1.2, "，", "spk1")]
    out = absorb_punct_fragments(segs)
    assert len(out) == 1 and out[0].text == "同学们好，"


def test_absorb_punct_fragments_moves_leading_punct_to_prev():
    from src.mtd.merge import absorb_punct_fragments

    segs = [_seg(0.0, 1.0, "请坐", "spk1"), _seg(1.0, 2.0, "。我们来看", "spk1")]
    out = absorb_punct_fragments(segs)
    assert [s.text for s in out] == ["请坐。", "我们来看"]


def test_absorb_punct_fragments_keeps_char_stream():
    """字符流必须逐字不变——CER 不动的全部依据。"""
    from src.mtd.merge import absorb_punct_fragments

    segs = [_seg(0.0, 1.0, "上课", "spk1"), _seg(1.0, 1.1, "，", "spk1"),
            _seg(1.1, 2.0, "同学们好", "spk2"), _seg(2.0, 2.2, "？", "spk2")]
    out = absorb_punct_fragments(segs)
    assert "".join(s.text for s in out) == "".join(s.text for s in segs)
    assert all(s.text.strip("，。！？") for s in out)


def test_aggregate_weights_embedding_by_duration():
    from src.mtd.merge import aggregate

    segs = [_seg(0.0, 3.0, "长", "spk1"), _seg(3.0, 3.1, "短", "spk1")]
    embs = np.array([[1.0, 0.0], [0.0, 1.0]])
    out_e, out_m = aggregate(segs, embs, np.array([0.9, 0.2]), [[0, 1]])
    assert out_e.shape == (1, 2)
    assert out_e[0][0] > 0.9        # 长段的向量主导
    assert out_m[0] == 0.2          # 置信取最不确定的一片


def test_tighten_to_words_uses_char_times_and_clamps_neighbors():
    """段边界按字时间收紧（P2 切分修正）：MTD 边界与字时间常差 0.3–2 s。"""
    from src.mtd.merge import tighten_to_words

    segs = [
        _seg(10.6, 11.7, "孩子", "spk1"),          # MTD 说 11.7 结束，字 11.1 就完了
        _seg(13.4, 15.3, "们，匆什么意思", "spk1"),  # MTD 说 13.4 才开始，字 11.1 就发了
        _seg(16.2, 20.8, "学生答", "spk2"),
    ]
    words = [
        [{"start": 10.6, "end": 10.9}, {"start": 10.9, "end": 11.1}],
        [{"start": 11.1, "end": 11.4}, {"start": 11.4, "end": 12.8}],
        [{"start": 16.2, "end": 20.8}],
    ]
    n = tighten_to_words(segs, words)
    assert n == 2
    assert segs[0].end == 11.1 and segs[1].start == 11.1   # 首尾相接，假停顿消失
    assert segs[2].start == 16.2 and segs[2].end == 20.8   # 没偏差的段不动
    # 空词表段不应被改动
    segs2 = [_seg(0.0, 1.0, "x", "spk1")]
    assert tighten_to_words(segs2, [[]]) == 0


def test_merge_labeled_after_tighten_merges_zero_gap_same_role():
    """收紧后 gap 变 0，同角色两句应并回一句（不再被假停顿拆开）。"""
    from src.mtd.merge import merge_labeled, tighten_to_words

    segs = [_seg(106.1, 106.9, "孩子", "spk1"),
            _seg(108.4, 110.3, "们，匆什么意思", "spk1")]
    tighten_to_words(segs, [[{"start": 106.1, "end": 107.0}],
                            [{"start": 107.0, "end": 109.9}]])
    merged, _ = merge_labeled(segs, gap_s=0.6)
    assert len(merged) == 1 and merged[0].text == "孩子们，匆什么意思"

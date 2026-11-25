# -*- coding: utf-8 -*-
"""换人边界按停顿重对齐（``merge.snap_label_boundaries``）的纯逻辑单测。

背景：align 模式按字中点把文本分给 MTD 原子，MTD 换人边界有 ±0.1–0.5 s 误差，
边界落在连续语音里时 1–2 个字漏给对面（实测「男同|学」「非|常棒」）。本层在
字级停顿证据下把边界滑到最近的 ≥0.15 s 停顿上并重新分发两侧的字。

刻意不碰 torch：输入是已经分发好的字表 + 打好标签的原子段，输出可逐字段断言。
"""

from __future__ import annotations

import numpy as np

from src.mtd.merge import snap_label_boundaries, snap_label_boundaries_nemotron
from src.mtd.parse import MTDSegment


def _seg(start: float, end: float, text: str, label: str) -> MTDSegment:
    return MTDSegment(start=start, end=end, text=text, label=label,
                      local_label="S1" if label == "spk1" else "S2")


def _w(t: str, s: float, e: float) -> dict:
    return {"text": t, "start": s, "end": e}


def test_moves_boundary_to_nearest_pause_forward():
    """「男同|学，有在绿的时候」：边界切在 同|学 之间（无停顿），滑到 学，→有 的停顿。"""
    segs = [_seg(1085.8, 1086.3, "男同", "spk1"),
            _seg(1086.4, 1089.4, "学，有在绿的时候", "spk2")]
    words = [
        [_w("男", 1085.8, 1086.0), _w("同", 1086.1, 1086.38)],
        [_w("学", 1086.40, 1086.7), _w("，", 1086.7, 1086.72),
         _w("有", 1086.92, 1087.1), _w("在", 1087.2, 1087.4),
         _w("绿", 1087.5, 1087.7), _w("的", 1087.8, 1088.0),
         _w("时", 1088.1, 1088.3), _w("候", 1088.4, 1088.6)],
    ]
    st = snap_label_boundaries(segs, words)
    assert st.moved == 1
    assert words[0][-1]["text"] == "，"
    assert "".join(w["text"] for w in words[0]) == "男同学，"
    assert "".join(w["text"] for w in words[1]) == "有在绿的时候"
    assert segs[0].text == "男同学，" and segs[1].text == "有在绿的时候"
    assert segs[1].start >= 1086.92   # 右段起点收到停顿之后


def test_moves_boundary_to_nearest_pause_backward():
    """「……的时候，|非常棒」：「非」漏给左段，滑回 候→非 的停顿。"""
    segs = [_seg(1086.4, 1089.7, "学，有在绿的时候，非", "spk2"),
            _seg(1089.73, 1090.3, "常棒。", "spk1")]
    words = [
        [_w("学", 1086.4, 1086.7), _w("，", 1086.7, 1086.72),
         _w("有", 1086.9, 1087.1), _w("在", 1087.2, 1087.4),
         _w("绿", 1087.5, 1087.7), _w("的", 1087.8, 1088.0),
         _w("时", 1088.1, 1088.3), _w("候", 1088.4, 1088.6),
         _w("，", 1088.6, 1088.62), _w("非", 1088.9, 1089.1)],
        [_w("常", 1089.13, 1089.33), _w("棒", 1089.43, 1089.63), _w("。", 1089.63, 1089.65)],
    ]
    st = snap_label_boundaries(segs, words)
    assert st.moved == 1
    assert "".join(w["text"] for w in words[0]).endswith("的时候，")
    assert "".join(w["text"] for w in words[1]) == "非常棒。"
    assert segs[1].text == "非常棒。"


def test_keeps_boundary_already_at_pause():
    """边界已落在 ≥0.05 s 停顿上：不动。"""
    segs = [_seg(10.0, 11.0, "请你", "spk1"), _seg(11.2, 12.0, "有在长的", "spk2")]
    words = [
        [_w("请", 10.0, 10.3), _w("你", 10.5, 10.9)],
        [_w("有", 11.2, 11.5), _w("在", 11.6, 11.8), _w("长的", 11.85, 12.0)],
    ]
    st = snap_label_boundaries(segs, words)
    assert st.boundaries == 1 and st.at_gap == 1 and st.moved == 0
    assert segs[0].text == "请你" and segs[1].text == "有在长的"


def test_abstains_when_no_qualifying_pause():
    """无缝接读（字间都无 ≥0.15 s 停顿）：弃权保持原状。"""
    segs = [_seg(10.0, 10.5, "男同", "spk1"), _seg(10.5, 11.5, "学有在绿", "spk2")]
    words = [
        [_w("男", 10.0, 10.2), _w("同", 10.3, 10.49)],
        [_w("学", 10.5, 10.7), _w("有", 10.72, 10.9),
         _w("在", 10.92, 11.1), _w("绿", 11.12, 11.3)],
    ]
    st = snap_label_boundaries(segs, words)
    assert st.moved == 0 and st.no_gap == 1
    assert segs[0].text == "男同" and segs[1].text == "学有在绿"


def test_abstains_when_required_move_exceeds_limit():
    """唯一的合规停顿在 max_move_words 窗口之外：弃权（段级错标不是本层的活）。"""
    segs = [_seg(10.0, 10.4, "甲", "spk1"), _seg(10.4, 12.0, "乙丙丁戊己庚", "spk2")]
    words = [
        [_w("甲", 10.0, 10.2)],
        [_w("乙", 10.21, 10.5), _w("丙", 10.52, 10.7), _w("丁", 10.72, 10.9),
         _w("戊", 10.92, 11.1), _w("己", 11.12, 11.3), _w("庚", 11.62, 11.8)],
    ]
    st = snap_label_boundaries(segs, words, max_move_words=4)
    assert st.moved == 0 and st.no_gap == 1


def test_ignores_same_label_boundaries():
    """同人相邻段：不检查（并句层的事）。"""
    segs = [_seg(10.0, 10.5, "你好", "spk1"), _seg(10.5, 11.0, "啊", "spk1")]
    words = [
        [_w("你", 10.0, 10.2), _w("好", 10.3, 10.45)],
        [_w("啊", 10.5, 10.7)],
    ]
    st = snap_label_boundaries(segs, words)
    assert st.boundaries == 0 and st.moved == 0


def test_abstains_on_interleaved_words():
    """两侧字时间交错（边界本身已乱）：弃权。"""
    segs = [_seg(10.0, 10.6, "甲乙", "spk1"), _seg(10.3, 11.0, "丙丁", "spk2")]
    words = [
        [_w("甲", 10.0, 10.2), _w("乙", 10.5, 10.7)],
        [_w("丙", 10.3, 10.45), _w("丁", 10.8, 11.0)],
    ]
    st = snap_label_boundaries(segs, words)
    assert st.interleaved == 1 and st.moved == 0


def test_skips_atoms_without_words():
    segs = [_seg(10.0, 10.5, "你好", "spk1"), _seg(10.5, 11.0, "", "spk2")]
    words = [[_w("你", 10.0, 10.2), _w("好", 10.3, 10.45)], []]
    st = snap_label_boundaries(segs, words)
    assert st.boundaries == 0


def test_char_stream_preserved_after_snap():
    """只重画边界：两侧拼接后的字符流与切分前完全一致（CER 不变的依据）。"""
    segs = [_seg(1085.8, 1086.3, "男同", "spk1"),
            _seg(1086.4, 1089.4, "学，有在绿的时候", "spk2")]
    words = [
        [_w("男", 1085.8, 1086.0), _w("同", 1086.1, 1086.3)],
        [_w("学", 1086.4, 1086.7), _w("，", 1086.7, 1086.72),
         _w("有", 1086.92, 1087.1), _w("在", 1087.2, 1087.4),
         _w("绿", 1087.5, 1087.7), _w("的", 1087.8, 1088.0),
         _w("时", 1088.1, 1088.3), _w("候", 1088.4, 1088.6)],
    ]
    before = "".join(w["text"] for ws in words for w in ws)
    snap_label_boundaries(segs, words)
    after = "".join(w["text"] for ws in words for w in ws)
    assert before == after


# --------------------------------------------------------------------------- #
# 帧级复核（snap_label_boundaries_nemotron）
# --------------------------------------------------------------------------- #
def _probs_two_slots(active_b_from: float, n_frames: int, frame_step: float = 0.01) -> np.ndarray:
    """两路合成概率：slot0 = 老师（active_b_from 之前），slot1 = 学生（之后）。"""
    p = np.full((n_frames, 8), 0.05, dtype=np.float32)
    for f in range(n_frames):
        t = f * frame_step
        if t < active_b_from:
            p[f][0], p[f][1] = 0.9, 0.1
        else:
            p[f][0], p[f][1] = 0.1, 0.9
    return p


def test_nemotron_moves_misassigned_boundary_char():
    """「男同|学，有在绿…」无停顿可依，但帧级概率说 学 仍是老师在说 → 边界滑过 学。"""
    segs = [_seg(1085.8, 1086.5, "男同", "spk1"),
            _seg(1086.5, 1089.4, "学，有在绿", "spk2")]
    words = [
        [_w("男", 1085.85, 1086.03), _w("同", 1086.03, 1086.50)],
        [_w("学", 1086.50, 1086.85), _w("，", 1086.85, 1086.85),
         _w("有", 1086.85, 1087.33), _w("在", 1087.33, 1087.71)],
    ]
    probs = _probs_two_slots(active_b_from=1086.86, n_frames=110000)
    st = snap_label_boundaries_nemotron(segs, words, probs)
    assert st.moved == 1
    assert "".join(w["text"] for w in words[0]) == "男同学，"
    assert "".join(w["text"] for w in words[1]) == "有在"
    assert st.detail[0]["wrong_before"] == 2 and st.detail[0]["wrong_after"] == 0


def test_nemotron_moves_backward_at_trailing_char():
    """「…的时候，|非常棒」：「非」漏给左段（spk2），帧级投票拉回右侧（spk1）。"""
    segs = [_seg(1086.5, 1089.62, "学，有在绿的时候，非", "spk2"),
            _seg(1089.62, 1090.3, "常棒。", "spk1")]
    words = [
        [_w("学", 1086.50, 1086.85), _w("，", 1086.85, 1086.85),
         _w("有", 1086.85, 1087.33), _w("在", 1087.33, 1087.71),
         _w("绿", 1087.71, 1088.58), _w("的", 1088.58, 1088.84),
         _w("时", 1088.84, 1089.05), _w("候", 1089.05, 1089.57),
         _w("，", 1089.57, 1089.57), _w("非", 1089.57, 1089.67)],
        [_w("常", 1089.67, 1090.15), _w("棒", 1090.15, 1090.31), _w("。", 1090.31, 1090.31)],
    ]
    probs = _probs_two_slots(active_b_from=1089.60, n_frames=110000)
    st = snap_label_boundaries_nemotron(segs, words, probs)
    assert st.moved == 1
    assert "".join(w["text"] for w in words[0]).endswith("的时候，")
    assert "".join(w["text"] for w in words[1]) == "非常棒。"


def test_nemotron_keeps_consistent_boundary():
    """帧级投票与当前分发一致：不动。"""
    segs = [_seg(10.0, 11.0, "请你", "spk1"), _seg(11.0, 12.0, "有在长的", "spk2")]
    words = [
        [_w("请", 10.0, 10.3), _w("你", 10.5, 10.9)],
        [_w("有", 11.0, 11.3), _w("在", 11.4, 11.6), _w("长的", 11.7, 12.0)],
    ]
    probs = _probs_two_slots(active_b_from=11.0, n_frames=1300)
    st = snap_label_boundaries_nemotron(segs, words, probs)
    assert st.moved == 0 and st.agree == 1
    assert segs[0].text == "请你" and segs[1].text == "有在长的"


def test_nemotron_abstains_on_flat_probs():
    """两路 slot 指派不出（概率平坦）：证据不足弃权。"""
    segs = [_seg(10.0, 10.5, "男同", "spk1"), _seg(10.5, 11.5, "学有在绿", "spk2")]
    words = [
        [_w("男", 10.0, 10.2), _w("同", 10.3, 10.49)],
        [_w("学", 10.5, 10.7), _w("有", 10.72, 10.9), _w("在", 10.92, 11.1)],
    ]
    probs = np.full((1200, 8), 0.3, dtype=np.float32)
    st = snap_label_boundaries_nemotron(segs, words, probs)
    assert st.moved == 0 and st.no_evidence == 1


def test_nemotron_char_stream_preserved():
    segs = [_seg(1085.8, 1086.5, "男同", "spk1"),
            _seg(1086.5, 1089.4, "学，有在绿", "spk2")]
    words = [
        [_w("男", 1085.85, 1086.03), _w("同", 1086.03, 1086.50)],
        [_w("学", 1086.50, 1086.85), _w("，", 1086.85, 1086.85),
         _w("有", 1086.85, 1087.33), _w("在", 1087.33, 1087.71)],
    ]
    before = "".join(w["text"] for ws in words for w in ws)
    probs = _probs_two_slots(active_b_from=1086.86, n_frames=110000)
    snap_label_boundaries_nemotron(segs, words, probs)
    after = "".join(w["text"] for ws in words for w in ws)
    assert before == after


def test_nemotron_absorbs_dead_zone_chars_to_nearest_active():
    """死区兜底：轻声跟读处八路全 ≈0（Nemotron 失明），紧贴边界的字按最近
    活动语音归属——老师语音到 1086.47 结束，学生 1088.40 才开始，中间的
    「学，」被吸到老师一侧（真源：1 男同学 / 2 有再绿的时候）。"""
    segs = [_seg(1085.8, 1086.5, "男同", "spk1"),
            _seg(1086.5, 1089.4, "学，有在绿", "spk2")]
    words = [
        [_w("男", 1085.85, 1086.03), _w("同", 1086.03, 1086.50)],
        [_w("学", 1086.50, 1086.85), _w("，", 1086.85, 1086.85),
         _w("有", 1086.85, 1087.33), _w("在", 1087.33, 1087.71)],
    ]
    n = 110000
    probs = np.full((n, 8), 0.02, dtype=np.float32)
    for f in range(n):
        t = f * 0.01
        if t < 1086.47:            # 老师说到「同」为止
            probs[f][0] = 0.95
        elif t >= 1088.40:         # 学生的轻声跟读 Nemotron 没听见
            probs[f][1] = 0.90
    st = snap_label_boundaries_nemotron(segs, words, probs)
    assert st.moved == 1
    assert "".join(w["text"] for w in words[0]) == "男同学，"
    assert "".join(w["text"] for w in words[1]) == "有在"


def test_nemotron_dead_zone_caps_absorption_at_two():
    """死区吸收每侧最多 2 个字：丙丁被吸给老师，戊己保持不表态。

    已知代价：若死区其实是"下一说话人的轻声起头"（真源里丙丁戊己都是学生的），
    前两个字会被误吸给前一人——帧级活动对这类场景本质上有歧义，只能靠
    ``max_absorb`` 限制损失，整体收益由真实数据评测（行级角色）裁决。
    """
    segs = [_seg(10.0, 10.5, "甲乙", "spk1"),
            _seg(10.5, 12.0, "丙丁戊己", "spk2")]
    words = [
        [_w("甲", 10.0, 10.2), _w("乙", 10.3, 10.45)],
        [_w("丙", 10.5, 10.7), _w("丁", 10.72, 10.9),
         _w("戊", 10.92, 11.1), _w("己", 11.12, 11.3)],
    ]
    n = 1300
    probs = np.full((n, 8), 0.02, dtype=np.float32)
    for f in range(n):
        t = f * 0.01
        if t < 10.45:              # 老师到「乙」为止
            probs[f][0] = 0.95
        elif t >= 11.40:           # 学生 0.95 s 后才开始，丙丁戊全在死区
            probs[f][1] = 0.90
    st = snap_label_boundaries_nemotron(segs, words, probs)
    assert st.moved == 1
    assert "".join(w["text"] for w in words[0]) == "甲乙丙丁"
    assert "".join(w["text"] for w in words[1]) == "戊己"
    assert st.words_moved == 2     # 上限生效：只吸收了紧贴边界的 2 个字


# ---------------------------------------------------------------------------
# 词完整性修复（P2 切分修正⑤）：merge.repair_split_words
# ---------------------------------------------------------------------------

from src.mtd.merge import repair_split_words


def test_repairs_split_word_fei_chang_bang():
    """「…非|常棒。」：边界切在 非常 内部，左尾碎片「非」并给后一人。"""
    segs = [_seg(1086.5, 1089.62, "学，有在绿的时候，非", "spk2"),
            _seg(1089.62, 1090.3, "常棒。", "spk1")]
    words = [
        [_w("学", 1086.5, 1086.85), _w("，", 1086.85, 1086.85),
         _w("有", 1086.85, 1087.33), _w("在", 1087.33, 1087.71),
         _w("绿", 1087.71, 1088.58), _w("的", 1088.58, 1088.84),
         _w("时", 1088.84, 1089.05), _w("候", 1089.05, 1089.57),
         _w("，", 1089.57, 1089.57), _w("非", 1089.57, 1089.67)],
        [_w("常", 1089.67, 1090.15), _w("棒", 1090.15, 1090.31),
         _w("。", 1090.31, 1090.31)],
    ]
    st = repair_split_words(segs, words)
    assert st.repaired == 1 and st.chars_moved == 1
    assert segs[0].text == "学，有在绿的时候，"
    assert segs[1].text == "非常棒。"
    assert "".join(w["text"] for w in words[0]).endswith("时候，")
    assert "".join(w["text"] for w in words[1]) == "非常棒。"


def test_repairs_split_word_lao_shi_hao():
    """「同学们好。老|师好，」：边界已落在 0.2 s 停顿上但切在 老师 内部。"""
    segs = [_seg(10.6, 11.7, "同学们好。老", "spk1"),
            _seg(11.9, 13.1, "师好，", "spk2")]
    words = [
        [_w("同", 10.6, 10.8), _w("学", 10.8, 11.0), _w("们", 11.0, 11.2),
         _w("好", 11.2, 11.4), _w("。", 11.4, 11.4), _w("老", 11.5, 11.7)],
        [_w("师", 11.9, 12.2), _w("好", 12.2, 12.6), _w("，", 12.6, 12.6)],
    ]
    st = repair_split_words(segs, words)
    assert st.repaired == 1
    assert segs[0].text == "同学们好。"
    assert segs[1].text == "老师好，"
    assert segs[1].start == 11.5   # 右段起点收到「老」的起点


def test_skips_when_left_does_not_end_with_punct():
    """真换人同形字（「好|好，谢谢」）：前一人去掉碎片后不以标点收尾 → 弃权。"""
    segs = [_seg(5.0, 6.0, "上课好", "spk1"), _seg(6.2, 8.0, "好，谢谢", "spk2")]
    words = [
        [_w("上", 5.0, 5.2), _w("课", 5.2, 5.4), _w("好", 5.6, 6.0)],
        [_w("好", 6.2, 6.5), _w("，", 6.5, 6.5), _w("谢", 6.6, 6.9),
         _w("谢", 6.9, 7.1)],
    ]
    st = repair_split_words(segs, words)
    assert st.repaired == 0
    assert segs[0].text == "上课好" and segs[1].text == "好，谢谢"


def test_skips_when_no_word_split():
    """边界落在两个词之间（词典切分不在词内）：不处理。"""
    segs = [_seg(1.0, 2.0, "上课了，", "spk1"), _seg(2.2, 3.5, "起立。", "spk2")]
    words = [
        [_w("上", 1.0, 1.2), _w("课", 1.2, 1.4), _w("了", 1.4, 1.6),
         _w("，", 1.6, 1.6)],
        [_w("起", 2.2, 2.5), _w("立", 2.5, 2.8), _w("。", 2.8, 2.8)],
    ]
    st = repair_split_words(segs, words)
    assert st.repaired == 0 and st.no_split == 1


def test_skips_fragment_longer_than_cap():
    """碎片 > max_move_chars（整段错标级别）：弃权不搬。"""
    segs = [_seg(1.0, 2.0, "中华人民共和国万", "spk1"),
            _seg(2.0, 3.5, "岁。", "spk2")]
    words = [
        [_w("中", 1.0, 1.1), _w("华", 1.1, 1.2), _w("人", 1.2, 1.3),
         _w("民", 1.3, 1.4), _w("共", 1.4, 1.5), _w("和", 1.5, 1.6),
         _w("国", 1.6, 1.7), _w("万", 1.7, 2.0)],
        [_w("岁", 2.0, 2.3), _w("。", 2.3, 2.3)],
    ]
    st = repair_split_words(segs, words, max_move_chars=2)
    assert st.repaired == 0 and st.skipped >= 1
    assert segs[0].text == "中华人民共和国万"


def test_char_stream_preserved_after_repair():
    """只搬碎片：两侧拼接后的字符流与修前完全一致（CER 不变的依据）。"""
    segs = [_seg(10.6, 11.7, "同学们好。老", "spk1"),
            _seg(11.9, 13.1, "师好，", "spk2")]
    words = [
        [_w("同", 10.6, 10.8), _w("学", 10.8, 11.0), _w("们", 11.0, 11.2),
         _w("好", 11.2, 11.4), _w("。", 11.4, 11.4), _w("老", 11.5, 11.7)],
        [_w("师", 11.9, 12.2), _w("好", 12.2, 12.6), _w("，", 12.6, 12.6)],
    ]
    before = "".join(w["text"] for ws in words for w in ws)
    repair_split_words(segs, words)
    after = "".join(w["text"] for ws in words for w in ws)
    assert before == after


# ---------------------------------------------------------------------------
# 跨原子句回退（P2 切分修正⑥）：merge.restore_cross_atom_utterances
# 复刻 118–128 s 真实病例：主链「连起来读一读。匆匆。」「匆匆再读。匆匆。」
# 两条 spk1 长句碾碎师生交替，「读一读」「读」被铺进纯静音区后分错原子。
# ---------------------------------------------------------------------------

from src.mtd.merge import restore_cross_atom_utterances


def _db(n: int = 1290, speech_ranges=()) -> "np.ndarray":
    """100 ms 能量帧：默认全静音 -60 dB，speech_ranges 里铺 -30 dB。"""
    arr = np.full(n, -60.0, dtype=np.float32)
    for a, b in speech_ranges:
        arr[int(a * 10):int(b * 10)] = -30.0
    return arr


def _cross_fixture(speech_ranges):
    """5 原子 + 分发后的字表/归属，返回 restore 调用所需全部入参。"""
    segs = [
        _seg(118.30, 120.13, "嗯，准", "spk1"),
        _seg(120.86, 122.13, "连起来", "spk1"),        # 分发后被碾剩「连起来」
        _seg(123.03, 124.53, "读一读。", "spk2"),      # 教师的「读一读」错进学生原子
        _seg(124.56, 126.13, "匆匆。匆匆再", "spk1"),  # 学生「匆匆」+ 教师「匆匆再」混一段
        _seg(126.36, 127.73, "读。匆匆。", "spk2"),    # 教师「读」错进学生原子
    ]
    orig = ["嗯，准", "连起来读一读", "匆匆", "匆匆再读", "匆匆"]
    words_spec = [
        # (text, start, end, atom, utt)
        ("嗯", 118.29, 118.76, 0, 0), ("准", 118.76, 119.47, 0, 0),
        ("连", 120.85, 121.43, 1, 1), ("起", 121.43, 121.88, 1, 1),
        ("来", 121.88, 122.38, 1, 1),
        ("读", 122.38, 123.64, 2, 1), ("一", 123.64, 123.85, 2, 1),
        ("读", 123.85, 124.54, 2, 1), ("，", 124.50, 124.53, 2, 1),
        ("匆", 124.54, 124.99, 3, 1), ("匆", 124.99, 125.39, 3, 1),
        ("。", 125.39, 125.39, 3, 1),
        ("匆", 125.41, 125.63, 3, 2), ("匆", 125.63, 125.90, 3, 2),
        ("再", 125.90, 126.04, 3, 2),
        ("读", 126.04, 126.45, 4, 2), ("。", 126.45, 126.45, 4, 2),
        ("匆", 126.45, 126.86, 4, 2), ("匆", 126.86, 126.91, 4, 2),
        ("。", 126.91, 126.91, 4, 2),
    ]
    seg_words = [[] for _ in segs]
    word_atom, word_utt = [], []
    for t, s, e, a, u in words_spec:
        seg_words[a].append(_w(t, s, e))
        word_atom.append(a)
        word_utt.append(u)
    return segs, seg_words, orig, word_atom, word_utt, _db(speech_ranges=speech_ranges)


SPEECH = [(118.4, 118.8), (119.4, 120.1), (120.9, 122.0), (123.2, 124.3),
          (124.6, 125.9), (126.5, 127.7)]


def test_restores_scrambled_exchange():
    """真实病例：两条跨标签主链句 + 铺进静音的字 → 4 个原子恢复为 MTD 原子文本。"""
    segs, seg_words, orig, wa, wu, fdb = _cross_fixture(SPEECH)
    st = restore_cross_atom_utterances(segs, seg_words, orig, wa, wu,
                                       frame_db=fdb, floor_db=-60.0)
    assert st.utts_cross == 2 and st.regions == 1
    assert st.atoms_restored == 4 and st.atoms_cleared == 0
    assert [s.text for s in segs] == ["嗯，准", "连起来读一读", "匆匆", "匆匆再读", "匆匆"]
    assert [s.label for s in segs] == ["spk1", "spk1", "spk2", "spk1", "spk2"]
    assert seg_words[1] == [] and seg_words[4] == []   # 恢复的原子不带字级时间


def test_no_trigger_when_all_words_voiced():
    """字都铺在真语音上（能量有声）：同样跨标签也不触发（分发本来就没错）。"""
    full = [(118.0, 128.0)]
    segs, seg_words, orig, wa, wu, fdb = _cross_fixture(full)
    st = restore_cross_atom_utterances(segs, seg_words, orig, wa, wu,
                                       frame_db=fdb, floor_db=-60.0)
    assert st.utts_cross == 0
    assert segs[2].text == "读一读。"   # 保持分发结果


def test_no_trigger_for_single_word_group():
    """少数派组只有 1 个字（句尾称呼斜出）：即使该字铺在静音里也不触发。"""
    segs, seg_words, orig, wa, wu, fdb = _cross_fixture(SPEECH)
    # utt1 落在 atom2 的字砍到只剩「读」（spk2 组 1 字）；
    # utt2 的静音字「读」也移除，并把「再」的字尾能量补上（125.9–126.04），
    # 保证全程除被砍的 utt1 外没有静音物证（标点字跳过不算）
    ranges = SPEECH + [(125.85, 126.10)]
    fdb2 = _db(speech_ranges=ranges)
    keep = [
            [("嗯", 118.29, 118.76, 0, 0), ("准", 118.76, 119.47, 0, 0),
             ("连", 120.85, 121.43, 1, 1), ("起", 121.43, 121.88, 1, 1),
             ("来", 121.88, 122.38, 1, 1),
             ("读", 122.38, 123.64, 2, 1),
             ("匆", 124.54, 124.99, 3, 1), ("匆", 124.99, 125.39, 3, 1),
             ("。", 125.39, 125.39, 3, 1),
             ("匆", 125.41, 125.63, 3, 2), ("匆", 125.63, 125.90, 3, 2),
             ("再", 125.90, 126.04, 3, 2),
             ("。", 126.45, 126.45, 4, 2),
             ("匆", 126.45, 126.86, 4, 2), ("匆", 126.86, 126.91, 4, 2),
             ("。", 126.91, 126.91, 4, 2)]]
    seg_words = [[] for _ in segs]
    wa2, wu2 = [], []
    for t, s, e, a, u in keep[0]:
        seg_words[a].append(_w(t, s, e))
        wa2.append(a)
        wu2.append(u)
    st = restore_cross_atom_utterances(segs, seg_words, orig, wa2, wu2,
                                       frame_db=fdb2, floor_db=-60.0)
    assert st.utts_cross == 0
    assert segs[2].text == "读一读。"


def test_energy_guard_blocks_silent_atom():
    """MTD 原子文本存在但原子本身无语音能量（幻觉温床）：清空而非恢复。"""
    segs, seg_words, orig, wa, wu, fdb = _cross_fixture(SPEECH)
    # 把 atom3（匆匆再读）的能量抹成静音
    fdb[int(124.56 * 10):int(126.13 * 10)] = -60.0
    st = restore_cross_atom_utterances(segs, seg_words, orig, wa, wu,
                                       frame_db=fdb, floor_db=-60.0)
    assert st.atoms_restored == 3 and st.atoms_cleared == 1
    assert segs[3].text == ""          # 幻觉温床：清空
    assert segs[1].text == "连起来读一读" and segs[4].text == "匆匆"

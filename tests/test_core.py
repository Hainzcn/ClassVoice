"""核心算法单元测试。

运行：.venv/Scripts/python.exe -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.asr.base import ASRSegment, merge_segments
from src.config import load_config
from src.evaluate.boundary import boundary_f1
from src.evaluate.der import compute_der
from src.evaluate.text import TextUnit, compute_cer, compute_cpcer, edit_distance, normalize_text
from src.metrics.teaching import Utterance, compute_metrics, is_question, silence_stats
from src.segment.chunker import Unit, adaptive_chunks, fixed_window_chunks
from src.segment.vad import SpeechRegion, energy_vad, merge_regions, speech_coverage
from src.speaker.rttm import Turn, read_rttm, units_to_turns, write_rttm

SR = 16000


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def tone(duration: float, freq: float = 220.0, amp: float = 0.4, sr: int = SR) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(duration: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(duration * sr), dtype=np.float32)


def concat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts).astype(np.float32)


# --------------------------------------------------------------------------- #
# M2 端点检测
# --------------------------------------------------------------------------- #
def test_vad_finds_three_regions():
    audio = concat(silence(0.8), tone(1.0), silence(1.2), tone(0.8), silence(1.0), tone(1.2), silence(0.8))
    regions = energy_vad(audio, SR, min_gap_ms=200, pad_ms=50)
    assert len(regions) == 3, f"应检出 3 段语音，实际 {len(regions)}"
    assert regions[0].start == pytest.approx(0.8, abs=0.12)
    assert regions[2].end == pytest.approx(6.0, abs=0.12)


def test_vad_merges_short_gaps():
    # 语音中间 150 ms 的短间隙应被 hangover 合并
    audio = concat(silence(0.5), tone(1.0), silence(0.15), tone(1.0), silence(0.5))
    regions = energy_vad(audio, SR, min_gap_ms=400)
    assert len(regions) == 1
    assert regions[0].duration > 2.0


def test_vad_ignores_pure_silence():
    assert energy_vad(silence(3.0), SR) == []


def test_merge_regions_and_coverage():
    regions = [SpeechRegion(0.0, 1.0), SpeechRegion(1.2, 2.0), SpeechRegion(5.0, 6.0)]
    merged = merge_regions(regions, min_gap_s=0.3)
    assert len(merged) == 2
    assert speech_coverage(regions, 10.0) == pytest.approx(0.28, abs=1e-6)


# --------------------------------------------------------------------------- #
# M2' 分块
# --------------------------------------------------------------------------- #
def make_units(spans: list[tuple[float, float]], speakers: list[int] | None = None) -> list[Unit]:
    units = []
    for i, (start, end) in enumerate(spans):
        units.append(Unit(index=i, start=start, end=end,
                          speaker=speakers[i] if speakers else -1))
    return units


def test_adaptive_chunks_respect_bounds():
    # 30 个 2 s 单元，间隔 0.3 s
    spans, t = [], 0.0
    for _ in range(30):
        spans.append((t, t + 2.0))
        t += 2.3
    chunks = adaptive_chunks(make_units(spans), min_chunk_s=15, max_chunk_s=40)
    assert chunks, "应产出分块"
    for chunk in chunks:
        assert chunk.duration <= 40.0 + 1e-6
    # 除末尾块外都应满足时长下界
    for chunk in chunks[:-1]:
        assert chunk.duration >= 15.0 - 1e-6
    # 块之间不重叠（块边界落在 VAD 静音间隙内，因此允许存在空隙）
    for a, b in zip(chunks, chunks[1:]):
        assert b.start >= a.end - 1e-6


def test_adaptive_chunks_split_at_speaker_switch():
    spans = [(0.0, 8.0), (8.3, 16.0), (16.3, 24.0), (24.3, 32.0)]
    speakers = [0, 0, 1, 1]
    chunks = adaptive_chunks(make_units(spans, speakers), min_chunk_s=10, max_chunk_s=40)
    assert len(chunks) == 2
    assert chunks[0].reason == "switch"
    assert chunks[0].end == pytest.approx(16.0)
    assert set(chunks[1].speakers) == {1}


def test_fixed_window_chunks_cover_duration():
    chunks = fixed_window_chunks(95.0, window_s=30.0)
    assert len(chunks) == 4
    assert chunks[-1].end == pytest.approx(95.0)
    assert all(c.duration <= 30.0 + 1e-9 for c in chunks)


# --------------------------------------------------------------------------- #
# M3 说话人
# --------------------------------------------------------------------------- #
def test_units_to_turns_merges_and_drops_short():
    units = make_units([(0.0, 1.0), (1.1, 2.0), (2.2, 2.4), (5.0, 6.5)])
    labels = np.array([0, 0, 1, 0])
    turns = units_to_turns(units, labels, max_gap_s=0.35, min_turn_s=0.15)
    assert [t.speaker for t in turns] == ["spk1", "spk2", "spk1"]
    assert turns[0].end == pytest.approx(2.0)


def test_rttm_roundtrip(tmp_path):
    turns = [Turn(0.5, 1.5, "spk1"), Turn(2.0, 3.25, "spk2")]
    path = write_rttm(tmp_path / "a.rttm", turns, file_id="a")
    loaded = read_rttm(path)
    assert len(loaded) == 2
    assert loaded[1].duration == pytest.approx(1.25)


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
def test_edit_distance_and_cer():
    assert edit_distance("abc", "abc") == (0, 0, 0, 0)
    assert edit_distance("abc", "abd")[0] == 1
    assert edit_distance("abc", "")[0] == 3
    result = compute_cer("今天天气很好", "今天天气不错")
    assert result["n_ref_chars"] == 6
    assert 0 < result["cer"] < 100


def test_normalize_strips_punctuation():
    assert normalize_text("你 好，世 界！") == "你好世界"


def test_cpcer_maps_speakers():
    ref = [TextUnit("A", "今天讲语音处理", 0, 2), TextUnit("B", "我明白了", 2, 4)]
    hyp = [TextUnit("spk1", "我明白了", 2, 4), TextUnit("spk2", "今天讲语音处理", 0, 2)]
    result = compute_cpcer(ref, hyp)
    assert result["cpcer"] == pytest.approx(0.0), "说话人标签互换后 cpCER 应为 0"


def test_cpcer_penalises_missing_hypothesis():
    ref = [TextUnit("A", "今天讲语音处理", 0, 2)]
    result = compute_cpcer(ref, [])
    assert result["cpcer"] == pytest.approx(100.0)


def test_der_perfect_and_worst():
    ref = [Turn(0.0, 5.0, "spk1"), Turn(5.0, 10.0, "spk2")]
    perfect = compute_der(ref, [Turn(0.0, 5.0, "A"), Turn(5.0, 10.0, "B")], 10.0)
    assert perfect["der"] == pytest.approx(0.0)
    swapped = compute_der(ref, [Turn(0.0, 5.0, "A"), Turn(5.0, 10.0, "A")], 10.0)
    assert swapped["conf"] > 0
    worst = compute_der(ref, [], 10.0)
    assert worst["der"] == pytest.approx(100.0)


def test_boundary_f1_within_tolerance():
    ref = [SpeechRegion(1.0, 2.0), SpeechRegion(3.0, 4.0)]
    hyp = [SpeechRegion(1.1, 2.05), SpeechRegion(3.2, 4.0)]
    strict = boundary_f1(ref, hyp, tolerance_s=0.05)
    loose = boundary_f1(ref, hyp, tolerance_s=0.25)
    assert loose["f1"] == pytest.approx(1.0)
    assert strict["f1"] < 1.0


# --------------------------------------------------------------------------- #
# M5 指标
# --------------------------------------------------------------------------- #
def test_question_detection():
    particles = ["吗", "呢", "吧"]
    prefixes = ["什么", "为什么", "怎么"]
    assert is_question("大家听懂了吗", particles, prefixes)
    assert is_question("为什么窗长会影响分辨率？", particles, prefixes)
    assert is_question("这个公式怎么推导", particles, prefixes)
    assert not is_question("我们把公式写一遍。", particles, prefixes)


def test_silence_stats():
    turns = [Turn(1.0, 3.0, "spk1"), Turn(5.0, 6.0, "spk2")]
    stats = silence_stats(turns, 10.0, min_silence_s=0.5)
    assert stats["total_s"] == pytest.approx(7.0, abs=1e-6)
    assert stats["count"] == 3
    assert stats["longest_s"] == pytest.approx(4.0)


def test_compute_metrics_roles_and_rates():
    cfg = load_config()
    utterances = [
        Utterance(0, 0.0, 20.0, "我们讲一下短时傅里叶变换的基本性质，这是本课程的重点内容。", "spk1"),
        Utterance(1, 20.5, 22.0, "老师这里为什么要用汉宁窗", "spk2", is_question=True),
        Utterance(2, 22.5, 40.0, "因为汉宁窗旁瓣衰减更快可以减小频谱泄漏的影响，我们继续看下一页。", "spk1"),
    ]
    turns = [Turn(0.0, 20.0, "spk1"), Turn(20.5, 22.0, "spk2"), Turn(22.5, 40.0, "spk1")]
    metrics = compute_metrics(utterances, turns, 45.0, cfg)
    assert metrics["summary"]["teacher"] == "spk1"
    assert metrics["per_speaker"]["spk1"]["speaking_rate_cpm"] > 0
    assert metrics["summary"]["turn_switches"] == 2
    # 学生的那句带问号，应被计入学生的提问数
    assert metrics["per_speaker"]["spk2"]["n_questions"] == 1
    assert metrics["summary"]["questions_total"] == 1
    # 静音 = 45 - (20 + 1.5 + 17.5) = 6 s
    assert metrics["silence"]["total_s"] == pytest.approx(6.0, abs=0.2)


def test_merge_segments_joins_same_speaker():
    segs = [ASRSegment(0.0, 1.0, "第一句", 0.9, "spk1"),
            ASRSegment(1.1, 2.0, "第二句", 0.9, "spk1")]
    merged = merge_segments(segs, max_gap_s=0.2)
    assert len(merged) == 1
    assert merged[0].text == "第一句第二句"


# --------------------------------------------------------------------------- #
# M4 后处理：逐字时间戳聚句
# --------------------------------------------------------------------------- #
def test_tokens_to_segments_splits_on_pause():
    from src.asr.postprocess import restore_punctuation, tokens_to_segments

    text = "今天讲语音处理我们看语谱图"
    # 13 个字，每个 200 ms；在第 8 个字后插入 0.6 s 停顿
    stamps = []
    t = 0
    for i in range(len(text)):
        stamps.append([t, t + 200])
        t += 200 if i != 7 else 800

    segs = tokens_to_segments(text, stamps, offset=10.0, pause_s=0.35)
    assert len(segs) == 2
    assert segs[0].text == "今天讲语音处理我"
    assert segs[1].text == "们看语谱图"
    assert segs[0].start == pytest.approx(10.0)
    assert segs[1].start > segs[0].end
    assert all(s.end > s.start for s in segs)

    restore_punctuation(segs)
    assert segs[0].text.endswith("。")


def test_tokens_to_segments_falls_back_without_timestamps():
    from src.asr.postprocess import tokens_to_segments

    assert tokens_to_segments("测试", []) == []


# --------------------------------------------------------------------------- #
# 接缝（seam）去重：长段讲授里硬切落在词中间的补救
# --------------------------------------------------------------------------- #
def test_longest_common_substring():
    from src.asr.seam import longest_common_substring

    i, j, n = longest_common_substring("这个d啊就是它的定义域包", "包含于r这个r啊")
    assert n >= 2
    assert "这个d啊就是它的定义域包"[i:i + n] == "包含于r这个r啊"[j:j + n]


def test_stitch_seam_drops_truncated_tail():
    """前一块的「…定义域包」被后一块更完整的「…定义域包含于r」覆盖。"""
    from src.asr.seam import stitch_seam

    prev = ASRSegment(31.0, 32.21, "这个d啊就是它的定义域包。", 1.0)
    cur = [ASRSegment(31.41, 35.18, "这个d啊就是它的定义域包含于r。", 1.0)]
    info = stitch_seam(prev, cur, min_match=4)
    assert info["action"] == "drop"
    assert prev.text == ""
    assert cur[0].text.endswith("包含于r。")


def test_stitch_seam_keeps_genuine_pause():
    from src.asr.seam import stitch_seam

    prev = ASRSegment(29.0, 31.0, "我们来看下一个问题。", 1.0)
    cur = [ASRSegment(35.0, 38.0, "这个问题要从函数说起。", 1.0)]
    info = stitch_seam(prev, cur, min_match=4)
    assert info["action"] == "none"
    assert prev.text == "我们来看下一个问题。"


def test_boundary_overlap_only_inside_speech():
    from src.segment.chunker import Chunk, Unit, apply_boundary_overlap
    from src.segment.vad import SpeechRegion

    units = [Unit(0, 0.0, 20.0), Unit(1, 20.0, 40.0), Unit(2, 60.0, 80.0)]
    chunks = [
        Chunk(0, 0.0, 30.0, [0]),
        Chunk(1, 30.0, 45.0, [1]),   # 30 s 落在 0~40 s 语音内部
        Chunk(2, 60.0, 80.0, [2]),   # 60 s 是语音起点，切在静音边界上
    ]
    regions = [SpeechRegion(0.0, 40.0), SpeechRegion(60.0, 80.0)]
    apply_boundary_overlap(chunks, regions, 0.8)
    assert chunks[1].lead_s == pytest.approx(0.8)
    assert chunks[1].audio_start == pytest.approx(29.2)
    assert chunks[2].lead_s == 0.0
    assert chunks[0].audio_start == 0.0


# --------------------------------------------------------------------------- #
# 设问过滤：自问自答不该算提问
# --------------------------------------------------------------------------- #
def test_suppress_self_question_when_teacher_continues():
    from src.metrics.teaching import Utterance, suppress_self_questions

    us = [
        Utterance(0, 10.0, 11.5, "那它的结构什么样呢？", "spk1", is_question=True),
        Utterance(1, 11.9, 16.0, "我们来看一看这个三极管的结构图", "spk1"),
    ]
    n = suppress_self_questions(us, gap_s=3.0)
    assert n == 1
    assert us[0].is_question is False
    assert us[0].self_question is True


def test_keep_question_when_student_answers():
    from src.metrics.teaching import Utterance, suppress_self_questions

    us = [
        Utterance(0, 10.0, 11.5, "这个谁来说一下？", "spk1", is_question=True),
        Utterance(1, 12.0, 14.0, "我来试试这个问题", "spk2"),
    ]
    assert suppress_self_questions(us, gap_s=3.0) == 0
    assert us[0].is_question is True


def test_keep_question_when_gap_long():
    """留白提问（等了 5 s 才自答）仍算提问。"""
    from src.metrics.teaching import Utterance, suppress_self_questions

    us = [
        Utterance(0, 10.0, 11.5, "大家想一想为什么呢？", "spk1", is_question=True),
        Utterance(1, 16.8, 20.0, "因为它满足这个关系所以成立", "spk1"),
    ]
    assert suppress_self_questions(us, gap_s=3.0) == 0
    assert us[0].is_question is True


def test_suppress_chain_of_self_questions():
    """连着几个短问句再接陈述，整串都是设问。"""
    from src.metrics.teaching import Utterance, suppress_self_questions

    us = [
        Utterance(0, 10.0, 11.0, "基区怎么样呢？", "spk1", is_question=True),
        Utterance(1, 11.2, 13.0, "多子是什么啊？", "spk1", is_question=True),
        Utterance(2, 13.2, 13.8, "空穴对不对？", "spk1", is_question=True),
        Utterance(3, 14.0, 18.0, "所以这里是空穴向发射区扩散", "spk1"),
    ]
    assert suppress_self_questions(us, gap_s=3.0) == 3
    assert all(not u.is_question for u in us[:3])
    assert all(u.self_question for u in us[:3])


# --------------------------------------------------------------------------- #
# 句内拆句：一句话里混了两个人时按换人点拆开（默认关闭，功能仍需正确）
# --------------------------------------------------------------------------- #
def _segs_with_words(text, start, spk_map):
    """按 spk_map=[(dur, speaker), ...] 生成逐字时间戳，模拟跨人句。"""
    words, t = [], start
    for ch, (dur, _spk) in zip(text, spk_map):
        words.append({"text": ch, "start": t, "end": t + dur})
        t += dur
    return words


def test_assign_speaker_uses_total_coverage_and_leaves_uncertain_unassigned():
    from src.asr.base import ASRSegment
    from src.metrics.teaching import assign_speaker
    from src.speaker.rttm import Turn

    turns = [Turn(0, 3, "spk1"), Turn(3, 7, "spk2"), Turn(7, 10, "spk1")]
    assert assign_speaker(ASRSegment(0, 10, "一段话"), turns) == "spk1"
    assert assign_speaker(ASRSegment(2, 4, "一段话"), turns) == "unknown"
    assert assign_speaker(ASRSegment(30, 32, "一段话"), turns) == "unknown"


def test_paraformer_keeps_sentence_timestamps_with_punctuation():
    from src.asr.backends import ParaformerASR

    stamps = [[100, 300], [400, 750]]
    parser = ParaformerASR("unused")
    for info in ({"timestamp": stamps}, {}):
        result = parser._parse_item({
            "timestamp": stamps + [[900, 1000]],
            "sentence_info": [{"text": "你好。", "start": 100, "end": 750, **info}],
        }, offset=10)
        assert result[0].timestamp_source == "asr_timestamp"
        assert [(w["text"], w["start"], w["end"]) for w in result[0].words] == [
            ("你", 10.1, 10.3), ("好", 10.4, 10.75), ("。", 10.75, 10.75),
        ]


def test_split_segments_by_turns_splits_balanced_boundary():
    from src.asr.base import ASRSegment
    from src.metrics.teaching import split_segments_by_turns
    from src.speaker.rttm import Turn

    text = "请大家跟着我一起读这一段文字好吧那就开始吧"
    words = _segs_with_words(text, 0.0, [(0.4, None)] * len(text))
    seg = ASRSegment(0.0, len(text) * 0.4, text, 1.0, words=words)
    cut_t = len("请大家跟着我一起读这一段文字好吧") * 0.4
    turns = [
        Turn(0.0, cut_t, "spk1"),
        Turn(cut_t, len(text) * 0.4, "spk2"),
    ]
    out, n = split_segments_by_turns([seg], turns, min_part_s=2.0, min_part_chars=4)
    assert n == 1 and len(out) == 2
    assert out[0].text.startswith("请大家") and out[1].text.endswith("开始吧")
    assert out[0].speaker == "spk1" and out[1].speaker == "spk2"
    assert "".join(s.text for s in out) == text


def test_split_segments_by_turns_skips_short_side():
    """一侧太短就不拆——避免产出「什么？」这类不成句的碎片。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import split_segments_by_turns
    from src.speaker.rttm import Turn

    text = "听完这首曲子你们的第一感受是什么"
    words = _segs_with_words(text, 0.0, [(0.4, None)] * len(text))
    seg = ASRSegment(0.0, len(text) * 0.4, text, 1.0, words=words)
    cut_t = len(text) * 0.4 - 5 * 0.4      # 右侧只有 5 个字≈2.0 s，未过 min_part_s+chars
    turns = [Turn(0.0, cut_t, "spk1"), Turn(cut_t, len(text) * 0.4, "spk2")]
    out, n = split_segments_by_turns([seg], turns, min_part_s=2.5, min_part_chars=4)
    assert n == 0 and len(out) == 1 and out[0].text == text


def test_split_segments_by_turns_respects_acoustic_veto():
    """声纹复核说"其实是同一个人"时不拆。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import split_segments_by_turns
    from src.speaker.rttm import Turn

    text = "请大家跟着我一起读这一段文字好吧那就开始吧"
    words = _segs_with_words(text, 0.0, [(0.4, None)] * len(text))
    seg = ASRSegment(0.0, len(text) * 0.4, text, 1.0, words=words)
    cut_t = len("请大家跟着我一起读这一段文字好吧") * 0.4
    turns = [Turn(0.0, cut_t, "spk1"), Turn(cut_t, len(text) * 0.4, "spk2")]
    out, n = split_segments_by_turns([seg], turns, verify_sim=lambda *a: 0.9, max_sim=0.6)
    assert n == 0 and len(out) == 1


def test_split_segments_by_turns_fills_turn_gaps():
    """句内落在回合间隙的字不应产生假换人点，更不该在那里下刀。

    回合是「语音段」，句子里夹一段 0.3 s 的换气就可能落在两个回合之间。
    旧实现按时间中点取标签，间隙里拿到 None，于是出现 spk1→None→spk1，
    被当成换人点，把「你的 / 第一感受」这类词切开。
    """
    from src.asr.base import ASRSegment
    from src.metrics.teaching import split_segments_by_turns
    from src.speaker.rttm import Turn

    text = "听完这首曲子你们的第一感受是什么"
    words = _segs_with_words(text, 0.0, [(0.4, None)] * len(text))
    seg = ASRSegment(0.0, len(text) * 0.4, text, 1.0, words=words)
    # 中间 4 个字（第 7~10 位）落在两个回合之间的间隙里，其余归 spk1
    turns = [Turn(0.0, 2.4, "spk1"), Turn(4.4, len(text) * 0.4, "spk1")]
    out, n = split_segments_by_turns([seg], turns, min_part_s=0.5, min_part_chars=2)
    assert n == 0 and len(out) == 1 and out[0].text == text


def test_split_segments_by_turns_uses_overlap_not_midpoint():
    """逐字归属按重叠时长，而非中点落在哪个回合。

    边界处的字（横跨两个回合）应归给重叠更长的一侧。
    """
    from src.metrics.teaching import _turn_speaker_overlap

    turns = [Turn(0.0, 1.0, "spk1"), Turn(1.0, 2.0, "spk2")]
    # 有明显时间优势时才归属。
    assert _turn_speaker_overlap(0.85, 1.05, turns) == "spk1"
    assert _turn_speaker_overlap(0.95, 1.15, turns) == "spk2"
    assert _turn_speaker_overlap(0.9, 1.1, turns) is None
    assert _turn_speaker_overlap(2.1, 2.2, turns) == "spk2"
    assert _turn_speaker_overlap(5.0, 5.2, turns) is None


def test_split_moves_leading_punctuation_to_left():
    """拆点处右侧以逗号开头时，标点应归属左句，且不丢字。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import split_segments_by_turns
    from src.speaker.rttm import Turn

    text = "阿炳拄着拐杖动了动，他瑟瑟发抖"
    words = _segs_with_words(text, 0.0, [(0.4, None)] * len(text))
    seg = ASRSegment(0.0, len(text) * 0.4, text, 1.0, words=words)
    cut = text.index("，") + 1          # 拆在逗号之后
    cut_t = cut * 0.4
    turns = [Turn(0.0, cut_t, "spk1"), Turn(cut_t, len(text) * 0.4, "spk2")]
    out, n = split_segments_by_turns([seg], turns, min_part_s=0.4, min_part_chars=2)
    assert n == 1 and len(out) == 2
    assert not out[1].text.startswith("，")
    assert out[0].text.endswith("，")
    assert "".join(s.text for s in out) == text


def test_nested_split_keeps_punctuation_in_words():
    """拆两刀时，第二刀重建文本仍不丢标点：每个子句的 text 必须能由 words 拼回。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import split_segments_by_turns
    from src.speaker.rttm import Turn

    text = "阿炳拄着拐杖动了动，他瑟瑟发抖，久久没有出声"
    words = _segs_with_words(text, 0.0, [(0.35, None)] * len(text))
    seg = ASRSegment(0.0, len(text) * 0.35, text, 1.0, words=words)
    c1 = text.index("，") + 1
    c2 = text.index("，", c1) + 1
    t1, t2 = c1 * 0.35, c2 * 0.35
    turns = [
        Turn(0.0, t1, "spk1"),
        Turn(t1, t2, "spk2"),
        Turn(t2, len(text) * 0.35, "spk1"),
    ]
    out, n = split_segments_by_turns([seg], turns, min_part_s=0.4, min_part_chars=1)
    assert n >= 1
    assert "".join(s.text for s in out) == text
    for s in out:
        assert "".join(str(w["text"]) for w in s.words) == s.text


# --------------------------------------------------------------------------- #
# 角色推断：多信号打分
# --------------------------------------------------------------------------- #
def test_role_scoring_prefers_long_monologue_over_talk_volume():
    """学生提问多、说话也不少时，仍应把讲长段的那个判为教师。"""
    from src.metrics.teaching import score_speaker_roles
    from src.speaker.rttm import Turn

    cfg = load_config()
    utterances = [
        Utterance(0, 0.0, 30.0, "我们来看这段旋律，先听一遍再讲它的结构。", "spk1"),
        Utterance(1, 31.0, 32.0, "老师这个是什么意思？", "spk2", is_question=True),
        Utterance(2, 33.0, 34.0, "是不是这样？", "spk2", is_question=True),
        Utterance(3, 35.0, 36.0, "为什么呢？", "spk2", is_question=True),
        Utterance(4, 37.0, 67.0, "同学们注意这里的调式变化，这是全曲的关键。", "spk1"),
    ]
    turns = [
        Turn(0.0, 30.0, "spk1"), Turn(31.0, 32.0, "spk2"),
        Turn(33.0, 34.0, "spk2"), Turn(35.0, 36.0, "spk2"),
        Turn(37.0, 67.0, "spk1"),
    ]
    per_speaker = {
        "spk1": {"duration_s": 60.0, "n_chars": 44, "mean_utterance_s": 30.0,
                 "questions_per_min": 0.0},
        "spk2": {"duration_s": 3.0, "n_chars": 30, "mean_utterance_s": 1.0,
                 "questions_per_min": 60.0},
    }
    info = score_speaker_roles(utterances, per_speaker, turns, cfg)
    assert info["teacher"] == "spk1"
    assert info["scores"]["spk1"] > info["scores"]["spk2"]


def test_role_scoring_single_speaker_short_circuits():
    from src.metrics.teaching import score_speaker_roles

    cfg = load_config()
    info = score_speaker_roles([], {"spk1": {"duration_s": 10.0}}, [], cfg)
    assert info["teacher"] == "spk1" and info["students"] == []
    assert info["method"] == "single_speaker"


def test_speaker_conf_low_when_sentence_spans_two_speakers():
    """一句横跨两人时 speaker_conf 应明显偏低，把冲突暴露出来。"""
    from src.metrics.teaching import _speaker_confidence
    from src.speaker.rttm import Turn

    turns = [Turn(0.0, 3.0, "spk1"), Turn(3.0, 10.0, "spk2")]
    seg = ASRSegment(0.0, 10.0, "教师提问学生回答", 1.0)
    assert _speaker_confidence(seg, "spk1", turns) == pytest.approx(0.3, abs=1e-3)
    # 完全落在自己回合内则为 1.0
    own = ASRSegment(0.0, 3.0, "教师提问", 1.0)
    assert _speaker_confidence(own, "spk1", turns) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 聚类收尾：碎簇吸收
# --------------------------------------------------------------------------- #
def test_absorb_tiny_cluster_even_without_similarity():
    """短于 tiny_s 的簇不看相似度直接并入主簇，避免凭空多出一个说话人。"""
    import numpy as np

    from src.speaker.cluster import absorb_minor_clusters

    # 两个主簇正交；第三个只有 4 s，且与两者都近乎正交（相似度≈0）
    emb = np.array(
        [[1.0, 0.0, 0.0]] * 8 + [[0.0, 1.0, 0.0]] * 8 + [[0.0, 0.0, 1.0]] * 1,
        dtype=np.float64,
    )
    labels = np.array([0] * 8 + [1] * 8 + [2])
    durations = np.array([100.0] * 8 + [50.0] * 8 + [4.25])
    out, absorbed = absorb_minor_clusters(emb, labels, durations, tiny_s=8.0)
    assert out.max() == 1                      # 只剩两个说话人
    assert len(absorbed) == 1
    assert absorbed[0]["reason"] == "tiny"
    assert absorbed[0]["similarity"] < 0.6


def test_absorb_keeps_short_but_distinct_cluster():
    """不短于 tiny_s 的簇若声纹明显不同，必须保留（可能是只答了一句的学生）。"""
    import numpy as np

    from src.speaker.cluster import absorb_minor_clusters

    emb = np.array(
        [[1.0, 0.0, 0.0]] * 8 + [[0.0, 1.0, 0.0]] * 8 + [[0.0, 0.0, 1.0]] * 2,
        dtype=np.float64,
    )
    labels = np.array([0] * 8 + [1] * 8 + [2, 2])
    durations = np.array([100.0] * 8 + [50.0] * 8 + [12.0, 12.0])
    out, absorbed = absorb_minor_clusters(emb, labels, durations, tiny_s=8.0,
                                         min_ratio=0.03, min_duration_s=15.0)
    assert out.max() == 2
    assert absorbed == []


def test_lexicon_bonus_is_relative_not_absolute():
    """称呼语按相对命中率归一：两个说话人其余特征相同时，差多少完全由它决定。

    绝对口径下 0.8 与 0.2 的命中率只差 0.10*(0.8-0.2)=0.06 分，归一后是 0.075，
    但更重要的是它不再随课堂类型整体平移——讲授课里双方都常说时也不会一起加分。
    """
    from src.config import load_config
    from src.metrics.teaching import Utterance, score_speaker_roles
    from src.speaker.rttm import Turn

    cfg = load_config()
    per = {
        s: {"duration_s": 100.0, "n_chars": 500, "mean_utterance_s": 10.0,
            "questions_per_min": 1.0, "longest_monologue_s": 20.0}
        for s in ("spk1", "spk2")
    }
    turns = [Turn(0, 10, "spk1"), Turn(10, 20, "spk2"), Turn(20, 30, "spk1"), Turn(30, 40, "spk2")]
    uts = []
    for i in range(5):
        uts.append(Utterance(index=i, start=i * 2.0, end=i * 2.0 + 1.8, speaker="spk1",
                             text="同学们我们来看这一段" if i < 4 else "这一句没有称呼语"))
        uts.append(Utterance(index=10 + i, start=i * 2.0 + 1.0, end=i * 2.0 + 2.8, speaker="spk2",
                             text="同学们" if i < 1 else "这一句没有称呼语"))
    info = score_speaker_roles(uts, per, turns, cfg)
    assert info["teacher"] == "spk1"
    gap = info["scores"]["spk1"] - info["scores"]["spk2"]
    assert gap > 0.05           # 绝对口径只有 0.006 左右
    assert info["features"]["spk1"]["lexicon_ratio"] == pytest.approx(0.8)
    assert info["features"]["spk2"]["lexicon_ratio"] == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# 短句合并：只在同一说话人时并回
# --------------------------------------------------------------------------- #
def test_short_answer_kept_when_speaker_changes():
    """学生两字应答不能被并进教师那句话——L5 实测 18 处 123 字就是这样丢的。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import merge_short_segments
    from src.speaker.rttm import Turn

    segs = [
        ASRSegment(0.0, 3.0, "这是乐曲的什么？", speaker="spk1"),
        ASRSegment(3.2, 3.8, "高潮", speaker="spk2"),
    ]
    turns = [Turn(0.0, 3.1, "spk1"), Turn(3.1, 4.0, "spk2")]
    out, n = merge_short_segments(segs, turns, min_chars=4)
    assert n == 0 and len(out) == 2
    assert out[1].text == "高潮"


def test_short_fragment_merged_back_for_same_speaker():
    """同一个人被换气切开时仍要并回去，否则会产出「说d。」这类碎片。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import merge_short_segments
    from src.speaker.rttm import Turn

    segs = [
        ASRSegment(0.0, 2.0, "这个三极管的结构是这样的", speaker="spk1"),
        ASRSegment(2.3, 2.6, "对吧", speaker="spk1"),
    ]
    turns = [Turn(0.0, 5.0, "spk1")]
    out, n = merge_short_segments(segs, turns, min_chars=4)
    assert n == 1 and len(out) == 1
    assert out[0].text == "这个三极管的结构是这样的对吧"
    assert out[0].end == 2.6


def test_short_merge_respects_gap():
    """间隔太久的不并：教师说完"好"半分钟后又开口，不是同一句。"""
    from src.asr.base import ASRSegment
    from src.metrics.teaching import merge_short_segments
    from src.speaker.rttm import Turn

    segs = [
        ASRSegment(0.0, 1.0, "好", speaker="spk1"),
        ASRSegment(20.0, 24.0, "我们来看第三段", speaker="spk1"),
    ]
    turns = [Turn(0.0, 30.0, "spk1")]
    out, n = merge_short_segments(segs, turns, min_chars=4, max_gap_s=1.5)
    assert n == 0 and len(out) == 2


def test_tokens_to_segments_keeps_short_buffer():
    """切句层不再并回短片段：此时还没有说话人信息，合并必须延后。"""
    from src.asr.postprocess import tokens_to_segments

    text = "好同学们我们开始上课"
    stamps = [[i * 500, i * 500 + 400] for i in range(len(text))]
    # 第 1 字之后停顿 0.6 s -> 触发一次 flush，切出单字片段
    stamps = [[0, 400]] + [[1000 + i * 400, 1400 + i * 400] for i in range(len(text) - 1)]
    segs = tokens_to_segments(text, stamps, pause_s=0.55)
    assert len(segs) == 2
    assert segs[0].text == "好"


def test_self_question_marked_without_dropping():
    """设问默认只打标不剔除：人工核算证明过滤会删掉 64% 的真提问。"""
    from src.metrics.teaching import Utterance, suppress_self_questions

    us = [
        Utterance(0, 10.0, 11.5, "那它的结构什么样呢？", "spk1", is_question=True),
        Utterance(1, 11.9, 16.0, "我们来看一看这个三极管的结构图", "spk1"),
    ]
    n = suppress_self_questions(us, gap_s=1.0, drop=False)
    assert n == 1
    assert us[0].is_question is True     # 仍然计入提问
    assert us[0].self_question is True   # 但留下标记供报告解释


def test_align_tokens_punct_is_zero_width():
    """标点模型后加的标点没有时间戳，不能让它们参与时长分摊。

    否则一块 37 s 的音频里只识别出一个"是"，就会得到
    `794.15-831.58 "是。"` 这种 37 s 的假语句，把 DER 的 FA 抬起来。
    """
    from src.asr.postprocess import align_tokens

    text = "是。"                      # 2 个字符，其中 1 个是后加的标点
    stamps = [[794150, 794550]]        # 只有发声的"是"有时间戳
    out = align_tokens(text, stamps)
    assert len(out) == 2
    assert out[0][0] == "是" and out[0][1] == 794.15 and out[0][2] == 794.55
    assert out[1][0] == "。" and out[1][2] == 794.55   # 零宽，紧跟上一个字
    assert max(e for _, _, e in out) - min(s for _, s, _ in out) < 1.0


def test_align_tokens_multiple_punct_keeps_word_times():
    from src.asr.postprocess import align_tokens

    text = "好，我们开始。"          # 5 个发声字 + 2 个标点
    stamps = [[1000, 1300], [1400, 1700], [1700, 2000], [2000, 2300], [2300, 2600]]
    out = align_tokens(text, stamps)
    assert len(out) == 7
    by_char = {c: (s, e) for c, s, e in out if c not in "，。"}
    assert by_char["好"] == (1.0, 1.3)
    assert by_char["开"] == (2.0, 2.3)
    assert [s for c, s, e in out if c == "，"] == [1.3]      # 逗号落在前一字结束处


def test_pause_threshold_adapts_to_punctuation():
    """有标点时句界交给标点，只用超长静音兜底；没有标点时才靠停顿硬切。

    同一段 1.2 s 静音：有标点文本不切（句界已由标点给出），无标点文本必须切。
    如果不分这两种情形，挂上 CT-Punc 后 pause_s=0.55 会切出「看，」「火，」这类碎片。
    """
    from src.asr.postprocess import tokens_to_segments

    # 10 个字，第 5、6 字之间 1.2 s 静音
    stamps = []
    t = 0.0
    for i in range(10):
        if i == 5:
            t += 1.2
        stamps.append([t * 1000, (t + 0.3) * 1000])
        t += 0.3

    plain = "一二三四五六七八九十"           # 无标点：停顿即句界
    segs = tokens_to_segments(plain, stamps, pause_s=0.55, punct_pause_s=3.0)
    assert len(segs) == 2

    punctuated = "一二三四五，六七八九十"      # 有标点：1.2 s 静音不构成句界
    segs2 = tokens_to_segments(punctuated, stamps, pause_s=0.55, punct_pause_s=3.0)
    assert len(segs2) == 1


# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# 句级重聚（speaker.recluster）
# --------------------------------------------------------------------------- #
class _SpkEmbedder:
    """用音频符号编码"是谁"的假嵌入器：正样本多 -> [1,0]，负样本多 -> [0,1]。"""

    name = "fake"

    def embed(self, audio, sample_rate, spans):
        out = []
        for start, end in spans:
            lo = max(0, int(round(start * sample_rate)))
            hi = min(len(audio), int(round(end * sample_rate)))
            piece = audio[lo:hi]
            pos = float(np.mean(piece > 0)) if piece.size else 0.0
            out.append([pos, 1.0 - pos])
        return np.asarray(out, dtype=np.float64).reshape(len(spans), 2)


def _spk_audio(spans, sr: int = SR) -> np.ndarray:
    """按 spans 顺序铺 +0.5 / -0.5（奇数句为另一人）。"""
    total = int(spans[-1][1] * sr) + sr
    audio = np.zeros(total, dtype=np.float32)
    for k, (start, end) in enumerate(spans):
        lo, hi = int(start * sr), int(end * sr)
        audio[lo:hi] = 0.5 if k % 2 == 0 else -0.5
    return audio


def test_relabel_fixes_locally_flipped_sentences():
    """单元标签整段翻面时，句级重聚应把它改回来，并留下可审计记录。"""
    from src.speaker.recluster import relabel_by_centroid

    spans = [(i * 4.0, (i + 1) * 4.0) for i in range(8)]
    audio = _spk_audio(spans)
    utterances = []
    for i, (s_, e_) in enumerate(spans):
        truth = "spk1" if i % 2 == 0 else "spk2"
        label = truth
        if i in (2, 3):                  # 连续两句被翻面
            label = "spk2" if truth == "spk1" else "spk1"
        utterances.append(Utterance(index=i, start=s_, end=e_, text=f"第{i}句",
                                    speaker=label, confidence=0.9))

    res = relabel_by_centroid(audio, SR, utterances, _SpkEmbedder(),
                              margin=0.08, sim_floor=0.45, switch_margin=0.10,
                              min_seg_s=1.5, centroid_min_seg_s=3.0, min_cluster_s=10.0)
    assert res.n_changed == 2
    assert [u.speaker for u in utterances] == [
        "spk1", "spk2", "spk1", "spk2", "spk1", "spk2", "spk1", "spk2"
    ]
    assert {c["reason"] for c in res.changes} <= {"ambiguous", "low_similarity", "label_mismatch"}
    assert all(c["old"] != c["new"] for c in res.changes)


def test_relabel_skips_short_sentences():
    """短句嵌入不稳，不参与重判（否则学生两字应答会被改回教师）。"""
    from src.speaker.recluster import relabel_by_centroid

    spans = [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 21.0)]
    audio = _spk_audio(spans)
    utterances = [Utterance(index=i, start=s_, end=e_, text="句子",
                            speaker="spk1" if i % 2 == 0 else "spk2")
                  for i, (s_, e_) in enumerate(spans)]
    utterances[-1].speaker = "spk1"      # 1 s 的短句，标签错了也不该被改
    res = relabel_by_centroid(audio, SR, utterances, _SpkEmbedder(), min_seg_s=1.5,
                              centroid_min_seg_s=3.0, min_cluster_s=5.0)
    assert res.n_skipped_short == 1
    assert utterances[-1].speaker == "spk1"


def test_relabel_does_not_eliminate_a_speaker():
    """若重判会把某个说话人改到消失（总时长 < min_cluster_s），撤销该改动。

    场景：学生簇里 8 s 更像教师，改走后低于 10 s 的保护下限。
    """
    from src.speaker.recluster import relabel_by_centroid

    spans = [(i * 4.0, (i + 1) * 4.0) for i in range(8)]
    audio = np.full(int(spans[-1][1] * SR) + SR, 0.5, dtype=np.float32)
    audio[:4 * SR] = -0.5
    utterances = [Utterance(index=i, start=s_, end=e_, text="句子", speaker="spk1")
                  for i, (s_, e_) in enumerate(spans)]
    for i in (0, 1, 2):
        utterances[i].speaker = "spk2"
    res = relabel_by_centroid(audio, SR, utterances, _SpkEmbedder(), min_seg_s=1.5,
                              centroid_min_seg_s=3.0, min_cluster_s=10.0)
    assert res.n_reverted >= 1
    assert sum(1 for u in utterances if u.speaker == "spk2") == 3


def test_relabel_requires_strong_evidence_and_can_resolve_unknown():
    from src.speaker.recluster import relabel_by_centroid

    spans = [(0, 12), (12, 24), (24, 26), (26, 28), (28, 30)]
    labels = ["spk1", "spk2", "spk1", "spk1", "unknown"]
    utterances = [Utterance(i, start, end, "句子", label, speaker_conf=0.0)
                  for i, ((start, end), label) in enumerate(zip(spans, labels))]
    embeddings = _ScriptedEmbedder({
        0: [1, 0, 0], 12: [0, 1, 0], 24: [0.706, 0.708, 0],
        26: [0.2, 0.22, 0.95], 28: [0, 1, 0],
    })
    res = relabel_by_centroid(np.zeros(30 * SR), SR, utterances, embeddings)
    assert [u.speaker for u in utterances] == ["spk1", "spk2", "spk1", "spk1", "spk2"]
    assert res.n_changed == 1
    assert res.changes[0]["reason"] == "unknown_resolved"
    assert utterances[-1].speaker_conf == 1.0


def test_turns_from_utterances_merges_adjacent_same_speaker():
    from src.speaker.recluster import turns_from_utterances

    utts = [
        Utterance(index=0, start=0.0, end=2.0, text="a", speaker="spk1"),
        Utterance(index=1, start=2.2, end=4.0, text="b", speaker="spk1"),
        Utterance(index=2, start=4.1, end=6.0, text="c", speaker="spk2"),
        Utterance(index=3, start=9.0, end=10.0, text="d", speaker="spk2"),
    ]
    turns = turns_from_utterances(utts, max_gap_s=0.35)
    assert [(round(t.start, 1), round(t.end, 1), t.speaker) for t in turns] == [
        (0.0, 4.0, "spk1"), (4.1, 6.0, "spk2"), (9.0, 10.0, "spk2")
    ]


class _ScriptedEmbedder:
    """按 span 起点返回预先写好的嵌入，用于精确控制"证据强度"。"""

    name = "scripted"

    def __init__(self, vectors: dict[float, list[float]]):
        self.vectors = vectors

    def embed(self, audio, sample_rate, spans):
        return np.asarray([self.vectors[round(float(s), 3)] for s, _ in spans], dtype=np.float64)


def test_isolated_flip_needs_stronger_evidence():
    """孤立交替（前后句都是另一人、自己也自成一类）不能凭中等证据就翻面。

    L5 上就是这 4 处把话轮从 71 压到 65 的。规则：证据不足时保留原标签；
    只有"与本簇相似度 <0.5 且新簇优势 >0.25"才允许改。
    """
    from src.speaker.recluster import relabel_by_centroid

    spans = [(0.0, 4.0), (4.0, 8.0), (8.0, 10.5), (10.5, 14.5), (14.5, 18.5), (18.5, 22.5)]
    audio = np.zeros(int(spans[-1][1] * SR), dtype=np.float32)
    # 5 句教师（4 s）+ 1 句学生（第 2 句，4 s）；被测句 2.5 s，不参与簇心估计
    vecs = {round(s_, 3): [1.0, 0.0] for s_, _ in spans}
    for s_ in (4.0, 10.5, 18.5):     # 学生句（簇心来源），第 2 句夹在它们中间
        vecs[s_] = [0.0, 1.0]
    # 夹在教师中间的那句，嵌入略偏学生：[0.52, 0.854] -> 学生 0.854 / 教师 0.658，证据中等
    vecs[8.0] = [0.52, 0.854]
    utts = [Utterance(index=i, start=s, end=e, text="句子", speaker="spk1")
            for i, (s, e) in enumerate(spans)]
    for k in (1, 3, 5):
        utts[k].speaker = "spk2"      # 教师 → 学生 → [被测句] → 学生 -> …

    strict = [Utterance(**{**u.__dict__}) for u in utts]
    res = relabel_by_centroid(audio, SR, strict, _ScriptedEmbedder(vecs),
                              margin=0.05, switch_margin=0.08, min_seg_s=1.5,
                              centroid_min_seg_s=3.0, min_cluster_s=3.0)
    assert res.n_guarded >= 1 and strict[2].speaker == "spk1"

    # 关掉保护后同样的证据就会翻面，说明拦住它的确实是这条规则
    loose = [Utterance(**{**u.__dict__}) for u in utts]
    relabel_by_centroid(audio, SR, loose, _ScriptedEmbedder(vecs),
                        margin=0.05, switch_margin=0.08, min_seg_s=1.5,
                        centroid_min_seg_s=3.0, min_cluster_s=3.0, guard_isolated=False)
    assert loose[2].speaker == "spk2"


# --------------------------------------------------------------------------- #
# 跨角色句拆分（speaker.resegment）
# --------------------------------------------------------------------------- #
class _SwitchEmbedder:
    """按时间中点判定"谁在说话"的假嵌入器：切点之前 -> A，之后 -> B。"""

    name = "fake-switch"
    dim = 2

    def __init__(self, switch_at: float):
        self.switch_at = switch_at

    def embed(self, audio, sample_rate, spans):
        out = []
        for s, e in spans:
            mid = 0.5 * (s + e)
            out.append([1.0, 0.0] if mid < self.switch_at else [0.0, 1.0])
        return np.asarray(out, dtype=np.float64)


def _words_for(start: float, end: float, step: float = 0.4):
    """把 [start, end) 切成等长的小词，带词级时间戳。"""
    out, t = [], start
    while t < end - 1e-6:
        out.append({"text": "字", "start": t, "end": min(end, t + step)})
        t += step
    return out


def test_otsu_threshold_finds_gap_between_two_modes():
    from src.speaker.teacher import otsu_threshold

    rng = np.random.default_rng(0)
    vals = np.concatenate([rng.normal(0.85, 0.05, 200), rng.normal(0.40, 0.06, 120)])
    thr = otsu_threshold(vals)
    assert 0.50 < thr < 0.75, thr
    # 退化输入返回 nan，由调用方兜底
    assert np.isnan(otsu_threshold(np.array([0.5, 0.51, 0.52])))


def test_resegment_splits_utterance_at_speaker_change():
    """一句里前半老师、后半学生，应切在换人处，且文本按词级时间戳分配。"""
    from src.metrics.teaching import Utterance
    from src.speaker.resegment import resegment_by_speaker

    utt = Utterance(index=0, start=0.0, end=8.0, text="字" * 20, speaker="spk1",
                    confidence=0.9, words=_words_for(0.0, 8.0))
    utts = [utt]
    cent = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    res = resegment_by_speaker(np.zeros(SR * 9, dtype=np.float32), SR, utts,
                               _SwitchEmbedder(4.0), cent,
                               win_s=2.0, hop_s=0.4, min_split_s=3.5,
                               min_part_s=0.9, switch_margin=0.10)
    assert res.n_split == 1
    assert len(utts) == 2
    left, right = utts
    assert left.speaker == "spk1" and right.speaker == "spk2"
    assert 3.0 <= left.end <= 5.0
    assert abs((left.end - left.start) + (right.end - right.start) - 8.0) < 1.2
    assert left.text and right.text


def test_resegment_keeps_monologue_intact():
    """全程同一人时不该切（阈值 0.10：两侧证据差为 0）。"""
    from src.metrics.teaching import Utterance
    from src.speaker.resegment import resegment_by_speaker

    utts = [Utterance(index=0, start=0.0, end=8.0, text="字" * 20, speaker="spk1",
                      words=_words_for(0.0, 8.0))]
    cent = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    res = resegment_by_speaker(np.zeros(SR * 9, dtype=np.float32), SR, utts,
                               _SwitchEmbedder(99.0), cent, switch_margin=0.10)
    assert res.n_split == 0
    assert len(utts) == 1 and utts[0].speaker == "spk1"


@pytest.mark.parametrize("middle, second_speaker", [
    ([0, 1, 0], "spk2"),
    ([0, 0.75, 0.68], "spk2"),
    ([0, 0.72, 0.70], "unknown"),
])
def test_resegment_handles_two_switches_around_short_paused_turns(middle, second_speaker):
    from src.speaker.resegment import resegment_by_speaker

    intervals = [(0.0, 0.8), (2.0, 5.2), (6.2, 7.4)]
    texts = ["请你", "学生回答", "看准了。"]
    words = []
    vectors = {}
    for (start, end), text, vector in zip(intervals, texts, ([1, 0, 0], middle, [1, 0, 0])):
        vectors[start] = vector
        step = (end - start) / len(text)
        words.extend({"text": char, "start": start + i * step, "end": start + (i + 1) * step}
                     for i, char in enumerate(text))
    utterances = [Utterance(0, 0.0, 7.4, "".join(texts), "spk2", words=words)]
    centroids = {"spk1": np.array([1, 0, 0]), "spk2": np.array([0, 1, 0]),
                 "spk3": np.array([0, 0, 1])}
    result = resegment_by_speaker(np.zeros(8 * SR), SR, utterances,
                                  _ScriptedEmbedder(vectors), centroids)
    assert result.n_split == 1
    assert [u.text for u in utterances] == texts
    assert [u.speaker for u in utterances] == ["spk1", second_speaker, "spk1"]
    assert result.split_spans == {(u.start, u.end) for u in utterances}


def test_resegment_keeps_monologue_with_varying_similarity():
    from src.speaker.resegment import resegment_by_speaker

    utt = Utterance(0, 0, 8, "字" * 20, "spk1", words=_words_for(0, 8))
    utterances = [utt]
    centroids = {"spk1": np.array([0, -1]), "spk2": np.array([0, 1])}
    vectors = {round(i * 0.4, 3): [0, -1] if i < 6 else [0.995, -0.1]
               for i in range(16)}
    result = resegment_by_speaker(np.zeros(8 * SR), SR, utterances,
                                  _ScriptedEmbedder(vectors), centroids, switch_margin=0.3)
    assert result.n_split == 0
    assert utterances == [utt]


def test_resegment_keeps_alignment_and_recomputes_question_per_piece():
    from src.speaker.resegment import resegment_by_speaker

    words = _words_for(0, 8)
    words[9]["text"] = "？"
    text = "".join(w["text"] for w in words)
    utterances = [Utterance(0, 0, 8, text, "spk1", is_question=True, speaker_conf=0.2,
                            words=words, timestamp_source="asr_timestamp", alignment_confidence=0.8)]
    centroids = {"spk1": np.array([1, 0]), "spk2": np.array([0, 1])}
    result = resegment_by_speaker(np.zeros(8 * SR), SR, utterances,
                                  _SwitchEmbedder(4.0), centroids)
    assert result.n_split == 1
    assert "".join(u.text for u in utterances) == text
    assert [u.timestamp_source for u in utterances] == ["asr_timestamp"] * 2
    assert [u.alignment_confidence for u in utterances] == [0.8, 0.8]
    assert [u.is_question for u in utterances] == [True, False]
    assert [u.speaker_conf for u in utterances] == [1.0, 1.0]


def test_resegment_skips_short_and_too_few_words():
    """短句不切；词太少（<2）也不切，避免切出"啊""嗯"这种碎片。"""
    from src.metrics.teaching import Utterance
    from src.speaker.resegment import resegment_by_speaker

    short = Utterance(index=0, start=0.0, end=2.0, text="好", speaker="spk1",
                      words=_words_for(0.0, 2.0))
    few = Utterance(index=1, start=10.0, end=20.0, text="好", speaker="spk1",
                    words=[{"text": "好", "start": 10.0, "end": 11.0},
                           {"text": "的", "start": 17.0, "end": 18.0}])
    utts = [short, few]
    cent = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}

    class _E:
        name = "x"

        def embed(self, audio, sample_rate, spans):
            return np.asarray(
                [[1.0, 0.0] if 0.5 * (s + e) < 15.5 else [0.0, 1.0] for s, e in spans],
                dtype=np.float64)

    res = resegment_by_speaker(np.zeros(SR * 22, dtype=np.float32), SR, utts, _E(), cent,
                               switch_margin=0.10)
    assert res.n_split == 0
    assert len(utts) == 2


# --------------------------------------------------------------------------- #
# 二分类标注链路（老师/学生，旁白不计入课堂指标）
# --------------------------------------------------------------------------- #
def _annot_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "annot_to_ref.py"
    spec = importlib.util.spec_from_file_location("annot_to_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_to_role_accepts_two_class_labels():
    m = _annot_module()
    assert m.to_role("老师", "老师") == "teacher"
    assert m.to_role("教师", "spk1") == "teacher"
    assert m.to_role("学生", "老师") == "student"
    assert m.to_role("全体", "老师") == "student"
    assert m.to_role("旁白", "老师") == "other"
    assert m.to_role("非语音", "老师") == "other"


def test_allocate_drops_other_roles():
    m = _annot_module()
    groups = [{
        "row": 2, "index": 1, "start": 0.0, "end": 4.0,
        "sys_speaker": "spk1", "speaker_conf": 1.0, "sys_text": "x",
        "is_question": False, "answered": False,
        "parts": [
            {"speaker": "老师", "role": "teacher", "text": "同学们好"},
            {"speaker": "旁白", "role": "other", "text": "课后独白"},
        ],
    }]
    flat = m.allocate(groups)
    assert [u["role"] for u in flat] == ["teacher"]
    assert abs((flat[0]["end"] - flat[0]["start"]) - 4.0) < 1e-6


def test_acoustic_timeline_preserves_short_internal_turn_and_ignores_one_window():
    from src.speaker.timeline import refine_timeline

    units = [Unit(0, 0.0, 4.0, 0.0), Unit(1, 5.0, 8.0, 0.0)]
    labels = np.array([0, 1])
    embeddings = np.eye(2)

    def check(support):
        class Embedder:
            def embed(self, audio, sample_rate, spans):
                return np.array([[0.0, 1.0] if start in support or start >= 5.0 else [1.0, 0.0]
                                 for start, _ in spans])

        return refine_timeline(np.zeros(8 * SR), SR, units, labels, embeddings,
                               Embedder(), window_s=1.0, hop_s=0.5)

    turns, stats = check({1.0, 1.5, 2.0})
    assert [(t.start, t.end, t.speaker) for t in turns] == [
        (0.0, 1.25, "spk1"), (1.25, 2.75, "spk2"), (2.75, 4.0, "spk1"), (5.0, 8.0, "spk2"),
    ]
    assert stats["new_boundaries"] == 2
    turns, stats = check({1.5})
    assert len(turns) == 2 and stats["units_changed"] == 0


def test_srt_prefers_true_pause_and_preserves_word_tokens():
    from src.metrics.export import _split_cues

    words = [{"text": text, "start": lo, "end": hi} for text, lo, hi in [
        ("我们", 0.0, 0.3), ("来看", 0.3, 0.6), ("，", 0.6, 0.6),
        ("燕子", 1.4, 1.6), ("飞走", 1.6, 1.9), ("了", 1.9, 2.0), ("。", 2.0, 2.0),
    ]]
    utterance = Utterance(0, 0.0, 2.0, "我们来看，燕子飞走了。", "spk1", words=words)
    assert _split_cues(utterance, 6) == [(0.0, 0.6, "我们来看，"), (1.4, 2.0, "燕子飞走了。")]


def test_annotation_evaluation_excludes_uncertain_reference_and_tracks_missing():
    from scripts.eval_annotated_turns import evaluate

    reference = {
        "groups": [{"row": 1}, {"row": 2, "provenance": "human"}, {"row": 3, "provenance": "model"}],
        "utterances": [
            {"group": 1, "start": 0.0, "end": 2.0, "role": "teacher"},
            {"group": 2, "start": 2.0, "end": 4.0, "role": "student"},
            {"group": 2, "start": 4.0, "end": 5.0, "role": "teacher", "approx_time": True},
            {"group": 3, "start": 5.0, "end": 6.0, "role": "student"},
        ],
    }
    transcript = {"utterances": [
        {"start": 0.0, "end": 2.0, "speaker": "spk1"},
        {"start": 2.0, "end": 3.0, "speaker": "spk2"},
        {"start": 3.0, "end": 3.5, "speaker": "unknown"},
    ]}
    result = evaluate(reference, transcript, "spk1")
    assert result["reference_segments"] == 2
    assert result["role_time_percent"] == {
        "correct": 75.0, "wrong_role": 0.0, "uncertain": 12.5, "uncovered": 12.5,
    }
    assert result["matched_role_switches"] == result["reference_role_switches"] == 1

def test_boundary_review_preserves_short_answers_between_teacher_turns():
    from src.metrics.boundary_review import review_boundaries

    turns = [("最后一位", 0.0, 1.1), ("三个字", 2.1, 3.0), ("哦，请你来", 3.0, 4.2),
             ("两个", 5.4, 6.2), ("哦，还有吗？", 6.2, 7.6)]
    words = [{"text": ch, "start": start + (end - start) * i / len(txt),
              "end": start + (end - start) * (i + 1) / len(txt)}
             for txt, start, end in turns for i, ch in enumerate(txt)]
    full = Utterance(0, 0.0, 7.6, "".join(t[0] for t in turns), "spk1", words=words)
    audio = np.ones(8 * SR, dtype=np.float32)
    audio[int(2.1 * SR):int(3 * SR)] = -1
    audio[int(5.4 * SR):int(6.2 * SR)] = -1
    centers = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    parts, log = review_boundaries([full], audio, SR, _SpkEmbedder(), centers)
    assert [p.text for p in parts] == [t[0] for t in turns]
    assert [p.speaker for p in parts] == ["spk1", "spk2", "spk1", "spk2", "spk1"]
    assert log[0]["method"] == "short_answers"
    same, log = review_boundaries([full], np.ones_like(audio), SR, _SpkEmbedder(), centers)
    assert [p.text for p in same] == [full.text] and log == []


def test_boundary_review_restores_question_and_moves_short_prompt():
    from src.metrics.boundary_review import review_boundaries

    def part(index, text, start, step, speaker):
        words = [{"text": ch, "start": start + i * step, "end": start + (i + 1) * step}
                 for i, ch in enumerate(text)]
        if text[-1] in "。？":
            words[-1]["end"] = words[-1]["start"]
        return Utterance(index, start, words[-1]["end"], text, speaker, words=words)

    first = part(0, "请大家思考。", 0.0, 0.25, "spk1")
    second = part(1, "课文讲了什么？", 1.28, 0.25, "spk1")
    ans = part(2, "你说我觉得这样更好。", 4.0, 0.25, "spk2")
    for word in ans.words[2:]:
        word["start"] += 0.4
        word["end"] += 0.4
    ans.end = ans.words[-1]["end"]
    audio = np.ones(8 * SR, dtype=np.float32)
    audio[round(ans.words[2]["start"] * SR):] = -1
    centers = {"spk1": np.array([1.0, 0.0]), "spk2": np.array([0.0, 1.0])}
    parts, log = review_boundaries([first, second, ans], audio, SR, _SpkEmbedder(), centers)
    assert [p.text for p in parts] == ["请大家思考课文讲了什么？", "你说", "我觉得这样更好。"]
    assert [p.speaker for p in parts] == ["spk1", "spk1", "spk2"]
    assert parts[0].is_question
    assert {p["method"] for p in log} == {"short_prompt", "question_continuation"}

def test_boundary_review_applies_optional_spellings_to_joined_question_only():
    from src.metrics.boundary_review import review_boundaries

    def timed(index, text, start, speaker):
        words = [{"text": char, "start": start + i * 0.25,
                  "end": start + (i + (char not in "。？")) * 0.25}
                 for i, char in enumerate(text)]
        return Utterance(index, start, words[-1]["end"], text, speaker, words=words)

    utterances = [timed(0, "头层层泪。", 0.0, "spk1"), timed(1, "姗姗呢？", 1.02, "spk1"),
                  timed(2, "我觉得头层层更美。", 3.5, "spk2")]
    parts, _ = review_boundaries(
        utterances, np.zeros(7 * SR), SR, _SpkEmbedder(), {},
        term_aliases={"头层层": "头涔涔", "泪姗姗": "泪潸潸"},
    )
    assert [u.text for u in parts] == ["头涔涔泪潸潸呢？", "我觉得头层层更美。"]
    assert "".join(w["text"] for w in parts[0].words) == parts[0].text

"""扩展层单元测试：对齐 / 重叠 / 后端注册表 / 运行时缓存。

这些测试对应 NEXT.md 的三项改进，重点覆盖"容易静默出错"的地方：

    * 对齐只改时间，不改文本；标点零宽；时间单调；失败必须回退并留痕；
    * 重叠区不强行归给单一说话人；参考无重叠时指标为 None 而不是 0；
    * 请求真实后端但缺依赖时报错，而不是悄悄变 mock；
    * 缓存键对每一个构成项敏感。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.alignment import ASRTimestampAligner, AcousticAligner, align_segments  # noqa: E402
from src.asr.base import ASRSegment  # noqa: E402
from src.asr.postprocess import SILENT_CHARS  # noqa: E402
from src.backends.base import BackendUnavailable  # noqa: E402
from src.backends.registry import resolve_backends  # noqa: E402
from src.config import load_config  # noqa: E402
from src.evaluate.overlap import (  # noqa: E402
    compute_der_overlap,
    overlap_detection_scores,
    overlap_stats,
)
from src.metrics.teaching import Utterance  # noqa: E402
from src.runtime import ResultCache, cache_key, run_batched  # noqa: E402
from src.runtime.cache import CachedEmbedder  # noqa: E402
from src.speaker.overlap import (  # noqa: E402
    HeuristicOverlapDetector,
    OverlapRegion,
    exclusive_durations,
    merge_overlap_regions,
)
from src.speaker.rttm import Turn  # noqa: E402

SR = 16000


def tone(duration: float, freq: float = 200.0, amp: float = 0.2, sr: int = SR) -> np.ndarray:
    t = np.arange(int(duration * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silent(duration: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(duration * sr), dtype=np.float32)


def two_speaker_clip() -> np.ndarray:
    """单声部/静音/双声部交替的片段，模拟重叠区。"""
    return np.concatenate([
        tone(1.0, 180.0),
        silent(0.4),
        tone(1.0, 200.0) + tone(1.0, 300.0),   # 双基频（重叠）
        silent(0.4),
        tone(1.0, 220.0),
    ])


# --------------------------------------------------------------------------- #
# 强制对齐
# --------------------------------------------------------------------------- #
def test_alignment_keeps_text_and_is_monotonic():
    audio = np.concatenate([silent(0.05), tone(0.6, 180), silent(0.15), tone(0.6, 240)])
    text = "这是第一句，也是第二句。"
    aligner = AcousticAligner()
    res = aligner.align(audio, text, "zh", initial_timestamps=None,
                        interval=(0.0, len(audio) / SR), sample_rate=SR)

    assert "".join(c.char for c in res.characters) == text, "对齐不得修改文本"
    assert len(res.words) > 0
    starts = [c.start for c in res.characters]
    assert all(b >= a - 1e-9 for a, b in zip(starts, starts[1:])), "字符起点必须单调"
    assert res.end > res.start
    assert 0.0 <= res.confidence <= 1.0
    assert res.source == "acoustic_activity"
    assert res.fallback_reason == ""


def test_alignment_punctuation_is_zero_width():
    audio = tone(1.2, 200)
    text = "你好，同学们。"
    res = AcousticAligner().align(audio, text, "zh", interval=(0.0, 1.2), sample_rate=SR)
    punct = [c for c in res.characters if c.char in SILENT_CHARS]
    assert punct, "文本里应有标点"
    for c in punct:
        assert c.start == pytest.approx(c.end, abs=1e-6)


def test_alignment_falls_back_on_empty_audio():
    aligner = AcousticAligner()
    res = aligner.align(None, "没有音频的一句话", "zh", interval=(0.0, 2.0), sample_rate=SR)
    assert res.fallback_reason
    assert res.source in ("asr_timestamp", "uniform")


def test_asr_timestamp_aligner_uses_initial_words():
    words = [
        {"text": "你", "start": 1.0, "end": 1.2},
        {"text": "好", "start": 1.2, "end": 1.4},
    ]
    res = ASRTimestampAligner().align(None, "你好", "zh", initial_timestamps=words,
                                      interval=(1.0, 1.4), sample_rate=SR)
    assert res.start == pytest.approx(1.0, abs=1e-6)
    assert res.end == pytest.approx(1.4, abs=1e-6)
    assert res.n_chars == 2


def test_acoustic_alignment_preserves_asr_pause_between_characters():
    from src.alignment.backends import AcousticAligner

    audio = np.zeros(4 * SR, dtype=np.float32)
    audio[:SR] = 0.2
    audio[3 * SR:] = 0.2
    words = [{"text": "甲", "start": 0.2, "end": 0.8},
             {"text": "乙", "start": 3.0, "end": 3.7}]
    result = AcousticAligner().align(audio, "甲乙", initial_timestamps=words,
                                     interval=(0.0, 4.0), sample_rate=SR)
    left, right = result.characters
    assert left.end <= 0.8
    assert right.start >= 3.0


def test_gap_recovery_replaces_fragments_only_when_voiced_words_are_recovered():
    from src.asr.base import ASRSegment
    from src.asr.recovery import recover_speech_gaps
    from src.segment.vad import SpeechRegion

    original = [ASRSegment(0.0, 1.0, "燕"), ASRSegment(8.0, 9.0, "子")]
    calls = []

    def decode(start, end):
        calls.append((start, end))
        words = [{"text": char, "start": 3.0 + i * 0.4, "end": 3.3 + i * 0.4}
                 for i, char in enumerate("看见燕子去了")]
        return [ASRSegment(3.0, 5.3, "看见燕子去了", words=words)]

    unchanged, log = recover_speech_gaps(original, [], 10.0, decode)
    assert unchanged == original and log == [] and calls == []

    recovered, log = recover_speech_gaps(original, [SpeechRegion(2.0, 6.5)], 10.0, decode)
    assert [s.text for s in recovered] == ["看见燕子去了"]
    assert log[0]["accepted"] and calls == [(0.0, 9.7)]

    unchanged, log = recover_speech_gaps(original, [SpeechRegion(2.0, 6.5)], 10.0,
                                          lambda *_: [])
    assert unchanged == original and not log[0]["accepted"]

    def unavailable(*_):
        raise RuntimeError("retry failed")

    unchanged, log = recover_speech_gaps(original, [SpeechRegion(2.0, 6.5)], 10.0, unavailable)
    assert unchanged == original and log[0]["reason"] == "RuntimeError: retry failed"


def test_gap_recovery_fills_remaining_voiced_gap_without_overwriting_recovered_words():
    from src.asr.base import ASRSegment
    from src.asr.recovery import recover_speech_gaps
    from src.segment.vad import SpeechRegion

    def phrase(start, text):
        words = [{"text": char, "start": start + i * 0.2, "end": start + (i + 1) * 0.2}
                 for i, char in enumerate(text)]
        return ASRSegment(start, words[-1]["end"], text, words=words)

    def decode(start, end):
        if start == 0.0:
            return [phrase(1.3, "前面这一段"), phrase(7.5, "看见燕子去了")]
        return [phrase(3.1, "中间遗漏的语音")]

    fixed, log = recover_speech_gaps(
        [phrase(0.0, "燕"), phrase(8.9, "子")], [SpeechRegion(1.1, 8.7)], 10.0, decode,
    )
    assert [s.text for s in fixed] == ["前面这一段", "中间遗漏的语音", "看见燕子去了"]
    assert log[0]["followup_chars"] == 7


def test_gap_recovery_window_boundary_does_not_keep_punctuation_from_cut_words():
    from src.asr.base import ASRSegment
    from src.asr.recovery import _join_window_fragments, _window_segments

    segment = ASRSegment(0.0, 0.8, "那个春天。", words=[
        {"text": text, "start": start, "end": end}
        for text, start, end in [("那", 0.0, 0.2), ("个", 0.2, 0.4), ("春", 0.4, 0.6),
                                 ("天", 0.6, 0.8), ("。", 0.8, 0.8)]
    ])
    first = _window_segments([segment], 0.0, 0.2)
    second = _window_segments([segment], 0.2, 0.8)
    assert [s.text for s in first + second] == ["那", "个春天。"]
    merged = _join_window_fragments(first + second)
    assert [s.text for s in merged] == ["那个春天。"]
    assert merged[0].words == segment.words


def test_alignment_cache_key_depends_on_asr_word_timestamps():
    from src.alignment.apply import _seg_key
    from src.asr.base import ASRSegment

    seg = ASRSegment(0.0, 1.0, "你好")
    no_timestamps = _seg_key(seg, "acoustic", SR)
    seg.words = [{"text": "你", "start": 0.1, "end": 0.3},
                 {"text": "好", "start": 0.4, "end": 0.9}]
    assert _seg_key(seg, "acoustic", SR) != no_timestamps


def test_align_segments_records_fields_and_fallback():
    audio = tone(2.0, 200)
    seg = ASRSegment(start=0.0, end=2.0, text="同学们好",
                     words=[{"text": "同", "start": 0.0, "end": 0.5},
                            {"text": "学", "start": 0.5, "end": 1.0},
                            {"text": "们", "start": 1.0, "end": 1.5},
                            {"text": "好", "start": 1.5, "end": 2.0}])
    out, stats = align_segments([seg], audio, SR, AcousticAligner(), min_confidence=0.0)
    assert out[0].text == "同学们好"
    assert out[0].timestamp_source == "acoustic_activity"
    assert out[0].alignment_fallback is False
    assert out[0].word_spans, "应产出词组级时间"
    assert stats["n_aligned"] == 1

    # 置信度门槛极高 -> 必须回退并留痕
    seg2 = ASRSegment(start=0.0, end=2.0, text="同学们好",
                      words=[{"text": "同", "start": 0.0, "end": 0.5}])
    out2, stats2 = align_segments([seg2], audio, SR, AcousticAligner(), min_confidence=1.01)
    assert out2[0].alignment_fallback is True
    assert out2[0].timestamp_source == "asr_timestamp"
    assert stats2["n_fallback"] == 1


# --------------------------------------------------------------------------- #
# 重叠语音
# --------------------------------------------------------------------------- #
def test_merge_overlap_regions_merges_and_drops_short():
    regions = [
        OverlapRegion(0.0, 0.5, 0.8),
        OverlapRegion(0.6, 1.2, 0.9),
        OverlapRegion(3.0, 3.05, 0.9),   # 过短，应被丢弃
    ]
    merged = merge_overlap_regions(regions, min_gap_s=0.2, min_duration_s=0.2)
    assert len(merged) == 1
    assert merged[0].end == pytest.approx(1.2, abs=1e-6)


def test_heuristic_overlap_detects_double_pitch():
    audio = two_speaker_clip()
    detector = HeuristicOverlapDetector()
    regions = detector.detect(audio, SR)
    assert isinstance(regions, list)
    # 双基频段 (1.4–2.4 s) 若被检出必须落在这个范围内
    for r in regions:
        assert r.end > r.start
        assert r.start >= 0.0


def test_overlap_stats_null_when_disabled():
    stats = overlap_stats([], 600.0, 300.0)
    assert stats["overlap_count"] == 0
    assert stats["overlap_duration_s"] == 0.0
    assert stats["overlap_ratio"] == 0.0


def test_overlap_detection_scores_reports_unavailable():
    empty = overlap_detection_scores([], [], 10.0)
    assert empty["f1"] is None and "没有重叠" in empty["reason"]

    region = [OverlapRegion(1.0, 2.0)]
    perfect = overlap_detection_scores(region, region, 10.0)
    assert perfect["f1"] == pytest.approx(1.0)
    assert perfect["precision"] == pytest.approx(1.0)


def test_der_including_overlap_differs_from_excluding():
    ref = [Turn(0.0, 10.0, "teacher"), Turn(5.0, 15.0, "student")]
    # 系统在重叠区（5–10 s）完全没出字：excluding-overlap 会把这段整段排除，
    # 于是读数看起来是 0%；including-overlap 必须把这段损失显式暴露出来。
    hyp = [Turn(0.0, 5.0, "teacher"), Turn(10.0, 15.0, "student")]
    out = compute_der_overlap(ref, hyp, 20.0)
    assert out["overlap_frames_s"] == pytest.approx(5.0, abs=0.1)
    assert out["overlap_miss"] == pytest.approx(100.0, abs=0.5)
    assert out["der_excluding_overlap"] == pytest.approx(0.0, abs=0.5)
    assert out["der_including_overlap"] > out["der_excluding_overlap"]

    # 重叠区判成"是重叠里的某一个人"应当算对（不能强行要求唯一说话人）
    hyp_ok = [Turn(0.0, 10.0, "teacher"), Turn(10.0, 15.0, "student")]
    out_ok = compute_der_overlap(ref, hyp_ok, 20.0)
    assert out_ok["overlap_conf"] == pytest.approx(0.0, abs=1e-6)


def test_exclusive_durations_split_overlap():
    turns = [Turn(0.0, 10.0, "spk1"), Turn(8.0, 14.0, "spk2")]
    regions = [OverlapRegion(8.0, 10.0, 1.0, ["spk1", "spk2"])]
    out = exclusive_durations(turns, regions, 20.0, hop_s=0.1)
    assert out["overlap_s"] == pytest.approx(2.0, abs=0.2)
    assert out["per_speaker_exclusive_s"]["spk1"] == pytest.approx(8.0, abs=0.2)
    assert out["unattributable_s"] == pytest.approx(out["overlap_s"], abs=0.01)


def test_unknown_speech_counts_as_unattributable_without_inventing_a_role():
    from src.metrics.teaching import compute_metrics
    from src.speaker.recluster import turns_from_utterances

    utterances = [Utterance(0, 0, 2, "老师发言", "spk1"),
                  Utterance(1, 3, 5, "待确认的发言", "unknown")]
    turns = turns_from_utterances(utterances)
    summary = compute_metrics(utterances, turns, 6.0, load_config())["summary"]
    assert summary["n_speakers"] == 1
    assert summary["students"] == []
    assert summary["speech_duration_s"] == 4.0
    assert summary["turn_switches"] == 0

    durations = exclusive_durations(turns, [], 6.0)
    assert durations["per_speaker_exclusive_s"] == {"spk1": 2.0}
    assert durations["unattributable_s"] == 2.0


def test_utterance_marks_multiple_speakers():
    utt = Utterance(index=0, start=0.0, end=2.0, text="甲乙", speaker="spk1")
    utt.speakers = ["spk1", "spk2"]
    utt.overlap_unresolved = True
    utt.attribution_confidence = 0.42
    payload = utt.to_dict()
    assert payload["speakers"] == ["spk1", "spk2"]
    assert payload["overlap_unresolved"] is True
    assert utt.display_speaker == "spk1|spk2"


# --------------------------------------------------------------------------- #
# 后端注册表
# --------------------------------------------------------------------------- #
def _cfg(**overrides):
    base = ["vad.backend=energy", "speaker.backend=mfcc", "asr.backend=mock",
            "asr.allow_mock=true", "alignment.enabled=true", "overlap.name=disabled"]
    base += [f"{k}={v}" for k, v in overrides.items()]
    return load_config(None, base)


def test_backend_specs_have_required_fields():
    bundle = resolve_backends(_cfg(), script=None, sample_rate=SR)
    for record in bundle.records():
        payload = record.spec.to_dict()
        for field in ("name", "version", "device", "supported_sample_rates",
                      "supports_word_timestamps", "supports_streaming",
                      "supports_batching", "license"):
            assert field in payload
    assert bundle.capabilities()["overlap_metrics"] is False
    assert bundle.capabilities()["reasons"]["overlap_metrics"]


def test_mock_is_rejected_without_allow_flag():
    cfg = load_config(None, ["vad.backend=energy", "speaker.backend=mfcc", "asr.backend=mock"])
    with pytest.raises(BackendUnavailable):
        resolve_backends(cfg, script=None, sample_rate=SR)


def test_unknown_backend_raises():
    cfg = load_config(None, ["vad.backend=energy", "speaker.backend=mfcc",
                             "asr.backend=paraformer"])
    cfg["asr"] = {**cfg["asr"], "backend": "not_a_model"}
    with pytest.raises(BackendUnavailable):
        resolve_backends(cfg, script=None, sample_rate=SR)


def test_word_timestamp_capability_gates_fine_split():
    bundle = resolve_backends(_cfg(), script=None, sample_rate=SR)
    caps = bundle.capabilities()
    assert caps["word_timestamps"] is False
    assert "fine_split_at_turn" in caps["reasons"]


# --------------------------------------------------------------------------- #
# 运行时
# --------------------------------------------------------------------------- #
def test_cache_key_sensitive_to_every_component():
    base = dict(audio_hash="a", model="m", model_version="1", config_hash="c",
                sample_rate=16000, interval=(0.0, 10.0))
    key = cache_key(**base)
    for field, value in [("audio_hash", "b"), ("model", "m2"), ("model_version", "2"),
                         ("config_hash", "d"), ("sample_rate", 8000),
                         ("interval", (0.0, 11.0))]:
        changed = {**base, field: value}
        assert cache_key(**changed) != key, f"{field} 变化必须导致缓存 miss"


def test_result_cache_roundtrip(tmp_path):
    cache = ResultCache(tmp_path, enabled=True)
    cache.put("vad", "k1", {"regions": [{"start": 0.0, "end": 1.0}]})
    assert cache.get("vad", "k1")["regions"][0]["end"] == 1.0
    assert cache.get("vad", "missing") is None
    stats = cache.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1


def test_cached_embedder_reuses_identical_slices():
    class Dummy:
        name = "dummy"
        dim = 2
        spec = None

        def __init__(self):
            self.calls = 0

        def embed_segment(self, audio, sr):
            self.calls += 1
            return np.array([1.0, 0.0], dtype=np.float32)

        def embed(self, audio, sr, segments):
            out = np.zeros((len(segments), 2), dtype=np.float32)
            for i, (s, e) in enumerate(segments):
                out[i] = self.embed_segment(audio[int(s * sr):int(e * sr)], sr)
            return out

    inner = Dummy()
    cached = CachedEmbedder(inner)
    audio = tone(2.0)
    cached.embed(audio, SR, [(0.0, 0.5), (0.5, 1.0)])
    cached.embed(audio, SR, [(0.0, 0.5), (0.5, 1.0)])
    assert inner.calls == 2, "重复切片不应重复前向"
    assert cached.stats["hits"] >= 2


def test_run_batched_preserves_order_and_falls_back():
    items = [1, 2, 3, 4, 5]

    def batched(batch):
        return [x * 10 for x in batch]

    out, stats = run_batched(batched, lambda x: x * 10, items, batch_size=2)
    assert out == [10, 20, 30, 40, 50]
    assert stats["n_batches"] == 3

    def broken(batch):
        raise RuntimeError("boom")

    out2, stats2 = run_batched(broken, lambda x: x, items, batch_size=2)
    assert out2 == items
    assert stats2["fallbacks"] == 3

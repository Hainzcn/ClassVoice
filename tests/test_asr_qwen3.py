"""Qwen3-ASR 后端（P2）的纯逻辑测试：分句、时间铺排、切窗、配置校验。

不加载权重：只测不依赖模型的部分，保证 CI 里不需要 1.5 GB 权重。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.asr.backends import Qwen3ASRBackend, _voiced_len
from src.config import load_config


def _backend(**kw) -> Qwen3ASRBackend:
    return Qwen3ASRBackend("unused", device="cpu", **kw)


def test_voiced_len_skips_punct():
    assert _voiced_len("你好，世界。") == 4
    assert _voiced_len("《匆匆》") == 2
    assert _voiced_len("") == 0


def test_sentences_split_on_end_punct():
    b = _backend()
    pieces = b._sentences("你好，世界。今天讲匆匆？好！")
    assert pieces == ["你好，世界。", "今天讲匆匆？", "好！"]


def test_sentences_merge_tiny_fragments():
    b = _backend(max_sentence_chars=40)
    # "对。"只有 1 个发声字，应并进上一句而不是单列
    assert b._sentences("大家一起读。对。") == ["大家一起读。对。"]


def test_sentences_split_long_clause():
    b = _backend(max_sentence_chars=6)
    pieces = b._sentences("一二三四，五六七八，九十")
    assert all(_voiced_len(p) <= 6 for p in pieces)
    assert "".join(pieces) == "一二三四，五六七八，九十"


def test_pack_allocates_monotonic_time_in_window():
    b = _backend()
    pieces = ["一二三四。", "五六。"]
    segs = b._pack(pieces, 10.0, 16.0)
    assert [s.text for s in segs] == pieces
    assert segs[0].start == pytest.approx(10.0)
    assert segs[-1].end == pytest.approx(16.0)
    assert segs[0].end <= segs[1].start + 1e-6
    assert all(s.words == [] for s in segs)


def test_pack_with_forced_words_consumes_by_char_count():
    b = _backend()
    words = [
        {"text": "一", "start": 10.1, "end": 10.3},
        {"text": "二", "start": 10.3, "end": 10.5},
        {"text": "三", "start": 20.0, "end": 20.2},
    ]
    segs = b._pack(["一二。", "三。"], 10.0, 21.0, words)
    assert [w["text"] for w in segs[0].words] == ["一", "二"]
    assert [w["text"] for w in segs[1].words] == ["三"]
    assert segs[0].timestamp_source == "forced_aligner"
    # 句界跟着字走，而不是按比例摊派
    assert segs[0].start == pytest.approx(10.1)
    assert segs[0].end == pytest.approx(10.5)
    assert segs[1].start == pytest.approx(20.0)


def test_windows_short_audio_single_window():
    b = _backend(max_window_s=30.0)
    audio = np.zeros(16000 * 20, dtype=np.float32)
    assert b._windows(audio, 16000) == [(0.0, pytest.approx(20.0))]


def test_windows_long_audio_cut_at_low_energy():
    b = _backend(max_window_s=10.0)
    sr = 16000
    audio = np.zeros(sr * 25, dtype=np.float32)
    # 12.0–12.6 s 留一段静音，切点应落在这里
    audio[: int(12.0 * sr)] = 0.1
    audio[int(12.0 * sr): int(12.6 * sr)] = 0.0
    audio[int(12.6 * sr):] = 0.1
    wins = b._windows(audio, sr)
    assert len(wins) >= 2
    assert wins[0][1] == pytest.approx(12.0, abs=0.25)
    assert wins[0][0] == 0.0 and wins[-1][1] == pytest.approx(25.0)


def test_asr_backend_enum_accepts_qwen3():
    cfg = load_config(None, ["asr.backend=qwen3_asr"])
    assert cfg.get_path("asr.backend") == "qwen3_asr"
    assert cfg.get_path("asr.qwen3_model")

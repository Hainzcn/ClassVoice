# -*- coding: utf-8 -*-
"""Nemotron 帧级分人的纯逻辑单测。

刻意不加载 379 MB 权重：推理正确性由 ``scripts/p3_diarize.py`` 的人工验收覆盖，
单测只锁住三件确定性的事——窗口怎么切、slot 怎么指派、概率怎么变成重叠区。
"""

from __future__ import annotations

import numpy as np

from src.config import Cfg
from src.speaker.nemotron import (
    NemotronDiarizer,
    assign_slots,
    role_masks,
    windows,
)
from src.speaker.overlap import (
    DisabledOverlapDetector,
    NemotronOverlapDetector,
    build_overlap,
)
from src.speaker.rttm import Turn


def _cfg(**overlap) -> Cfg:
    return Cfg({"overlap": {"name": "nemotron", **overlap}})


# --------------------------------------------------------------------------- #
# 窗口
# --------------------------------------------------------------------------- #
def test_windows_cover_tail_without_gap():
    sr, n = 16000, 16000 * 620
    out = windows(n, sr, 300.0, 290.0)
    assert out[0][0] == 0
    assert out[-1][1] == n                       # 覆盖到末尾
    for (a, b), (c, _) in zip(out, out[1:]):
        assert c <= b                            # 相邻窗有重叠、无空档


def test_windows_single_window_for_short_audio():
    assert windows(16000 * 10, 16000, 300.0, 290.0) == [(0, 160000)]


# --------------------------------------------------------------------------- #
# slot 指派
# --------------------------------------------------------------------------- #
def test_assign_slots_picks_teacher_and_student():
    probs = np.zeros((100, 8), np.float32)
    probs[:, 0] = 0.1
    probs[:60, 3] = 0.9      # teacher 在 slot 3
    probs[60:, 5] = 0.9      # student 在 slot 5
    t = np.zeros(100, bool)
    t[:60] = True
    s = np.zeros(100, bool)
    s[60:] = True
    i, j, margin = assign_slots(probs, t, s)
    assert (i, j) == (3, 5)
    assert margin > 0


def test_assign_slots_bails_out_when_role_too_short():
    """学生只有 2–3 字（<0.1 s）时不能拿嵌入式证据硬判，交给上一窗映射。"""
    probs = np.zeros((100, 8), np.float32)
    t = np.zeros(100, bool)
    t[:80] = True
    s = np.zeros(100, bool)
    s[80:85] = True          # 5 帧 = 0.05 s
    assert assign_slots(probs, t, s) == (-1, -1, 0.0)


# --------------------------------------------------------------------------- #
# 角色掩码
# --------------------------------------------------------------------------- #
def test_role_masks_split_by_teacher_id():
    turns = [Turn(0.0, 1.0, "spk1"), Turn(1.0, 2.0, "spk2")]
    t, s = role_masks(turns, 200, teacher="spk1")
    assert t[:100].all() and not t[100:].any()
    assert s[100:].all() and not s[:100].any()


def test_role_masks_defaults_to_longest_speaker():
    turns = [Turn(0.0, 3.0, "a"), Turn(3.0, 3.5, "b")]
    t, s = role_masks(turns, 400, teacher=None)
    assert t[:300].all()
    assert s[300:].sum() == 50


# --------------------------------------------------------------------------- #
# 重叠区
# --------------------------------------------------------------------------- #
def _diarizer(**kw) -> NemotronDiarizer:
    return NemotronDiarizer(model_dir="__none__", **kw)


def test_regions_from_splits_and_merges():
    d = _diarizer(thresh=0.5, min_duration_s=0.1, merge_gap_s=0.2)
    probs = np.zeros((500, 2), np.float32)
    probs[100:150] = 0.9      # 0.5 s 重叠
    probs[170:220] = 0.9      # 距上一段 0.2 s → 合并
    probs[400:410] = 0.9      # 0.1 s，恰好达到 min_duration
    out = d.regions_from(probs)
    assert len(out) == 2
    assert abs(out[0].start - 1.0) < 1e-6 and abs(out[0].end - 2.2) < 1e-6
    assert abs(out[1].duration - 0.1) < 1e-6


def test_regions_from_drops_shorter_than_min_duration():
    d = _diarizer(thresh=0.5, min_duration_s=0.1)
    probs = np.zeros((300, 2), np.float32)
    probs[100:105] = 0.9      # 0.05 s
    assert d.regions_from(probs) == []


def test_detect_without_turns_returns_empty_without_loading_model():
    """没有 turns 就无法把 slot 映射到角色——返回空，且不许为此加载权重。"""
    d = _diarizer()
    assert d.detect(np.zeros(16000, np.float32), 16000, turns=None) == []
    assert d._model is None


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def test_build_overlap_returns_nemotron_detector():
    det = build_overlap(_cfg(model="models/hf/Nemotron-3-Diarization"))
    assert isinstance(det, NemotronOverlapDetector)
    assert det.spec.name == "nemotron"
    assert det.spec.supported_sample_rates == (16000,)


def test_build_overlap_disabled_by_default():
    det = build_overlap(Cfg({"overlap": {}}))
    assert isinstance(det, DisabledOverlapDetector)


def test_build_overlap_passes_thresholds():
    det = build_overlap(_cfg(thresh=0.4, min_duration_s=0.05, win_s=120, hop_s=100))
    assert det._kwargs["thresh"] == 0.4
    assert det._kwargs["min_duration_s"] == 0.05
    assert det._kwargs["win_s"] == 120

"""历史结果浏览（``src/app/runs.py``）的单元测试。

这些测试全部基于临时目录里的假运行，不读真实 ``outputs/``：列表页一旦
被真实数据的变化牵着走，测试就会变脆，也跑不进 CI。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.app.runs import (  # noqa: E402
    _merge_turns,
    _kind_of,
    describe_run,
    discover_runs,
    load_run,
    transcript_rows,
)
from src.metrics.teaching import Utterance  # noqa: E402


def _make_run(root: Path, name: str, *, duration_s: float = 2400.0,
              audio: str = "data/lecture/L5_erquan.mp3",
              simulated: bool = False, n_utt: int = 2,
              with_transcript: bool = True) -> Path:
    """在 ``root/name`` 下造一次运行，字段与真实产物同名。"""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    metrics = {
        "summary": {
            "total_duration_s": duration_s,
            "n_utterances": n_utt,
            "n_speakers": 2,
            "teacher": "spk1",
        },
        "per_speaker": {"spk1": {"duration_s": duration_s * 0.6, "ratio_of_speech": 0.6}},
        "speaking_rate_series": [{"bin_start": 0.0, "bin_end": 30.0, "cpm": 120.0}],
        "meta": {
            "audio": audio,
            "duration_s": duration_s,
            "rtf": 0.078,
            "gpu_peak_mb": 3384,
            "simulated": simulated,
            "backends": {
                "vad": {"name": "fsmn"},
                "asr": {"name": "paraformer"},
                "speaker": {"name": "campplus"},
                "overlap": {"name": "disabled"},
            },
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    if with_transcript:
        transcript = {
            "meta": {"audio": audio},
            "utterances": [
                {"index": 0, "start": 0.5, "end": 3.0, "speaker": "spk1",
                 "text": "同学们好。", "confidence": 0.9, "is_question": False},
                {"index": 1, "start": 3.2, "end": 6.0, "speaker": "spk1",
                 "text": "今天讲二泉映月。", "confidence": 0.9, "is_question": False},
                {"index": 2, "start": 6.1, "end": 8.0, "speaker": "spk2",
                 "text": "老师我有一个问题。", "confidence": 0.8, "is_question": False,
                 "speakers": ["spk1", "spk2"], "overlap_unresolved": True},
            ],
        }
        (run_dir / "transcript.json").write_text(
            json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
        (run_dir / "transcript.srt").write_text("1\n", encoding="utf-8")
    return run_dir


def test_discover_finds_run_and_builds_label(tmp_path: Path):
    _make_run(tmp_path, "L5_reseg")
    runs = discover_runs(tmp_path)
    assert len(runs) == 1
    run = runs[0]
    assert run.lesson == "L5"
    assert run.minutes == 40.0
    assert "2 句" in run.label and "L5_reseg" in run.label  # 句数与目录都要能认出来
    assert run.teacher == "spk1"
    assert run.complete is True
    assert run.primary is True


def test_short_slice_is_not_complete(tmp_path: Path):
    _make_run(tmp_path, "chk_base", duration_s=600.0)
    run = discover_runs(tmp_path)[0]
    assert run.complete is False
    assert run.primary is False  # 调试运行连"完整"都不算


def test_simulated_and_app_runs_are_skipped(tmp_path: Path):
    _make_run(tmp_path, "L5_mock", simulated=True)
    _make_run(tmp_path, "app/L5_upload")
    assert discover_runs(tmp_path) == []


def test_experiment_kind_excluded_from_primary(tmp_path: Path):
    _make_run(tmp_path, "exp_E5_sensevoice")
    _make_run(tmp_path, "L5_reseg")
    runs = {r.rel: r for r in discover_runs(tmp_path)}
    assert runs["exp_E5_sensevoice"].kind == "experiment"
    assert runs["exp_E5_sensevoice"].primary is False
    assert runs["L5_reseg"].primary is True


def test_kind_of_matches_nested_dir(tmp_path: Path):
    assert _kind_of(("lecture_full", "L4")) == "main"
    assert _kind_of(("lecture", "L1_calc_c00")) == "main"
    assert _kind_of(("ab_split", "L5_on")) == "experiment"
    assert _kind_of(("tune_pause15", "L5")) == "debug"


def test_lesson_falls_back_to_dir_for_temp_audio(tmp_path: Path):
    """旧上传目录的音频是临时文件名，课程号只能从目录名取。"""
    _make_run(tmp_path, "L2_20261129_0039",
              audio=r"C:\Users\x\AppData\Local\Temp\csr_aecfafda.mp3")
    assert discover_runs(tmp_path)[0].lesson == "L2"


def test_lesson_falls_back_when_meta_has_no_audio(tmp_path: Path):
    """早期 MTD 实验没把 audio 写进 meta，目录名是唯一线索。"""
    _make_run(tmp_path, "l6_mtd_p1c", audio="")
    assert discover_runs(tmp_path)[0].lesson == "L6"


def test_load_run_restores_utterances_and_files(tmp_path: Path):
    run_dir = _make_run(tmp_path, "L5_reseg")
    view = load_run(run_dir)
    assert len(view.utterances) == 3
    assert isinstance(view.utterances[0], Utterance)
    assert view.utterances[0].text == "同学们好。"
    assert any(f.endswith("transcript.srt") for f in view.files)
    assert not any(f.endswith("chunks.json") for f in view.files)


def test_load_run_without_metrics_raises(tmp_path: Path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "empty")


def test_load_run_without_transcript_still_works(tmp_path: Path):
    run_dir = _make_run(tmp_path, "L5_notext", with_transcript=False)
    view = load_run(run_dir)
    assert view.utterances == []
    assert view.turns == []


def test_merge_turns_merges_same_speaker_and_keeps_overlap_apart():
    utts = [
        Utterance(index=0, start=0.0, end=2.0, text="a", speaker="spk1"),
        Utterance(index=1, start=2.2, end=4.0, text="b", speaker="spk1"),
        Utterance(index=2, start=4.1, end=6.0, text="c", speaker="spk2",
                  speakers=["spk1", "spk2"], overlap_unresolved=True),
    ]
    turns = _merge_turns(utts)
    assert len(turns) == 2
    assert (turns[0].start, turns[0].end) == (0.0, 4.0)
    assert turns[1].speaker == "spk1|spk2"


def test_merge_turns_splits_on_long_gap():
    utts = [
        Utterance(index=0, start=0.0, end=2.0, text="a", speaker="spk1"),
        Utterance(index=1, start=10.0, end=12.0, text="b", speaker="spk1"),
    ]
    assert len(_merge_turns(utts)) == 2


def test_transcript_rows_marks_overlap(tmp_path: Path):
    view = load_run(_make_run(tmp_path, "L5_reseg"))
    rows = transcript_rows(view)
    assert rows[2][3] == "spk1|spk2"
    assert rows[2][7] == "重叠"
    assert rows[0][7] == ""


def test_describe_run_reports_backends_and_path(tmp_path: Path):
    view = load_run(_make_run(tmp_path, "L5_reseg"))
    text = describe_run(view)
    assert "paraformer" in text
    assert "L5_erquan.mp3" in text
    assert "mock" not in text.lower()


def test_discover_sorted_by_mtime_desc(tmp_path: Path):
    import os
    import time

    old = _make_run(tmp_path, "L5_old")
    new = _make_run(tmp_path, "L5_new")
    now = time.time()
    os.utime(old / "metrics.json", (now - 1000, now - 1000))
    os.utime(new / "metrics.json", (now, now))
    assert [r.rel for r in discover_runs(tmp_path)] == ["L5_new", "L5_old"]


def test_discover_missing_root_returns_empty(tmp_path: Path):
    assert discover_runs(tmp_path / "nope") == []

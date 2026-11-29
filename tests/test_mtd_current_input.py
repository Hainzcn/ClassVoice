"""两遍分析须使用当前音频和同一时间轴，禁止借用其他课堂字源。"""
from pathlib import Path

import pytest

from src.config import load_config
from src.app.events import EventSink
import src.pipeline as main_pipeline
import src.mtd.pipeline as mtd_pipeline


@pytest.mark.parametrize("config_name", ["E13_mtd_p1c.yaml", "E14_mtd_p2.yaml"])
def test_generated_word_source_uses_current_uncropped_audio(tmp_path, monkeypatch, config_name):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / config_name,
                      ["mtd.align_run=", "mtd.overlap_stats=false"])
    audio = tmp_path / "different_classroom.wav"
    audio.write_bytes(b"test input")
    out = tmp_path / "run"
    captured = {}
    sink = EventSink("new_analysis", "two-pass-test")

    def generate_source(audio_path, source_cfg, source_dir, **kwargs):
        captured.update(audio=audio_path, cfg=source_cfg, source_dir=source_dir)
        kwargs["event_sink"].emit("asr_completed", stage="asr", progress=1.0, message="done")

    class StopBeforeModelLoading(Exception):
        pass

    def inspect_second_pass(audio_path, sr, **kwargs):
        assert audio_path == audio
        assert kwargs["trim"] is False
        raise StopBeforeModelLoading

    monkeypatch.setattr(main_pipeline, "run_pipeline", generate_source)
    monkeypatch.setattr(mtd_pipeline.audio_ops, "preprocess", inspect_second_pass)
    with pytest.raises(StopBeforeModelLoading):
        mtd_pipeline.run_mtd_pipeline(audio, cfg, out, event_sink=sink)
    assert captured["audio"] == audio
    assert captured["source_dir"] == out / "asr_source"
    assert captured["cfg"].get_path("mtd.enabled") is False
    assert captured["cfg"].get_path("semantic.enabled") is False
    assert captured["cfg"].get_path("preprocess.trim_silence") is False
    assert captured["cfg"].get_path("runtime.offload_after_use") is True
    assert cfg.get_path("mtd.align_run") in ("", None)
    assert any(e.kind == "source_asr_completed" for e in sink.events())

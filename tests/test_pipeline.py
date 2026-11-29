"""端到端集成测试：合成一段短课堂录音，跑通全链路并校验产物。

不用真实课堂数据：测试需要确定性输入，且不能依赖教师授权（PLAN 风险 P1）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config  # noqa: E402
from src.pipeline import load_script, run_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    import make_synthetic_classroom as gen

    out = tmp_path_factory.mktemp("synthetic")
    meta = gen.build(out, duration=60.0, n_speakers=3, snr_db=18.0, seed=3, name="lesson")
    return Path(meta["wav"]), meta


@pytest.fixture(scope="module")
def result(synthetic, tmp_path_factory):
    wav, meta = synthetic
    cfg = load_config(None, ["asr.backend=mock", "asr.allow_mock=true",
                             "vad.backend=energy", "speaker.backend=mfcc",
                             "punctuation.name=rule",
                             "enhance.mode=gated"])
    script = load_script(meta["script"])
    out = tmp_path_factory.mktemp("run")
    return run_pipeline(wav, cfg, out_dir=out, script=script, save_intermediate=True)


def test_artifacts_exist(result):
    for key in ("srt", "json", "csv", "metrics", "rttm", "chunks", "config"):
        assert Path(result.paths[key]).exists(), f"缺少产物 {key}"


def test_transcript_structure(result):
    payload = json.loads(Path(result.paths["json"]).read_text(encoding="utf-8"))
    assert payload["utterances"], "转写不应为空"
    for utt in payload["utterances"]:
        assert utt["end"] >= utt["start"]
        assert utt["speaker"].startswith("spk") or utt["speaker"] == "unknown"
        assert utt["text"]


def test_metrics_consistency(result):
    summary = result.metrics["summary"]
    assert 0.0 <= summary["speech_ratio"] <= 1.0
    assert summary["n_speakers"] >= 1
    total_ratio = sum(s["ratio_of_speech"] for s in result.metrics["per_speaker"].values())
    assert total_ratio == pytest.approx(1.0, abs=0.02)


def test_chunks_within_bounds(result):
    lo = 15.0
    hi = 40.0
    for chunk in result.chunks:
        assert chunk.duration <= hi + 1e-6
        # 末尾块可能短于下界
        if chunk is not result.chunks[-1]:
            assert chunk.duration >= lo - 1e-6


def test_mock_marked_simulated(result):
    assert result.meta["simulated"] is True


def test_rtf_recorded(result):
    assert result.timings["total_s"] > 0
    assert 0 < result.rtf < 10

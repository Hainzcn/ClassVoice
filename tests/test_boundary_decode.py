import numpy as np
import pytest

from src.asr.base import ASRSegment
from src.metrics.teaching import Utterance
from src.speaker.boundary_decode import _restore_tail, revise_speaker_seams


def test_seam_redecode_keeps_the_neighboring_boundary_when_ctc_overruns():
    revised = [{"text": "完", "start": 9.1, "end": 9.3},
               {"text": "成。", "start": 10.1, "end": 10.2}]
    original = [{"text": "成", "start": 9.6, "end": 10.0}]
    assert _restore_tail(revised, original, 10.0)
    assert revised[-1] == {"text": "成。", "start": 9.6, "end": 10.0}


@pytest.mark.parametrize("scenario", ["agree", "different_text", "independent_timing"])
def test_seam_redecode_requires_overlapping_token_agreement(scenario):
    def words(text, start, step):
        result = []
        for char in text:
            end = start if char in "，。" else round(start + step, 3)
            result.append({"text": char, "start": start, "end": end})
            start = end
        return result

    def segment(timed):
        text = "".join(w["text"] for w in timed)
        return ASRSegment(timed[0]["start"], timed[-1]["end"], text, words=timed)

    spoken = words("学生完整回答，好的，意思完全相同。", 0.8, 0.7)
    left = segment(spoken[:11])
    right = segment(spoken[11:])
    original = [
        Utterance(i, seg.start, seg.end, seg.text, speaker, words=seg.words)
        for i, (seg, speaker) in enumerate(zip((left, right), ("a", "b")))
    ]
    revised_windows = [spoken[:10], spoken[4:]]
    if scenario == "different_text":
        revised_windows[1] = words("答得名副其实。", 4.4, 0.7)
    elif scenario == "independent_timing":
        revised_windows[1] = [
            {**w, "start": w["start"] + 0.65, "end": w["end"] + 0.65}
            for w in revised_windows[1]
        ]
    calls = []

    def transcribe(start, end):
        calls.append((start, end))
        return [segment(revised_windows[0 if len(calls) == 1 else 1])]

    class Voices:
        def embed(self, audio, sample_rate, spans):
            return np.array([[max(0, min(5.0, end) - start), max(0, end - max(5.0, start))]
                             for start, end in spans])

    revised, log = revise_speaker_seams(
        original, [(left.start, right.end)], np.zeros(1600), 100, Voices(),
        {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}, transcribe,
        transcribe_ctc=(lambda *_: [segment(spoken)]) if scenario == "independent_timing" else None,
    )
    assert calls[0][1] > calls[1][0]
    if scenario == "different_text":
        assert revised == original
        assert log == []
        return
    assert [(u.speaker, u.text) for u in revised] == [
        ("a", "学生完整回答。"), ("b", "好的，意思完全相同。")
    ]
    assert revised[0].end == revised[1].start == 5.0
    assert log[0]["method"] == "speaker_seam_decode"
    assert revised[1].timestamp_source == ("sensevoice_ctc" if scenario == "independent_timing" else "asr_timestamp")

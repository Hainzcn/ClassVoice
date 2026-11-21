"""Revisit speaker seams inside a shared ASR hypothesis."""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np

from ..alignment.base import chars_from_words, group_words
from ..metrics.teaching import PUNCT, Utterance, is_question
from .embed import l2_normalize


def _has_speech(word: dict) -> bool:
    return bool(word["text"].strip(PUNCT))


def _fit_window(segments, reference: list[dict], *, left: bool) -> list[tuple[int, dict]] | None:
    """Map a window to the original voiced tokens, keeping its punctuation."""
    words = [word for segment in segments for word in segment.words]
    voiced = [(i, w) for i, w in enumerate(words) if _has_speech(w)]
    old = [w["text"].strip(PUNCT) for w in reference]
    new = [w["text"].strip(PUNCT) for _, w in voiced]
    if not new:
        return None
    # Use a contiguous match to anchor context at the edges. Only accept
    # replacements on a consistent token grid. Insertions/deletions are ambiguous
    # at a speaker seam and leave the original pair intact.
    match = SequenceMatcher(None, old, new, autojunk=False).find_longest_match()
    offset = match.a - match.b
    lo, hi = max(0, offset), min(len(old), len(new) + offset)
    if match.size < 4 or hi <= lo or (left and lo != 0) or (not left and hi != len(old)):
        return None
    differences = sum(old[i] != new[i - offset] for i in range(lo, hi))
    if differences > min(3, (hi - lo) // 8):
        return None
    mapped = []
    for i in range(lo, hi):
        j = i - offset
        index, word = voiced[j]
        end_index = voiced[j + 1][0] if j + 1 < len(voiced) else len(words)
        text = "".join(w["text"] for w in words[index:end_index]).rstrip()
        mapped.append((i, {**word, "text": text}))
    return mapped


def _restore_tail(words: list[dict], original: list[dict], next_start: float) -> bool:
    """Keep an unchanged suffix anchored if the new timestamps overrun a neighbor."""
    if words[-1]["end"] <= next_start:
        return True
    for i, (new, old) in enumerate(zip(reversed(words), reversed(original)), start=1):
        if new["text"].rstrip(PUNCT) != old["text"].rstrip(PUNCT) or old["end"] > next_start:
            return False
        new.update(start=old["start"], end=old["end"])
        if i < len(words) and words[-i - 1]["end"] <= new["start"]:
            return True
    return False


def _utterance(u: Utterance, words: list[dict], source, particles, prefixes) -> Utterance:
    # Split attached punctuation back into its own zero-width token.
    timed = []
    for word in words:
        spoken = word["text"].rstrip(PUNCT)
        timed.append({"text": spoken, "start": word["start"], "end": word["end"]})
        end = word["end"]
        timed.extend({"text": ch, "start": end, "end": end} for ch in word["text"][len(spoken):])
    text = "".join(w["text"] for w in timed)
    return replace(
        u, start=timed[0]["start"], end=timed[-1]["end"], text=text, words=timed,
        word_spans=[w.to_dict() for w in group_words(chars_from_words(timed, source=source))],
        timestamp_source=source, alignment_confidence=None, alignment_fallback=False,
        is_question=is_question(text, particles, prefixes), self_question=False,
    )


def _verified_stitch(left, right, reference, original_cut, acoustic_at, voice_contrast, ctc=None):
    a = dict(_fit_window(left, reference, left=True) or [])
    b = dict(_fit_window(right, reference, left=False) or [])
    independent = dict(_fit_window(ctc, reference, left=True) or []) if ctc else {}
    # Use CTC timing only where it represents the exact sequence returned
    # by the text decoders. This keeps its recognition errors out of the text.
    independent_timing = len(independent) == len(reference) and all(
        w["text"].rstrip(PUNCT) == independent[i]["text"].rstrip(PUNCT)
        for window in (a, b) for i, w in window.items()
    )
    if independent_timing:
        for window in (a, b):
            for i, w in window.items():
                w.update(start=independent[i]["start"], end=independent[i]["end"])
    shared = sorted(a.keys() & b.keys())
    candidates = []
    for edge in shared:
        if (edge == original_cut or min(edge, len(reference) - edge) < 2
                or edge - 1 not in a or edge - 1 not in b):
            continue
        if any(a[i]["text"].rstrip(PUNCT) != b[i]["text"].rstrip(PUNCT) for i in (edge - 1, edge)):
            continue
        times = [(words[edge - 1]["end"] + words[edge]["start"]) / 2 for words in (a, b)]
        if independent_timing:
            # CTC emissions bound a seam anywhere in the inter-token gap.
            if max(a[edge - 1]["end"] - acoustic_at, acoustic_at - a[edge]["start"]) > 0.6:
                continue
        elif abs(times[0] - times[1]) > 0.25 or max(abs(t - acoustic_at) for t in times) > 0.45:
            continue
        phrase_break = any(words[edge - 1]["text"][-1] in PUNCT for words in (a, b))
        if not phrase_break and min(words[edge]["start"] - words[edge - 1]["end"] for words in (a, b)) < 0.18:
            continue
        if a[edge - 1]["start"] >= b[edge]["start"] or a[edge - 1]["end"] > b[edge]["start"] + 0.06:
            continue
        candidates.append((float(np.mean(times)), edge))
    if not candidates:
        return None
    # Compare the voices of the tokens whose labels differ across candidate paths.
    # Broad flank embeddings can locate the change but blur short replies.
    lo, hi = min(i for _, i in candidates), max(i for _, i in candidates)
    spans = []
    for i in range(lo, hi):
        start = (a[i]["start"] + b[i]["start"]) / 2
        end = (a[i]["end"] + b[i]["end"]) / 2
        padding = max(0.0, (0.4 - (end - start)) / 2)
        spans.append((start - padding, end + padding))
    contrast = voice_contrast(spans) if spans else []
    prefix = np.r_[0.0, np.cumsum(contrast)]
    # The peak of the wide acoustic window is a coarse cue. With independent
    # CTC timing, the disputed tokens' voices can outweigh that cue.
    distance_weight = 0.25 if independent_timing else 0.5
    _, edge = min(candidates, key=lambda item: distance_weight * abs(item[0] - acoustic_at) - prefix[item[1] - lo])
    before = [dict(a[i]) for i in range(edge)]
    after = [dict(b[i]) for i in range(edge, len(reference))]
    before[-1]["end"] = min(before[-1]["end"], after[0]["start"])
    if before[-1]["text"][-1] not in "。？！.!?":
        before[-1]["text"] = before[-1]["text"].rstrip(PUNCT) + "。"
    # A stop at the end of the left decode can supply a clause break missing
    # from the right decode, if the longer context also contains a pause there.
    last_a = max(a)
    if edge <= last_a < len(reference) - 1:
        current, following = after[last_a - edge:last_a - edge + 2]
        if (a[last_a]["text"].endswith(("。", "！", "？"))
                and a[last_a]["text"].rstrip(PUNCT) == current["text"]
                and following["start"] - current["end"] >= 0.55):
            current["text"] += "，"
    return (before, after), "sensevoice_ctc" if independent_timing else "asr_timestamp"


def revise_speaker_seams(
    utterances: list[Utterance], source_spans, audio, sample_rate, embedder, centroids, transcribe,
    *, regions=(), transcribe_ctc=None, particles=None, prefixes=None,
) -> tuple[list[Utterance], list[dict]]:
    """Compare the current seam to local alternatives, then verify with two decodes.

    A shared ASR span signals an existing split made by speaker attribution,
    rather than independent recognitions meeting at an ASR chunk boundary.
    """
    revised = list(utterances)
    changes = []
    for i, (left, right) in enumerate(pairwise(utterances)):
        if revised[i] is not left or left.speaker == right.speaker:
            continue
        if left.speaker not in centroids or right.speaker not in centroids:
            continue
        if not (-0.06 <= right.start - left.end <= 2.0 and right.end - left.start <= 22.0):
            continue
        if not any(lo < left.end - 0.12 and hi > right.start + 0.12 for lo, hi in source_spans):
            continue
        if any(not u.words or "".join(w["text"] for w in u.words).strip() != u.text for u in (left, right)):
            continue
        left_tokens = [w for w in left.words if _has_speech(w)]
        right_tokens = [w for w in right.words if _has_speech(w)]
        if min(len(left_tokens), len(right_tokens)) < 4:
            continue
        # Outer anchors are independent of all proposed cuts. Verify their labels
        # against cluster centroids before using their voice as local evidence.
        current = (left.end + right.start) / 2
        window = 1.5
        lo = max(left.start + 2 * window, left.end - 2.3)
        hi = min(right.end - 2 * window, right.start + 2.3)
        if not lo < current < hi:
            continue
        anchors = [(lo - 2 * window, lo - window), (hi + window, hi + 2 * window)]
        samples = np.unique(np.r_[np.arange(lo, hi, 0.15), current, hi])
        sides = [(t - window, t) for t in samples] + [(t, t + window) for t in samples]
        vectors = l2_normalize(embedder.embed(audio, sample_rate, anchors + sides))
        anchor_scores = vectors[:2] @ np.stack([centroids[left.speaker], centroids[right.speaker]]).T
        if np.min(np.diag(anchor_scores) - np.diag(anchor_scores[:, ::-1])) < 0.12:
            continue
        direction = vectors[0] - vectors[1]
        left_gain, right_gain = (vectors[2:] @ direction).reshape(2, -1)
        right_gain = -right_gain
        scores = np.minimum(left_gain, right_gain) + (left_gain + right_gain) / 2
        best = int(np.argmax(scores))
        at = float(samples[best])
        old_score = float(scores[np.searchsorted(samples, current)])
        if (min(left_gain[best], right_gain[best]) < 0.13 or scores[best] < old_score + 0.20
                or abs(at - current) < 0.42):
            continue
        decode_start = left.start - 0.35
        # A long opening gap can be a timestamp attached to the preceding turn.
        # With a fresh VAD onset there, give the decoder an uncontaminated start.
        if left_tokens[1]["start"] - left_tokens[0]["end"] >= 0.8:
            for region in regions:
                if left_tokens[0]["end"] + 0.5 <= region.start <= left_tokens[1]["start"] + 0.2:
                    decode_start = region.start - 0.25
                    break

        def voice_contrast(spans):
            local = l2_normalize(embedder.embed(audio, sample_rate, spans)) @ vectors[:2].T
            return (local[:, 0] - local[:, 1]) / (0.10 + np.abs(local).sum(axis=1))

        stitch = None
        reference = left_tokens + right_tokens
        ctc = None
        if transcribe_ctc:
            try:
                ctc = transcribe_ctc(decode_start, right.end + 0.35)
            except RuntimeError:
                pass
        try:
            a = transcribe(decode_start, at + 1.0)
            for start in (at - window, at - window - 0.15):
                b = transcribe(start, right.end + 0.35)
                stitch = _verified_stitch(a, b, reference, len(left_tokens), at, voice_contrast, ctc)
                if stitch is not None:
                    break
        except RuntimeError:
            continue
        if stitch is None:
            continue
        stitch, timing_source = stitch
        previous_end = revised[i - 1].end if i else 0.0
        next_start = utterances[i + 2].start if i + 2 < len(utterances) else len(audio) / sample_rate
        first = stitch[0][0]
        if first["start"] < previous_end - 0.03 or first["end"] <= previous_end:
            continue
        if not _restore_tail(stitch[1], right_tokens, next_start):
            continue
        first["start"] = max(previous_end, first["start"])
        a, b = (_utterance(u, words, timing_source, particles, prefixes) for u, words in zip((left, right), stitch))
        revised[i:i + 2] = [a, b]
        changes.append({"method": "speaker_seam_decode", "at": b.start, "before_at": round(current, 3),
                        "acoustic_at": round(at, 3), "score_gain": round(float(scores[best]) - old_score, 3),
                        "timestamp_source": timing_source,
                        "before": [left.text, right.text],
                        "parts": [{"speaker": u.speaker, "text": u.text} for u in (a, b)]})
    return revised, changes

"""Repair transcript gaps that overlap detected speech using bounded ASR windows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

from ..segment.vad import SpeechRegion
from .base import ASRSegment
from .postprocess import SILENT_CHARS


def _n_chars(text: str) -> int:
    return sum(char not in SILENT_CHARS for char in text)


def _window_segments(segments: list[ASRSegment], start: float, end: float) -> list[ASRSegment]:
    """Keep timed words owned by this window's core; context can cross its edges."""
    out = []
    for segment in segments:
        words = []
        previous_kept = False
        for word in segment.words:
            lo, hi = float(word["start"]), float(word["end"])
            if not _n_chars(word["text"]):
                if previous_kept and start <= lo <= end:
                    anchor = words[-1]["end"]
                    words.append({**word, "start": anchor, "end": anchor})
                continue
            previous_kept = lo < end and hi > start and start <= (lo + hi) / 2 < end
            if previous_kept:
                words.append({**word, "start": max(lo, start), "end": min(hi, end)})
        if words:
            out.append(replace(
                segment, start=words[0]["start"], end=words[-1]["end"], words=words,
                text="".join(w["text"] for w in words).strip(), word_spans=[],
            ))
    return out


def _join_window_fragments(segments: list[ASRSegment]) -> list[ASRSegment]:
    """Join a clipped sentence continuation across adjacent recovery windows."""
    joined = []
    for segment in sorted(segments, key=lambda s: s.start):
        if (joined and joined[-1].text[-1] not in "。！？；….!?;"
                and 0 <= segment.start - joined[-1].end <= 0.25):
            left = joined[-1]
            joined[-1] = replace(left, end=segment.end, text=left.text + segment.text,
                                 words=left.words + segment.words,
                                 confidence=min(left.confidence, segment.confidence))
        else:
            joined.append(segment)
    return joined


def recover_speech_gaps(
    segments: Sequence[ASRSegment],
    regions: Sequence[SpeechRegion],
    duration: float,
    transcribe: Callable[[float, float], list[ASRSegment]],
    *,
    min_gap_s: float = 3.0,
    min_speech_s: float = 1.5,
    window_s: float = 11.0,
    context_s: float = 0.7,
    max_repairs: int = 4,
) -> tuple[list[ASRSegment], list[dict]]:
    """Re-decode adjacent fragments only when recovered words land in voiced gaps."""
    if window_s <= 0 or context_s < 0:
        raise ValueError("gap recovery requires a positive window and nonnegative context")
    ordered = sorted(segments, key=lambda s: s.start)
    if len(ordered) < 2 or not regions or max_repairs <= 0:
        return ordered, []

    groups: list[tuple[int, int, list[tuple[float, float]], float]] = []
    gap_regions: list[tuple[float, float]] = []
    group_first = 0
    voice_s = 0.0
    covered_end = ordered[0].end
    for index in range(1, len(ordered)):
        hi = ordered[index].start
        voiced = [(max(covered_end, r.start), min(hi, r.end)) for r in regions
                  if r.end > covered_end and r.start < hi]
        overlap_s = sum(max(0.0, end - start) for start, end in voiced)
        if hi - covered_end >= min_gap_s and overlap_s >= min_speech_s:
            if not gap_regions:
                group_first = index - 1
            gap_regions.extend(voiced)
            voice_s += overlap_s
        elif gap_regions:
            groups.append((group_first, index, gap_regions, voice_s))
            gap_regions, voice_s = [], 0.0
        covered_end = max(covered_end, ordered[index].end)
    if gap_regions:
        groups.append((group_first, len(ordered), gap_regions, voice_s))

    replacements = {}
    log = []
    for lo, hi, gaps, voice_s in sorted(groups, key=lambda g: g[3], reverse=True)[:max_repairs]:
        start = ordered[lo].start
        end = max(s.end for s in ordered[lo:hi])
        # Restrict retries to local spans and avoid replacing neighbors with overlapping timestamps.
        if (end - start > 4 * window_s or (lo and ordered[lo - 1].end > start)
                or (hi < len(ordered) and ordered[hi].start < end)):
            continue
        recovered = []
        at = start
        while at < end:
            cut = min(end, at + window_s)
            if cut < end:
                quiet_edges = [r.end for r in regions if at + window_s * 0.7 <= r.end <= cut]
                cut = max(quiet_edges, default=cut)
            try:
                local = transcribe(max(0.0, at - context_s), min(duration, cut + context_s))
            except Exception as exc:
                log.append({
                    "start": round(start, 3), "end": round(end, 3),
                    "voiced_gap_s": round(voice_s, 3), "accepted": False,
                    "reason": f"{type(exc).__name__}: {exc}"[:200],
                })
                break
            recovered.extend(_window_segments(local, at, cut))
            at = cut
        if at < end:
            continue

        recovered_chars = sum(_n_chars(s.text) for s in recovered)
        missing_chars = sum(
            _n_chars(word["text"])
            for segment in recovered for word in segment.words
            if any(a <= (word["start"] + word["end"]) / 2 < b for a, b in gaps)
        )
        original_chars = sum(_n_chars(s.text) for s in ordered[lo:hi])
        accepted = missing_chars >= 4 and recovered_chars >= original_chars + 4
        log.append({
            "start": round(start, 3), "end": round(end, 3), "voiced_gap_s": round(voice_s, 3),
            "old_chars": original_chars, "new_chars": recovered_chars,
            "chars_in_gaps": missing_chars, "accepted": accepted,
        })
        if accepted:
            supplements = []
            for left, right in zip(recovered, recovered[1:]):
                start_s, end_s = left.end, right.start
                if not min_gap_s <= end_s - start_s <= window_s:
                    continue
                voiced = sum(max(0.0, min(r.end, end_s) - max(r.start, start_s)) for r in regions)
                if voiced < min_speech_s:
                    continue
                try:
                    extra = transcribe(max(0.0, start_s - 2 * context_s),
                                       min(duration, end_s + 2 * context_s))
                except Exception:
                    continue
                inserts = _window_segments(extra, start_s, end_s)
                if sum(_n_chars(seg.text) for seg in inserts) >= 4:
                    supplements.extend(inserts)
            log[-1]["followup_chars"] = sum(_n_chars(seg.text) for seg in supplements)
            replacements[lo] = (hi, _join_window_fragments(recovered + supplements))

    out = []
    index = 0
    while index < len(ordered):
        stop, items = replacements.get(index, (index + 1, [ordered[index]]))
        out.extend(items)
        index = stop
    return out, log

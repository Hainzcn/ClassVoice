"""Review short classroom exchanges and punctuation boundaries after attribution."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from ..alignment.base import chars_from_words, group_words
from ..speaker.embed import l2_normalize
from .teaching import PUNCT, Utterance, count_chars, is_question

# These cues propose boundaries. Speaker changes still require acoustic evidence.
_PROMPT = re.compile(r"^(?:请你说|你来说说|你来说|你说|请说|请你)(?=[，。！？、\s]|我|因为|是|有)")
_ACK = re.compile(r"^(?:哦|嗯|好)[，、]?(?:请|还|再|对|谢谢)")
_CONTINUATION = re.compile(r"(?:思考|讨论|想想|说说|看看|找找)[。！]$")
_QUESTION = re.compile(r"(?:什么|怎么|怎样|为什么|哪(?:里|些|个)|多少|谁).*？$")
_REPEATED_QUESTION = re.compile(r"^(.)\1(?:呢|吗|呀)[？。]$")


def _text(words: list[dict]) -> str:
    return "".join(w["text"] for w in words)


def _timed(u: Utterance) -> bool:
    return bool(u.words) and _text(u.words).strip() == u.text


def _piece(u, words, speaker, confidence, particles, prefixes):
    start = float(words[0]["start"])
    end = float(words[-1]["end"])
    text = _text(words).strip()
    return replace(
        u, start=start, end=end, text=text, speaker=speaker, words=words,
        speaker_conf=confidence, word_spans=[span.to_dict() for span in group_words(chars_from_words(words))],
        self_question=False,
        is_question=is_question(text, particles, prefixes),
    )


def _word_index(words: list[dict], chars: int) -> int | None:
    total = 0
    for i, word in enumerate(words, start=1):
        total += len(word["text"])
        if total == chars:
            return i
        if total > chars:
            break
    return None


def _join(a, b, particles, prefixes, *, drop_stop=False):
    left = a.words[:-1] if drop_stop else a.words
    merged = _piece(a, left + b.words, a.speaker, min(a.speaker_conf, b.speaker_conf), particles, prefixes)
    return replace(merged, start=a.start, end=b.end, confidence=min(a.confidence, b.confidence))


def review_boundaries(
    utterances: list[Utterance], audio, sample_rate: int, embedder, centroids: dict[str, np.ndarray],
    *, particles=None, prefixes=None, transcribe=None, term_aliases=None, max_retries=6,
) -> tuple[list[Utterance], list[dict]]:
    """Recover very short turns around invitations and acknowledgments."""
    names = list(centroids)
    matrix = np.stack(list(centroids.values())) if names else None
    revised = []
    log = []
    for i, u in enumerate(utterances):
        if not _timed(u) or u.speaker not in centroids or len(names) < 2:
            revised.append(u)
            continue
        words = u.words
        previous = utterances[i - 1] if i else None
        prompt = _PROMPT.match(u.text)
        if prompt and previous and previous.speaker != u.speaker and previous.speaker in centroids:
            cut = _word_index(words, prompt.end())
            while cut and cut < len(words) and not words[cut]["text"].strip(PUNCT):
                cut += 1
            if cut and cut < len(words):
                change = _review_prompt(u, cut, previous, audio, sample_rate, embedder,
                                        names, matrix, particles, prefixes)
                if change:
                    revised.extend(change)
                    log.append({"method": "short_prompt", "at": change[1].start, "text": change[0].text})
                    continue

        groups = _review_answers(u, previous, audio, sample_rate, embedder, names, matrix,
                                 particles, prefixes)
        if groups:
            revised.extend(groups)
            log.append({"method": "short_answers", "at": u.start,
                        "parts": [{"speaker": p.speaker, "text": p.text} for p in groups]})
        else:
            revised.append(u)

    joined = []
    retries = 0
    for u in revised:
        prev = joined[-1] if joined else None
        if prev and prev.speaker == u.speaker != "unknown" and _timed(prev) and _timed(u):
            gap = u.start - prev.end
            close = -0.06 <= gap <= 0.20 and prev.words[-1]["text"] in {"。", "！"}
            continuation = close and _CONTINUATION.search(prev.text) and _QUESTION.search(u.text)
            short_question = (close and prev.words[-1]["text"] == "。" and 2 <= count_chars(prev.text) <= 6
                              and _REPEATED_QUESTION.fullmatch(u.text))
            if continuation or short_question:
                merged = _join(prev, u, particles, prefixes, drop_stop=True)
                if transcribe is not None and retries < max_retries and merged.duration <= 14:
                    retries += 1
                    retried = _retry_sentence(merged, transcribe, particles, prefixes)
                    if retried is not None:
                        log.append({"method": "local_redecode", "at": merged.start,
                                    "before": merged.text, "text": retried.text})
                        merged = retried
                if short_question and term_aliases:
                    merged = _apply_spellings(merged, term_aliases, particles, prefixes)
                joined[-1] = merged
                log.append({"method": "question_continuation", "at": u.start, "text": merged.text})
                continue
            # A repeated invitation can straddle two ASR fragments.
            if (0 <= gap <= 2.2 and prev.text.endswith("请你")
                    and u.text.startswith("请你来") and count_chars(u.text) <= 6):
                joined[-1] = _join(prev, u, particles, prefixes)
                log.append({"method": "invitation_continuation", "at": u.start, "text": joined[-1].text})
                continue
        joined.append(u)

    for i, u in enumerate(joined):
        u.index = i
    return joined, log


def _apply_spellings(u, aliases, particles, prefixes):
    words = [w.copy() for w in u.words]
    for variant, spelling in aliases.items():
        if not variant or len(variant) != len(spelling):
            continue
        surface = _text(words)
        offset = surface.find(variant)
        while offset >= 0:
            lo = _word_index(words, offset) if offset else 0
            hi = _word_index(words, offset + len(variant))
            if lo is not None and hi is not None:
                cursor = 0
                for w in words[lo:hi]:
                    n = len(w["text"])
                    w["text"] = spelling[cursor:cursor + n]
                    cursor += n
            offset = surface.find(variant, offset + len(variant))
    if _text(words).strip() == u.text:
        return u
    return replace(_piece(u, words, u.speaker, u.speaker_conf, particles, prefixes),
                   start=u.start, end=u.end)


def _retry_sentence(u, transcribe, particles, prefixes):
    try:
        segments = transcribe(u.start - 0.7, u.end + 0.35)
    except RuntimeError:
        return None
    words = [w.copy() for seg in segments for w in seg.words
             if u.start - 0.12 <= (w["start"] + w["end"]) / 2 <= u.end + 0.20]
    if not words:
        return None
    old = u.text.translate(str.maketrans("", "", PUNCT))
    new = _text(words).translate(str.maketrans("", "", PUNCT))
    if len(old) != len(new) or sum(a != b for a, b in zip(old, new)) > min(4, (len(old) + 1) // 2):
        return None

    # Remove the same spurious stop from the re-decoded sentence and retain other punctuation.
    for i in range(len(words) - 1, 0, -1):
        if words[i]["text"] in {"。", "！", "？"} and i < len(words) - 1:
            if _CONTINUATION.search(_text(words[:i + 1])):
                del words[i]
    if u.text.endswith("？"):
        if words[-1]["text"] in {"。", "！"}:
            words[-1]["text"] = "？"
        elif words[-1]["text"] != "？":
            end = words[-1]["end"]
            words.append({"text": "？", "start": end, "end": end})
    if _text(words).strip() == u.text:
        return None
    return replace(_piece(u, words, u.speaker, u.speaker_conf, particles, prefixes),
                   start=u.start, end=u.end)


def _review_prompt(u, cut, previous, audio, sample_rate, embedder, names, matrix, particles, prefixes):
    left, right = u.words[:cut], u.words[cut:]
    lo, hi = left[0]["start"], left[-1]["end"]
    if not (0.48 <= hi - lo <= 1.4 and 0.28 <= right[0]["start"] - hi
            and -0.15 <= lo - previous.end <= 3.2 and u.end - right[0]["start"] >= 1.25):
        return []
    spans = [(lo, hi), (right[0]["start"], min(u.end, right[0]["start"] + 3.0)),
             (max(previous.start, previous.end - 2.5), previous.end)]
    vectors = l2_normalize(embedder.embed(audio, sample_rate, spans))
    scores = vectors @ matrix.T
    anchor, reply = names.index(previous.speaker), names.index(u.speaker)
    # The cue favors the previous voice and the reply must support its current label.
    if (scores[1].argmax() != reply or scores[1, reply] < 0.45
            or scores[0, anchor] - scores[0, reply] < 0.06
            or vectors[0] @ vectors[2] - vectors[0] @ vectors[1] < 0.10):
        return []
    return [
        _piece(u, left, previous.speaker, max(0.0, float(scores[0, anchor])), particles, prefixes),
        _piece(u, right, u.speaker, max(0.0, float(scores[1, reply])), particles, prefixes),
    ]


def _review_answers(u, previous, audio, sample_rate, embedder, names, matrix, particles, prefixes):
    words = u.words
    candidates = []
    for i in range(len(words) - 1):
        gap = words[i]["start"] - (words[i - 1]["end"] if i else previous.end if previous else u.start)
        if gap < 0.65 or not words[i]["text"].strip(PUNCT):
            continue
        for j in range(i + 1, min(len(words), i + 6)):
            if not _ACK.match(_text(words[j:j + 6])):
                continue
            part = words[i:j]
            chars = count_chars(_text(part))
            length = part[-1]["end"] - part[0]["start"]
            if 2 <= chars <= 5 and 0.46 <= length <= 1.8:
                candidates.append((i, j))
            break

    if not candidates:
        return []
    owner = names.index(u.speaker)
    cuts = []
    for i, j in candidates:
        start, end = words[i]["start"], words[j - 1]["end"]
        right_start = words[j]["start"]
        spans = [(start, end), (right_start, min(u.end, right_start + 2.3))]
        if i and start - words[i - 1]["end"] >= 0.65:
            left_end = words[i - 1]["end"]
            left_start = max(u.start, left_end - 1.25)
            for k in range(i - 1, 0, -1):
                if words[k]["start"] - words[k - 1]["end"] >= 0.65:
                    left_start = max(left_start, words[k]["start"])
                    break
            if left_end - left_start >= 0.48:
                spans.append((left_start, left_end))
        if spans[1][1] - spans[1][0] < 0.55:
            continue
        vectors = l2_normalize(embedder.embed(audio, sample_rate, spans))
        scores = vectors @ matrix.T
        winner = int(scores[0].argmax())
        if (winner == owner or scores[0, winner] < 0.40
                or scores[0, winner] - scores[0, owner] < 0.07
                or scores[1, owner] < 0.38 or scores[1, owner] < scores[1, winner] + 0.06
                or vectors[0] @ vectors[1] > 0.42):
            continue
        if len(spans) == 3 and scores[2, owner] < scores[2, winner] + 0.06:
            continue
        if len(spans) == 3 and (vectors[1] @ vectors[2] < 0.35
                                or vectors[0] @ vectors[2] > 0.42):
            continue
        cuts.append((i, j, names[winner], max(0.0, float(scores[0, winner]))))
    if not cuts:
        return []
    parts = []
    last = 0
    for i, j, speaker, confidence in cuts:
        if i < last:
            continue
        if i > last:
            parts.append(_piece(u, words[last:i], u.speaker, u.speaker_conf, particles, prefixes))
        parts.append(_piece(u, words[i:j], speaker, confidence, particles, prefixes))
        last = j
    if last < len(words):
        parts.append(_piece(u, words[last:], u.speaker, u.speaker_conf, particles, prefixes))
    return parts

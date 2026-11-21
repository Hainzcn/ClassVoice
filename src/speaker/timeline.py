"""Refine speaker boundaries from audio, independently of the transcript."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .embed import l2_normalize
from .rttm import Turn, units_to_turns


def refine_timeline(audio, sample_rate, units, labels, embeddings, embedder, *,
                    window_s: float = 1.4, hop_s: float = 0.35,
                    min_similarity: float = 0.54, margin: float = 0.16,
                    min_run_s: float = 0.7) -> tuple[list[Turn], dict]:
    """Resolve sustained changes inside VAD units using strong cluster matches."""
    if window_s <= 0 or hop_s <= 0 or min_run_s <= 0:
        raise ValueError("speaker timeline durations must be positive")

    base = units_to_turns(units, labels)
    names = np.unique(labels[labels >= 0])
    stats = {"units_scanned": 0, "units_changed": 0, "new_boundaries": 0}
    if len(names) < 2:
        return base, stats

    emb = l2_normalize(np.asarray(embeddings, dtype=np.float64))
    centers = l2_normalize(np.stack([emb[labels == name].mean(0) for name in names]))
    similarity = emb @ centers.T
    quality = similarity - np.max(
        np.where(labels[:, None] == names[None, :], -np.inf, similarity), axis=1
    )[:, None]
    anchors = []
    durations = np.asarray([u.duration for u in units])
    for col, name in enumerate(names):
        valid = (labels == name) & (quality[:, col] >= margin) & (durations >= 2.0)
        anchors.append(emb[valid].mean(0) if valid.any() else centers[col])
    centers = l2_normalize(np.stack(anchors))

    pieces = []
    piece_labels = []
    for unit, original in zip(units, labels):
        start, end = unit.start, unit.end
        count = int(np.ceil((unit.duration - window_s) / hop_s)) + 1
        if count < 3:
            pieces.append(unit)
            piece_labels.append(original)
            continue

        starts = np.linspace(start, end - window_s, count)
        mids = starts + window_s / 2
        mids = np.r_[start, (mids[:-1] + mids[1:]) / 2, end]
        windows = [(s, s + window_s) for s in starts]
        scores = l2_normalize(embedder.embed(audio, sample_rate, windows)) @ centers.T
        best = scores.argmax(axis=1)
        top = scores[np.arange(count), best]
        strong = (top >= min_similarity) & (top - np.partition(scores, -2, axis=1)[:, -2] >= margin)
        local = np.where(strong, names[best], original)
        edges = np.flatnonzero(np.r_[True, local[1:] != local[:-1], True])
        for lo, hi in zip(edges, edges[1:]):
            if local[lo] != original and (hi - lo < 2 or mids[hi] - mids[lo] < min_run_s):
                local[lo:hi] = original

        stats["units_scanned"] += 1
        if np.all(local == original):
            pieces.append(unit)
            piece_labels.append(original)
            continue
        stats["units_changed"] += 1
        edges = np.flatnonzero(np.r_[True, local[1:] != local[:-1], True])
        stats["new_boundaries"] += len(edges) - 2
        for lo, hi in zip(edges, edges[1:]):
            pieces.append(replace(unit, start=float(mids[lo]), end=float(mids[hi])))
            piece_labels.append(local[lo])
    return units_to_turns(pieces, np.asarray(piece_labels)), stats

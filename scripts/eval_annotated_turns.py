"""Compare transcript turns using only timed, human-labeled classroom references."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path


def evaluate(reference: dict, transcript: dict, teacher: str, *, tolerance_s: float = 0.5) -> dict:
    trusted = {g["row"] for g in reference["groups"] if g.get("provenance", "human") == "human"}
    ordered = sorted(reference["utterances"], key=lambda row: row["start"])
    gold = [r for r in ordered if r["group"] in trusted and not r.get("approx_time")
            and r["role"] in {"teacher", "student"} and r["end"] > r["start"]]
    eligible = {id(r) for r in gold}
    predictions = sorted(transcript["utterances"], key=lambda row: row["start"])
    if not teacher:
        raise ValueError("the transcript has no resolved teacher label")

    def role(speaker: str) -> str:
        if speaker == "unknown":
            return "unknown"
        return "teacher" if speaker == teacher else "student"

    totals: Counter[str] = Counter()
    for ref in gold:
        start, end = ref["start"], ref["end"]
        clipped = [(max(start, h["start"]), min(end, h["end"]), role(h["speaker"]))
                   for h in predictions if h["start"] < end and h["end"] > start]
        edges = sorted({start, end} | {t for a, b, _ in clipped for t in (a, b)})
        for a, b in pairwise(edges):
            labels = {label for lo, hi, label in clipped if lo < b and hi > a}
            if not labels:
                key = "uncovered"
            elif len(labels) > 1 or "unknown" in labels:
                key = "uncertain"
            elif ref["role"] in labels:
                key = "correct"
            else:
                key = "wrong_role"
            totals[key] += b - a

    # Only score a reference boundary if both sides were annotated and adjacent.
    def boundaries(rows):
        for left, right in pairwise(rows):
            gap = right["start"] - left["end"]
            if -tolerance_s <= gap <= 1.5:
                yield left, right, (left["end"] + right["start"]) / 2

    ref_edges = [(at, a["role"] != b["role"]) for a, b, at in boundaries(ordered)
                 if id(a) in eligible and id(b) in eligible]
    hyp_edges = list(boundaries(predictions))
    cuts = [at for _, _, at in hyp_edges]
    switches = [at for a, b, at in hyp_edges if a["speaker"] != b["speaker"]
                and "unknown" not in (a["speaker"], b["speaker"])]
    role_switches = [at for a, b, at in hyp_edges if role(a["speaker"]) != role(b["speaker"])
                     and "unknown" not in (a["speaker"], b["speaker"])]

    def count_matches(expected, observed):
        matched = set()
        for at in expected:
            choices = [(abs(t - at), idx) for idx, t in enumerate(observed)
                       if idx not in matched and abs(t - at) <= tolerance_s]
            if choices:
                matched.add(min(choices)[1])
        return len(matched)

    def count_internal(points):
        return sum(any(r["start"] + tolerance_s < t < r["end"] - tolerance_s
                       for r in gold) for t in points)

    expected_switches = [at for at, changed in ref_edges if changed]
    duration = sum(totals.values())
    return {
        "reference_segments": len(gold),
        "reference_seconds": round(duration, 3),
        "role_time_percent": {key: round(100 * totals[key] / duration, 2) if duration else None
                              for key in ("correct", "wrong_role", "uncertain", "uncovered")},
        "reference_role_switches": len(expected_switches),
        "matched_role_switches": count_matches(expected_switches, role_switches),
        "internal_speaker_switches": count_internal(switches),
        "reference_boundaries": len(ref_edges),
        "matched_boundaries": count_matches([at for at, _ in ref_edges], cuts),
        "internal_boundaries": count_internal(cuts),
        "tolerance_s": tolerance_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tolerance-s", type=float, default=0.5)
    parser.add_argument("--teacher", help="Override the teacher speaker ID")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    results = {}
    for path in args.runs:
        transcript = path / "transcript.json" if path.is_dir() else path
        teacher = args.teacher
        if teacher is None:
            metrics = json.loads(transcript.with_name("metrics.json").read_text(encoding="utf-8"))
            teacher = metrics["summary"]["teacher"]
        results[str(path)] = evaluate(reference, json.loads(transcript.read_text(encoding="utf-8")),
                                      teacher, tolerance_s=args.tolerance_s)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

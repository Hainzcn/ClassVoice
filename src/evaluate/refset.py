"""人工真源（annot/*/ref.json）的读取、切片与统一评测。

E7–E11 需要"同一把尺子"比较多次运行，而 ``scripts/eval_vs_ref.py`` 是命令行
脚本、逐次调用开销大。这里把它用到的口径抽成可复用函数，供实验脚本批量调用：

    CER / cpCER            整篇与分角色拼接后的字错率
    分段级角色正确率        每个参考分段找覆盖最多的系统句，比角色
    DER（排除/包含重叠）    见 evaluate.overlap.compute_der_overlap
    CONF                    帧级角色错误率
    话轮切换 / 跨角色句比例
    重叠检测 P/R/F1         参考重叠区由"教师与学生在时间上真正交叠"定义
    句边界平均绝对误差      每个参考分段的起止 vs 最近系统句边界

真源的时间来自被标注的那一次运行，边界本身有几十毫秒误差，因此
**MISS / FA / 时长占比只作诊断，不跨版本比较**；可以跨版本比较的是
CER、分段级角色正确率、CONF、话轮、跨角色句比例。报告里必须写明这一点。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..metrics.teaching import Utterance
from ..speaker.overlap import OverlapRegion
from ..speaker.rttm import Turn
from ..utils import read_json
from .der import compute_der
from .overlap import compute_der_overlap, overlap_detection_scores
from .text import edit_distance, normalize_text

ROLES = ("teacher", "student")


# --------------------------------------------------------------------------- #
# 真源读取与切片
# --------------------------------------------------------------------------- #
def load_ref(path: str | Path) -> dict:
    data = read_json(Path(path))
    utts = [
        u for u in data.get("utterances", [])
        if str(u.get("role")) in ROLES and str(u.get("text", "")).strip()
    ]
    utts.sort(key=lambda u: float(u["start"]))
    return {**data, "utterances": utts,
            "groups": sorted(data.get("groups", []), key=lambda g: float(g["start"]))}


def slice_ref(ref: dict, lo: float | None = None, hi: float | None = None) -> dict:
    """把真源裁到 [lo, hi]，时间与文本同时裁，保证 CER 与角色都只算范围内。"""
    lo = 0.0 if lo is None else float(lo)
    hi = float("inf") if hi is None else float(hi)
    utts: list[dict] = []
    for u in ref["utterances"]:
        start, end = float(u["start"]), float(u["end"])
        if end <= lo or start >= hi:
            continue
        utts.append({**u, "start": max(start, lo), "end": min(end, hi)})
    groups = []
    for g in ref.get("groups", []):
        start, end = float(g["start"]), float(g["end"])
        if end <= lo or start >= hi:
            continue
        groups.append({**g, "start": max(start, lo), "end": min(end, hi)})
    return {**ref, "utterances": utts, "groups": groups}


def ref_overlap_regions(utterances: Sequence[dict], *, min_duration_s: float = 0.05
                        ) -> list[OverlapRegion]:
    """参考里"教师与学生在时间上真正交叠"的区间。

    人工分段通常是按话轮切的，所以真实课堂的真源里重叠往往只有零星几段，
    甚至没有——这时重叠评测必须报 unavailable，而不是报 0。
    """
    by_role: dict[str, list[tuple[float, float]]] = {r: [] for r in ROLES}
    for u in utterances:
        by_role[str(u["role"])].append((float(u["start"]), float(u["end"])))

    regions: list[OverlapRegion] = []
    for t0, t1 in by_role["teacher"]:
        for s0, s1 in by_role["student"]:
            lo, hi = max(t0, s0), min(t1, s1)
            if hi - lo >= min_duration_s:
                regions.append(OverlapRegion(lo, hi, 1.0, ["teacher", "student"]))
    regions.sort(key=lambda r: r.start)
    merged: list[OverlapRegion] = []
    for r in regions:
        if merged and r.start - merged[-1].end <= 0.1:
            merged[-1].end = max(merged[-1].end, r.end)
        else:
            merged.append(OverlapRegion(r.start, r.end, r.confidence, list(r.speakers)))
    return merged


def role_turns(utterances: Sequence[dict]) -> tuple[list[Turn], list[Turn]]:
    ref = [Turn(float(u["start"]), float(u["end"]), str(u["role"])) for u in utterances]
    return ref, ref


# --------------------------------------------------------------------------- #
# 文本指标
# --------------------------------------------------------------------------- #
def _cer(ref_text: str, hyp_text: str) -> float:
    r, h = normalize_text(ref_text), normalize_text(hyp_text)
    d, *_ = edit_distance(r, h)
    return d / max(1, len(r))


def _cpcer(ref_utts: Sequence[dict], hyp_utts: Sequence[Utterance], teacher: str | None) -> float:
    ref_by: dict[str, list[str]] = {r: [] for r in ROLES}
    hyp_by: dict[str, list[str]] = {r: [] for r in ROLES}
    for u in ref_utts:
        ref_by[str(u["role"])].append(str(u["text"]))
    for u in hyp_utts:
        role = "teacher" if u.speaker == teacher else "student"
        hyp_by[role].append(u.text)
    total_dist = 0
    total_chars = 0
    for role in ROLES:
        r = normalize_text("".join(ref_by[role]))
        h = normalize_text("".join(hyp_by[role]))
        d, *_ = edit_distance(r, h)
        total_dist += d
        total_chars += len(r)
    return total_dist / max(1, total_chars)


# --------------------------------------------------------------------------- #
# 位置匹配
# --------------------------------------------------------------------------- #
def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _best_match(start: float, end: float, items: Sequence[Any],
                get=lambda x: (x.start, x.end)):
    best, best_ov = None, 0.0
    for item in items:
        s, e = get(item)
        ov = _overlap(start, end, s, e)
        if ov > best_ov:
            best, best_ov = item, ov
    return best, best_ov


def _switches(seq: Sequence[str]) -> int:
    n, prev = 0, None
    for s in seq:
        if prev is not None and s != prev:
            n += 1
        prev = s
    return n


# --------------------------------------------------------------------------- #
# 总评测
# --------------------------------------------------------------------------- #
def evaluate_against_ref(
    result,
    ref: dict,
    *,
    hop_s: float = 0.01,
    collar_s: float = 0.25,
    scope: tuple[float, float] | None = None,
) -> dict:
    """把一次运行与真源对照，返回一行实验指标。"""
    lo, hi = scope if scope else (0.0, float(result.duration_s))
    ref_utts = [u for u in slice_ref(ref, lo, hi)["utterances"]]
    teacher = (result.metrics.get("summary") or {}).get("teacher")
    hyp = [u for u in result.utterances if u.end > lo and u.start < hi]
    total_s = max([float(result.duration_s)] + [u["end"] for u in ref_utts] + [0.0])
    n_ref = max(1, len(ref_utts))

    # --- 文本 ---
    cer = _cer("".join(u["text"] for u in ref_utts), "".join(u.text for u in hyp))
    cpcer = _cpcer(ref_utts, hyp, teacher)

    # --- 角色 ---
    ref_turns = [Turn(float(u["start"]), float(u["end"]), str(u["role"])) for u in ref_utts]
    hyp_turns = [
        Turn(float(u.start), float(u.end), "teacher" if u.speaker == teacher else "student")
        for u in hyp
    ]

    part_ok = 0
    part_solid_ok = 0
    part_solid_n = 0
    mismatch = Counter()
    for u in ref_utts:
        best, ov = _best_match(float(u["start"]), float(u["end"]), hyp)
        if best is None or ov <= 0:
            continue
        hyp_role = "teacher" if best.speaker == teacher else "student"
        ok = hyp_role == str(u["role"])
        part_ok += int(ok)
        if not u.get("approx_time"):
            part_solid_n += 1
            part_solid_ok += int(ok)
        if not ok:
            mismatch[f"ref{u['role']}_hyp{hyp_role}"] += 1

    # --- 重叠 ---
    ref_ov = ref_overlap_regions(ref_utts)
    hyp_ov = list(getattr(result, "overlap_regions", []) or [])
    det = overlap_detection_scores(ref_ov, hyp_ov if hyp_ov else None, total_s, hop_s=hop_s)
    der = compute_der_overlap(ref_turns, hyp_turns, total_s, hyp_overlap=hyp_ov or None,
                              hop_s=hop_s, collar_s=collar_s)
    der_strict = compute_der(ref_turns, hyp_turns, total_s, collar_s=collar_s,
                             ignore_overlap=False)

    # --- 断句与话轮 ---
    ordered_hyp = sorted(hyp, key=lambda u: u.start)
    hyp_sw = _switches(["teacher" if u.speaker == teacher else "student" for u in ordered_hyp])
    ref_sw = _switches([str(u["role"]) for u in ref_utts])
    cross_role = 0
    for u in ordered_hyp:
        ov = Counter()
        for r in ref_utts:
            o = _overlap(u.start, u.end, float(r["start"]), float(r["end"]))
            if o > 0:
                ov[str(r["role"])] += o
        if len([k for k, v in ov.items() if v >= 0.3]) >= 2:
            cross_role += 1

    # --- 句边界误差（相对参考分段的起止） ---
    boundary_errs: list[float] = []
    for u in ref_utts:
        starts = [float(h.start) for h in hyp]
        ends = [float(h.end) for h in hyp]
        if starts:
            boundary_errs.append(min(abs(float(u["start"]) - s) for s in starts) * 1000.0)
        if ends:
            boundary_errs.append(min(abs(float(u["end"]) - e) for e in ends) * 1000.0)

    summary = result.metrics.get("summary") or {}
    align = result.meta.get("alignment") or {}
    return {
        "audio": Path(result.audio_path).stem,
        "duration_s": round(float(result.duration_s), 2),
        "n_hyp_utt": len(hyp),
        "n_ref_utt": n_ref,
        "cer": round(cer, 4),
        "cpcer": round(cpcer, 4),
        "role_part_acc": round(part_ok / n_ref, 4),
        "role_part_acc_solid": round(part_solid_ok / max(1, part_solid_n), 4),
        "role_mismatch": dict(mismatch),
        "conf": der.get("conf_including_overlap"),
        "der": der.get("der_including_overlap"),
        "der_excluding_overlap": der.get("der_excluding_overlap"),
        "der_including_overlap": der.get("der_including_overlap"),
        "miss_including_overlap": der.get("miss_including_overlap"),
        "fa_including_overlap": der.get("fa_including_overlap"),
        "conf_including_overlap": der.get("conf_including_overlap"),
        "overlap_miss": der.get("overlap_miss"),
        "overlap_conf": der.get("overlap_conf"),
        "overlap_fa": der.get("overlap_fa"),
        "overlap_ref_duration_s": round(sum(r.duration for r in ref_ov), 2),
        "overlap_det_precision": det.get("precision"),
        "overlap_det_recall": det.get("recall"),
        "overlap_det_f1": det.get("f1"),
        "overlap_det_reason": det.get("reason", ""),
        "overlap_ratio": (result.metrics.get("overlap") or {}).get("stats", {}).get("overlap_ratio")
        if isinstance((result.metrics.get("overlap") or {}).get("stats"), dict) else None,
        "turn_switches": hyp_sw,
        "turn_switches_ref": ref_sw,
        "turn_switch_recall": round(min(hyp_sw, ref_sw) / max(1, ref_sw), 4),
        "cross_role_ratio": round(cross_role / max(1, len(hyp)), 4),
        "boundary_mae_ms": round(float(np.mean(boundary_errs)), 1) if boundary_errs else None,
        "teacher_ratio": summary.get("teacher_talk_ratio_of_speech"),
        "questions": summary.get("questions_total"),
        "mean_response_latency_s": summary.get("mean_response_latency_s"),
        "alignment": {
            "backend": align.get("backend"),
            "n_aligned": align.get("n_aligned"),
            "n_fallback": align.get("n_fallback"),
            "mean_confidence": align.get("mean_confidence"),
            "mean_start_shift_ms": align.get("mean_start_shift_ms"),
            "mean_end_shift_ms": align.get("mean_end_shift_ms"),
        },
        "rtf": result.rtf,
        "gpu_peak_mb": result.meta.get("gpu_peak_mb"),
        "cpu_rss_mb": (result.meta.get("resources") or {}).get("cpu_rss_mb"),
        "gpu_util_mean": (result.meta.get("resources") or {}).get("gpu_util_mean"),
        "n_failed": 0,
        "simulated": bool(result.meta.get("simulated")),
        "backends": {
            k: (v.get("name") if isinstance(v, dict) else v)
            for k, v in (result.meta.get("backends") or {}).items()
        },
        "cache": (result.meta.get("runtime") or {}).get("cache"),
    }

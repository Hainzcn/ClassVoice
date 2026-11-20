"""强制对齐的可控基准：把真实课堂语音重新拼成"已知边界"的测试带。

为什么需要它
------------
真实课堂录音没有字符级真值，直接用 CER/DER 评价对齐会被别的误差掩盖。
这里从 L5 真源里取 N 句真实语音，按已知时刻切片、插入已知静音、重排成
一条新音频：

    [0.6 s 静音][真值片段 1][0.6 s 静音][真值片段 2] ...

于是每个片段的真实起止是**构造时就知道的**，可以严格测量：

    片段起点误差 / 终点误差        （毫秒，真值 = 拼接位置）
    静音侵入率                    对齐出的字符时间落进已知静音的比例（越小越好，
                                  这是唯一不依赖任何近似的严格指标）
    字符级平均时间误差（近似参考）  字符真值按"片段内均匀语速"线性插值给出，
                                  报告中必须注明这是近似口径

用法
----
    python scripts/bench_alignment.py --lesson L5 --items 24 --gap 1.0
产物
----
    reports/alignment_benchmark.json
    reports/alignment_benchmark.md

注意：``--gap`` 必须大于 ASR 的聚句阈值 ``asr.sentence_pause_s``（默认 0.55 s），
否则 Paraformer 后端会把相邻两句合并成一条片段，"一句真值 ↔ 一条片段"的 1:1
配对句数会掉到个位数，边界指标失去统计意义（0.6 s 时实测只剩 1 句）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.alignment import ASRTimestampAligner, AcousticAligner  # noqa: E402
from src.asr.backends import ParaformerASR  # noqa: E402
from src.asr.postprocess import SILENT_CHARS  # noqa: E402
from src.config import load_config  # noqa: E402
from src.evaluate.refset import load_ref  # noqa: E402
from src.preprocess import audio as audio_ops  # noqa: E402
from src.utils import write_json  # noqa: E402

LESSONS = {
    "L5": {"audio": "data/lecture/L5_erquan.mp3", "ref": "annot/L5_erquan/ref.json"},
    "L6": {"audio": "data/lecture/L6_congcong.mp3", "ref": "annot/L6_congcong/ref.json"},
}


def pick_items(ref: dict, n: int, min_s: float = 2.0, max_s: float = 6.0) -> list[dict]:
    """均匀抽取时长合适的参考句，保证文本不重复、覆盖整节课。"""
    cands = [u for u in ref["utterances"]
             if min_s <= float(u["end"]) - float(u["start"]) <= max_s
             and len(str(u["text"])) >= 6]
    if not cands:
        return []
    step = max(1, len(cands) // n)
    return cands[::step][:n]


def build_spliced(audio: np.ndarray, sr: int, items: list[dict], gap_s: float
                  ) -> tuple[np.ndarray, list[dict]]:
    gap = np.zeros(int(gap_s * sr), dtype=np.float32)
    chunks: list[np.ndarray] = []
    truth: list[dict] = []
    cursor = 0.0
    for item in items:
        lo = int(round(float(item["start"]) * sr))
        hi = int(round(float(item["end"]) * sr))
        piece = np.asarray(audio[lo:hi], dtype=np.float32)
        if piece.size < int(0.3 * sr):
            continue
        # 电平归一到同一 RMS，避免"响度"成为边界线索
        rms = float(np.sqrt(np.mean(piece ** 2)) + 1e-9)
        piece = piece * (0.05 / rms)
        chunks.append(gap)
        start = cursor + gap_s
        chunks.append(piece)
        truth.append({
            "text": str(item["text"]),
            "role": item["role"],
            "start": round(start, 3),
            "end": round(start + piece.size / sr, 3),
        })
        cursor = start + piece.size / sr
    chunks.append(gap)
    return np.concatenate(chunks).astype(np.float32), truth


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


MIN_PAIRS = 8  # 边界 MAE 至少要有这么多 1:1 配对句才报告


def _assign_1to1(items_truth: list[dict], segments) -> dict[int, object]:
    """找出「一句真值 ↔ 一条 ASR 片段」的干净配对。

    只有这种 1:1 配对才能用片段边界误差衡量对齐层：如果 ASR 把两句话并成一条
    片段，无论对齐多准都不可能同时贴合两个构造边界，那种样本会把指标污染成
    "ASR 分段误差"，而不是"对齐误差"。
    """
    pairs: dict[int, object] = {}
    for i, truth in enumerate(items_truth):
        covered = [s for s in segments
                   if _overlap(s.start, s.end, truth["start"], truth["end"]) > 0.5 *
                   min(s.end - s.start, truth["end"] - truth["start"])]
        if len(covered) != 1:
            continue
        seg = covered[0]
        # 该片段也不能再压到别的真值句上
        touches = [j for j, other in enumerate(items_truth)
                   if _overlap(seg.start, seg.end, other["start"], other["end"]) > 0.2]
        if touches == [i]:
            pairs[i] = seg
    return pairs


def score(items_truth: list[dict], segments, gap_spans: list[tuple[float, float]],
          aligner, audio, sr) -> dict:
    """对一次 ASR 输出 + 指定对齐器打分。

    边界误差取自**对齐后的字符跨度**（首字起点 / 末字终点），而不是直接取段落，
    否则两个对齐器拿到的是同一份段落，指标必然相同；这样才是在比"对齐层"。
    """
    start_err: list[float] = []
    end_err: list[float] = []
    char_err: list[float] = []
    chars_scored = 0
    in_silence_s = 0.0
    voiced_s = 0.0
    n_matched = 0
    n_fallback = 0
    n_aligned_seg = 0
    sources: dict[str, int] = {}

    pairs = _assign_1to1(items_truth, segments)
    for i, truth in enumerate(items_truth):
        covered = [s for s in segments
                   if _overlap(s.start, s.end, truth["start"], truth["end"]) > 0.05]
        if not covered:
            continue
        n_matched += 1

        spans = []
        for seg in covered:
            res = aligner.align(
                audio, seg.text, "zh", initial_timestamps=seg.words or None,
                interval=(seg.start, seg.end), sample_rate=sr,
            )
            n_aligned_seg += 1
            if res.fallback_reason:
                n_fallback += 1
            sources[res.source or "unknown"] = sources.get(res.source or "unknown", 0) + 1
            spans.extend([c for c in res.characters if not c.silent])

        if not spans:
            continue
        spans.sort(key=lambda c: c.start)

        if i in pairs:
            start_err.append(abs(spans[0].start - truth["start"]) * 1000.0)
            end_err.append(abs(spans[-1].end - truth["end"]) * 1000.0)

        dur = truth["end"] - truth["start"]
        n = len(spans)
        for k, span in enumerate(spans):
            ref_time = truth["start"] + (k + 0.5) / max(1, n) * dur
            char_err.append(abs((span.start + span.end) / 2 - ref_time) * 1000.0)
            voiced_s += max(0.0, span.end - span.start)
            for g0, g1 in gap_spans:
                in_silence_s += _overlap(span.start, span.end, g0, g1)
        chars_scored += n

    # 1:1 配对少于 8 句时，边界 MAE 的样本量不足以支撑结论——宁可输出 null，
    # 也不要把 4 个样本的均值当"实测改进"写进报告。
    reliable = len(pairs) >= MIN_PAIRS
    return {
        "n_items": len(items_truth),
        "n_matched": n_matched,
        "n_items_1to1": len(pairs),
        "item_start_mae_ms": round(float(np.mean(start_err)), 1) if (start_err and reliable) else None,
        "item_end_mae_ms": round(float(np.mean(end_err)), 1) if (end_err and reliable) else None,
        "item_boundary_mae_ms": round(
            float(np.mean(start_err + end_err)), 1) if (start_err and reliable) else None,
        "boundary_reason": None if reliable else (
            f"1:1 配对仅 {len(pairs)} 句（<{MIN_PAIRS}），边界误差样本不足；"
            "ASR 把多句合成一段，任何对齐器都无法同时贴合多个构造边界"
        ),
        "char_mae_ms_approx": round(float(np.mean(char_err)), 1) if char_err else None,
        "n_chars_scored": chars_scored,
        "silence_encroach_ratio": round(in_silence_s / max(1e-9, voiced_s), 4),
        "voiced_duration_s": round(voiced_s, 2),
        "n_segments_aligned": n_aligned_seg,
        "n_fallback": n_fallback,
        "timestamp_sources": sources,
        "reference": {
            "item_boundary": "拼接位置（构造真值，严格；只用 1:1 配对句，边界取自对齐后字符跨度）",
            "char": "片段内均匀语速线性插值（近似口径，报告需注明）",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="强制对齐可控基准")
    parser.add_argument("--lesson", default="L5", choices=sorted(LESSONS))
    parser.add_argument("--items", type=int, default=24)
    parser.add_argument("--gap", type=float, default=0.6)
    parser.add_argument("--out", default="reports/alignment_benchmark")
    args = parser.parse_args()

    cfg = load_config(None, ["asr.backend=paraformer", "asr.allow_mock=false"])
    lesson = LESSONS[args.lesson]
    audio_full = audio_ops.decode(ROOT / lesson["audio"], 16000)
    sr = 16000
    ref = load_ref(ROOT / lesson["ref"])
    items = pick_items(ref, args.items)
    if not items:
        print("没有可用的参考句", file=sys.stderr)
        return 2

    spliced, truth = build_spliced(audio_full, sr, items, args.gap)
    gap_spans: list[tuple[float, float]] = []
    cursor = 0.0
    for t in truth:
        gap_spans.append((cursor, t["start"]))
        cursor = t["end"]
    gap_spans.append((cursor, cursor + args.gap))

    print(f"拼接测试带: {len(truth)} 句, {len(spliced) / sr:.1f} s（含 {args.gap}s 静音缝）")

    asr = ParaformerASR(
        model_id=cfg.get_path("asr.paraformer_model"),
        device=cfg.get_path("asr.device", "auto"),
        punc_model=cfg.get_path("asr.punc_model", "") or "",
        punctuation=True,
    )
    segments = asr.transcribe(spliced, sr, offset=0.0)
    print(f"识别: {len(segments)} 条片段")

    results = {
        "lesson": args.lesson,
        "n_items": len(truth),
        "n_segments": len(segments),
        "spliced_duration_s": round(len(spliced) / sr, 2),
        "gap_s": args.gap,
        "variants": {},
    }
    for name, aligner in (
        ("asr_timestamp", ASRTimestampAligner()),
        ("acoustic", AcousticAligner()),
    ):
        score_block = score(truth, segments, gap_spans, aligner, spliced, sr)
        results["variants"][name] = score_block
        print(f"  {name}: 片段边界 MAE {score_block['item_boundary_mae_ms']} ms, "
              f"字符 MAE(近似) {score_block['char_mae_ms_approx']} ms, "
              f"静音侵入率 {score_block['silence_encroach_ratio']*100:.2f}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.with_suffix(".json"), results)

    a = results["variants"]["asr_timestamp"]
    b = results["variants"]["acoustic"]

    def pct(v: float) -> str:
        return f"{v*100:.2f}%" if v is not None else "null"

    md = [
        f"# 强制对齐可控基准（{args.lesson}）",
        "",
        f"从 {args.lesson} 真源抽取 {len(truth)} 句真实语音（{results['spliced_duration_s']} s），"
        f"按已知时刻拼接并在句间插入 {args.gap}s 静音，使每个片段的真实起止成为构造真值。"
        "两次对齐共用**同一次** ASR 输出，差异只来自对齐层。",
        "",
        "| 指标 | Paraformer 原始时间戳 | acoustic 强制对齐 | 变化 |",
        "| --- | --- | --- | --- |",
    ]

    def row(label: str, ka: str, kb: str = None, fmt: str = "{:.1f}") -> None:
        kb = kb or ka
        va, vb = a.get(ka), b.get(kb)
        if va is None or vb is None:
            md.append(f"| {label} | null | null | — |")
            return
        md.append(f"| {label} | {fmt.format(va)} | {fmt.format(vb)} | "
                  f"{vb - va:+.1f} |")

    row("片段起点 MAE (ms)", "item_start_mae_ms")
    row("片段终点 MAE (ms)", "item_end_mae_ms")
    row("片段边界 MAE (ms)", "item_boundary_mae_ms")
    row("字符级 MAE (ms，近似口径)", "char_mae_ms_approx")
    md.append(f"| 静音侵入率 | {pct(a['silence_encroach_ratio'])} | "
              f"{pct(b['silence_encroach_ratio'])} | "
              f"{(b['silence_encroach_ratio'] - a['silence_encroach_ratio'])*100:+.2f} pp |")
    md.append(f"| 参与打分的字符数 | {a['n_chars_scored']} | {b['n_chars_scored']} | — |")
    md.append(f"| 1:1 干净配对句数 | {a.get('n_items_1to1')} | {b.get('n_items_1to1')} | — |")
    md.append(f"| 对齐回退片段数 | {a.get('n_fallback')} | {b.get('n_fallback')} | — |")
    if a.get("boundary_reason") or b.get("boundary_reason"):
        md += ["", f"> ⚠️ 边界指标本次 **不可用**：{a.get('boundary_reason') or b.get('boundary_reason')}。"]
    md += [
        "",
        "> 口径说明：片段边界来自拼接时的构造真值，是严格测量；但只有「一句真值 ↔ 一条",
        "> ASR 片段」的 1:1 配对句才计入边界误差，且边界取自**对齐后的首字/末字跨度**",
        "> （若直接取 ASR 段落，两个对齐器输入相同、指标必然相同，比的就不是对齐层了）。",
        "> 字符级真值只能按「片段内均匀语速」线性插值近似，**不可当作精确真值**，",
        "> 因此结论以片段边界 MAE 与静音侵入率为准。",
        "",
        f"数字由 `scripts/bench_alignment.py` 生成（{args.lesson}），不得手工修改。",
    ]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {out.with_suffix('.json')}\n-> {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

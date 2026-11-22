# -*- coding: utf-8 -*-
"""P3 诊断：串位字里有多少是「真·两人同时发声」。

为什么先做这一步：帧级归属裁判只能分「同一时刻只有一个人在说」的字；真同时发声
的帧，任何 diarization 都只能标记不能切字。所以在动模型之前，先量出串位字落在
同时发声区里的比例——这个比例就是 P3 的天花板。

**串位字的定义**（与 cpCER 的惩罚口径一致，可直接和"198 字"的旧账对上）：

1. 真源行 ↔ 系统句做单调对齐（`eval_plain_ref.align`，阈值 0.4）；
2. 配上对但**角色相反**的行：该句全部字 = 串位字（这一段被记到了错的人名下）；
3. 没配上对的系统句：全部字 = 多余字（识别多出的语气词、重复，与归属无关，单列）。

**同时发声证据**只有两种来源，都要显式给，不给就不猜：

- ``--overlap-json``：外部 OSD 模型（`scripts/p3_osd.py` 产出的区域表）——**唯一可信源**；
- ``--heuristic``：内置零权重判据（`HeuristicOverlapDetector` 同款）。

内置判据实测**没有区分能力**（合成重叠 vs 单人的双峰帧占比 25% vs 20%，
见 `docs/EXPERIMENTS.md` 5.11），所以默认不跑；留着只是为了留痕与复现。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_plain_ref as E  # noqa: E402
from src.evaluate.text import normalize_text  # noqa: E402
from src.preprocess.audio import decode, frame_signal  # noqa: E402

EPS = 1e-9
CUT_END = 2333.0          # 与评测统一窗口一致（录音尾部有无关旁白）
PARAMS_STRICT = dict(min_peak=0.30, flatness_max=0.35, f0_min_hz=70.0, f0_max_hz=400.0)


# --------------------------------------------------------------------------- #
# 串位字定位
# --------------------------------------------------------------------------- #
def char_spans(hyp: list[dict]) -> list[list[tuple[float, float]]]:
    """每句的逐字时间跨度：有字级时间就用字级，没有就在句内均匀插值。"""
    out = []
    for h in hyp:
        text = normalize_text(h["text"])
        if not text:
            out.append([])
            continue
        words = h.get("words") or []
        spans: list[tuple[float, float]] = []
        for w in words:
            for _ in normalize_text(w["text"]):
                spans.append((float(w["start"]), float(w["end"])))
        if len(spans) != len(text):
            lo, hi = float(h["start"]), float(h["end"])
            step = max(1e-3, (hi - lo) / len(text))
            spans = [(lo + k * step, lo + (k + 1) * step) for k in range(len(text))]
        out.append(spans)
    return out


def locate(ref: list[dict], hyp: list[dict], match_min: float = 0.4) -> dict:
    """返回 {wrong_role: [句下标], extra: [句下标], missed: [真源行号]}。"""
    pairs = E.align(ref, hyp, match_min)
    used_ref = {i for i, _ in pairs}
    used_hyp = {j for _, j in pairs}
    wrong, right = [], []
    for i, j in pairs:
        (wrong if ref[i]["role"] != hyp[j]["role"] else right).append((i, j))
    extra = [j for j in range(len(hyp)) if j not in used_hyp]
    missed = [i for i in range(len(ref)) if i not in used_ref]
    return {"wrong": wrong, "right": right, "extra": extra, "missed": missed,
            "n_pairs": len(pairs)}


# --------------------------------------------------------------------------- #
# 重叠覆盖
# --------------------------------------------------------------------------- #
def load_regions(path: Path) -> list[tuple[float, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    regs = data["regions"] if isinstance(data, dict) else data
    return [(float(r["start"]), float(r["end"])) for r in regs]


def coverage(spans: list[tuple[float, float]],
             regions: list[tuple[float, float]]) -> list[float]:
    """每个字的时间跨度里，被重叠区覆盖的比例。"""
    if not regions:
        return [0.0] * len(spans)
    starts = np.asarray([r[0] for r in regions])
    ends = np.asarray([r[1] for r in regions])
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    out = []
    for lo, hi in spans:
        hi = max(hi, lo + 1e-3)
        ov = 0.0
        for s, e in zip(starts, ends):
            if e <= lo:
                continue
            if s >= hi:
                break
            ov += max(0.0, min(hi, e) - max(lo, s))
        out.append(min(1.0, ov / (hi - lo)))
    return out


def heuristic_flags(audio: np.ndarray, sr: int, spans: list[tuple[float, float]],
                    params: dict, hop_ms: float = 20.0, win_ms: float = 40.0) -> list[float]:
    """零权重双基频判据：返回每个跨度「双峰帧占比」。"""
    if not spans:
        return []
    win = max(64, int(sr * win_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    n_frames = max(0, 1 + (len(audio) - win) // hop)
    if n_frames <= 0:
        return [0.0] * len(spans)
    frames = frame_signal(audio, win, hop)[:n_frames]
    energy = 10 * np.log10(np.mean(frames ** 2, axis=1) + EPS)
    floor = float(np.percentile(energy, 15.0))
    hop_s = hop / float(sr)
    lag_min = max(2, int(sr / params["f0_max_hz"]))
    lag_max = min(win - 2, int(sr / params["f0_min_hz"]))
    hann = np.hanning(win)

    out = []
    for lo_s, hi_s in spans:
        lo = max(0, int(lo_s / hop_s))
        hi = min(n_frames, int(np.ceil(hi_s / hop_s)) + 1)
        n = hits = 0
        for i in range(lo, hi):
            if energy[i] <= floor + 6.0:
                continue
            n += 1
            frame = frames[i] - float(np.mean(frames[i]))
            denom = float(np.dot(frame, frame))
            if denom <= EPS:
                continue
            ac = np.correlate(frame, frame, mode="full")[win - 1:] / (denom + EPS)
            seg = ac[lag_min:lag_max + 1]
            if seg.size < 4:
                continue
            peaks = [(float(seg[k]), k + lag_min) for k in range(1, seg.size - 1)
                     if seg[k] > seg[k - 1] and seg[k] >= seg[k + 1] and seg[k] >= params["min_peak"]]
            if len(peaks) < 2:
                continue
            peaks.sort(reverse=True)
            (_, l1), (_, l2) = peaks[0], peaks[1]
            ratio = max(l1, l2) / max(1, min(l1, l2))
            if any(abs(ratio - h) < 0.12 for h in (2.0, 3.0)) or ratio < 1.25:
                continue
            spectrum = np.abs(np.fft.rfft(frame * hann, n=512))
            power = spectrum ** 2
            flat = float(np.exp(np.mean(np.log(power + EPS))) / (np.mean(power) + EPS))
            if flat > params["flatness_max"]:
                continue
            hits += 1
        out.append(hits / n if n else 0.0)
    return out


def summarize(fracs: list[float]) -> dict:
    n = len(fracs)
    arr = np.asarray(fracs, dtype=float) if n else np.zeros(0)
    return {
        "chars": n,
        "ge30": int((arr >= 0.3).sum()),
        "ge50": int((arr >= 0.5).sum()),
        "ge80": int((arr >= 0.8).sum()),
        "rate_ge30": round(float((arr >= 0.3).mean()) if n else 0.0, 4),
        "rate_ge50": round(float((arr >= 0.5).mean()) if n else 0.0, 4),
        "mean": round(float(arr.mean()) if n else 0.0, 4),
    }


def probe_run(run_dir: Path, ref: list[dict], regions, audio, sr,
              want_heuristic: bool) -> dict:
    hyp = E.load_run(run_dir, "spk1")
    hyp = [h for h in hyp if h["start"] < CUT_END]
    spans = char_spans(hyp)
    loc = locate(ref, hyp)

    def gather(idx):
        return [s for j in idx for s in spans[j]]

    wrong_spans = gather([j for _, j in loc["wrong"]])
    right_spans = gather([j for _, j in loc["right"]])
    extra_spans = gather(loc["extra"])

    res = {
        "run": run_dir.name, "n_hyp_utt": len(hyp), "n_pairs": loc["n_pairs"],
        "wrong_role_utts": len(loc["wrong"]),
        "wrong_role_chars": len(wrong_spans),
        "wrong_role_by_ref": {
            role: sum(len(spans[j]) for i, j in loc["wrong"] if ref[i]["role"] == role)
            for role in ("teacher", "student")
        },
        "extra_utts": len(loc["extra"]), "extra_chars": len(extra_spans),
        "missed_ref_lines": len(loc["missed"]),
    }
    if regions:
        res["overlap_source"] = "osd"
        res["wrong_role_osd"] = summarize(coverage(wrong_spans, regions))
        res["right_role_osd"] = summarize(coverage(right_spans, regions))
        res["extra_osd"] = summarize(coverage(extra_spans, regions))
    if want_heuristic and audio is not None:
        res["overlap_source_heuristic"] = "dual-f0"
        res["wrong_role_heur"] = summarize(heuristic_flags(audio, sr, wrong_spans, PARAMS_STRICT))
        res["right_role_heur"] = summarize(heuristic_flags(audio, sr, right_spans, PARAMS_STRICT))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["l6_cur_default", "l6_mtd_p1c"])
    ap.add_argument("--audio", default=str(ROOT / "data" / "lecture" / "L6_congcong.mp3"))
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L6_congcong_标注_简表.txt"))
    ap.add_argument("--overlap-json", default=str(ROOT / "reports" / "p3_osd_regions.json"))
    ap.add_argument("--heuristic", action="store_true")
    ap.add_argument("--json-out", default=str(ROOT / "reports" / "p3_overlap_probe.json"))
    args = ap.parse_args()

    ref, _ = E.load_plain_ref(Path(args.ref))
    regions = []
    if args.overlap_json and Path(args.overlap_json).exists():
        regions = load_regions(Path(args.overlap_json))
        print(f"重叠区：{len(regions)} 段，合计 {sum(e - s for s, e in regions):.1f} s")
    elif args.overlap_json:
        print(f"[警告] 找不到 {args.overlap_json}，只报串位字数，不给重叠覆盖")

    audio = None
    if args.heuristic:
        audio = decode(args.audio, 16000)[: int(CUT_END * 16000)]

    out = {"cut_end": CUT_END, "overlap_regions": len(regions), "runs": {}}
    for name in args.runs:
        r = probe_run(ROOT / "outputs" / name, ref, regions, audio, 16000, args.heuristic)
        out["runs"][name] = r
        print(f"\n=== {name} ===")
        print(f"  句 {r['n_hyp_utt']}  配对 {r['n_pairs']}  角色反了的句 {r['wrong_role_utts']}"
              f" → 串位字 {r['wrong_role_chars']}"
              f"（真源侧 师 {r['wrong_role_by_ref']['teacher']}"
              f" / 生 {r['wrong_role_by_ref']['student']}）")
        print(f"  多余字 {r['extra_chars']}（{r['extra_utts']} 句）  漏句 {r['missed_ref_lines']} 行")
        if regions:
            for key in ("wrong_role_osd", "right_role_osd", "extra_osd"):
                s = r[key]
                print(f"  {key:16} ≥30%重叠 {s['ge30']}/{s['chars']} = {s['rate_ge30']*100:.1f}%"
                      f"   ≥50% {s['rate_ge50']*100:.1f}%   ≥80% {s['rate_ge80']*100:.1f}%"
                      f"   均值 {s['mean']*100:.1f}%")
        if args.heuristic:
            for key in ("wrong_role_heur", "right_role_heur"):
                s = r[key]
                print(f"  {key:16} 双峰≥30% {s['ge30']}/{s['chars']} = {s['rate_ge30']*100:.1f}%")

    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {args.json_out}")


if __name__ == "__main__":
    main()

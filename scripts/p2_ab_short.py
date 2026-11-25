"""P2 阶段一：短段对拍（Paraformer vs Qwen3-ASR）。

从整课里按内容类别挑 12 段 20–40 s，两个后端跑同一批音频，
按整段拼接 CER 对比。不接 pipeline，不写 outputs/，零风险。

类别（自动判定，规则可核）：
    rare   含课文生僻词（涔/潸/伶/俐/裸/徘徊/蒸融/游丝/薄雾）
    repeat 含叠词跟读（斜斜/白白/悄悄/默默/渐渐/伶伶俐俐）
    qa     师生快问快答（≥6 句、≥4 次角色切换、平均句长 <8 字）
    read   课文朗读（窗内最长一句 ≥12 字）

用法：
    python scripts/p2_ab_short.py
    python scripts/p2_ab_short.py --n 12 --out reports/p2_ab_short.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.backends.asr import build_asr  # noqa: E402
from src.config import load_config  # noqa: E402
from src.evaluate.text import compute_cer, normalize_text  # noqa: E402
from src.preprocess.audio import decode  # noqa: E402

RARE_WORDS = "涔潸伶俐裸徘徊蒸融游丝薄雾茫茫"
REPEAT_WORDS = ("斜斜", "白白", "悄悄", "默默", "渐渐", "伶伶俐俐", "轻轻悄悄")


def _cat_of(text: str, utts: list[dict]) -> str:
    if any(ch in text for ch in RARE_WORDS):
        return "rare"
    if any(w in text for w in REPEAT_WORDS) or any(text.count(c) >= 4 for c in set(text)):
        return "repeat"
    longest = max((len(u["text"]) for u in utts), default=0)
    switches = sum(1 for a, b in zip(utts, utts[1:]) if a["role"] != b["role"])
    if len(utts) >= 6 and switches >= 4 and len(text) / max(1, len(utts)) < 8:
        return "qa"
    if longest >= 12:
        return "read"
    return ""


def _candidates(utts: list[dict], min_s: float = 20.0, max_s: float = 40.0,
                max_gap_s: float = 0.6) -> list[dict]:
    """只在"连续发声"的片段里起窗。

    真源有 1060 s 是静默（学生默读、写字），窗口一旦跨进静默，参考文本就
    覆盖不满音频，CER 会被"系统多识别出来的字"顶到 100% 以上——那是口径错，
    不是模型错。因此要求：窗内相邻句间隙 ≤0.6 s，且窗口时长落在 [20,40] s。
    """
    out = []
    n = len(utts)
    for i in range(n):
        lo = float(utts[i]["start"])
        j = i
        while j + 1 < n and utts[j + 1]["start"] - utts[j]["end"] <= max_gap_s \
                and float(utts[j + 1]["end"]) - lo <= max_s:
            j += 1
        hi = float(utts[j]["end"])
        if hi - lo < min_s:
            continue
        seg = utts[i:j + 1]
        span = hi - lo
        voiced = sum(float(u["end"]) - float(u["start"]) for u in seg)
        if voiced / span < 0.85:          # 静默占比过高则跳过
            continue
        text = "".join(u["text"] for u in seg)
        cat = _cat_of(normalize_text(text), seg)
        if not cat:
            continue
        out.append({"start": lo, "end": hi, "cat": cat, "text": text,
                    "n_utt": len(seg), "coverage": round(voiced / span, 3),
                    "role_switches": sum(
                        1 for a, b in zip(seg, seg[1:]) if a["role"] != b["role"])})
    return out


def _pick(cands: list[dict], n: int) -> list[dict]:
    """每类最多 n//4 段，按时间均匀取，且互不重叠（重叠会让同一段被重复计分）。"""
    per = max(1, n // 4)

    def overlaps(c: dict, picked: list[dict]) -> bool:
        for p in picked:
            inter = min(c["end"], p["end"]) - max(c["start"], p["start"])
            if inter > 0.2 * min(c["end"] - c["start"], p["end"] - p["start"]):
                return True
        return False

    picked: list[dict] = []
    for cat in ("rare", "repeat", "qa", "read"):
        pool = [c for c in cands if c["cat"] == cat]
        if not pool:
            continue
        step = max(1, len(pool) // per)
        for c in pool[::step]:
            if len([p for p in picked if p["cat"] == cat]) >= per:
                break
            if not overlaps(c, picked):
                picked.append(c)
    if len(picked) < n:
        rest = [c for c in cands if not overlaps(c, picked)]
        step = max(1, len(rest) // max(1, n - len(picked)))
        for c in rest[::step]:
            if len(picked) >= n:
                break
            if not overlaps(c, picked):
                picked.append(c)
    return sorted(picked, key=lambda c: c["start"])[:n]


def _run(backend, audio: np.ndarray, windows: list[dict], sr: int) -> list[dict]:
    out = []
    for w in windows:
        clip = audio[int(round(w["start"] * sr)):int(round(w["end"] * sr))]
        t0 = time.time()
        segs = backend.transcribe(clip, sr, offset=0.0)
        cost = time.time() - t0
        hyp = "".join(s.text for s in segs)
        res = compute_cer(normalize_text(w["text"]), normalize_text(hyp))
        out.append({
            "start": round(w["start"], 2), "end": round(w["end"], 2), "cat": w["cat"],
            "ref": w["text"], "hyp": hyp, "cer": round((res["cer"] or 0.0) / 100.0, 4),
            "n_ref_chars": res["n_ref_chars"],
            "n_seg": len(segs), "seconds": round(cost, 2),
            "rtf": round(cost / max(0.1, w["end"] - w["start"]), 4),
        })
    return out


def _summary(rows: list[dict]) -> dict:
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["cat"] for r in rows}):
        sub = [r for r in rows if r["cat"] == cat]
        n_ref = sum(r["n_ref_chars"] for r in sub)
        by_cat[cat] = {
            "n": len(sub),
            "cer": round(sum(r["cer"] * r["n_ref_chars"] for r in sub) / max(1, n_ref), 4),
            "seconds": round(sum(r["seconds"] for r in sub), 2),
        }
    n_ref = sum(r["n_ref_chars"] for r in rows)
    return {
        "n": len(rows),
        "cer": round(sum(r["cer"] * r["n_ref_chars"] for r in rows) / max(1, n_ref), 4),
        "seconds": round(sum(r["seconds"] for r in rows), 2),
        "by_cat": by_cat,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P2 阶段一短段对拍")
    ap.add_argument("--audio", default="data/lecture/L6_congcong.mp3")
    ap.add_argument("--ref", default="annot/L6_congcong/ref.json")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default="reports/p2_ab_short.json")
    ap.add_argument("--backends", default="paraformer,qwen3_asr")
    args = ap.parse_args()

    utts = json.loads(Path(args.ref).read_text(encoding="utf-8"))["utterances"]
    windows = _pick(_candidates(utts), args.n)
    audio = decode(args.audio, 16000)
    print(f"音频 {len(audio)/16000:.1f} s；选段 {len(windows)} 个")
    for w in windows:
        print(f"  [{w['cat']:6}] {w['start']:7.1f}-{w['end']:7.1f} "
              f"({w['end']-w['start']:5.1f}s, {w['n_utt']:2d}句) {normalize_text(w['text'])[:28]}")

    report: dict = {"audio": args.audio, "ref": args.ref, "windows": windows, "backends": {}}
    for name in [b.strip() for b in args.backends.split(",") if b.strip()]:
        cfg = load_config(None, [f"asr.backend={name}"])
        backend = build_asr(cfg)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        t0 = time.time()
        rows = _run(backend, audio, windows, 16000)
        total = time.time() - t0
        peak = None
        try:
            import torch
            if torch.cuda.is_available():
                peak = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        except Exception:
            pass
        inner = getattr(backend, "inner", None)
        report["backends"][name] = {
            "summary": _summary(rows),
            "rows": rows,
            "wall_s": round(total, 2),
            "peak_vram_mb": peak,
            "inner_peak_vram_mb": round(getattr(inner, "peak_vram_mb", 0.0), 1) if inner else None,
        }
        print(f"\n== {name}: CER {report['backends'][name]['summary']['cer']*100:.2f}% "
              f"用时 {total:.1f}s 峰值显存 {peak} MB")
        for r in rows:
            print(f"  {r['cat']:6} {r['start']:7.1f} CER {r['cer']*100:5.2f}% {r['seconds']:5.1f}s")
        # 释放，避免两个模型同时占显存
        if inner is not None and hasattr(inner, "unload"):
            inner.unload()
        else:
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

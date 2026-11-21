"""对"系统 vs 真源"的角色分歧做第三方仲裁，估计真源本身的错误量。

背景：`eval_vs_ref.py` 的分段级角色正确率把参考当真值，但真源里既有
  - 人工按字数比例拆出来的分段（系统一句必然只能对上一半）；
  - 人工补进去、系统从未产出的短应答（"老师好""没有"）；
  - 由 `configs/L6_role_model.json` 判读填写的模型组；
因此"与参考不符"不等于"系统错"，直接读分段级正确率会系统性低估。

仲裁用手机录音机的独立转写（`annot/L6_congcong/phone_transcript.txt`）。它不是真值，
是第三套 ASR + 另一种分段器：如果手机那边把同一时刻判给了系统所说的角色，就说明
真源这一格更可能是标错；如果判给真源的角色，则是系统错。裁决只覆盖"两边不一致"的格子，
一致的格子不参与，避免用一份机器判断去推翻另一份。

用法：
    python scripts/audit_disputes.py --run outputs/l6_seam_off \
        --ref annot/L6_congcong/ref.json \
        --phone annot/L6_congcong/phone_ref.json \
        --out reports/disputes_l6_seam_off.json

口径：
  - 角色只在 teacher / student 之间比，unknown 与 none 单列；
  - 手机块只有起始时刻，结束时刻取下一块起点，因此长独白块内部无法细分，
    重叠时长接近时记为 ambiguous，不计入任何一侧。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate.text import normalize_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MATCH_MIN = 0.5


def bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--phone", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--teacher-phone", default="说话人1",
                    help="手机转写里教师的说话人标签，用于给映射定锚")
    args = ap.parse_args()

    run = Path(args.run)
    data = json.loads((run / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    teacher = (metrics.get("summary") or {}).get("teacher")
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    phone = json.loads(Path(args.phone).read_text(encoding="utf-8"))
    blocks = phone["blocks"]

    scope = ref.get("scope_s")
    if scope:
        lo, hi = float(scope[0]), float(scope[1])
        utts = [u for u in utts if u["end"] > lo and u["start"] < hi]
    ref_utts = ref["utterances"]

    def role_of(spk: str) -> str:
        return "teacher" if spk == teacher else "student"

    # ---------- 1. 文本锚定配对 ----------
    # 先按时间圈定候选（必须与该参考分段有重叠），再在候选里用字符双连字选最佳。
    # 只用文本会在"老师好""匆匆"这种 2–3 字短句上匹配到全课任意同类短句，
    # 只用时间又会被真源的近似时刻带偏，两者合起来才稳。
    hyp_text = [(u, bigrams(normalize_text(u["text"]))) for u in utts]
    pairs: list[dict] = []
    for r in ref_utts:
        rb = bigrams(normalize_text(r["text"]))
        cands = [(u, hb) for u, hb in hyp_text
                 if overlap(u["start"], u["end"], r["start"], r["end"]) > 0 and hb]
        if not cands:
            pairs.append({"ref": r, "hyp": None, "hyp_role": None, "score": 0.0,
                          "matched": False, "basis": "none"})
            continue
        scored = [(len(rb & hb) / len(rb), u) for u, hb in cands] if rb else []
        scored.sort(key=lambda x: -x[0])
        text_best_score, text_best = (scored[0] if scored else (0.0, None))
        if len(normalize_text(r["text"])) >= 4 and text_best_score >= MATCH_MIN:
            best, basis = text_best, "text"
        else:
            # 短句或文本对不上：退回"时间重叠最大"
            best = max(cands, key=lambda c: overlap(c[0]["start"], c[0]["end"],
                                                    r["start"], r["end"]))[0]
            basis = "time"
        hyp_role = role_of(best["speaker"])
        pairs.append({
            "ref": r, "hyp": best, "hyp_role": hyp_role,
            "score": round(text_best_score, 3), "matched": True, "basis": basis,
        })

    # ---------- 2. 手机说话人 -> 角色映射 ----------
    # 只用"系统与真源一致"的格子投票，避免拿分歧格子自证。教师那一路用
    # --teacher-phone 定锚（开场问候语所在块），防止全课投票被学生簇带偏。
    vote: dict[str, Counter] = defaultdict(Counter)
    for p in pairs:
        if not p["matched"] or p["hyp_role"] != p["ref"]["role"]:
            continue
        u = p["hyp"]
        for b in blocks:
            ov = overlap(u["start"], u["end"], b["start"], b["end"])
            if ov > 0:
                vote[b["speaker"]][p["ref"]["role"]] += ov
    spk_role: dict[str, str] = {}
    for spk, c in vote.items():
        spk_role[spk] = c.most_common(1)[0][0]
    anchor = args.teacher_phone
    if anchor in phone["speakers"]:
        spk_role[anchor] = "teacher"
    roles = Counter(spk_role.values())

    def phone_role(a0: float, a1: float) -> tuple[str | None, float]:
        """返回 (角色, 置信度=该角色覆盖占比)。"""
        acc: Counter = Counter()
        for b in blocks:
            ov = overlap(a0, a1, b["start"], b["end"])
            if ov > 0:
                acc[spk_role.get(b["speaker"], "unknown")] += ov
        total = sum(acc.values())
        if total <= 0:
            return None, 0.0
        r, v = acc.most_common(1)[0]
        return r, v / total

    # ---------- 3. 分歧仲裁 ----------
    disputes: list[dict] = []
    verdicts: Counter = Counter()
    for p in pairs:
        if not p["matched"]:
            verdicts["unmatched"] += 1
            continue
        if p["hyp_role"] == p["ref"]["role"]:
            verdicts["agree"] += 1
            continue
        u = p["hyp"]
        ref_txt = normalize_text(p["ref"]["text"])
        # 短应答（<5 字）与人工按字数比例拆出来的分段，手机块 3 s 级的时间精度
        # 不足以裁决，单列不参与统计——否则会用一份粗粒度判断去推翻另一份细判断。
        if len(ref_txt) < 5 or p["ref"].get("approx_time"):
            verdict = "low_info"
        else:
            prole, conf = phone_role(u["start"], u["end"])
            if prole is None or conf < 0.6:
                verdict = "ambiguous"
            elif prole == p["hyp_role"]:
                verdict = "supports_system"
            elif prole == p["ref"]["role"]:
                verdict = "supports_ref"
            else:
                verdict = "ambiguous"
        verdicts[verdict] += 1
        disputes.append({
            "ref_text": p["ref"]["text"][:28],
            "ref_role": p["ref"]["role"],
            "hyp_text": u["text"][:28],
            "hyp_role": p["hyp_role"],
            "at": round(u["start"], 1),
            "text_score": p["score"],
            "group": p["ref"].get("group"),
            "approx_time": bool(p["ref"].get("approx_time")),
            "basis": p["basis"],
            "phone_role": prole if verdict not in ("low_info",) else None,
            "phone_conf": round(conf, 2) if verdict not in ("low_info",) else None,
            "verdict": verdict,
        })

    n_matched = verdicts["agree"] + verdicts["supports_system"] + \
        verdicts["supports_ref"] + verdicts["ambiguous"] + verdicts["low_info"]
    n_decidable = verdicts["agree"] + verdicts["supports_system"] + \
        verdicts["supports_ref"] + verdicts["ambiguous"]
    acc_raw = (verdicts["agree"] + verdicts["low_info"]) / max(1, n_matched)
    acc_fix = (verdicts["agree"] + verdicts["low_info"] + verdicts["supports_system"]) / max(1, n_matched)
    out = {
        "run": str(run).replace("\\", "/"),
        "ref": str(args.ref).replace("\\", "/"),
        "teacher": teacher,
        "n_ref_parts": len(ref_utts),
        "n_matched": n_matched,
        "verdicts": dict(verdicts),
        "acc_text_anchored": round(acc_raw, 4),
        "acc_after_phone_correction": round(acc_fix, 4),
        "n_decidable": n_decidable,
        "phone_speaker_role": spk_role,
        "phone_role_counts": dict(roles),
        "disputes": disputes,
    }
    outpath = Path(args.out) if args.out else ROOT / "reports" / "disputes.json"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"参考分段 {len(ref_utts)} | 文本配对 {n_matched} | "
          f"一致 {verdicts['agree']} / 系统获支持 {verdicts['supports_system']} / "
          f"真源获支持 {verdicts['supports_ref']} / 无法裁决 {verdicts['ambiguous']} / "
          f"配不上 {verdicts['unmatched']}")
    print(f"文本锚定正确率 {acc_raw:.1%} -> 第三方仲裁后 {acc_fix:.1%}")
    print(f"手机说话人映射 {spk_role}")
    for d in disputes[:12]:
        print(f"  [{d['verdict']:15s}] @{d['at']:7.1f}s ref={d['ref_role']:7s} "
              f"hyp={d['hyp_role']:7s} phone={d['phone_role']} "
              f"ref:{d['ref_text']} | hyp:{d['hyp_text']}")
    print(f"-> {outpath}")


if __name__ == "__main__":
    main()

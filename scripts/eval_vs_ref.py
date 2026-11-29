"""用人工真源评价任意一次运行：角色 DER、CER、断句、提问、回合。

与 `audit_annotation.py` 的区别：
  - `audit_annotation.py` 核算的是"标注表本身"（人工 vs 系统逐行对照，只适用于
    生成标注表的那一次运行）；
  - 本脚本用 `scripts/annot_to_ref.py` 产出的真源，可以评**任何一次新运行**，
    因此能给出"改进前 / 改进后"的同一把尺子。

口径：
  - **真源的时间是"旧版切句"给的**：标注表里的起止时刻来自被标注的那次运行，而那次
    运行的逐字时间戳受一个已知 bug 影响（标点字符参与时长分摊），段跨度偏大。因此
    真源可信的是 **顺序、角色、文本、提问标记**，不是"这段语音到哪一秒为止"。
    结论：CER、提问 P/R、角色标签错误率（CONF）、话轮、句数可用于跨版本比较；
    MISS / FA / 时长占比 **不跨版本比**，只作诊断（`der` 字段里照常输出）。
  - CER 在整篇拼接文本上算（与断句无关），另有逐句 CER 反映实际使用体验。
  - 断句错误单独统计：一句覆盖多个参考组 = 并句；一个参考组被切成多句 = 切句。
  - 提问用"每个参考组覆盖最多的系统句"做配对，避免边界抖动影响 P/R。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate.der import compute_der
from src.evaluate.text import edit_distance, normalize_text
from src.speaker.rttm import Turn

ROOT = Path(__file__).resolve().parent.parent


def load_run(run_dir: Path) -> tuple[list[dict], dict]:
    tpath = run_dir / "transcript.json"
    mpath = run_dir / "metrics.json"
    if not tpath.exists():
        raise SystemExit(f"缺少 {tpath}")
    data = json.loads(tpath.read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    metrics = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    return utts, metrics


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def role_of(spk: str, teacher: str | None) -> str:
    return "teacher" if spk == teacher else "student"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="运行输出目录，如 outputs/interact_v4/L5_erquan")
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L5_erquan" / "ref.json"))
    ap.add_argument("--tag", default=None, help="报告里的运行名，默认取 run 目录名")
    ap.add_argument("--label", default="", help="给人看的版本标签，如 baseline / opt1+2")
    ap.add_argument("--out", default=None, help="结果 JSON 路径")
    args = ap.parse_args()

    run_dir = Path(args.run)
    tag = args.tag or run_dir.name
    utts, metrics = load_run(run_dir)
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    ref_utts = ref["utterances"]
    ref_groups = ref["groups"]

    # 真源声明了"课堂范围"（如 L6 课末有与课堂无关的旁白）时，把范围外的系统句剔掉，
    # 否则那段话会同时抬高 CER 和角色错误率——它本来就不该被评。
    scope = ref.get("scope_s")
    if scope:
        lo, hi = float(scope[0]), float(scope[1])
        utts = [u for u in utts if u["end"] > lo and u["start"] < hi]

    teacher = (metrics.get("summary") or {}).get("teacher")
    total_s = max(
        [u["end"] for u in utts] + [u["end"] for u in ref_utts] + [0.0]
    )

    # ---------- 1. 角色级 DER ----------
    ref_turns = [Turn(u["start"], u["end"], u["role"]) for u in ref_utts]
    hyp_turns = [Turn(u["start"], u["end"], role_of(u["speaker"], teacher)) for u in utts]
    # 真源边界来自某一次运行的切句，换一次运行就会有几十毫秒的错位。collar 0.25 s
    # 用来吸收这种机械化噪声；同时报一个 1.0 s 的宽松口径，说明结论不依赖边界对齐。
    der = compute_der(ref_turns, hyp_turns, total_s, collar_s=0.25, ignore_overlap=False)
    der_wide = compute_der(ref_turns, hyp_turns, total_s, collar_s=1.0, ignore_overlap=False)

    # ---------- 2. 角色标签一致率（按系统句，时长加权） ----------
    w_ok = w_all = 0.0
    role_conf: Counter[tuple[str, str]] = Counter()
    for u in utts:
        best, best_ov = None, 0.0
        for r in ref_utts:
            ov = overlap(u["start"], u["end"], r["start"], r["end"])
            if ov > best_ov:
                best, best_ov = r, ov
        if best is None:
            continue
        hyp = role_of(u["speaker"], teacher)
        w_all += u["end"] - u["start"]
        if hyp == best["role"]:
            w_ok += u["end"] - u["start"]
        role_conf[(best["role"], hyp)] += 1

    # ---------- 3d. 文本锚定的角色正确率 ----------
    # 上面的分段级口径靠"时间重叠最大"配对，而真源的时间轴来自旧版切句；新版一旦
    # 移动了句界（对齐保留停顿、局部换人复核重切），配对就会跟着漂，错的其实是尺子。
    # 这里改用**文本**配对：对每个参考分段，找包含它字符双连字最多的系统句。
    # 只统计能配上（覆盖率 ≥ 阈值）的分段，因此它度量的是"认出来的那句话给了谁"，
    # 与时间轴漂移无关。配不上的分段单列，代表系统没产出这段文字。
    def bigrams(s: str) -> set[str]:
        return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}

    hyp_text = [(u, bigrams(normalize_text(u["text"]))) for u in utts]
    MATCH_MIN = 0.5
    txt_ok = txt_all = 0
    txt_nomatch = 0
    txt_nomatch_ex: list[str] = []
    for r in ref_utts:
        rb = bigrams(normalize_text(r["text"]))
        if not rb:
            continue
        best, best_score = None, 0.0
        for u, hb in hyp_text:
            if not hb:
                continue
            score = len(rb & hb) / len(rb)
            if score > best_score:
                best, best_score = u, score
        if best is None or best_score < MATCH_MIN:
            txt_nomatch += 1
            if len(txt_nomatch_ex) < 8:
                txt_nomatch_ex.append(r["text"][:16])
            continue
        txt_all += 1
        txt_ok += role_of(best["speaker"], teacher) == r["role"]
    text_match = {
        "acc": round(txt_ok / max(1, txt_all), 4),
        "n_matched": txt_all,
        "n_nomatch": txt_nomatch,
        "nomatch_ex": txt_nomatch_ex,
        "match_min": MATCH_MIN,
    }

    # ---------- 3. 文本：整篇 CER + 分角色 CER ----------
    hyp_all = normalize_text("".join(u["text"] for u in utts))
    ref_all = normalize_text("".join(p["text"] for g in ref_groups
                                     for p in g["parts"] if p["role"] != "other"))
    d_all, *_ = edit_distance(ref_all, hyp_all)
    cer_all = d_all / max(1, len(ref_all))

    # 分角色：把系统句按"覆盖最多的参考角色"分组后拼接
    by_role: dict[str, list[str]] = {"teacher": [], "student": []}
    ref_by_role: dict[str, list[str]] = {"teacher": [], "student": []}
    bad = [r for r in ref_utts if r["role"] not in ref_by_role]
    if bad:
        raise SystemExit(
            f"[中止] 参考里有 {len(bad)} 条不是 teacher/student 的分段（角色 = "
            f"{sorted({r['role'] for r in bad})}），常见原因是标注表有空的“标注说话人”。"
            f"先回 annot_to_ref 补齐。")
    for r in ref_utts:
        ref_by_role[r["role"]].append(r["text"])
    for u in utts:
        best, best_ov = None, 0.0
        for r in ref_utts:
            ov = overlap(u["start"], u["end"], r["start"], r["end"])
            if ov > best_ov:
                best, best_ov = r, ov
        if best is None:
            continue
        by_role[best["role"]].append(u["text"])
    cer_role = {}
    for role in ("teacher", "student"):
        rr = normalize_text("".join(ref_by_role[role]))
        hh = normalize_text("".join(by_role[role]))
        dd, *_ = edit_distance(rr, hh)
        cer_role[role] = round(dd / max(1, len(rr)), 4)

    # ---------- 3b. 分段级角色正确率（对跨度不敏感，可跨版本比较） ----------
    # 对每个"参考分段"（190 个，教师/学生各有真实时刻），找覆盖它最多的系统句，
    # 比角色。相比帧级 CONF，它不会被"旧版段跨度偏大"这类口径问题放大或掩盖。
    part_ok = part_all = 0
    part_conf: Counter[tuple[str, str]] = Counter()
    part_miss: list[dict] = []
    # 逐参考分段先算一次"覆盖最多的系统句"，再按不同口径聚合——避免为每个子集
    # 重复一遍 O(n_ref × n_hyp) 的双层循环。
    per_ref: list[dict] = []
    for r in ref_utts:
        best, best_ov = None, 0.0
        for u in utts:
            ov = overlap(u["start"], u["end"], r["start"], r["end"])
            if ov > best_ov:
                best, best_ov = u, ov
        hyp_role = role_of(best["speaker"], teacher) if (best is not None and best_ov > 0) else None
        per_ref.append({"r": r, "hyp": hyp_role})
        part_all += 1
        if hyp_role is None:
            part_miss.append({"text": r["text"][:20], "ref": r["role"], "hyp": None})
            continue
        if hyp_role == r["role"]:
            part_ok += 1
        else:
            part_conf[(r["role"], hyp_role)] += 1
            part_miss.append({"text": r["text"][:20], "ref": r["role"], "hyp": hyp_role,
                              "at": round(r["start"], 1)})

    # 分段级还有一版"剔除拆分组"（approx_time）的口径：人工把一句话拆给两个人后，
    # 系统一句必然只能对上一半，这部分不公平，单列出来便于跨课比较。
    solid_ok = solid_all = 0
    for row in per_ref:
        if row["r"].get("approx_time"):
            continue
        solid_all += 1
        solid_ok += row["hyp"] == row["r"]["role"]

    # 3c. 真源可信度分层。L6 的 302 个参考分段里只有 52 组是人工逐句核过的，
    # 其余由 L6_role_model.json 依"系统文本 + 手机转写 + 话轮结构"三路判读填写。
    # 与参考不符不一定等于系统错，所以按可信度分层再报一次，用来给出测量下界：
    #   human      —— 人工核对组，最接近真值；
    #   notlowconf —— 去掉 18 个模型自评低置信组后的主体。
    # 两个子集都还带 approx_time 的拆分组，故与 solid 口径不可直接相加。
    prov = ref.get("provenance") or {}
    gprov: dict[int, str] = {}
    for g in ref_groups:
        if "provenance" in g:
            gprov[int(g["index"])] = g["provenance"]
    lowconf = set(int(i) for i in (prov.get("model_low_conf") or []))
    human_ok = human_all = hc_ok = hc_all = 0
    for row in per_ref:
        gidx = int(row["r"].get("group", -1))
        ok = row["hyp"] == row["r"]["role"]
        if gprov.get(gidx, "human") == "human":
            human_all += 1
            human_ok += ok
        if gidx not in lowconf:
            hc_all += 1
            hc_ok += ok
    ref_trust = None
    if prov:
        ref_trust = {
            "human_groups": prov.get("human_groups"),
            "model_groups": prov.get("model_groups"),
            "n_low_conf": len(lowconf),
            "role_part_acc_human": round(human_ok / max(1, human_all), 4),
            "n_human": human_all,
            "role_part_acc_highconf": round(hc_ok / max(1, hc_all), 4),
            "n_highconf": hc_all,
        }

    # ---------- 4. 断句 ----------
    # 真源的分组边界来自被评测的那次分段，所以"并句/切句"在 baseline 上恒为 0，
    # 换个运行才有意义。真正可比的缺陷指标是 **一句话里塞了几个角色**：
    n_ref_groups = len(ref_groups)
    cross_role = 0
    role_span: Counter[str] = Counter()
    for u in utts:
        ov = Counter()
        for r in ref_utts:
            o = overlap(u["start"], u["end"], r["start"], r["end"])
            if o > 0:
                ov[r["role"]] += o
        strong = [k for k, v in ov.items() if v >= 0.3]
        if len(strong) >= 2:
            cross_role += 1
            role_span["teacher+student"] += 1
        elif strong:
            role_span[strong[0]] += 1
        else:
            role_span["none"] += 1
    short_utt = sum(1 for u in utts if len(normalize_text(u["text"])) < 4)

    # ---------- 5. 提问：参考组 -> 覆盖最多的系统句 ----------
    tp = fp = fn = 0
    for g in ref_groups:
        best, best_ov = None, 0.0
        for u in utts:
            ov = overlap(u["start"], u["end"], g["start"], g["end"])
            if ov > best_ov:
                best, best_ov = u, ov
        hyp_q = bool(best and best.get("is_question"))
        ref_q = bool(g["is_question"])
        tp += int(hyp_q and ref_q)
        fp += int(hyp_q and not ref_q)
        fn += int(ref_q and not hyp_q)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    # ---------- 6. 回合 ----------
    def switches(seq: list[str]) -> int:
        n, prev = 0, None
        for s in seq:
            if prev is not None and s != prev:
                n += 1
            prev = s
        return n

    sys_sw = switches([role_of(u["speaker"], teacher) for u in sorted(utts, key=lambda x: x["start"])])
    ref_sw = switches([u["role"] for u in sorted(ref_utts, key=lambda x: x["start"])])

    q = metrics.get("quality") or {}
    meta = metrics.get("meta") or {}
    result = {
        "tag": tag,
        "label": args.label,
        "run": str(run_dir).replace("\\", "/"),
        "ref": str(args.ref).replace("\\", "/"),
        "teacher": teacher,
        "n_utt": len(utts),
        "n_ref_groups": n_ref_groups,
        "comparable": ["cer_all", "cer_role", "question", "der.conf", "turns", "segmentation"],
        "caveat": "真源时间来自旧版切句，MISS/FA/时长占比不可跨版本比较",
        "der": {k: round(v, 4) if isinstance(v, float) else v for k, v in der.items() if k != "per_speaker"},
        "der_collar1s": {k: round(v, 4) if isinstance(v, float) else v for k, v in der_wide.items()
                         if k != "per_speaker"},
        "role_label_acc_maxoverlap": round(w_ok / max(1e-9, w_all), 4),
        "ref_speech_s": round(der.get("ref_duration_s") or 0.0, 1),
        "role_confusion": {f"ref{k[0]}_hyp{k[1]}": v for k, v in role_conf.items()},
        "role_part_acc": round(part_ok / max(1, part_all), 4),
        "role_part_n": part_all,
        "role_part_acc_solid": round(solid_ok / max(1, solid_all), 4),
        "role_part_n_solid": solid_all,
        "role_part_confusion": {f"ref{k[0]}_hyp{k[1]}": v for k, v in part_conf.items()},
        "role_part_wrong": part_miss[:12],
        "ref_trust": ref_trust,
        "role_text_match": text_match,
        "cer_all": round(cer_all, 4),
        "cer_role": cer_role,
        "segmentation": {
            "n_utt": len(utts), "n_ref_groups": n_ref_groups,
            "cross_role_utt": cross_role,
            "cross_role_ratio": round(cross_role / max(1, len(utts)), 4),
            "short_utt": short_utt,
            "covered_by": dict(role_span),
        },
        "question": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
            "n_predicted_ref_groups": tp + fp,
            "denominator_note": "P/R 在参考组覆盖配对上计算；n_hyp 是原始系统句数，分母不同",
            "n_ref": sum(1 for g in ref_groups if g["is_question"]),
            "n_hyp": sum(1 for u in utts if u.get("is_question")),
        },
        "turns": {"system": sys_sw, "ref": ref_sw},
        "rtf": meta.get("rtf"),
        "gpu_mb": meta.get("gpu_peak_mb"),
        "split_at_turn": q.get("segments_split_at_turn"),
    }

    out = Path(args.out) if args.out else ROOT / "reports" / f"eval_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[{tag}] {args.label}")
    der_ = result["der"]
    print(f"  角色标签错误率 CONF {der_.get('conf', 0):.2f}%（可比） | "
          f"MISS {der_.get('miss', 0):.1f}% / FA {der_.get('fa', 0):.1f}%（口径受限，仅诊断）")
    print(f"  DER 合计 {der_.get('der', 0):.2f}% (collar .25) / {der_wide.get('der', 0):.2f}% (collar 1.0) | "
          f"最大重叠匹配一致率 {result['role_label_acc_maxoverlap']:.1%}")
    print(f"  分段级角色正确率 {result['role_part_acc']:.1%}（{part_ok}/{part_all}，可比）"
          f" | 剔除人工拆分组后 {result['role_part_acc_solid']:.1%}"
          f"（{solid_ok}/{solid_all}）"
          f" | 混淆 {result['role_part_confusion']}")
    if ref_trust:        print(f"  真源可信度分层：人工核对组 {ref_trust['role_part_acc_human']:.1%}"
              f"（{round(ref_trust['role_part_acc_human']*ref_trust['n_human'])}/{ref_trust['n_human']}）"
              f" | 剔除 {ref_trust['n_low_conf']} 个低置信模型组后 "
              f"{ref_trust['role_part_acc_highconf']:.1%}（{ref_trust['n_highconf']} 段）"
              f" | 真源构成 人工 {ref_trust['human_groups']} 组 / 模型判读 {ref_trust['model_groups']} 组")
    print(f"  文本锚定角色正确率 {text_match['acc']:.1%}"
          f"（配对 {text_match['n_matched']} 段，配不上 {text_match['n_nomatch']} 段）")
    print(f"  CER 整篇 {result['cer_all']:.2%} | 教师侧 {cer_role['teacher']:.2%} | 学生侧 {cer_role['student']:.2%}")
    print(f"  断句 跨角色句 {cross_role}/{len(utts)} ({cross_role/max(1,len(utts)):.1%})"
          f" | 短句 {short_utt} | 句数 {len(utts)} vs 参考分段 {len(ref_utts)}")
    print(f"  提问 P {precision:.1%} R {recall:.1%} (tp{tp}/fp{fp}/fn{fn}) | 回合 {sys_sw} vs 参考 {ref_sw}")
    print(f"  RTF {meta.get('rtf')} | 显存 {meta.get('gpu_peak_mb')} MB")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()

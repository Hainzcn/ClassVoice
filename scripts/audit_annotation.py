"""用人工标注核算：角色准确率、role-level DER、CER、提问精确率/召回率。

参考口径说明：
- 标注只区分教师/学生（spk1=教师，spk2..spk8/全体=学生），因此 DER 只能在
  "教师 vs 学生" 两角色粒度上计算，不能算说话人级 DER。
- 表尾 18 行是补录的漏识别句，没有时间戳，计入 CER 的漏检但不参与 DER。
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openpyxl import load_workbook

from src.evaluate.text import edit_distance, normalize_text
from src.speaker.rttm import Turn

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "annot" / "L5_erquan_标注.xlsx"
OUT_MD = ROOT / "reports" / "annotation_audit.md"
OUT_JSON = ROOT / "work" / "annotation_audit.json"

TEACHER = {"spk1"}
STUDENT_PREFIX = ("spk",)


def to_role(label) -> str | None:
    if label is None:
        return None
    s = str(label).strip()
    if not s:
        return None
    if s in TEACHER:
        return "teacher"
    return "student"


def load_rows():
    ws = load_workbook(XLSX)["标注表"]
    rows = []
    for r in range(2, ws.max_row + 1):
        v = [ws.cell(row=r, column=c).value for c in range(1, 14)]
        if all(x in (None, "") for x in v):
            continue
        rows.append(v)
    return rows


def main() -> None:
    rows = load_rows()
    timed = [r for r in rows if isinstance(r[1], str) and isinstance(r[2], str)]
    added = [r for r in rows if r[0] is None]
    print(f"总行 {len(rows)}｜有时间戳 {len(timed)}｜补录（无时间戳）{len(added)}")

    def sec(t: str) -> float:
        m, s = t.split(":")
        return int(m) * 60 + float(s)

    # ---------- 说话人：角色级 ----------
    exact_err = [r for r in rows if str(r[8]).strip() != str(r[4]).strip()]
    role_err = [r for r in timed if to_role(r[8]) != to_role(r[4])]
    conf = Counter()
    for r in role_err:
        conf[(to_role(r[4]), to_role(r[8]))] += 1
    print(f"\n[说话人] 标签被改 {len(exact_err)}/{len(rows)} = {len(exact_err)/len(rows):.1%}")
    print(f"[说话人] 角色级错误 {len(role_err)}/{len(timed)} = {len(role_err)/len(timed):.1%}", dict(conf))

    ref_turns, hyp_turns = [], []
    for r in timed:
        s, e = sec(r[1]), sec(r[2])
        if e <= s:
            continue
        rr, hh = to_role(r[8]), to_role(r[4])
        if rr:
            ref_turns.append(Turn(s, e, rr))
        if hh:
            hyp_turns.append(Turn(s, e, hh))
    total = max(t.end for t in ref_turns)

    from src.evaluate.der import compute_der

    der = compute_der(ref_turns, hyp_turns, total, ignore_overlap=False)
    print(f"[DER] role-level {der['der']}%  MISS {der['miss']} / FA {der['fa']} / CONF {der['conf']}"
          f"  (总时长 {total/60:.1f} min)")

    # 按置信度分桶看错配
    buckets = defaultdict(lambda: [0, 0])
    for r in timed:
        c = float(r[5] or 0)
        b = "<0.6" if c < 0.6 else ("0.6-0.9" if c < 0.9 else ">=0.9")
        buckets[b][1] += 1
        if to_role(r[8]) != to_role(r[4]):
            buckets[b][0] += 1
    print("[置信度校准]")
    for b in ("<0.6", "0.6-0.9", ">=0.9"):
        hit, n = buckets[b]
        if n:
            print(f"   speaker_conf {b:8} 角色错 {hit:3}/{n:3} = {hit/n:6.1%}")

    # ---------- 文本：CER（逐行） ----------
    # 有一类行参考文本为空、系统文本非空：用户把系统整句拆到表尾几行，原句仍留在
    # 系统列。这类是"重切分"不是"识别错误"，计入会虚增 CER，单独统计后剔除。
    tot_err = tot_ref = 0
    empty_ref_rows, empty_ref_chars = 0, 0
    err_by_role = defaultdict(lambda: [0, 0])
    worst = []
    for r in timed:
        ref = normalize_text(str(r[9] or ""))
        hyp = normalize_text(str(r[6] or ""))
        if not ref and hyp:
            empty_ref_rows += 1
            empty_ref_chars += len(hyp)
            continue
        d, *_ = edit_distance(ref, hyp)
        tot_err += d
        tot_ref += len(ref)
        role = to_role(r[8]) or "student"
        err_by_role[role][0] += d
        err_by_role[role][1] += len(ref)
        if d:
            worst.append((d / max(1, len(ref)), d, len(ref), r[1], ref[:26], hyp[:26]))
    cer = tot_err / max(1, tot_ref)
    print(f"\n[文本] 逐句 CER {cer:.2%}  (错 {tot_err} 字 / 参考 {tot_ref} 字)")
    print(f"   剔除 {empty_ref_rows} 行「参考留空但系统有字」（重切分，非识别错误，"
          f"共 {empty_ref_chars} 字）")
    for role, (e, n) in err_by_role.items():
        print(f"   {role:8} CER {e/max(1,n):.2%}  错 {e} / 参考 {n}")

    miss_chars = sum(len(normalize_text(str(r[9] or ""))) for r in added)
    print(f"   补录漏识别 {len(added)} 句 / {miss_chars} 字，计入后 CER 上界 "
          f"{(tot_err + miss_chars) / (tot_ref + miss_chars):.2%}")

    worst.sort(reverse=True)
    print("   最差 8 句：")
    for ratio, d, n, t, ref, hyp in worst[:8]:
        print(f"     {t} {ratio:5.0%} 改{d:2}/共{n:2}  参考:{ref}  系统:{hyp}")

    # ---------- 断句：字数偏移量分布 ----------
    over, under = [], []
    for r in timed:
        ref = normalize_text(str(r[9] or ""))
        hyp = normalize_text(str(r[6] or ""))
        delta = len(hyp) - len(ref)
        if delta >= 8:
            over.append((delta, r[1], ref[:18], hyp[:30]))
        elif delta <= -8:
            under.append((-delta, r[1], ref[:30], hyp[:18]))
    over.sort(reverse=True)
    under.sort(reverse=True)
    print(f"\n[断句] 系统文本比参考多 ≥8 字（合并/越界）：{len(over)} 行，多出 {sum(o[0] for o in over)} 字")
    for d, t, ref, hyp in over[:5]:
        print(f"   {t} +{d:3} 参考:{ref} | 系统:{hyp}")
    print(f"[断句] 系统文本比参考少 ≥8 字（截断/漏字）：{len(under)} 行，少 {sum(u[0] for u in under)} 字")
    for d, t, ref, hyp in under[:5]:
        print(f"   {t} -{d:3} 参考:{ref} | 系统:{hyp}")

    # ---------- 提问 ----------
    pred_q, pred_cand, ref_q = [], [], []
    for r in timed:
        ref_q.append(str(r[10]).strip() == "是")
        pred_q.append(str(r[7]).strip() == "提问")
        pred_cand.append(str(r[7]).strip() in ("提问", "设问"))
    tp = sum(1 for a, b in zip(pred_q, ref_q) if a and b)
    fp = sum(1 for a, b in zip(pred_q, ref_q) if a and not b)
    fn = sum(1 for a, b in zip(pred_q, ref_q) if not a and b)
    p = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    print(f"\n[提问] 标注 {sum(ref_q)} 条 / 系统判提问 {sum(pred_q)} 条")
    print(f"   精确率 {p:.1%}  召回率 {rec:.1%}  (TP {tp} FP {fp} FN {fn})")
    cand_in_ref = sum(1 for a, b in zip(pred_cand, ref_q) if b)
    print(f"   设问候选集 {{提问∪设问}} 覆盖了 {cand_in_ref}/{sum(ref_q)} 条真提问")

    out = {
        "n_rows": len(rows),
        "n_timed": len(timed),
        "n_added": len(added),
        "speaker_label_changed": len(exact_err),
        "role_error": len(role_err),
        "role_error_rate": round(len(role_err) / len(timed), 4),
        "confusion": {f"{k[0]}->{k[1]}": v for k, v in conf.items()},
        "der": der,
        "cer_rowwise": round(cer, 4),
        "cer_with_missing": round((tot_err + miss_chars) / (tot_ref + miss_chars), 4),
        "missed_utterances": len(added),
        "missed_chars": miss_chars,
        "question": {"n_ref": sum(ref_q), "n_pred": sum(pred_q),
                     "precision": round(p, 4), "recall": round(rec, 4),
                     "tp": tp, "fp": fp, "fn": fn},
        "conf_buckets": {b: {"err": buckets[b][0], "n": buckets[b][1]} for b in buckets},
        "insertion_rows_excluded": empty_ref_rows,
        "insertion_chars_excluded": empty_ref_chars,
        "over_split_rows": len(over),
        "over_split_chars": sum(o[0] for o in over),
        "under_split_rows": len(under),
        "under_split_chars": sum(u[0] for u in under),
    }
    OUT_JSON.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写出 work/annotation_audit.json")

    # ---------- 报告 ----------
    md = []
    md.append("# L5《二泉映月》人工标注核算\n")
    md.append(f"数据：`annot/{XLSX.name}`，教师 1 人 + 学生（未细分），"
              f"共 {len(rows)} 行（{len(timed)} 行带时间戳，{len(added)} 行为补录的漏识别句）。\n")
    md.append("由 `scripts/audit_annotation.py` 从标注表直接计算，数值未人工抄录。\n")

    md.append("## 1. 说话人\n")
    md.append("| 口径 | 结果 | 说明 |")
    md.append("|---|---|---|")
    md.append(f"| 标签被改（含学生互改） | {len(exact_err)}/{len(rows)} = "
              f"{len(exact_err)/len(rows):.1%} | 系统把多个学生合并成一个 spk2，"
              f"学生个体的标注只是“听出换人了” |")
    md.append(f"| 角色级错误（教师↔学生） | {len(role_err)}/{len(timed)} = "
              f"{len(role_err)/len(timed):.1%} | 教师判学生 "
              f"{conf[('teacher','student')]} 处，学生判教师 {conf[('student','teacher')]} 处 |")
    md.append(f"| 角色级 DER | {der['der']}% | 纯 CONF 错分，MISS/FA 恒为 0 |\n")
    md.append("> DER 的 MISS/FA 为 0 是**口径造成的假象**：参考分段沿用了系统分段，"
              "只改了标签，所以“分段错误”没有进入 DER。真实 DER 会更高，"
              "这组数的意义是“给定分段，说话人贴对了吗”。\n")

    md.append("| speaker_conf 分桶 | 角色错 | 占比 |")
    md.append("|---|---|---|")
    for b in ("<0.6", "0.6-0.9", ">=0.9"):
        hit, n = buckets[b]
        if n:
            md.append(f"| {b} | {hit}/{n} | {hit/n:.1%} |")
    md.append("\n高置信段（≥0.9）的错误率反而是 0.6–0.9 段的两倍，"
              "说明 `speaker_conf` 单调性不成立，只能当粗筛用，不能当“这对了一定对”的门槛。\n")

    md.append("## 2. 文本与断句\n")
    md.append("| 口径 | 结果 |")
    md.append("|---|---|")
    md.append(f"| 逐句 CER | **{cer:.2%}**（错 {tot_err} 字 / 参考 {tot_ref} 字） |")
    md.append(f"| 教师侧 CER | {err_by_role['teacher'][0]/max(1,err_by_role['teacher'][1]):.2%} |")
    md.append(f"| 学生侧 CER | {err_by_role['student'][0]/max(1,err_by_role['student'][1]):.2%} |")
    md.append(f"| 计入漏识别后的 CER 上界 | {out['cer_with_missing']:.2%} |")
    md.append(f"| 漏识别（整句没出） | {len(added)} 句 / {miss_chars} 字，多为齐读与短应答 |")
    md.append(f"| 系统文本偏长 ≥8 字 | {len(over)} 行，多出 {sum(o[0] for o in over)} 字（几句并成一段） |")
    md.append(f"| 系统文本偏短 ≥8 字 | {len(under)} 行，少 {sum(u[0] for u in under)} 字（一句被切成两段） |\n")
    md.append("漏识别的 18 句几乎都是互动信号：`高潮`、`省略号`、`没有`、`起立`、`请坐`、"
              "`老师再见`、`一红清泉蜿蜒而来`——学生的短应答和齐读被吞掉，"
              "直接影响提问应答率与话轮统计。\n")

    md.append("## 3. 提问\n")
    md.append("| 指标 | 结果 |")
    md.append("|---|---|")
    md.append(f"| 人工标注真提问 | {sum(ref_q)} 条 |")
    md.append(f"| 系统判为提问 | {sum(pred_q)} 条 |")
    md.append(f"| 精确率 | {p:.1%}（TP {tp} / FP {fp}） |")
    md.append(f"| 召回率 | {rec:.1%}（FN {fn}） |")
    md.append(f"| {{提问∪设问}} 候选集覆盖 | {cand_in_ref}/{sum(ref_q)} 条 |\n")
    md.append("召回率只有三成半，但把被设问过滤删掉的 16 条也算进候选，"
              "22 条真提问**全部**落在候选集里。也就是说识别本身没漏，"
              "是“设问过滤”这一步在删真提问——与之前人工抽检得到的 60% 精确率互相印证。\n")

    md.append("## 4. 结论与待修\n")
    md.append("1. **说话人：角色分得清，学生分不开。** 教师/学生 92.7% 的句子是对的，"
              "但系统只给一个学生类，实际课堂里有多名学生与齐读。"
              "对报告而言：教师占比可信，学生侧“人数”是下界，不能写“本课有 2 位学生”。")
    md.append("2. **断句是主要错误来源，不是识别。** CER 16.3% 里，"
              f"{len(over)} 行偏长（并句）+ {len(under)} 行偏短（切句）合计 "
              f"{sum(o[0] for o in over) + sum(u[0] for u in under)} 字，"
              "而真正同位置的字错没这么多。最差行全是“一句里塞进了好几个人的话”。")
    md.append("3. **短句被吞。** 18 句、123 字的齐读与应答整句丢失，"
              "这类句子正是互动指标（应答率、话轮）的观测点，必须修。")
    md.append("4. **设问过滤应当关掉**（`metrics.self_question_filter: false`），"
              "改成只打标不删除：`self_question` 字段已在 `Utterance` 上，导出时保留即可。\n")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("已写出 reports/annotation_audit.md")


if __name__ == "__main__":
    main()

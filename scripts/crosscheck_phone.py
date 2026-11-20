"""把手机录音机的分段转写（Markdown 文本）与本项目的说话人结果对照。

输入两份东西：
  1. 手机转写：`**说话人N | HH:MM:SS**` + 段落正文（块级，只有起始时刻）；
  2. 本项目的 `transcript.json`（句级，起止齐全，说话人已判）。

产出：
  annot/L6_congcong/phone_ref.json     解析后的块级参考（供后续对照/画图复用）
  reports/phone_crosscheck.json|md     对照结果

口径先说清楚：手机转写**不是真源**，它是另一套 ASR + 另一种分段器。两边的差异
既可能是我错，也可能是它错。因此这里的数字只回答两个问题：
  - 时间轴上两边的"谁在说话"分到多一致；
  - 不一致的地方集中在哪（老师的朗读腔？学生串门？），值不值得改。

用法：
    python scripts/crosscheck_phone.py \
        --phone "A:/Downloads/1.txt" \
        --run outputs/L6_reseg \
        --teacher 说话人1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate.text import edit_distance, normalize_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HEAD_RE = re.compile(r"^\*\*(说话人\d+)\s*\|\s*(\d{1,2}):(\d{2}):(\d{2})\*\*$")


def parse_phone(path: Path) -> dict:
    blocks: list[dict] = []
    cur: dict | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m = HEAD_RE.match(line)
        if m:
            h, mi, s = int(m.group(2)), int(m.group(3)), int(m.group(4))
            cur = {"speaker": m.group(1), "start": h * 3600 + mi * 60 + s,
                   "lines": []}
            blocks.append(cur)
            continue
        if not line or line.startswith("##"):
            continue
        if cur is None:
            raise SystemExit(f"首个说话人标记之前出现正文：{line[:40]}")
        cur["lines"].append(line)
    if not blocks:
        raise SystemExit(f"{path} 里没有解析到任何 `**说话人N | 时:分:秒**` 标记")

    for i, b in enumerate(blocks):
        b["text"] = "".join(b["lines"])
        b["n_chars"] = len(normalize_text(b["text"]))
        b["end"] = None
    for i, b in enumerate(blocks):
        nxt = next((x["start"] for x in blocks[i + 1:] if x["start"] > b["start"]), None)
        b["end"] = nxt if nxt is not None else b["start"] + 8.0
    return {"source": str(path).replace("\\", "/"), "n_blocks": len(blocks),
            "speakers": sorted({b["speaker"] for b in blocks}), "blocks": blocks}


def frame_roles(utts: list[dict], teachers: set[str], step: float,
                t0: float, t1: float) -> list[str]:
    """每 step 秒一个标签：teacher / student / silence。"""
    grid = []
    out = []
    for u in sorted(utts, key=lambda x: x["start"]):
        r = "teacher" if u["speaker"] in teachers else "student"
        grid.append((float(u["start"]), float(u["end"]), r))
    t = t0
    i = 0
    while i < len(grid) and grid[i][0] <= t:
        i += 1
    while t < t1:
        while i < len(grid) and grid[i][1] <= t:
            i += 1
        lab = "silence"
        if i < len(grid) and grid[i][0] <= t < grid[i][1]:
            lab = grid[i][2]
        out.append(lab)
        t += step
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone", required=True)
    ap.add_argument("--run", default="outputs/L6_reseg")
    ap.add_argument("--teacher", default="说话人1", help="手机转写里哪个标签是老师")
    ap.add_argument("--narrator", default=None,
                    help="课末旁白的手机标签（如 说话人9），默认按'首个课堂结束后的块'自动找")
    ap.add_argument("--step", type=float, default=0.1, help="逐帧比较的步长（秒）")
    ap.add_argument("--extra-teachers", default="",
                    help="二分类口径下额外算作老师的簇，逗号分隔，如 spk3")
    ap.add_argument("--out-json", default="reports/phone_crosscheck.json")
    ap.add_argument("--out-md", default="reports/phone_crosscheck.md")
    args = ap.parse_args()
    args.extra_teachers = [x.strip() for x in args.extra_teachers.split(",") if x.strip()]

    phone = parse_phone(Path(args.phone))
    blocks = phone["blocks"]
    run = Path(args.run)
    data = json.loads((run / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"]
    total_s = float(data.get("meta", {}).get("duration_s") or max(u["end"] for u in utts))
    teacher = (json.loads((run / "metrics.json").read_text(encoding="utf-8"))
               .get("summary", {}).get("teacher"))

    # ---- 课堂范围：手机转写末尾那段"课外独白"不算 ----
    scope_end = total_s
    narr_label = args.narrator
    if narr_label is None:
        last = blocks[-1]
        # 末尾单块、起点落在最后 15% 且明显是长独白 → 判为课末旁白
        if last["start"] > 0.85 * total_s and last["n_chars"] > 120:
            narr_label = last["speaker"]
            scope_end = last["start"]
    else:
        scope_end = min(b["start"] for b in blocks if b["speaker"] == narr_label)
    scope = [min(b["start"] for b in blocks), min(scope_end, total_s)]

    # ---- 1. 簇 × 手机说话人 混淆（按时长） ----
    conf: dict[str, Counter] = defaultdict(Counter)
    for b in blocks:
        if b["start"] >= scope_end:
            continue
        w = b["end"] - b["start"]
        conf["__ref__"][b["speaker"]] += w
    for u in utts:
        if u["start"] >= scope_end:
            continue
        span = max(0.0, min(u["end"], scope_end) - u["start"])
        for b in blocks:
            if b["start"] >= scope_end:
                continue
            ov = max(0.0, min(u["end"], b["end"], scope_end) - max(u["start"], b["start"]))
            if ov > 0:
                conf[u["speaker"]][b["speaker"]] += ov

    # ---- 2. 逐帧角色一致率 ----
    ref_role: list[str] = []
    t = scope[0]
    idx = 0
    while t < scope[1]:
        while idx < len(blocks) - 1 and blocks[idx + 1]["start"] <= t:
            idx += 1
        b = blocks[idx]
        ref_role.append("teacher" if b["speaker"] == args.teacher else "student")
        t += args.step
    hyp_role = frame_roles(utts, {teacher}, args.step, scope[0], scope[1])
    n = min(len(ref_role), len(hyp_role))
    both = [(ref_role[i], hyp_role[i]) for i in range(n) if hyp_role[i] != "silence"]
    agree = sum(1 for r, h in both if r == h)
    cm = Counter(both)
    teacher_miss = cm[("teacher", "student")]
    teacher_false = cm[("student", "teacher")]

    # 二分类口径（把老师被劈开的簇也算回老师）下的同一组数字
    teachers2 = {teacher} | set(args.extra_teachers)
    hyp_role2 = frame_roles(utts, teachers2, args.step, scope[0], scope[1])
    both2 = [(ref_role[i], hyp_role2[i]) for i in range(n) if hyp_role2[i] != "silence"]
    agree2 = sum(1 for r, h in both2 if r == h)
    cm2 = Counter(both2)

    # ---- 3. 教师块被认回的比例 ----
    tb = [b for b in blocks if b["speaker"] == args.teacher and b["start"] < scope_end]
    per_block = []
    for b in tb:
        tot = covered = 0.0
        for u in utts:
            ov = max(0.0, min(u["end"], b["end"]) - max(u["start"], b["start"]))
            if ov > 0:
                tot += ov
                if u["speaker"] == teacher:
                    covered += ov
        share = covered / tot if tot > 0 else 0.0
        per_block.append({"start": b["start"], "end": b["end"], "share": share,
                          "text": b["text"][:40]})
    recalled = sum(1 for x in per_block if x["share"] >= 0.5)

    # 学生块被判成老师
    sb = [b for b in blocks if b["speaker"] != args.teacher and b["start"] < scope_end]
    s_false = []
    for b in sb:
        tot = covered = 0.0
        for u in utts:
            ov = max(0.0, min(u["end"], b["end"]) - max(u["start"], b["start"]))
            if ov > 0:
                tot += ov
                if u["speaker"] == teacher:
                    covered += ov
        if tot > 0 and covered / tot >= 0.5:
            s_false.append({"start": b["start"], "end": b["end"],
                            "share": covered / tot, "text": b["text"][:40]})

    # ---- 3b. 分歧片段（连续 >=1.5 s 的角色不一致） ----
    dis: list[dict] = []
    cur_dis = None
    for i in range(n):
        rr, hh = ref_role[i], hyp_role[i]
        bad = hh != "silence" and rr != hh
        if bad:
            if cur_dis and cur_dis["kind"] == f"{rr}->{hh}":
                cur_dis["end"] = scope[0] + (i + 1) * args.step
            else:
                if cur_dis:
                    dis.append(cur_dis)
                cur_dis = {"start": scope[0] + i * args.step, "end": scope[0] + (i + 1) * args.step,
                           "kind": f"{rr}->{hh}"}
        else:
            if cur_dis:
                dis.append(cur_dis)
                cur_dis = None
    if cur_dis:
        dis.append(cur_dis)
    for dseg in dis:
        txt = "".join(u["text"] for u in utts
                      if u["end"] > dseg["start"] and u["start"] < dseg["end"])
        seg_spk = Counter(u["speaker"] for u in utts
                          if u["end"] > dseg["start"] and u["start"] < dseg["end"])
        dseg["dur"] = round(dseg["end"] - dseg["start"], 1)
        dseg["text"] = txt[:46]
        dseg["our_speaker"] = seg_spk.most_common(1)[0][0] if seg_spk else "-"
    dis = [d for d in dis if d["dur"] >= 1.5]
    dis.sort(key=lambda d: -d["dur"])

    # ---- 4. 教师发言占比 ----
    def speech_share(role_of, items, key_start, key_end):
        t_dur = s_dur = 0.0
        for it in items:
            s, e = float(it[key_start]), float(it[key_end])
            if s >= scope_end:
                continue
            e = min(e, scope_end)
            d = max(0.0, e - s)
            if role_of(it) == "teacher":
                t_dur += d
            s_dur += d
        return t_dur / s_dur if s_dur else 0.0

    ref_ratio = speech_share(lambda b: "teacher" if b["speaker"] == args.teacher else "student",
                             [b for b in blocks if b["start"] < scope_end], "start", "end")
    hyp_ratio = speech_share(lambda u: "teacher" if u["speaker"] == teacher else "student",
                             utts, "start", "end")
    hyp_ratio2 = speech_share(lambda u: "teacher" if u["speaker"] in teachers2 else "student",
                              utts, "start", "end")

    # ---- 5. 文本一致率（不是 CER，因为两边都不是真值） ----
    ref_text = normalize_text("".join(b["text"] for b in blocks if b["start"] < scope_end))
    hyp_text = normalize_text("".join(u["text"] for u in utts if u["start"] < scope_end))
    d, sub, dele, ins = edit_distance(ref_text, hyp_text)
    cer = d / max(1, len(ref_text))
    ref_t_text = normalize_text("".join(b["text"] for b in blocks
                                        if b["speaker"] == args.teacher and b["start"] < scope_end))
    hyp_t_text = normalize_text("".join(u["text"] for u in utts
                                        if u["speaker"] == teacher and u["start"] < scope_end))
    d_t, *_ = edit_distance(ref_t_text, hyp_t_text)
    cer_t = d_t / max(1, len(ref_t_text))

    # ---- 5b. 逐块文本缺口：哪些块我们漏得最多 ----
    gaps = []
    for b in blocks:
        if b["start"] >= scope_end:
            continue
        mine = "".join(u["text"] for u in utts
                       if u["end"] > b["start"] and u["start"] < b["end"])
        rb = normalize_text(b["text"])
        mb = normalize_text(mine)
        if not rb:
            continue
        dist, s_, dl, i_ = edit_distance(rb, mb)
        gaps.append({"start": b["start"], "end": b["end"], "speaker": b["speaker"],
                     "ref_chars": len(rb), "hyp_chars": len(mb),
                     "missing": dl, "extra": i_, "cer": round(dist / len(rb), 3),
                     "text": b["text"][:44]})
    gaps.sort(key=lambda g: -g["missing"])
    holes = [g for g in gaps if g["hyp_chars"] == 0 and g["ref_chars"] >= 6]
    hole_chars = sum(g["ref_chars"] for g in holes)

    # ---- 5c. 只在"系统认为有人说话"的帧上比老师占比，避免块跨度含静音 ----
    t_frames = s_frames = 0
    for i in range(n):
        if hyp_role[i] == "silence":
            continue
        t_frames += 1
        if ref_role[i] == "teacher":
            s_frames += 1
    ref_ratio_on_speech = s_frames / t_frames if t_frames else 0.0

    # ---- 6. 粒度 ----
    summary = {
        "phone_source": phone["source"],
        "run": str(run).replace("\\", "/"),
        "phone_n_blocks": phone["n_blocks"],
        "phone_n_speakers": len(phone["speakers"]),
        "our_n_utterances": len(utts),
        "our_n_speakers": len({u["speaker"] for u in utts}),
        "scope_s": [round(scope[0], 2), round(scope[1], 2)],
        "narrator_label": narr_label,
        "frame_agreement": round(agree / max(1, len(both)), 4),
        "frames_compared_s": round(len(both) * args.step, 1),
        "teacher_miss_s": round(teacher_miss * args.step, 1),
        "teacher_false_s": round(teacher_false * args.step, 1),
        "teacher_blocks": len(tb),
        "teacher_blocks_recalled": recalled,
        "false_teacher_blocks": len(s_false),
        "teacher_ratio_ref": round(ref_ratio, 4),
        "teacher_ratio_ref_on_speech": round(ref_ratio_on_speech, 4),
        "teacher_ratio_hyp": round(hyp_ratio, 4),
        "extra_teachers": sorted(args.extra_teachers),
        "frame_agreement_2class": round(agree2 / max(1, len(both2)), 4),
        "teacher_miss_s_2class": round(cm2[("teacher", "student")] * args.step, 1),
        "teacher_false_s_2class": round(cm2[("student", "teacher")] * args.step, 1),
        "teacher_ratio_hyp_2class": round(hyp_ratio2, 4),
        "text_cer_vs_phone": round(cer, 4),
        "text_cer_teacher_vs_phone": round(cer_t, 4),
        "edit_ops": {"sub": sub, "del": dele, "ins": ins},
        "ref_chars": len(ref_text),
        "hyp_chars": len(hyp_text),
        "silent_blocks": len(holes),
        "silent_block_chars": hole_chars,
        "cluster_vs_phone": {spk: {k: round(v, 1) for k, v in c.most_common()}
                             for spk, c in conf.items() if spk != "__ref__"},
        "phone_speaker_dur": {k: round(v, 1) for k, v in conf["__ref__"].most_common()},
    }

    # 解析后的块级转写单独存一份，后续做图/复核不必再解析 Markdown
    pref = ROOT / "annot" / "L6_congcong" / "phone_ref.json"
    pref.parent.mkdir(parents=True, exist_ok=True)
    pref.write_text(json.dumps(phone, ensure_ascii=False, indent=1), encoding="utf-8")

    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"summary": summary, "teacher_block_detail": per_block,
                                    "false_teacher_blocks": s_false,
                                    "disagreements": dis[:40],
                                    "text_gaps": gaps[:30]},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 写报告 ----
    L: list[str] = []
    L.append("# 手机转写 × 本项目结果 对照\n")
    L.append(f"- 手机转写：`{summary['phone_source']}`，{summary['phone_n_blocks']} 块、"
             f"{summary['phone_n_speakers']} 个说话人标签")
    L.append(f"- 本项目：`{summary['run']}`，{summary['our_n_utterances']} 句、"
             f"{summary['our_n_speakers']} 簇，教师 = `{teacher}`"
             + (f"（二分类另并入 {'/'.join(sorted(args.extra_teachers))}）" if args.extra_teachers else ""))
    L.append(f"- 课堂范围 {scope[0]:.1f}–{scope[1]:.1f} s（{scope_end / 60:.1f} min），"
             f"课末旁白在手机转写里是 `{narr_label}`\n")
    L.append("> 手机转写不是真源，是另一套 ASR + 另一种分段器。下面的数字只说明"
             "“两边分到多一致、不一致集中在哪”，不能直接当成准确率。\n")

    L.append(f"## 1. 角色一致率（逐帧 {args.step:g} s）\n")
    L.append("| 项 | 数值 |")
    L.append("|---|---|")
    L.append(f"| 比对时长 | {summary['frames_compared_s']:.0f} s |")
    L.append(f"| 角色一致 | **{summary['frame_agreement']:.1%}** |")
    L.append(f"| 老师被判成学生 | {summary['teacher_miss_s']:.1f} s |")
    L.append(f"| 学生被判成老师 | {summary['teacher_false_s']:.1f} s |")
    L.append(f"| 老师块认回 | **{recalled}/{len(tb)}** |")
    L.append(f"| 学生块误判为老师 | {len(s_false)} |")
    L.append(f"| 老师发言占比（手机 / 本系统） | {ref_ratio:.1%} / {hyp_ratio:.1%} |")
    L.append(f"| 老师发言占比（只算系统认为有声的帧） | **{ref_ratio_on_speech:.1%}** / {hyp_ratio:.1%} |")
    if args.extra_teachers:
        L.append(f"| 角色一致（二分类：老师={'+'.join(sorted(teachers2))}） | "
                 f"**{agree2 / max(1, len(both2)):.1%}** |")
        L.append(f"| ├ 老师被判成学生 | {summary['teacher_miss_s_2class']:.1f} s |")
        L.append(f"| ├ 学生被判成老师 | {summary['teacher_false_s_2class']:.1f} s |")
        L.append(f"| └ 老师发言占比 | {hyp_ratio2:.1%} |")
    L.append("")
    L.append("> 手机块的结束时刻由下一块起点倒推，块内静音也算进了说话时间，"
             f"所以第一行的 {ref_ratio:.1%} 偏高；第二行只在“系统认为有人说话”的帧上统计，"
             "两边可比。\n")

    L.append("## 2. 簇 × 手机说话人（按时长，秒）\n")
    cols = [s for s in phone["speakers"]]
    L.append("| 本系统簇 | " + " | ".join(cols) + " |")
    L.append("|---" * (len(cols) + 1) + "|")
    for spk, c in sorted((k, v) for k, v in conf.items() if k != "__ref__"):
        L.append(f"| {spk} | " + " | ".join(f"{c.get(s, 0):.0f}" for s in cols) + " |")
    L.append("\n## 3. 老师块没认回来的\n")
    miss = [x for x in per_block if x["share"] < 0.5]
    if not miss:
        L.append("无。")
    else:
        L.append("| 起点 | 时长 | 判为老师的比例 | 文本 |")
        L.append("|---|---|---|---|")
        for x in miss:
            L.append(f"| {x['start']:.0f} s | {x['end'] - x['start']:.1f} s | "
                     f"{x['share']:.0%} | {x['text']} |")
    L.append("\n## 3.5 分歧片段（连续 ≥1.5 s 的角色不一致，按长度排）\n")
    L.append("| 起点 | 时长 | 手机→本系统 | 本系统簇 | 我们的文本 |")
    L.append("|---|---|---|---|---|")
    for dseg in dis[:15]:
        L.append(f"| {dseg['start']:.0f} s | {dseg['dur']:.1f} s | {dseg['kind']} | "
                 f"{dseg['our_speaker']} | {dseg['text']} |")
    L.append(f"\n共 {len(dis)} 段，合计 {sum(d['dur'] for d in dis):.0f} s。\n")

    L.append("## 4. 学生块被当成老师的\n")
    if not s_false:
        L.append("无。")
    else:
        L.append("| 起点 | 时长 | 判为老师的比例 | 文本 |")
        L.append("|---|---|---|---|")
        for x in s_false:
            L.append(f"| {x['start']:.0f} s | {x['end'] - x['start']:.1f} s | "
                     f"{x['share']:.0%} | {x['text']} |")
    L.append("\n## 5. 文本一致性\n")
    L.append("| 项 | 数值 |")
    L.append("|---|---|")
    L.append(f"| 全篇 CER（vs 手机） | {cer:.2%} |")
    L.append(f"| 教师部分 CER（vs 手机） | {cer_t:.2%} |")
    L.append(f"| 手机字数 / 本系统字数 | {len(ref_text)} / {len(hyp_text)} |")
    L.append(f"| 编辑操作 替换/删除/插入 | {sub} / {dele} / {ins} |")
    L.append(f"| 完全没出句的块 | {len(holes)} 块，{hole_chars} 字 |\n")
    L.append("## 6. 漏得最多的块（按缺失字数）\n")
    L.append("| 起点 | 说话人 | 手机字数 | 本系统字数 | 缺 | 多 | CER | 文本 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for g in gaps[:12]:
        L.append(f"| {g['start']:.0f} s | {g['speaker']} | {g['ref_chars']} | "
                 f"{g['hyp_chars']} | {g['missing']} | {g['extra']} | {g['cer']:.0%} | "
                 f"{g['text']} |")

    out_md = ROOT / args.out_md
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "cluster_vs_phone"},
                     ensure_ascii=False, indent=1))
    print("\n簇 × 手机说话人（秒）")
    for spk, c in sorted((k, v) for k, v in conf.items() if k != "__ref__"):
        print(f"  {spk}: " + "  ".join(f"{s}={v:.0f}" for s, v in c.most_common()))
    print(f"\n写出 {out_json} / {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

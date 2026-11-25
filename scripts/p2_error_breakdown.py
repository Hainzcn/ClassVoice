"""P2 立项前的错误成分分析：CER 4.64% 到底由什么构成。

口径与 ``eval_plain_ref.cer_whole`` 一致：真源全文与系统全文**各自拼接**后做字符级
对齐——与断句无关。逐配对句算会把"系统句包含相邻真源内容"全记成插入，虚高 7 倍
（实测 33.4% vs 4.64%），这个坑先记下来。

四张表：
1. sub / del / ins 的字数与占比
2. 高频替换对（同音字优先）——决定「要不要上更强声学模型」
3. 高频删除字 —— 决定「是不是漏读/跟读被吞」
4. 未配上行 —— 只看行级口径的结构，不当成"丢字"
"""
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_plain_ref as E
from src.evaluate.text import normalize_text

run = sys.argv[1] if len(sys.argv) > 1 else "l6_mtd_p1c"
ref, _ = E.load_plain_ref(ROOT / "annot" / "L6_congcong_标注_简表.txt")
hyp = E.load_run(ROOT / "outputs" / run, "spk1")
hyp = [h for h in hyp if h["start"] < 2333.0]
# 与官方 cer_whole 同口径：只到"最后一个配上真源的系统句"为止，
# 否则片尾没标注的句子会被记成插入（本课实测差 37 字 / 0.9 个百分点）。
_pairs = E.align(ref, hyp, 0.4)
_cut = max((hyp[j]["end"] for _, j in _pairs), default=max(h["end"] for h in hyp))
hyp = [h for h in hyp if h["start"] <= _cut + 1.0]

rtxt = normalize_text("".join(r["text"] for r in ref))
htxt = normalize_text("".join(h["text"] for h in hyp))

# 总数用项目自己的 Levenshtein（带回溯，返回 sub/del/ins）。
# 不能用 difflib：SequenceMatcher 是 Ratcliff/Obershelp 启发式，**不保证最小编辑距离**
# （本课实测 218 vs 190，虚高 15%）。替换对仍用 difflib 的 replace 块抽取——
# 它只决定"谁对谁"，配对关系可以直接看，但计数以 edit_distance 为准。
dist, n_sub, n_del, n_ins = E.edit_distance(rtxt, htxt)
print(f"真源 {len(rtxt)} 字 / 系统 {len(htxt)} 字")
print(f"编辑距离 {dist}  = 替换 {n_sub} + 删除 {n_del} + 插入 {n_ins}")
print(f"占真源字  替换 {n_sub / len(rtxt) * 100:.2f}%  "
      f"删除 {n_del / len(rtxt) * 100:.2f}%  插入 {n_ins / len(rtxt) * 100:.2f}%")
official = json.loads((ROOT / "reports" / f"eval_plain_{run}.json").read_text(encoding="utf-8"))["cer"]
print(f"CER {dist / len(rtxt) * 100:.2f}%（官方口径 {official * 100:.2f}%）")

sub, dele, ins = Counter(), Counter(), Counter()
sm = difflib.SequenceMatcher(None, rtxt, htxt, autojunk=False)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "replace":
        for x, y in zip(rtxt[i1:i2], htxt[j1:j2]):
            sub[(x, y)] += 1
    elif tag == "delete":
        for ch in rtxt[i1:i2]:
            dele[ch] += 1
    elif tag == "insert":
        for ch in htxt[j1:j2]:
            ins[ch] += 1

print("\n=== 高频替换对（真源 → 系统）===")
pairs = [(k, v) for k, v in sub.items() if v]
pairs.sort(key=lambda x: -x[1])
for (a, b), c in pairs[:25]:
    print(f"  {c:3d}  「{a}」→「{b}」")

print("\n=== 缺失字（真源有、系统没有）top 20 ===")
print("  " + "  ".join(f"{ch}×{c}" for ch, c in dele.most_common(20)))
print("=== 多出字（系统有、真源没有）top 20 ===")
print("  " + "  ".join(f"{ch}×{c}" for ch, c in ins.most_common(20)))

print("\n=== 按角色（cpCER 同口径）===")
for role in ("teacher", "student"):
    rt = normalize_text("".join(r["text"] for r in ref if r["role"] == role))
    ht = normalize_text("".join(h["text"] for h in hyp
                                if ("teacher" if h["speaker"] == "spk1" else "student") == role))
    d, *_ = E.edit_distance(rt, ht)
    print(f"  {role:8} 真源 {len(rt):4d} 字  系统 {len(ht):4d} 字  距离 {d:3d}  "
          f"准确率 {1 - d / max(1, len(rt)):.2%}  字数差 {len(ht) - len(rt):+d}")

pairs2 = E.align(ref, hyp, 0.4)
used = {i for i, _ in pairs2}
miss = [r for i, r in enumerate(ref) if i not in used]
print(f"\n=== 行级未配上 {len(miss)} 行 / {sum(len(normalize_text(r['text'])) for r in miss)} 字 ===")
by_len = Counter(min(len(normalize_text(r["text"])), 10) for r in miss)
print("  按字数分布:", dict(sorted(by_len.items())))
for r in miss:
    t = normalize_text(r["text"])
    if len(t) <= 4:
        print(f"    短行 {r['role']:8} 「{r['text']}」")

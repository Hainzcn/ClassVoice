"""评测配对复核：275 个配对里，有多少是真的配错了行（而不是角色判错）。

真源无时间戳、课文句子反复出现，单调对齐可能把一句配到相邻同文行。
用**双向 F1**（防止真源短行被系统长句 100% 覆盖的子串陷阱），在 ±8 行窗口里
找最佳行；若它是另一个角色且 F1 高出当前配对 ≥0.15，记为「疑似配错」。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_plain_ref as E
from src.evaluate.text import normalize_text

run = sys.argv[1] if len(sys.argv) > 1 else "l6_mtd_p1c"
ref, _ = E.load_plain_ref(ROOT / "annot" / "L6_congcong_标注_简表.txt")
utts = json.loads((ROOT / "outputs" / run / "transcript.json").read_text(encoding="utf-8"))["utterances"]
hyp = [{"start": u["start"], "end": u["end"], "text": u["text"],
        "role": "teacher" if u["speaker"] == "spk1" else "student"}
       for u in utts if u["start"] < 2333.0]


def bg(s):
    s = normalize_text(s)
    return {s[k:k + 2] for k in range(max(0, len(s) - 1))}


HB = [bg(h["text"]) for h in hyp]
RB = [bg(r["text"]) for r in ref]


def f1(i, j):
    a, b = RB[i], HB[j]
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    p, r = inter / len(b), inter / len(a)
    return 2 * p * r / (p + r)


pairs = E.align(ref, hyp, 0.4)
wrong = [(i, j) for i, j in pairs if ref[i]["role"] != hyp[j]["role"]]
print(f"配对 {len(pairs)}，角色相反 {len(wrong)}")

suspect, real = [], []
for i, j in wrong:
    cur = f1(i, j)
    best = (cur, i)
    for k in range(max(0, i - 8), min(len(ref), i + 9)):
        c = f1(k, j)
        if c > best[0]:
            best = (c, k)
    if best[1] != i and ref[best[1]]["role"] == hyp[j]["role"] and best[0] - cur >= 0.15:
        suspect.append((i, j, best[1], cur, best[0]))
    else:
        real.append((i, j, cur))

print(f"\n疑似配错（局部最佳行角色与系统一致）: {len(suspect)}")
for i, j, k, cur, new in suspect:
    print(f"  [{hyp[j]['start']:6.1f}] 第 {i + 1:3d} 行「{ref[i]['text'][:16]}」({ref[i]['role']})"
          f" F1 {cur:.2f} → 第 {k + 1:3d} 行「{ref[k]['text'][:16]}」({ref[k]['role']}) F1 {new:.2f}")

print(f"\n真角色错: {len(real)}")
seen = set()
for i, j, cur in real:
    tag = " 同上句" if (j, ref[i]["role"]) in seen else ""
    seen.add((j, ref[i]["role"]))
    print(f"  [{hyp[j]['start']:6.1f}] 真源 {ref[i]['role']:8} 系统 {hyp[j]['role']:8}"
          f" (第 {i + 1} 行「{ref[i]['text'][:18]}」F1 {cur:.2f}){tag}")
    if not tag:
        print(f"          系统「{hyp[j]['text'][:32]}」")

n = len(pairs)
print(f"\n修正后行级角色: {n - len(real)}/{n} = {(n - len(real)) / n * 100:.2f}%"
      f"（原口径 {(n - len(wrong)) / n * 100:.2f}%）")

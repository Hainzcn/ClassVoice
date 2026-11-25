"""用 Nemotron 的帧级输出给 P1c 的每一句投票，看能不能判出「段内换人」。

三个数决定 P3 值不值得做：

1. 在 P1c **已经判对**的句上，模型与真源的一致率 → 误伤率（做越少越好）；
2. 在 P1c **判错**的句上，模型与真源的一致率 → 修复率（做越多越好）；
3. 按句长分组，看学生 2–3 字短答这一档是不是模型也无能为力。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_plain_ref as E

STEP = 0.01
CUT = 2333.0
run = sys.argv[1] if len(sys.argv) > 1 else "l6_mtd_p1c"
npz = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs/p3_diar" / run / "frame_probs.npz"

d = np.load(npz)
probs = d["probs"].astype(np.float32)
ref, _ = E.load_plain_ref(ROOT / "annot" / "L6_congcong_标注_简表.txt")
utts = json.loads((ROOT / "outputs" / run / "transcript.json").read_text(encoding="utf-8"))["utterances"]
utts = [u for u in utts if u["start"] < CUT]
hyp = [{"start": u["start"], "end": u["end"], "text": u["text"],
        "role": "teacher" if u["speaker"] == "spk1" else "student"} for u in utts]

pairs = E.align(ref, hyp, 0.4)
used_h = {j for _, j in pairs}

def model_role(u):
    lo = max(0, int(u["start"] / STEP))
    hi = min(len(probs), int(u["end"] / STEP) + 1)
    if hi <= lo:
        return None, 0.0
    seg = probs[lo:hi]
    mt, ms = float(seg[:, 0].mean()), float(seg[:, 1].mean())
    return ("teacher" if mt >= ms else "student"), (mt - ms)

rows = []
for i, j in pairs:
    u = hyp[j]
    mr, marg = model_role(u)
    rows.append({
        "j": j, "ref": ref[i]["role"], "hyp": u["role"], "model": mr,
        "nchar": len(u["text"]), "margin": marg,
        "hyp_ok": ref[i]["role"] == u["role"],
        "model_ok": mr == ref[i]["role"],
    })

def rate(sel, key):
    n = len(sel)
    return (sum(1 for r in sel if r[key]) / n if n else 0.0), n

ok = [r for r in rows if r["hyp_ok"]]
bad = [r for r in rows if not r["hyp_ok"]]
print(f"配对句 {len(rows)}  |  P1c 正确 {len(ok)}  错 {len(bad)}")
a, n = rate(ok, "model_ok")
print(f"正确句上 模型与真源一致 {a * 100:5.1f}%  ({sum(r['model_ok'] for r in ok)}/{n})  ← 误伤率 {(1 - a) * 100:.1f}%")
b, n2 = rate(bad, "model_ok")
print(f"错误句上 模型与真源一致 {b * 100:5.1f}%  ({sum(r['model_ok'] for r in bad)}/{n2})  ← 能修好这些")

print("\n按句长（字数）：")
bins = [(0, 3), (4, 8), (9, 20), (21, 10**6)]
for lo, hi in bins:
    sel = [r for r in rows if lo <= r["nchar"] <= hi]
    e_ = [r for r in sel if r["hyp_ok"]]
    w_ = [r for r in sel if not r["hyp_ok"]]
    print(f"  {lo:>2}-{hi if hi < 10**6 else '+':>2} 字: 共 {len(sel):3d}"
          f" | 正确句一致 {sum(r['model_ok'] for r in e_)}/{len(e_)}"
          f" | 错误句修对 {sum(r['model_ok'] for r in w_)}/{len(w_)}")

print("\nP1c 判错的句（逐条）：")
for r in bad:
    u = hyp[r["j"]]
    print(f"  [{u['start']:6.1f}] 真源 {r['ref']:8} P1c {r['hyp']:8} 模型 {str(r['model']):8}"
          f" margin {r['margin']:+.2f} ({r['nchar']}字) {u['text'][:24]}")

tot = int((probs[:, 0] >= probs[:, 1]).sum())
print(f"\n模型判 teacher 的帧占比 {tot / len(probs) * 100:.1f}%")

# -*- coding: utf-8 -*-
"""P1c 天花板探针：用真源构造 oracle 标签，量三种上界。

为什么要先做这个：P1c 的验收门是"行级角色 ≥91%、学生 ≥82%、cpCER ≥82.3%"，
但实测「问句后接 ≤8 字且 ≤1.5 s」只有 17 处，而 P1b 有 32 行角色错。
如果错行里只有一小部分能被"改标签"或"在已有刀口上切"修好，那门本身就定错了。

三个上界（都不动文本，所以 CER 恒为 P1b 的值）：

  A 边界冻结，只允许翻标签            —— 代价项调得再好也超不过它
  B 在「MTD 自己给的人边界」上切       —— raw 段之间 local_label 变化的 111 个接缝
  C 在「全部 227 个停顿刀口」上切      —— 需要新嵌入的那一档

用法：
    conda run -n torch python work/diag/p1c_ceiling.py \
        --run outputs/l6_mtd_p1b --raw outputs/l6_mtd_fresh/mtd_raw.json \
        --out outputs/l6_mtd_p1c_oracle
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_plain_ref import align, evaluate, load_plain_ref  # noqa: E402


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def pair_roles(utt: list[dict], ref: list[dict], pairs: list[tuple[int, int]]):
    """每个系统句承接了哪些真源行角色。"""
    per: dict[int, list[str]] = {}
    for i, j in pairs:
        per.setdefault(j, []).append(ref[i]["role"])
    out = []
    for j in range(len(utt)):
        roles = per.get(j, [])
        c = Counter(roles)
        if not roles:
            out.append({"n_pairs": 0, "roles": {}, "oracle": None, "fixable_by_flip": False})
            continue
        best, n = c.most_common(1)[0]
        # 行级得分：选多数角色能拿几分（多行真源落到同一句时，只有一行能"对"）
        out.append({
            "n_pairs": len(roles),
            "roles": dict(c),
            "oracle": best,
            "oracle_hits": n,
            "conflict": len(c) > 1,
            "fixable_by_flip": len(c) == 1,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/l6_mtd_p1b")
    ap.add_argument("--raw", default="outputs/l6_mtd_fresh/mtd_raw.json")
    ap.add_argument("--ref", default="annot/L6_congcong_标注_简表.txt")
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--match-min", type=float, default=0.4)
    ap.add_argument("--out", default="outputs/l6_mtd_p1c_oracle")
    args = ap.parse_args()

    run_dir = Path(args.run)
    tr = load_json(run_dir / "transcript.json")
    utt = tr["utterances"]
    ref, _ = load_plain_ref(Path(args.ref))
    pairs = align(ref, utt, args.match_min)

    info = pair_roles(utt, ref, pairs)
    n_pairs = len(pairs)

    # 当前行级正确数
    cur_ok = sum(1 for i, j in pairs
                 if ("teacher" if utt[j]["speaker"] == args.teacher else "student") == ref[i]["role"])

    # 上界 A：每句都选它的多数角色
    a_hits = sum(x.get("oracle_hits", 0) for x in info if x["oracle"])
    # 上界 B/C：允许把"多种角色的句子"切开 → 每一行真源都能拿到自己的角色
    b_hits = n_pairs

    print(f"配上行 {n_pairs} / 真源 {len(ref)} 行 / 系统 {len(utt)} 句")
    print(f"现状行级正确 {cur_ok}  ({cur_ok / max(1, n_pairs):.1%})")
    print(f"上界 A（只翻标签，不切） {a_hits}  ({a_hits / max(1, n_pairs):.1%})")
    print(f"上界 B/C（允许切）      {b_hits}  ({100.0:.1f}%)  —— 只要切点存在，行级可到 100%")

    # 错误归因
    conf = Counter()
    for i, j in pairs:
        truth = ref[i]["role"]
        pred = "teacher" if utt[j]["speaker"] == args.teacher else "student"
        if truth == pred:
            conf["ok"] += 1
        else:
            x = info[j]
            if x["conflict"]:
                conf["err:并句(多角色同句)"] += 1
            elif x["fixable_by_flip"]:
                conf["err:纯标签错(可翻)"] += 1
            else:
                conf["err:其他"] += 1
    print("错误归因:", dict(conf))

    # 并句错里，有多少句内已经存在「MTD 给的人边界」（raw 段间 local_label 变化）
    raw = sorted(load_json(Path(args.raw))["segments"], key=lambda s: s["start"])
    bounds = [0.5 * (a["end"] + b["start"]) for a, b in zip(raw, raw[1:])
              if a["local_label"] != b["local_label"]]
    import bisect
    has_bound = 0
    n_merge_err = 0
    for i, j in pairs:
        truth = ref[i]["role"]
        pred = "teacher" if utt[j]["speaker"] == args.teacher else "student"
        if truth == pred or not info[j]["conflict"]:
            continue
        n_merge_err += 1
        u = utt[j]
        k = bisect.bisect_left(bounds, u["start"])
        if k < len(bounds) and bounds[k] <= u["end"]:
            has_bound += 1
    print(f"并句错 {n_merge_err} 处，其中句内已有 MTD 人边界 {has_bound} 处")

    # 写 oracle 运行目录（只换标签，其余逐字节不动），跑统一口径
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    new = []
    for j, u in enumerate(utt):
        x = info[j]
        role = x["oracle"] or ("teacher" if u["speaker"] == args.teacher else "student")
        v = dict(u)
        v["speaker"] = args.teacher if role == "teacher" else "spk2"
        new.append(v)
    tr2 = dict(tr)
    tr2["utterances"] = new
    (out / "transcript.json").write_text(json.dumps(tr2, ensure_ascii=False, indent=2), encoding="utf-8")

    res = evaluate(Path(args.ref), out, args.teacher, args.match_min)
    print("\n--- oracle A 走统一口径（eval_plain_ref）---")
    for k in ("coverage", "role_acc", "n_role_err", "cer", "n_merge_turn"):
        print(f"  {k}: {res[k]}")
    (out / "oracle_plain.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/p1c_ceiling.json").write_text(json.dumps({
        "n_pairs": n_pairs, "cur_ok": cur_ok, "bound_a": a_hits,
        "role_acc_cur": round(cur_ok / max(1, n_pairs), 4),
        "role_acc_a": round(a_hits / max(1, n_pairs), 4),
        "confusion": dict(conf), "n_merge_err": n_merge_err, "has_mtd_bound": has_bound,
        "oracle_plain": res,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n写出 reports/p1c_ceiling.json 与", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

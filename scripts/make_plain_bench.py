# -*- coding: utf-8 -*-
"""生成 `reports/plain_bench_newref.json`：四版本与 MTD 各阶段的“不含断句”口径汇总。

为什么单开一个脚本：报告 4.3 节的图与表需要一组同批算出的 `solo_acc`（非并句行
角色正确率）、三类错误行数与漏句，而 `plain_bench.json` 是早期一次性算出的，
没有可复现入口，且基于 314 行真源。真源补入齐读段后改为 320 行，本脚本按同一
定义重算，供 `scripts/make_report_figs_v2.py` 直接读取。

口径：
  - `merged_rows`：同一个系统句承接了 ≥2 行真源的，这些真源行全部计入；
  - `solo_acc`   ：扣除上述行之后的角色正确率，即“非并句行角色正确率”；
  - `merge_err`  ：判错且该句还完整吞进了另一角色的真源行（文本覆盖 ≥0.6）；
  - `pure_err`   ：判错但不满足上一条，即真正给错了人；
  - `missed_lines` / `missed_chars`：真源未配上对的行数与字数。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import eval_plain_ref as E  # noqa: E402

TAGS = ["l6_base57", "l6_mid_bd9", "l6_cur_default", "l6_seam_on",
        "l6_mtd", "l6_mtd_p1b", "l6_mtd_p1c", "l6_mtd_p2_snap"]
CUT = 2333.0


def one(tag: str, ref: list[dict], rb: list[set]) -> dict:
    hyp = [h for h in E.load_run(ROOT / "outputs" / tag, "spk1") if h["start"] < CUT]
    pairs = E.align(ref, hyp, 0.4)
    by_hyp: dict[int, list[int]] = {}
    for i, j in pairs:
        by_hyp.setdefault(j, []).append(i)

    ok = bad = merge = 0
    for i, j in pairs:
        if ref[i]["role"] == hyp[j]["role"]:
            ok += 1
            continue
        hb = E.bigrams(hyp[j]["text"])
        swallowed = any(
            len(rb[k] & hb) / len(rb[k]) >= 0.6
            for k in range(len(ref))
            if k != i and ref[k]["role"] != ref[i]["role"] and rb[k])
        merge += swallowed
        bad += not swallowed

    merged = {i for idxs in by_hyp.values() if len(idxs) >= 2 for i in idxs}
    solo_ok = sum(1 for i, j in pairs
                  if i not in merged and ref[i]["role"] == hyp[j]["role"])
    solo_n = len(pairs) - len(merged)
    missed = [ref[i] for i in range(len(ref)) if i not in {a for a, _ in pairs}]

    return {
        "run": tag,
        "pairs": len(pairs),
        "acc": round(ok / max(1, len(pairs)), 4),
        "solo_n": solo_n,
        "solo_ok": solo_ok,
        "solo_acc": round(solo_ok / max(1, solo_n), 4),
        "merge_rows": len(merged),
        "merge_err": merge,
        "pure_err": bad,
        "missed_lines": len(missed),
        "missed_chars": sum(len(E.normalize_text(m["text"])) for m in missed),
    }


def main() -> int:
    ref, _ = E.load_plain_ref(ROOT / "annot" / "L6_congcong_标注_简表.txt")
    rb = [E.bigrams(r["text"]) for r in ref]
    out = {t: one(t, ref, rb) for t in TAGS}
    dst = ROOT / "reports" / "plain_bench_newref.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for t, v in out.items():
        print(f"{t:16} pairs{v['pairs']:>4} solo{v['solo_acc']:>7.2%} "
              f"pure{v['pure_err']:>3} merge{v['merge_err']:>3} miss{v['missed_lines']:>3}")
    print(f"-> {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

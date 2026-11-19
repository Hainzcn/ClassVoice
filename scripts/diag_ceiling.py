"""上限诊断：把系统标签直接换成真源角色，看分段级正确率的天花板。

如果"标签全对"时分段级仍不满分，说明剩下的损失来自**句子边界**（一条系统句
横跨师生两段，按"覆盖最多"配对必然有一边判错），而不是角色判定。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sweep_recluster import evaluate, to_utts  # noqa: E402


def main() -> None:
    run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "outputs/L5_recl_on2")
    rows = json.loads((run / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    ref = json.loads((ROOT / "annot/L5_erquan/ref_aligned.json").read_text(encoding="utf-8"))["utterances"]
    ref_mid = np.array([0.5 * (r["start"] + r["end"]) for r in ref])

    # 每条系统句按中点归属到最近的参考段，再用该段角色作金标签
    utts = to_utts(rows)
    for u in utts:
        k = int(np.abs(ref_mid - 0.5 * (u.start + u.end)).argmin())
        u.speaker = "spk1" if ref[k]["role"] == "teacher" else "spk2"

    ev = evaluate(run, ROOT / "annot/L5_erquan/ref_aligned.json", utts)
    print(f"【天花板】标签按真源替换后：分段级角色正确率 {ev['role_part_acc']:.1%}"
          f"（{ev['role_part_n']} 段）")
    print(f"  CONF {(ev.get('der') or {}).get('conf'):.2%} | "
          f"跨角色句 {(ev.get('segmentation') or {}).get('cross_role')}")
    print(f"  混淆 {ev.get('role_part_confusion')}")
    for w in ev.get("role_part_wrong") or []:
        print("   ", w)


if __name__ == "__main__":
    main()

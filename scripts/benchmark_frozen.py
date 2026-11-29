"""对冻结的转写重新评分，不运行模型；固定标注哈希、窗口和指标分母。"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import eval_plain_ref as plain
from eval_cpcer import cpcer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, default=ROOT)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--runs", nargs="+", default=["l6_base57", "l6_cur_default", "l6_mtd_p1c", "l6_mtd_p2_snap"])
    ap.add_argument("--cut-end", type=float, default=2333.)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "release_benchmark")
    args = ap.parse_args()
    ref = args.ref or args.project / "annot" / "L6_congcong_标注_简表.txt"
    args.out.mkdir(parents=True, exist_ok=True)
    reference, aside = plain.load_plain_ref(ref)
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "kind": "frozen_output_rescore",
              "python": platform.python_version(), "ref": str(ref),
              "ref_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(), "cut_end": args.cut_end,
              "reference_lines": len(reference), "excluded_aside_lines": aside, "runs": []}
    for name in args.runs:
        path = args.project / "outputs" / name
        if not (path / "transcript.json").exists():
            result["runs"].append({"run": name, "status": "missing_output"}); continue
        started = time.perf_counter()
        print(f"Scoring {name}", flush=True)
        metrics = plain.evaluate(ref, path, "spk1", .4, args.cut_end)
        hyp = [h for h in plain.load_run(path, "spk1") if h["start"] < args.cut_end]
        metrics["role_concatenated"] = cpcer(reference, hyp)
        metrics["evaluation_elapsed_s"] = round(time.perf_counter() - started, 3)
        config = path / "config_used.json"
        metrics["config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest() if config.exists() else None
        (args.out / f"{name}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        result["runs"].append(metrics)
    (args.out / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 冻结输出的统一复评", "", "本表仅重新评分现有转写，不代表重新运行模型或重新测量 GPU 性能。", "",
             f"参考标注 SHA256：`{result['ref_sha256']}`", f"评测范围：系统句起点 < {args.cut_end} 秒；所有方案使用同一标注。", "",
             "| 方案 | 已配对行角色正确率 | 配对覆盖率 | 全参考正确覆盖率 | 整篇 CER | 分角色拼接字面准确率 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in result["runs"]:
        if row.get("status"): continue
        lines.append(f"| {row['run']} | {row['role_acc']:.2%} | {row['coverage']:.2%} | {row['correct_reference_coverage']:.2%} | {row['cer']:.2%} | {row['role_concatenated']['overall']['acc']:.2%} |")
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.out / "summary.md", flush=True)


if __name__ == "__main__": main()

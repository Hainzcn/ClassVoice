"""一键复现：跑完一节课的完整评测链路。

    run_pipeline -> align_ref -> eval_vs_ref -> compare_runs

以前这四步散在四个脚本里，且 `ref_aligned.json` 会被下一次对齐覆盖——漏了某一步，
数字就是错的（历史上有过一次：拿旧的对齐文件评新运行）。本脚本把它们串成一条命令，
并在每一步之后校验产物是否存在、口径是否对得上。

    # 完整复现（需要 GPU + 模型缓存）
    python scripts/reproduce_all.py --lesson L5

    # 只评测已有运行（跳过耗时最长的识别）
    python scripts/reproduce_all.py --lesson L5 --run outputs/L5_recl_off --skip-pipeline

    # 一次跑多组对照并出对比表
    python scripts/reproduce_all.py --lesson L5 --compare outputs/A outputs/B

产物：`outputs/<名>/` 全套 + `reports/eval_<名>.json` + `reports/<名>_compare.md`。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

# 每节课的默认路径（新增课只要在这里加一行）
LESSONS = {
    "L5": {
        "audio": "data/lecture/L5_erquan.mp3",
        "ref": "annot/L5_erquan/ref.json",
        "out": "outputs/repro_L5",
    },
    "L6": {
        "audio": "data/lecture/L6_congcong.mp3",
        "ref": "annot/L6_congcong/ref.json",
        "out": "outputs/repro_L6",
    },
}

DEFAULT_SET = [
    "vad.backend=fsmn",
    "speaker.backend=campplus",
    "asr.backend=paraformer",
]


def run(cmd: list[str], *, quiet: bool = False) -> None:
    shown = " ".join(Path(cmd[0]).name if i == 0 else c for i, c in enumerate(cmd))
    print("  $ " + shown)
    kwargs = {"cwd": str(ROOT), "check": True}
    if quiet:
        kwargs["capture_output"] = True
    subprocess.run([PY, *cmd], **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lesson", default="L5", choices=sorted(LESSONS))
    ap.add_argument("--audio", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--run", default=None, help="已有运行目录；缺省则现场跑")
    ap.add_argument("--out", default=None, help="新运行的输出目录")
    ap.add_argument("--tag", default=None, help="评测标签，默认取运行目录名")
    ap.add_argument("--skip-pipeline", action="store_true", help="跳过识别，只对齐+评测")
    ap.add_argument("--compare", nargs="*", default=None, help="额外纳入对比表的运行目录")
    ap.add_argument("--set", action="append", default=None, help="传给 run_pipeline 的覆盖项")
    args = ap.parse_args()

    preset = LESSONS[args.lesson]
    audio = args.audio or preset["audio"]
    ref = args.ref or preset["ref"]
    run_dir = Path(args.run) if args.run else Path(args.out or preset["out"])
    tag = args.tag or run_dir.name
    started = time.perf_counter()

    print(f"[1/4] 识别{'（跳过）' if args.skip_pipeline else ''}")
    if not args.skip_pipeline:
        overrides = (args.set or []) + DEFAULT_SET
        cmd = ["scripts/run_pipeline.py", "--audio", audio, "--out", str(run_dir)]
        for item in overrides:
            cmd += ["--set", item]
        run(cmd)
    if not (run_dir / "transcript.json").exists():
        raise SystemExit(f"缺少 {run_dir / 'transcript.json'}：识别没跑或目录写错了")
    if (run_dir / "metrics.json").exists():
        meta = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if meta.get("meta", {}).get("simulated"):
            raise SystemExit("⛔ 这是 mock 后端的运行，数字不能进报告（asr.backend 漏了？）")

    print("[2/4] 真源对齐（每换一次运行都必须重跑，ref_aligned 不可跨运行复用）")
    aligned = Path(ref).with_name("ref_aligned.json")
    run(["scripts/align_ref.py", "--run", str(run_dir), "--ref", ref])

    print("[3/4] 评测")
    eval_out = ROOT / "reports" / f"eval_{tag}.json"
    run(["scripts/eval_vs_ref.py", "--run", str(run_dir), "--ref", str(aligned),
         "--out", str(eval_out), "--tag", tag])

    print("[4/4] 对比表")
    eval_files = [eval_out]
    for other in args.compare or []:
        cand = ROOT / "reports" / f"eval_{Path(other).name}.json"
        if cand.exists():
            eval_files.append(cand)
        else:
            print(f"  ! 跳过 {other}：没有 {cand.name}（先单独跑一次它）")
    if len(eval_files) > 1:
        run(["scripts/compare_runs.py", *[str(p) for p in eval_files],
             "--out", f"reports/{tag}_compare.md"], quiet=False)

    print(f"\n完成，用时 {time.perf_counter() - started:.0f} s")
    print(f"  运行目录：{run_dir}")
    print(f"  评测结果：{eval_out}")
    if len(eval_files) > 1:
        print(f"  对比表  ：reports/{tag}_compare.md")


if __name__ == "__main__":
    main()

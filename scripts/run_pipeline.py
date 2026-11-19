"""端到端入口。

示例
----
    # 基线配置，自动按文件名建立输出目录
    python scripts/run_pipeline.py --audio data/synthetic/classroom.wav

    # 指定实验配置并临时覆盖参数
    python scripts/run_pipeline.py --audio lesson01.m4a \
        --config configs/E1_adaptive.yaml --set enhance.mode=none

    # 有参考标注时顺带打印 DER 与 cpCER
    python scripts/run_pipeline.py --audio data/synthetic/classroom.wav \
        --ref-rttm data/synthetic/classroom.rttm --script data/synthetic/classroom.script.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.pipeline import load_script, run_pipeline  # noqa: E402
from src.utils import get_logger, read_json  # noqa: E402


def _auto_path(audio: Path, suffix: str) -> Path | None:
    candidates = [
        audio.with_suffix(suffix),
        audio.parent / f"{audio.stem}{suffix}",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="课堂录音自动分段与结构化标注")
    parser.add_argument("--audio", required=True, help="输入音频路径")
    parser.add_argument("--config", default=None, help="实验配置（缺省仅用 configs/base.yaml）")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="临时覆盖配置项，可重复")
    parser.add_argument("--ref-rttm", default=None, help="参考 RTTM，用于计算 DER")
    parser.add_argument("--script", default=None, help="台词脚本（mock 后端联调用）")
    parser.add_argument("--no-intermediate", action="store_true", help="不落盘中间 wav")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    audio = Path(args.audio)
    if not audio.exists():
        print(f"音频不存在: {audio}", file=sys.stderr)
        return 2

    script_path = args.script or _auto_path(audio, ".script.json")
    script = load_script(script_path)
    log = get_logger("csr.cli")

    result = run_pipeline(
        audio,
        cfg,
        out_dir=args.out,
        script=script,
        logger=log,
        save_intermediate=not args.no_intermediate,
    )

    summary = result.metrics.get("summary", {})
    print("\n" + "=" * 68)
    print(f"音频        : {result.audio_path}")
    print(f"时长        : {result.duration_s:.1f} s")
    print(f"分块        : {len(result.chunks)} 块, 平均 {result.quality.get('mean_duration_s', 0):.1f} s")
    print(f"说话人      : {summary.get('n_speakers')} 人, 教师={summary.get('teacher')}")
    print(f"教师讲授占比: {summary.get('teacher_talk_ratio_of_speech', 0) * 100:.1f}%")
    print(f"学生发言占比: {summary.get('student_talk_ratio_of_speech', 0) * 100:.1f}%")
    print(f"语速        : {summary.get('teacher_speaking_rate_cpm', 0):.1f} 字/分")
    print(f"提问        : 教师 {summary.get('teacher_questions')} 次 / 全体 {summary.get('questions_total')} 次"
          f"（其中设问 {summary.get('self_questions', 0)}，有效 {summary.get('questions_effective', 0)}）")
    print(f"话轮切换    : {summary.get('turn_switches')} 次")
    print(f"静音        : {result.metrics.get('silence', {}).get('total_s', 0):.1f} s "
          f"({result.metrics.get('silence', {}).get('ratio', 0) * 100:.1f}%)")
    print(f"RTF         : {result.rtf:.3f}  总耗时 {result.timings.get('total_s', 0):.1f} s")
    print(f"输出目录    : {result.out_dir}")
    print("=" * 68)

    if result.meta.get("simulated"):
        print("提示：本次识别后端为 mock（台词脚本模拟），结果仅用于流程联调。")

    # ---- 有参考标注时计算指标 ---- #
    ref_rttm = args.ref_rttm or _auto_path(audio, ".rttm")
    if ref_rttm and Path(ref_rttm).exists():
        from src.evaluate.der import compute_der
        from src.evaluate.text import TextUnit, compute_cpcer
        from src.speaker.rttm import read_rttm

        ref_turns = read_rttm(ref_rttm)
        der = compute_der(ref_turns, result.turns, result.duration_s)
        print(f"DER         : {der.get('der')}%  (MISS {der.get('miss')} / FA {der.get('fa')} / CONF {der.get('conf')})")

        if script:
            ref_units = [TextUnit(u["speaker"], u["text"], u["start"], u["end"]) for u in script]
            hyp_units = [TextUnit(u.speaker, u.text, u.start, u.end) for u in result.utterances]
            cp = compute_cpcer(ref_units, hyp_units)
            print(f"cpCER       : {cp.get('cpcer')}%  (参考字数 {cp.get('n_ref_chars')})")
            der["cpcer"] = cp

        eval_path = Path(result.out_dir) / "eval.json"
        eval_path.write_text(json.dumps(der, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"评测结果已写入: {eval_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

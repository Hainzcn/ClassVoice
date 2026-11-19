"""A/B 评估「句内按换人点拆句」是否值得默认开启。

对比两组配置：

    off  metrics.split_at_turn=false
    on   metrics.split_at_turn=true

评估不依赖人工转写，用四个自洽指标判断拆句到底有没有帮上忙：

    碎句数        字数 <= 3 的语句条数（拆过头就会涨）
    残句起点数    以「，、」开头的语句条数（从半句中间切开的痕迹）
    归属冲突率    speaker_conf < 0.6 的语句占比（拆句该把它压下来）
    话轮切换      相邻语句换人次数（互动课堂应更接近真实）

若「冲突率明显下降、碎句与残句起点不涨」，说明拆句方向正确。

用法
----
    python scripts/ab_split_at_turn.py --minutes 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.metrics.teaching import count_chars  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.utils import get_logger  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_lecture_test import ensure_wav, slice_chunk  # noqa: E402

LECTURES = [
    ("L5", ROOT / "test" / "王崧舟《二泉映月》公开课.mp3"),
    ("L6", ROOT / "test" / "《匆匆》公开课.mp3"),
]
REPORT = ROOT / "reports" / "ab_split_at_turn.md"
WORK = ROOT / "work" / "ab_split"


def _sentence_stats(result) -> dict:
    """从一次运行里抽出与拆句质量相关的统计。"""
    uts = result.utterances
    s = result.metrics.get("summary", {})
    fragments = sum(1 for u in uts if count_chars(u.text) <= 3)
    dangling = sum(1 for u in uts if u.text[:1] in ("，", "、", "。", "？"))
    switches = sum(1 for a, b in zip(uts, uts[1:]) if a.speaker != b.speaker)
    return {
        "n_utterances": len(uts),
        "fragments": fragments,
        "dangling_starts": dangling,
        "turn_switches": switches,
        "questions": s.get("questions_total"),
        "teacher_questions": s.get("teacher_questions"),
        "teacher_talk_ratio": round(float(s.get("teacher_talk_ratio_of_speech", 0)) * 100, 1),
        "n_speakers": s.get("n_speakers"),
        "teacher": s.get("teacher"),
        "role_margin": s.get("teacher_role_margin"),
        "speaker_conf_mean": s.get("speaker_conf_mean"),
        "conflict_ratio": round(float(s.get("low_speaker_conf_ratio", 0)) * 100, 1),
        "segments_split": result.quality.get("segments_split_at_turn", 0),
        "rtf": result.rtf,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20.0, help="每份课取前 N 分钟")
    ap.add_argument("--out", default=str(REPORT))
    ap.add_argument("--set", action="append", default=[],
                    metavar="KEY=VALUE", help="透传给 load_config 的配置覆盖项")
    args = ap.parse_args()

    length = args.minutes * 60.0
    rows: list[dict] = []

    for tag, src in LECTURES:
        if not src.exists():
            print(f"[skip] 找不到 {src}")
            continue
        wav = ensure_wav(src)
        clip = slice_chunk(wav, 0.0, length, WORK / f"{tag}_head{int(args.minutes)}min.wav")
        for split in (False, True):
            mode = "on" if split else "off"
            cfg = load_config(overrides=[
                *args.set, f"metrics.split_at_turn={str(split).lower()}",
            ])
            name = f"{tag}_{mode}"
            print(f"[run] {name} ...", flush=True)
            log = get_logger(f"csr.ab.{name}")
            try:
                result = run_pipeline(
                    clip, cfg,
                    out_dir=ROOT / "outputs" / "ab_split" / name,
                    logger=log, save_intermediate=False,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  失败: {type(exc).__name__}: {exc}")
                rows.append({"lecture": tag, "mode": mode, "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
                continue
            stats = _sentence_stats(result)
            rows.append({"lecture": tag, "mode": mode, "ok": True, **stats})
            print(f"  {json.dumps(stats, ensure_ascii=False)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r.get("ok")]
    lines = ["# 句内拆句 A/B（split_at_turn）", ""]
    lines.append(f"- 每份课取前 {args.minutes:.0f} min；教师判定已改为多信号加权打分")
    lines.append("- 冲突率 = speaker_conf<0.6 的语句占比；拆句正确时应下降")
    lines.append("- 碎句 = 字数≤3；残句起点 = 以逗号/顿号开头")
    lines.append("")
    lines.append("| 课 | 拆句 | 语句 | 碎句 | 残句起点 | 话轮切换 | 提问 | 讲授占比 | "
                 "说话人归属均值 | 冲突率 | 拆分数 | RTF |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if not r.get("ok"):
            lines.append(f"| {r['lecture']} | {r['mode']} | 失败：{r.get('error')} |"
                         " | | | | | | | |")
            continue
        lines.append(
            f"| {r['lecture']} | {r['mode']} | {r['n_utterances']} | {r['fragments']} | "
            f"{r['dangling_starts']} | {r['turn_switches']} | {r['questions']} | "
            f"{r['teacher_talk_ratio']:.0f}% | {r['speaker_conf_mean']} | "
            f"{r['conflict_ratio']}% | {r['segments_split']} | {r['rtf']:.3f} |"
        )
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n报告: {args.out}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

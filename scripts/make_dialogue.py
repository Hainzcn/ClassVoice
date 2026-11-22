"""把 outputs/<run>/transcript.json 整理成可读的师生对话稿（Markdown）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mmss(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def main() -> None:
    run = sys.argv[1] if len(sys.argv) > 1 else "l6_mtd_p1c"
    cut = float(sys.argv[2]) if len(sys.argv) > 2 else None
    run_dir = ROOT / "outputs" / run
    data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"]
    meta = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    summ = meta["summary"]

    name = {summ.get("teacher", "spk1"): "老师"}
    for s in summ.get("students") or []:
        name[s] = "学生"

    lines = [
        f"# {run} · 师生对话稿",
        "",
        f"- 时长 {summ['total_duration_s'] / 60:.1f} min，发声 {summ['speech_duration_s'] / 60:.1f} min"
        f"（{summ['speech_ratio'] * 100:.1f}%）",
        f"- {summ['n_utterances']} 句 / {summ['n_speakers']} 人；老师说 {summ['teacher_talk_ratio_of_speech'] * 100:.1f}%，"
        f"学生 {summ['student_talk_ratio_of_speech'] * 100:.1f}%",
        f"- 轮次切换 {summ['turn_switches']} 次，学生发言 {summ['student_turns']} 次，"
        f"老师提问 {summ['teacher_questions']} 次（{summ['questions_per_min']} 次/min）",
        f"- 老师语速 {summ['teacher_speaking_rate_cpm']:.0f} 字/min，学生 {meta['per_speaker'][summ['students'][0]]['speaking_rate_cpm']:.0f} 字/min",
        "",
        "> 转写由 MTD 端到端分人轨道 + 主链 Paraformer 出字拼接而成，未做人工校对；"
        "标点由 ASR 自带，识别错字保留原样。",
        "",
        "---",
        "",
    ]

    prev = None
    cut_marked = False
    for u in utts:
        if cut is not None and not cut_marked and u["start"] >= cut:
            lines += ["", "---", "",
                      f"> 以下 {mmss(cut)} 起是音频文件尾部的无关素材（上传失误，评测已按 "
                      f"`--cut-end {cut:.1f}` 裁掉），仅存档备查。", ""]
            cut_marked = True
            prev = None
        spk = name.get(u["speaker"], u["speaker"])
        text = (u.get("text") or "").strip()
        if not text:
            continue
        if spk != prev:
            lines.append("")
            lines.append(f"**{spk}**")
            lines.append("")
            prev = spk
        lines.append(f"[{mmss(u['start'])}] {text}")

    out = ROOT / "reports" / f"{run}_对话稿.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out}  ({len(utts)} 句)")


if __name__ == "__main__":
    main()

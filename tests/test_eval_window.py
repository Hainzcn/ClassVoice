# -*- coding: utf-8 -*-
"""评测窗口：录音尾部挂了与课堂无关的素材时，只裁系统侧、真源不动。

背景：L6 的音频尾部（2333.3 s 起）粘了一段 12 句、472 字的视频旁白（讲公开课），
真源里没有。不裁的话整段被记成"系统多出来的字"，把 extra_chars 从 406 抬到 821。
裁切必须显式传入、默认关闭，否则会悄悄改掉历史运行的口径。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from eval_plain_ref import evaluate  # noqa: E402


def _make_case(tmp_path: Path) -> tuple[Path, Path]:
    ref = tmp_path / "ref.txt"
    ref.write_text("1 上课\n2 老师好\n1 请坐\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    utts = [
        {"start": 0.0, "end": 1.0, "speaker": "spk1", "text": "上课"},
        {"start": 1.2, "end": 2.0, "speaker": "spk2", "text": "老师好"},
        {"start": 2.2, "end": 3.0, "speaker": "spk1", "text": "请坐"},
        {"start": 900.0, "end": 902.0, "speaker": "spk1",
         "text": "几乎所有的教师都不愿上公开课怕暴露太多问题"},
    ]
    (run / "transcript.json").write_text(
        json.dumps({"utterances": utts}, ensure_ascii=False), encoding="utf-8")
    return ref, run


def test_no_cut_counts_tail_as_extra(tmp_path):
    ref, run = _make_case(tmp_path)
    res = evaluate(ref, run, "spk1", 0.4)
    assert res["cut_end"] is None
    assert res["n_hyp_utt"] == 4 and res["n_hyp_dropped"] == 0
    assert res["n_extra_hyp"] == 1
    assert res["extra_chars"] == 21


def test_cut_end_drops_tail_only(tmp_path):
    ref, run = _make_case(tmp_path)
    res = evaluate(ref, run, "spk1", 0.4, cut_end=600.0)
    assert res["cut_end"] == 600.0
    assert res["n_hyp_utt"] == 3 and res["n_hyp_dropped"] == 1
    assert res["n_extra_hyp"] == 0 and res["extra_chars"] == 0
    # 真源侧不变：3 行全部配上、角色全对
    assert res["n_ref_lines"] == 3
    assert res["n_aligned"] == 3 and res["role_acc"] == 1.0


def test_cut_end_is_strict_at_boundary(tmp_path):
    """正好落在边界上的句子被丢弃（start >= cut_end）。"""
    ref, run = _make_case(tmp_path)
    res = evaluate(ref, run, "spk1", 0.4, cut_end=2.2)
    assert res["n_hyp_utt"] == 2
    assert res["n_hyp_dropped"] == 2

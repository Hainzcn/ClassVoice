"""语义校正层单元测试：两轮解析、五个动作、约束回退、降级与"关闭即零差异"。

这些测试的核心断言都是"**不该发生的事没有发生**"：

    * 非法角色 / 非法切点必须回退，而不是被静默采纳；
    * clean 之后 original 仍在，文本只删不加；
    * provider 挂掉、输出不合 schema 时必须回到声学结果；
    * 两轮关闭时产物与基线逐字节一致。

测试里注入的都是 :class:`ScriptedProvider`（确定性脚本），不依赖任何网络；
mock provider 只用于验证代码路径，**不当实验结果**。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config  # noqa: E402
from src.metrics.teaching import Utterance  # noqa: E402
from src.semantic.agent import SemanticAgent, run_semantic_correction  # noqa: E402
from src.semantic.providers import ProviderError  # noqa: E402
from src.speaker.rttm import Turn  # noqa: E402

SR = 16000


# --------------------------------------------------------------------------- #
# 测试脚手架
# --------------------------------------------------------------------------- #
class ScriptedProvider:
    """按脚本返回两轮结果；可传函数以依赖 payload 动态生成。"""

    name = "scripted"
    simulated = True

    def __init__(self, first=None, second=None, *, fail_on: str | None = None):
        self.first = first if first is not None else {"segments": []}
        self.second = second if second is not None else {"segments": []}
        self.fail_on = fail_on
        self.calls: list[dict] = []

    def complete_json(self, *, system, user, schema, payload, tag="", **_):
        if self.fail_on and tag == self.fail_on:
            raise ProviderError("模拟网络失败")
        self.calls.append({"tag": tag, "payload": payload, "user": user})
        script = self.first if tag == "first_pass" else self.second
        return script(payload) if callable(script) else script


def make_utt(i: int, text: str, speaker: str = "spk1", *, start: float | None = None,
             spk_conf: float = 1.0, conf: float = 0.9, is_q: bool = False) -> Utterance:
    """构造一条带逐字时间戳的语句（每字等分 4 秒）。"""
    start = float(i * 5.0) if start is None else float(start)
    n = max(1, len(text))
    step = 4.0 / n
    words = [
        {"text": ch, "start": round(start + k * step, 3), "end": round(start + (k + 1) * step, 3)}
        for k, ch in enumerate(text)
    ]
    return Utterance(
        index=i, start=start, end=words[-1]["end"], text=text, speaker=speaker,
        confidence=conf, speaker_conf=spk_conf, is_question=is_q, words=words,
    )


def basic_story() -> tuple[list[Utterance], list[Turn]]:
    utterances = [
        make_utt(0, "同学们我们来看这道题。", "spk1"),
        make_utt(1, "这个公式怎么推导出来的呢？", "spk1", spk_conf=0.3, is_q=True),
        make_utt(2, "先把两边同时除以二。", "spk1"),
        make_utt(3, "嗯，明白了。", "spk2", spk_conf=0.4),
    ]
    turns = [Turn(0.0, 12.0, "spk1"), Turn(15.0, 19.5, "spk2")]
    return utterances, turns


def cfg_for(**overrides):
    base = ["semantic.enabled=true", "semantic.provider=mock"]
    base += [f"{k}={v}" for k, v in overrides.items()]
    return load_config(None, base)


def first_pass_issue(sid: str, types=("speaker_conflict",), priority="high",
                     action="relabel", candidates=("spk2",)):
    return {
        "segments": [{
            "segment_id": sid,
            "issue_types": list(types),
            "priority": priority,
            "suggested_action": action,
            "evidence": "语义与标签冲突",
            "candidate_speakers": list(candidates),
        }]
    }


# --------------------------------------------------------------------------- #
# 第一轮
# --------------------------------------------------------------------------- #
def test_first_pass_parses_issues_and_merges_adjacent():
    utterances, turns = basic_story()
    provider = ScriptedProvider(
        first={"segments": [
            {"segment_id": "s0002", "issue_types": ["qa_mismatch"], "priority": "high",
             "suggested_action": "relabel", "evidence": "问句被判给答题者",
             "candidate_speakers": ["spk2"]},
            {"segment_id": "s0003", "issue_types": ["speaker_conflict"], "priority": "medium",
             "suggested_action": "keep", "evidence": "声纹不稳", "candidate_speakers": []},
            {"segment_id": "s9999", "issue_types": ["low_confidence"], "priority": "low",
             "suggested_action": "none", "evidence": "不存在的段号", "candidate_speakers": []},
        ]},
        second={"segments": []},
    )
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)

    log = out.log
    assert log["pass1"]["calls"] == 1
    assert [i["segment_id"] for i in log["pass1"]["issues"]] == ["s0002", "s0003"]
    assert log["pass1"]["n_invalid"] == 1, "越界段号要被丢弃并计数"
    assert out.stats["pass1"]["issue_counts"]["qa_mismatch"] == 1
    # 相邻（段距 = 1）的两个问题合并成一个区间
    assert log["selection"]["n_regions"] == 1
    assert log["selection"]["regions"][0]["segment_ids"] == ["s0002", "s0003"]
    assert log["selection"]["regions"][0]["primary"] == "s0002"


def test_first_pass_allows_no_change():
    utterances, turns = basic_story()
    provider = ScriptedProvider(first={"segments": []}, second={"segments": []})
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)
    assert out.log["pass1"]["n_issues"] == 0
    assert out.stats["n_applied"] == 0
    assert out.utterances == utterances
    assert len(provider.calls) == 1, "没有问题就不该发起第二轮"


def test_high_confidence_region_kept_without_second_pass():
    utterances, turns = basic_story()
    provider = ScriptedProvider(
        # 段 1：spk_conf=1.0，且只是"低置信"类提示，不含角色冲突 -> 保留声学结果
        first=first_pass_issue("s0001", types=("low_confidence",), priority="low",
                               action="none", candidates=()),
        second={"segments": []},
    )
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)
    kept = out.log["selection"]["kept"]
    assert kept and kept[0]["reason"] == "high_confidence_no_conflict"
    assert out.log["selection"]["n_selected"] == 0
    assert all(c["tag"] == "first_pass" for c in provider.calls)


def test_region_without_word_timestamps_kept():
    """没有词级时间戳时 split 无从下手，不该白送一次请求。"""
    utterances, turns = basic_story()
    utterances[1].words = []                 # 去掉段 1 的词级时间戳
    utterances[1].speaker_conf = 0.2         # 让它够格进入嫌疑池
    provider = ScriptedProvider(
        first=first_pass_issue("s0002", types=("segmentation",), priority="medium",
                               action="split", candidates=()),
        second={"segments": []},
    )
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)
    kept = out.log["selection"]["kept"]
    assert kept and kept[0]["reason"] == "no_word_boundaries"
    assert all(c["tag"] == "first_pass" for c in provider.calls)


# --------------------------------------------------------------------------- #
# 第二轮五个动作
# --------------------------------------------------------------------------- #
def _run_action(action_payload: dict, sid: str = "s0002", **cfg):
    utterances, turns = basic_story()
    provider = ScriptedProvider(
        first=first_pass_issue(sid, types=("qa_mismatch", "speaker_conflict"),
                               action="relabel", candidates=("spk2",)),
        second={"segments": [action_payload]},
    )
    out = run_semantic_correction(utterances, turns, cfg_for(**cfg), provider=provider)
    return out, provider


def test_action_keep_keeps_acoustic_result():
    out, _ = _run_action({"segment_id": "s0002", "action": "keep", "confidence": 0.9,
                          "reason": "上下文显示标签无误"})
    utt = next(u for u in out.utterances if u.segment_id == "s0002")
    assert utt.speaker == "spk1"
    assert utt.decision_source == "acoustic"
    assert utt.needs_review is False
    assert utt.semantic_action == "keep"


def test_action_relabel_applies_existing_speaker():
    out, _ = _run_action({"segment_id": "s0002", "action": "relabel", "speaker": "spk2",
                          "confidence": 0.9, "reason": "这句是学生作答"})
    utt = next(u for u in out.utterances if u.segment_id == "s0002")
    assert utt.speaker == "spk2"
    assert utt.decision_source == "semantic"
    assert utt.original == utt.cleaned == "这个公式怎么推导出来的呢？"
    assert out.stats["n_applied"] == 1
    assert out.turns and any(t.speaker == "spk2" for t in out.turns)


def test_action_relabel_accepts_role_alias():
    out, _ = _run_action({"segment_id": "s0002", "action": "relabel", "speaker": "student",
                          "confidence": 0.9, "reason": "学生作答"})
    utt = next(u for u in out.utterances if u.segment_id == "s0002")
    assert utt.speaker == "spk2", "student 应解析到除教师外时长最长的说话人"


def test_action_split_uses_word_timestamps():
    out, _ = _run_action({"segment_id": "s0002", "action": "split", "split_word_index": 6,
                          "confidence": 0.9, "reason": "问句与追问应分开"})
    pieces = [u for u in out.utterances if u.segment_id == "s0002"]
    assert len(pieces) == 2
    assert pieces[0].end <= pieces[1].start + 1e-6
    assert pieces[0].text + pieces[1].text == "这个公式怎么推导出来的呢？"
    assert all(p.decision_source == "semantic" and p.original == "这个公式怎么推导出来的呢？"
               for p in pieces)
    assert out.stats["action_counts"]["split"] == 1


def test_action_clean_keeps_original_text():
    sid = "s0004"  # 「嗯，明白了。」带语气词
    out, _ = _run_action(
        {"segment_id": sid, "action": "clean", "confidence": 0.9,
         "original": "嗯，明白了。", "cleaned": "明白了。", "reason": "删除语气词"},
        sid=sid,
    )
    utt = next(u for u in out.utterances if u.segment_id == sid)
    assert utt.text == "明白了。"
    assert utt.original == "嗯，明白了。", "原文必须保留"
    assert utt.cleaned == "明白了。"
    assert utt.decision_source == "semantic"


def test_text_mode_original_keeps_audio_text():
    sid = "s0004"
    out, _ = _run_action(
        {"segment_id": sid, "action": "clean", "confidence": 0.9,
         "original": "嗯，明白了。", "cleaned": "明白了。", "reason": "删语气词"},
        sid=sid, **{"semantic.text_mode": "original"},
    )
    utt = next(u for u in out.utterances if u.segment_id == sid)
    assert utt.text == "嗯，明白了。", "text_mode=original 时正文不变"
    assert utt.cleaned == "明白了。", "整理结果仍要留档"


def test_action_uncertain_flags_for_review():
    out, _ = _run_action({"segment_id": "s0002", "action": "uncertain", "confidence": 0.3,
                          "reason": "证据不足"})
    utt = next(u for u in out.utterances if u.segment_id == "s0002")
    assert utt.needs_review is True
    assert utt.speaker == "spk1"
    assert utt.decision_source == "acoustic"
    assert out.stats["n_uncertain"] == 1


# --------------------------------------------------------------------------- #
# 约束回退
# --------------------------------------------------------------------------- #
def test_invalid_speaker_reverts():
    out, _ = _run_action({"segment_id": "s0002", "action": "relabel", "speaker": "spk9",
                          "confidence": 0.95, "reason": "新造说话人"})
    utt = next(u for u in out.utterances if u.segment_id == "s0002")
    assert utt.speaker == "spk1", "非法角色必须回退"
    assert utt.needs_review is True
    assert out.stats["n_reverted"] == 1
    rec = next(r for r in out.log["apply"]["records"] if r["segment_id"] == "s0002")
    assert rec["status"] == "reverted" and "非法说话人" in rec["error"]


def test_invalid_split_boundary_reverts():
    out, _ = _run_action({"segment_id": "s0002", "action": "split", "split_word_index": 999,
                          "confidence": 0.95, "reason": "越界切点"})
    pieces = [u for u in out.utterances if u.segment_id == "s0002"]
    assert len(pieces) == 1
    assert pieces[0].text == "这个公式怎么推导出来的呢？"
    assert out.stats["n_reverted"] == 1


def test_clean_that_adds_content_reverts():
    sid = "s0004"
    out, _ = _run_action(
        {"segment_id": sid, "action": "clean", "confidence": 0.95,
         "original": "嗯，明白了。", "cleaned": "明白了，老师。", "reason": "凭空补字"},
        sid=sid,
    )
    utt = next(u for u in out.utterances if u.segment_id == sid)
    assert utt.text == "嗯，明白了。"
    assert out.stats["n_reverted"] == 1
    rec = next(r for r in out.log["apply"]["records"] if r["segment_id"] == sid)
    assert "子序列" in rec["error"]


def test_low_confidence_correction_pending_not_applied():
    out, _ = _run_action({"segment_id": "s0002", "action": "relabel", "speaker": "spk2",
                          "confidence": 0.2, "reason": "把握不大"})
    utt = next(u for u in out.utterances if u.segment_id == "s0002")
    assert utt.speaker == "spk1"
    assert utt.needs_review is True
    assert out.stats["n_pending"] == 1
    assert out.stats["n_applied"] == 0


# --------------------------------------------------------------------------- #
# 降级
# --------------------------------------------------------------------------- #
def test_provider_failure_degrades_to_acoustic():
    utterances, turns = basic_story()
    before = [u.text for u in utterances]
    provider = ScriptedProvider(fail_on="first_pass")
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)
    assert out.stats["degraded"] is True
    assert "第一轮" in out.stats["degrade_reason"]
    assert out.utterances == utterances
    assert [u.text for u in out.utterances] == before
    assert out.turns == turns
    assert out.log["degraded"] is True


def test_schema_violation_degrades():
    utterances, turns = basic_story()
    provider = ScriptedProvider(
        first={"segments": []},
        second={"segments": [{"segment_id": "s0002", "action": "rewrite", "confidence": 0.9,
                              "reason": "不在允许的动作集合里"}]},
    )
    # 第一轮没问题 -> 第二轮不会被调用；这里用第一轮坏输出来触发 schema 失败
    provider.first = {"segments": [{"segment_id": "s0002", "issue_types": ["nonsense"],
                                    "priority": "high", "suggested_action": "relabel",
                                    "evidence": "非法问题类型"}]}
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)
    assert out.stats["degraded"] is True
    assert "结构非法" in out.stats["degrade_reason"]
    assert out.utterances == utterances


def test_second_pass_schema_rejects_bad_action():
    utterances, turns = basic_story()
    provider = ScriptedProvider(
        first=first_pass_issue("s0002"),
        second={"segments": [{"segment_id": "s0002", "action": "rewrite",
                              "confidence": 0.9, "reason": "改写"}]},
    )
    out = run_semantic_correction(utterances, turns, cfg_for(), provider=provider)
    assert out.stats["degraded"] is True
    assert out.utterances == utterances


# --------------------------------------------------------------------------- #
# 关闭 / 未启用
# --------------------------------------------------------------------------- #
def test_disabled_returns_same_objects_without_calls():
    utterances, turns = basic_story()

    class Boom:
        name = "boom"
        simulated = False

        def complete_json(self, **_):
            raise AssertionError("关闭时不得调用 provider")

    cfg = load_config(None, ["semantic.enabled=false"])
    out = run_semantic_correction(utterances, turns, cfg, provider=Boom())
    assert out.utterances is utterances
    assert out.turns is turns
    assert out.stats["enabled"] is False


def test_both_passes_off_skips_model():
    utterances, turns = basic_story()
    provider = ScriptedProvider()
    cfg = cfg_for(**{"semantic.first_pass_enabled": "false",
                     "semantic.second_pass_enabled": "false"})
    out = run_semantic_correction(utterances, turns, cfg, provider=provider)
    assert provider.calls == []
    assert out.stats["skipped"] is True
    assert out.utterances == utterances


def test_utterance_dict_has_no_semantic_keys_when_untouched():
    utt = make_utt(0, "同学们好。", "spk1")
    payload = utt.to_dict()
    for key in ("segment_id", "original", "cleaned", "decision_source", "needs_review"):
        assert key not in payload, f"{key} 不应出现在未校正的句子里"


def test_mock_provider_runs_end_to_end():
    """mock provider 只验证代码路径：能跑完、日志完整，但结果不能当实验。"""
    utterances, turns = basic_story()
    cfg = cfg_for()
    out = SemanticAgent(cfg).run(utterances, turns)
    assert out.stats["enabled"] is True and out.stats["degraded"] is False
    assert out.stats["simulated"] is True
    assert out.log["note"].startswith("provider=mock")
    assert "pass1" in out.log and "selection" in out.log and "apply" in out.log


# --------------------------------------------------------------------------- #
# 流水线级：关闭时零差异 / 降级后仍能跑完
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def short_audio(tmp_path_factory):
    import make_synthetic_classroom as gen

    out = tmp_path_factory.mktemp("sem_audio")
    meta = gen.build(out, duration=20.0, n_speakers=2, snr_db=18.0, seed=5, name="sem")
    return Path(meta["wav"]), meta


BASE_OVERRIDES = ["punctuation.name=rule", "asr.backend=mock", "asr.allow_mock=true", "vad.backend=energy",
                  "speaker.backend=mfcc", "enhance.mode=none", "alignment.enabled=false",
                  "speaker.recluster.enabled=false", "speaker.resegment.enabled=false"]


def _run(short_audio, tmp_path, extra):
    from src.pipeline import load_script, run_pipeline

    wav, meta = short_audio
    cfg = load_config(None, BASE_OVERRIDES + extra)
    script = load_script(meta["script"])
    return run_pipeline(wav, cfg, out_dir=tmp_path, script=script, save_intermediate=False)


def test_pipeline_result_identical_when_semantic_off(short_audio, tmp_path):
    off = _run(short_audio, tmp_path / "a", ["semantic.enabled=false"])
    both_off = _run(short_audio, tmp_path / "b",
                    ["semantic.enabled=true",
                     "semantic.first_pass_enabled=false",
                     "semantic.second_pass_enabled=false"])

    for key in ("srt", "txt", "csv"):
        assert Path(off.paths[key]).read_text(encoding="utf-8") == \
            Path(both_off.paths[key]).read_text(encoding="utf-8"), f"{key} 不应变化"

    a = json.loads(Path(off.paths["json"]).read_text(encoding="utf-8"))["utterances"]
    b = json.loads(Path(both_off.paths["json"]).read_text(encoding="utf-8"))["utterances"]
    assert a == b, "两轮全关时转写结构必须逐字段一致"
    assert all("decision_source" not in u for u in a)

    assert off.metrics["semantic"]["enabled"] is False
    assert both_off.metrics["semantic"]["skipped"] is True
    # 关闭时不产生语义日志文件
    assert "semantic_log" not in off.paths


def test_pipeline_survives_broken_provider(short_audio, tmp_path):
    """provider=none 无法构造 -> 降级，但流水线照常出全部产物。"""
    result = _run(short_audio, tmp_path / "c",
                  ["semantic.enabled=true", "semantic.provider=none"])
    assert result.metrics["semantic"]["degraded"] is True
    assert result.metrics["semantic"]["degrade_reason"]
    for key in ("srt", "json", "csv", "metrics"):
        assert Path(result.paths[key]).exists()
    log = json.loads(Path(result.paths["semantic_log"]).read_text(encoding="utf-8"))
    assert log["degraded"] is True


# --------------------------------------------------------------------------- #
# 提示词落盘（semantic.prompt_dump_dir）
# --------------------------------------------------------------------------- #
def test_prompt_dump_writes_system_user_and_payload(tmp_path):
    """落盘内容必须就是"发给模型的东西"：user 文本 + 等价 payload。"""
    utterances, turns = basic_story()
    cfg = cfg_for(**{"semantic.prompt_dump_dir": str(tmp_path / "dump")})
    out = SemanticAgent(cfg).run(utterances, turns)

    dump = tmp_path / "dump"
    users = sorted(dump.glob("pass1_*.user.txt"))
    assert users, "第一轮必须至少落盘一次 user 文本"
    assert sorted(dump.glob("pass2_*.user.txt")), "第二轮有嫌疑区间时也必须落盘"

    text = users[0].read_text(encoding="utf-8")
    assert "[s0001]" in text, "user 文本应是可读的逐行上下文，而不是 JSON 串"

    payload = json.loads((dump / "pass1_001.payload.json").read_text(encoding="utf-8"))
    assert payload["task"] == "first_pass"
    assert payload["segments"][0]["segment_id"] == "s0001"
    # 第一轮不带词级时间戳（省 token），第二轮才有
    assert "words" not in payload["segments"][0]
    assert (dump / "pass1_001.system.txt").read_text(encoding="utf-8").startswith("你是一名")

    manifest = json.loads((dump / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["pass1_calls"] == out.stats["pass1"]["calls"]


def test_prompt_dump_off_by_default(tmp_path):
    utterances, turns = basic_story()
    SemanticAgent(cfg_for()).run(utterances, turns)
    assert not list(tmp_path.rglob("*.user.txt"))

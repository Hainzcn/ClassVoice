# -*- coding: utf-8 -*-
"""语义校正层开关对照：同一份冻结声学转写，分别关/开语义层并统一评分。

为什么要单独一个脚本：语义层在默认配置下关闭，若为了对照重跑整条声学链路，
两边的声学结果就不再是同一份输入，收益与代价无法归因。本脚本只读
``transcript.json``，把句子还原成内存对象后单独运行两轮语义校正。

纪律：
  * 声学输入必须来自已完成的一次运行，前后两次比较用同一 transcript；
  * 只有 ``--provider`` 为真实接口（openai / openai_compatible）时结果才算证据；
  * ``mock`` 只用于验证脚本本身，输出标记 ``simulated=true``，不得写入实验结论；
  * 误改率的分母是「经人工核验的实际采纳修改数」，未核验时输出 ``not_verified``。
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

import eval_plain_ref as plain  # noqa: E402
from src.config import load_config  # noqa: E402
from src.metrics.teaching import Utterance  # noqa: E402
from src.semantic.agent import run_semantic_correction  # noqa: E402
from src.speaker.recluster import turns_from_utterances  # noqa: E402

_FIELDS = {f.name for f in dataclasses.fields(Utterance)}


def load_utterances(run_dir: Path) -> tuple[list[Utterance], dict]:
    data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    meta = data.get("meta", {}) if isinstance(data, dict) else {}
    return [Utterance(**{k: v for k, v in u.items() if k in _FIELDS}) for u in utts], meta


def score(ref: Path, utterances: list[Utterance], teacher: str, cut_end: float | None,
          tag: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "transcript.json").write_text(json.dumps(
            {"utterances": [u.to_dict() for u in utterances]}, ensure_ascii=False), encoding="utf-8")
        res = plain.evaluate(ref, out, teacher, 0.4, cut_end)
    res["variant"] = tag
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="冻结声学运行目录（含 transcript.json）")
    ap.add_argument("--ref", type=Path, default=ROOT / "annot" / "L6_congcong_标注_简表.txt")
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--cut-end", type=float, default=2333.0)
    ap.add_argument("--provider", default="openai_compatible",
                    choices=["openai", "openai_compatible", "mock"])
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--strength", default="balanced",
                    choices=["conservative", "balanced", "aggressive", "maximal"])
    ap.add_argument("--text-mode", default="cleaned", choices=["cleaned", "original"])
    ap.add_argument("--allow-mock", action="store_true", help="仅验证脚本流程时使用")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "semantic_ab")
    args = ap.parse_args()

    if args.provider == "mock" and not args.allow_mock:
        raise SystemExit("mock 只能验证脚本流程，不能作为对照结果；确需验证请加 --allow-mock")
    if args.provider != "mock" and not args.model:
        raise SystemExit("真实 provider 必须给 --model")

    off_utterances, run_meta = load_utterances(args.run)
    # 语义层会原地改写传入对象，关闭版必须在独立副本上评分，否则“off”被污染
    utterances = copy.deepcopy(off_utterances)
    turns = turns_from_utterances(utterances)
    overrides = [
        "semantic.enabled=true",
        f"semantic.provider={args.provider}",
        f"semantic.model={args.model or 'mock-semantic-v1'}",
        f"semantic.api_key_env={args.api_key_env}",
        f"semantic.correction_strength={args.strength}",
        f"semantic.text_mode={args.text_mode}",
    ]
    if args.base_url:
        overrides.append(f"semantic.base_url={args.base_url}")
    cfg = load_config(None, overrides)

    started = time.perf_counter()
    outcome = run_semantic_correction(utterances, turns, cfg)
    elapsed = time.perf_counter() - started
    stats = outcome.stats or {}
    log = outcome.log or {}

    summary = log.get("summary", {})
    off_map = {u.index: u for u in off_utterances}
    actual = [u for u in outcome.utterances
              if u.index in off_map and (u.text != off_map[u.index].text
                                         or u.speaker != off_map[u.index].speaker)]
    n_words_before = sum(len(u.text) for u in off_utterances)
    n_words_after = sum(len(u.text) for u in outcome.utterances)

    off = score(args.ref, off_utterances, args.teacher, args.cut_end, "off")
    on = score(args.ref, outcome.utterances, args.teacher, args.cut_end, "on")
    delta = {k: round((on[k] - off[k]) * 100, 2)
             for k in ("role_acc", "coverage", "correct_reference_coverage", "cer")}

    result = {
        "kind": "semantic_switch_ab",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": str(args.run.resolve()), "ref": str(args.ref.resolve()),
        "cut_end": args.cut_end, "teacher": args.teacher,
        "provider": args.provider, "model": args.model or "mock-semantic-v1",
        "strength": args.strength, "text_mode": args.text_mode,
        "simulated": args.provider == "mock",
        "evidence": "not_evidence" if args.provider == "mock" else "provider_run",
        "degraded": bool(stats.get("degraded", summary.get("degraded", False))),
        "degrade_reason": stats.get("degrade_reason", summary.get("degrade_reason", "")),
        "calls": {"pass1": summary.get("pass1", {}).get("calls"),
                  "pass2": summary.get("pass2", {}).get("calls")},
        "regions": summary.get("selection", {}),
        "actions": summary.get("action_counts", {}),
        "n_applied": summary.get("n_applied"), "n_reverted": summary.get("n_reverted"),
        "n_uncertain": summary.get("n_uncertain"),
        "changed_utterances": len(actual), "semantic_decided": len(actual),
        "chars_before": n_words_before, "chars_after": n_words_after,
        "char_delta": n_words_after - n_words_before,
        "elapsed_s": round(elapsed, 2),
        "cost": {"note": "接口费用按供应商计价单与实际 token 结算；本脚本未取用计费接口，需以账单核对",
                 "calls": (summary.get("pass1", {}).get("calls") or 0)
                 + (summary.get("pass2", {}).get("calls") or 0)},
        "mis_edit_rate": {"value": None,
                          "numerator": "经人工核验为误改的实际采纳修改数",
                          "denominator": "经人工核验的全部实际采纳修改数",
                          "note": "未做人工核验时为 not_verified，需组员逐条核查采纳修改"},
        "metrics": {"off": off, "on": on, "delta_pp": delta},
        "run_meta_keys": sorted(run_meta)[:8],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = "mock" if args.provider == "mock" else "real"
    (args.out_dir / f"semantic_ab_{tag}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if log:
        (args.out_dir / f"review_log_{tag}.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    # 落盘两份转写并输出逐句改动清单，供组员核验“改对/误改”
    rows = []
    for u in outcome.utterances:
        old = off_map.get(u.index)
        if old is None:
            continue
        if old.text == u.text and old.speaker == u.speaker:
            continue
        rows.append({
            "句号": u.index, "起": round(u.start, 2), "止": round(u.end, 2),
            "角色_前": old.speaker, "角色_后": u.speaker,
            "修改前": old.text, "修改后": u.text,
            "动作": u.semantic_action or "", "来源": u.decision_source or "",
            "人工判定": "", "备注": "",
        })
    (args.out_dir / f"adopted_edits_{tag}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        import csv
        with (args.out_dir / f"adopted_edits_{tag}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    md = [
        "# 语义校正层开关对照", "",
        f"- 运行目录：`{args.run}`",
        f"- provider：`{args.provider}`，model：`{args.model or 'mock-semantic-v1'}`，档位：`{args.strength}`",
        f"- 证据级别：{result['evidence']}" + ("（mock，仅验证流程）" if result["simulated"] else ""),
        f"- 调用次数：第一轮 {result['calls']['pass1']}，第二轮 {result['calls']['pass2']}",
        f"- 采纳 {result['n_applied']}，回退 {result['n_reverted']}，待复核 {result['n_uncertain']}",
        f"- 改动句数：{result['changed_utterances']}，字数变化：{result['char_delta']:+d}",
        f"- 语义层耗时：{result['elapsed_s']} s", "",
        "| 版本 | 已配对行角色正确率 | 配对覆盖率 | 全参考正确覆盖率 | CER |",
        "|---|---:|---:|---:|---:|",
        f"| 关闭 | {off['role_acc']:.2%} | {off['coverage']:.2%} | {off['correct_reference_coverage']:.2%} | {off['cer']:.2%} |",
        f"| 开启 | {on['role_acc']:.2%} | {on['coverage']:.2%} | {on['correct_reference_coverage']:.2%} | {on['cer']:.2%} |",
        f"| 差值(pp) | {delta['role_acc']:+.2f} | {delta['coverage']:+.2f} | "
        f"{delta['correct_reference_coverage']:+.2f} | {delta['cer']:+.2f} |", "",
        "> 误改率的分母为「经人工核验为错误的实际采纳修改数」；本次未做人工核验时为 not_verified。",
    ]
    (args.out_dir / f"semantic_ab_{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({
        "provider": result["provider"], "evidence": result["evidence"],
        "calls": result["calls"], "n_applied": result["n_applied"],
        "changed": result["changed_utterances"], "delta_pp": delta,
        "elapsed_s": result["elapsed_s"]}, ensure_ascii=False, indent=2))
    print(f"[写出] {args.out_dir}")


if __name__ == "__main__":
    main()

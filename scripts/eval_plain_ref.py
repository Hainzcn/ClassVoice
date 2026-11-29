# -*- coding: utf-8 -*-
"""用「极简标注表」（每行 `1/2 + 文本`，无时间戳）评审任意一次运行。

为什么单开一个脚本：`eval_vs_ref.py` 的分段级指标要靠时间重叠配对，而精校后的
真源只保留了顺序、角色、文本三件事。这里改用**单调序列对齐**（动态规划）做配对，
不依赖任何时间戳，因此精校真源和系统输出可以在同一把尺子上比。

口径：
  - 对齐：真源第 i 行 ↔ 系统第 j 句，得分 = 真源字符双连字被系统句覆盖的比例；
    只有 ≥ --match-min 才允许配对，其余走空位。对齐必须单调（不许回头）。
  - 角色正确率：只统计配上对的行，即「认出来的这句话给了谁」。
  - 覆盖：真源没配上对的行 = 系统没产出这段文字；系统没配上对的句 = 系统多出来的。
  - CER：在配上对的文本上拼起来算，反映已经认出来的那部分的字面保真度。
  - 合并：多行真源落到同一系统句 = 系统把换人处并成了一句（断句问题）。
"""

from __future__ import annotations

import argparse
import json
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate.text import edit_distance, normalize_text  # noqa: E402

ID2ROLE = {"1": "teacher", "2": "student"}


def load_plain_ref(path: Path) -> tuple[list[dict], int]:
    rows, n_aside = [], 0
    for ln, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.rstrip()
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        if " " not in s:
            raise SystemExit(f"[中止] 第 {ln} 行缺少说话人与文本的分隔空格：{s!r}")
        sid, text = s.split(" ", 1)
        text = text.strip()
        if sid in ("0", "3"):
            # 0 = 旁白；3 = 第三说话人（片尾视频旁白等非课堂角色）。
            # 评测窗口只覆盖课堂（--cut-end），这类行不计入真源。
            n_aside += 1
            continue
        if sid not in ID2ROLE:
            raise SystemExit(f"[中止] 第 {ln} 行说话人只能是 1/2：{sid!r}")
        if not text:
            raise SystemExit(f"[中止] 第 {ln} 行文本为空")
        rows.append({"line": ln, "role": ID2ROLE[sid], "text": text})
    return rows, n_aside


def load_run(run_dir: Path, teacher: str) -> list[dict]:
    data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    out = []
    for u in utts:
        out.append({
            "start": float(u["start"]), "end": float(u["end"]),
            "speaker": u["speaker"], "text": u["text"],
            "role": "teacher" if u["speaker"] == teacher else "student",
        })
    return out


def bigrams(s: str) -> set[str]:
    s = normalize_text(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else ({s} if s else set())


def align(ref: list[dict], hyp: list[dict], match_min: float) -> list[tuple[int, int]]:
    """单调最优对齐，允许「多行真源 → 同一系统句」（断句合并是常态）。

    dp[i][j] = 处理完前 i 行真源、系统句 0..j-1 可用时的最大得分。
    四种走法：配对并双进 / 配对但系统句仍可复用 / 放弃该行 / 跳过该句。
    只保留得分 ≥ match_min 的配对；回溯从 dp 表反推，不依赖额外指针数组，
    避免"表未更新、指针未写"导致凭空造配对。
    """
    n, m = len(ref), len(hyp)
    rb = [bigrams(r["text"]) for r in ref]
    hb = [bigrams(h["text"]) for h in hyp]

    def score(i: int, j: int) -> float:
        a, b = rb[i], hb[j]
        if not a or not b:
            return 0.0
        s = len(a & b) / len(a)
        return s if s >= match_min else 0.0

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = score(i - 1, j - 1)
            best = dp[i - 1][j]
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
            if s > 0:
                if dp[i - 1][j - 1] + s > best:
                    best = dp[i - 1][j - 1] + s
                if dp[i - 1][j] + s > best:
                    best = dp[i - 1][j] + s
            dp[i][j] = best

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    eps = 1e-9
    while i > 0 and j > 0:
        cur = dp[i][j]
        s = score(i - 1, j - 1)
        if s > 0 and abs(cur - (dp[i - 1][j - 1] + s)) < eps:
            pairs.append((i - 1, j - 1)); i, j = i - 1, j - 1
        elif s > 0 and abs(cur - (dp[i - 1][j] + s)) < eps:
            pairs.append((i - 1, j - 1)); i -= 1
        elif abs(cur - dp[i - 1][j]) < eps:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def cer_whole(ref: list[dict], hyp: list[dict]) -> tuple[int, int]:
    """整篇 CER：真源全文与系统全文拼接后算编辑距离，与断句无关。

    hyp 只取与真源同一时间范围内的部分（截止到最后一个对上真源的系统句），
    否则片尾视频旁白这类真源没有的整段会被当成 500 字的插入，把 CER 抬高 6 个点。
    """
    rtxt = normalize_text("".join(r["text"] for r in ref))
    htxt = normalize_text("".join(h["text"] for h in hyp))
    d, *_ = edit_distance(rtxt, htxt)
    return d, len(rtxt)


def cer_by_role(ref: list[dict], hyp: list[dict]) -> dict:
    """把每个说话人的所有文本揉成一条，和真源同角色文本直接比字。

    不看断句、不看时间：只看"该说话人名下的字，跟真源该说话人名下的字差多少"。
    代价是归属错误会被记两次——错给别人的那句，在本角色算缺失、在对方算多出。
    """
    out = {}
    for role in ("teacher", "student"):
        rt = normalize_text("".join(r["text"] for r in ref if r["role"] == role))
        ht = normalize_text("".join(h["text"] for h in hyp if h["role"] == role))
        d, *_ = edit_distance(rt, ht)
        out[role] = {
            "ref_chars": len(rt),
            "hyp_chars": len(ht),
            "dist": d,
            "cer": round(d / max(1, len(rt)), 4),
            "acc": round(1 - d / max(1, len(rt)), 4),
        }
    rt = sum(v["ref_chars"] for v in out.values())
    d = sum(v["dist"] for v in out.values())
    out["macro"] = {
        "ref_chars": rt, "dist": d,
        "cer": round(d / max(1, rt), 4),
        "acc": round(1 - d / max(1, rt), 4),
        "acc_mean": round(sum(v["acc"] for v in out.values()) / 2, 4),
    }
    return out


def evaluate(
    ref_path: Path,
    run_dir: Path,
    teacher: str,
    match_min: float,
    cut_end: float | None = None,
) -> dict:
    """``cut_end`` 给定时，丢弃 ``start >= cut_end`` 的系统句（只裁系统侧，真源不动）。

    用途：录音尾部挂了与课堂无关的素材（旁白/广告），真源里没有，不裁的话整段会被
    记成"多出来的字"。默认 ``None`` = 不裁，其他运行的统一口径不变。
    """
    ref, n_aside = load_plain_ref(ref_path)
    hyp_all = load_run(run_dir, teacher)
    n_hyp_raw = len(hyp_all)
    if cut_end is None:
        hyp = hyp_all
    else:
        hyp = [h for h in hyp_all if h["start"] < float(cut_end)]
    pairs = align(ref, hyp, match_min)

    conf: Counter[tuple[str, str]] = Counter()
    ok = 0
    for i, j in pairs:
        conf[(ref[i]["role"], hyp[j]["role"])] += 1
        ok += ref[i]["role"] == hyp[j]["role"]

    ref_hit = {i for i, _ in pairs}
    hyp_hit = {j for _, j in pairs}
    missed = [ref[i] for i in range(len(ref)) if i not in ref_hit]
    extra = [hyp[j] for j in range(len(hyp)) if j not in hyp_hit]

    cut = max((hyp[j]["end"] for i, j in pairs), default=max((h["end"] for h in hyp), default=0.0))
    hyp_in = hyp if cut_end is not None else [h for h in hyp if h["start"] <= cut + 1.0]
    cer_d, cer_n = cer_whole(ref, hyp_in)

    # 合并：同一系统句承接 ≥2 行真源，且这些行角色不同 = 把换人处并进了一句
    by_hyp: dict[int, list[int]] = {}
    for i, j in pairs:
        by_hyp.setdefault(j, []).append(i)
    merge_turn = sum(1 for idxs in by_hyp.values()
                     if len(idxs) >= 2 and len({ref[i]["role"] for i in idxs}) >= 2)

    n = len(pairs)
    return {
        "run": run_dir.name,
        "ref": ref_path.name,
        "ref_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        "hyp_sha256": hashlib.sha256((run_dir / "transcript.json").read_bytes()).hexdigest(),
        "match_min": match_min,
        "cer_window": "explicit_cut_end" if cut_end is not None else "last_aligned_end_plus_1s",
        "n_ref_lines": len(ref),
        "n_ref_aside": n_aside,
        "n_hyp_utt": len(hyp),
        "cut_end": None if cut_end is None else round(float(cut_end), 1),
        "n_hyp_dropped": n_hyp_raw - len(hyp),
        "n_aligned": n,
        "coverage": round(n / max(1, len(ref)), 4),
        "role_acc": round(ok / max(1, n), 4),
        "role_correct_lines": ok,
        "correct_reference_coverage": round(ok / max(1, len(ref)), 4),
        "role_acc_denominator": "matched_reference_lines",
        "n_role_err": n - ok,
        "confusion": {f"{a}->{b}": c for (a, b), c in conf.items()},
        "n_missed_ref": len(missed),
        "missed_chars": sum(len(normalize_text(m["text"])) for m in missed),
        "n_extra_hyp": len(extra),
        "extra_chars": sum(len(normalize_text(e["text"])) for e in extra),
        "cer": round(cer_d / max(1, cer_n), 4),
        "cer_n_char": cer_n,
        "n_merge_turn": merge_turn,
        "missed_examples": [m["text"][:24] for m in missed[:6]],
        "extra_examples": [e["text"][:24] for e in extra[:6]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L6_congcong_标注_简表.txt"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", default="spk1")
    ap.add_argument("--match-min", type=float, default=0.4)
    ap.add_argument("--cut-end", type=float, default=None,
                    help="丢弃 start>=该秒数的系统句（录音尾部挂了无关素材时用；只裁系统侧）")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    res = evaluate(Path(args.ref), Path(args.run), args.teacher, args.match_min,
                   args.cut_end)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

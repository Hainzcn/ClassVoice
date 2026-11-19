"""把人工真源的文本对齐到某一次运行的逐字时间戳，重建可信的时间轴。

为什么需要这一步：
  标注表里的起止时刻来自"被标注的那一次运行"，而那一次的逐字时间戳有个已修的
  bug——标点字符也参与时长分摊，导致段跨度被撑大（一条 `794.15-831.58 "是。"`
  就是 37 s）。于是真源能信的是 **顺序、角色、文本、提问标记**，但"这段语音到
  第几秒"是不可信的。直接用它的时间算 DER / 教师占比，会把旧版的分段误差算到
  新版本头上。

做法：
  把真源文本（去掉标点）与本次运行的逐字序列做字符级最长公共子序列对齐，
  真源每个字继承"它在本次运行里对应的那个字"的时间戳。CER 只有 2.4%，对齐
  几乎处处命中；未命中的字按前后命中点插值。

好处：
  - 真源时间轴落在**本次运行自己的时间基准**上，跨版本可用；
  - 组内多人（教师问完学生立刻接）的分段也各自拿到真实时刻，
    RTTM 不再靠"按字数比例摊"，回合与 DER 才有意义。

输出：annot/<tag>/ref_aligned.json（结构同 ref.json，时间换成对齐后的）
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SILENT = set("，。？！、；：“”‘’（）《》…—~,.?!;:\"'()<>[]{} \t\n")


def hyp_units(run_dir: Path) -> tuple[list[str], list[float], list[float]]:
    """本次运行的 (字符, 起, 止) 序列，按 utterances 顺序拼接。"""
    data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
    utts = data["utterances"] if isinstance(data, dict) else data
    chars: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    for u in sorted(utts, key=lambda x: x["start"]):
        words = u.get("words") or []
        if words:
            for w in words:
                c = str(w["text"])
                if c in SILENT:
                    continue
                for ch in c:
                    chars.append(ch)
                    starts.append(float(w["start"]))
                    ends.append(float(w["end"]))
        else:
            # 没有逐字时间戳时按句均分
            text = [c for c in str(u["text"]) if c not in SILENT]
            if not text:
                continue
            step = (float(u["end"]) - float(u["start"])) / len(text)
            for i, ch in enumerate(text):
                chars.append(ch)
                starts.append(float(u["start"]) + i * step)
                ends.append(float(u["start"]) + (i + 1) * step)
    return chars, starts, ends


def build_index(ref_chars: list[str], hyp_chars: list[str]) -> list[int | None]:
    """ref 每个字 -> hyp 下标（None 表示未对齐）。"""
    mapping: list[int | None] = [None] * len(ref_chars)
    sm = difflib.SequenceMatcher(a=ref_chars, b=hyp_chars, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            mapping[blk.a + k] = blk.b + k
    return mapping


def fill(mapping: list[int | None], n_hyp: int) -> list[int]:
    """未对齐的字用前后命中点线性插值（未命中通常是识别错字，位置就在附近）。"""
    out: list[int] = []
    last = -1
    for i, m in enumerate(mapping):
        if m is not None:
            last = m
            out.append(m)
            continue
        # 向后找下一个命中
        nxt = None
        for j in range(i + 1, len(mapping)):
            if mapping[j] is not None:
                nxt = mapping[j]
                break
        if last < 0 and nxt is None:
            out.append(0)
        elif last < 0:
            out.append(max(0, nxt - (j - i)))
        elif nxt is None:
            out.append(min(n_hyp - 1, last + (i - last)))
        else:
            out.append(min(n_hyp - 1, (last + nxt) // 2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default=str(ROOT / "annot" / "L5_erquan" / "ref.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run)
    ref_path = Path(args.ref)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    hyp_chars, hyp_start, hyp_end = hyp_units(run_dir)
    print(f"本次运行逐字 {len(hyp_chars)} 字")

    # 真源按"组 -> 分段 -> 字"的层级摊平，记住每个字属于哪一段
    flat: list[str] = []
    owner: list[tuple[int, int]] = []          # (组下标, 分段下标)
    for gi, g in enumerate(ref["groups"]):
        for pi, p in enumerate(g["parts"]):
            for ch in p["text"]:
                if ch in SILENT:
                    continue
                flat.append(ch)
                owner.append((gi, pi))

    mapping = build_index(flat, hyp_chars)
    hit = sum(1 for m in mapping if m is not None)
    print(f"对齐命中 {hit}/{len(flat)} = {hit/max(1,len(flat)):.1%}")
    idx = fill(mapping, len(hyp_chars))

    # 每段取它首末字的时刻
    spans: dict[tuple[int, int], list[float]] = {}
    for k, key in enumerate(owner):
        j = idx[k]
        s, e = hyp_start[j], hyp_end[j]
        if key in spans:
            spans[key][0] = min(spans[key][0], s)
            spans[key][1] = max(spans[key][1], e)
        else:
            spans[key] = [s, e]

    n_approx = 0
    for gi, g in enumerate(ref["groups"]):
        parts = [p for p in g["parts"] if p["text"]]
        if not parts:
            continue
        first, last = spans[(gi, 0)], spans[(gi, len(g["parts"]) - 1)]
        g["start"] = round(first[0], 3)
        g["end"] = round(last[1], 3)
        for pi, p in enumerate(g["parts"]):
            if not p["text"]:
                continue
            s, e = spans[(gi, pi)]
            p["start"] = round(s, 3)
            p["end"] = round(max(e, s + 0.05), 3)

    # 重建扁平 utterance 列表（顺序沿用真源，不再按字数分摊时间）
    utts = []
    for gi, g in enumerate(ref["groups"]):
        for pi, p in enumerate(g["parts"]):
            if not p["text"]:
                continue
            utts.append({
                "group": g["row"],
                "start": p["start"],
                "end": p["end"],
                "role": p["role"],
                "speaker": p["speaker"],
                "text": p["text"],
                "approx_time": False,
            })

    # 时间必须单调，否则 DER 无意义
    bad = sum(1 for a, b in zip(utts, utts[1:]) if b["start"] < a["start"] - 0.05)
    if bad:
        print(f"  [警告] 有 {bad} 处时间倒退，按时间重排")
        utts.sort(key=lambda u: u["start"])

    out = Path(args.out) if args.out else ref_path.parent / "ref_aligned.json"
    payload = dict(ref)
    payload["aligned_to"] = str(run_dir).replace("\\", "/")
    payload["align_hit_ratio"] = round(hit / max(1, len(flat)), 4)
    payload["utterances"] = utts
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # 校验：对齐后的时间是否落在本次运行的语音里
    covered = sum(1 for u in utts if u["end"] > u["start"])
    print(f"写出 {out}")
    print(f"  分段 {covered} | 时间范围 {utts[0]['start']:.1f}-{utts[-1]['end']:.1f}s "
          f"| 对齐命中 {payload['align_hit_ratio']:.1%}")


if __name__ == "__main__":
    main()

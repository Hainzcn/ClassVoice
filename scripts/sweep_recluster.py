"""句级重聚的阈值扫描（离线，不重跑 ASR）。

思路：重聚只改**句子的说话人标签**，不动文本、不动时间。因此把某次运行的
`transcript.json` 拷出来，按不同阈值重打标签，再用 `eval_vs_ref.py` 同一把尺子
量「分段级角色正确率 / CONF / 话轮」，就能在几分钟内比较十几组参数，
而不必每次重跑 90 s 的整条流水线。

    python scripts/sweep_recluster.py --run outputs/L5_recl_on \
        --audio work/L5_erquan_16000/L5_erquan_16000_16000.wav \
        --ref annot/L5_erquan/ref_aligned.json

产物：reports/recluster_sweep.md / .json（数值由脚本生成，不手抄）。
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.metrics.teaching import Utterance
from src.speaker.embed import get_embedder
from src.speaker.recluster import relabel_by_centroid  # noqa: E402


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sr)


def to_utts(rows: list[dict]) -> list[Utterance]:
    return [
        Utterance(
            index=int(r.get("index", i)),
            start=float(r["start"]),
            end=float(r["end"]),
            text=r.get("text", ""),
            speaker=r.get("speaker", "unknown"),
            confidence=float(r.get("confidence", 1.0)),
            is_question=bool(r.get("is_question", False)),
            self_question=bool(r.get("self_question", False)),
            speaker_conf=float(r.get("speaker_conf", 1.0)),
            words=list(r.get("words", []) or []),
        )
        for i, r in enumerate(rows)
    ]


def evaluate(run_dir: Path, ref: Path, utts: list[Utterance]) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="recl_", dir=str(ROOT / "work")))
    try:
        for name in ("transcript.json", "metrics.json", "diarization.rttm"):
            src = run_dir / name
            if src.exists():
                shutil.copy2(src, tmp / name)
        data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
        rows = data["utterances"] if isinstance(data, dict) else data
        for row, utt in zip(rows, utts):
            row["speaker"] = utt.speaker
        data["utterances"] = rows
        (tmp / "transcript.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
        out = tmp / "eval.json"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "eval_vs_ref.py"),
             "--run", str(tmp), "--ref", str(ref), "--out", str(out)],
            check=True, capture_output=True,
        )
        return json.loads(out.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/L5_recl_on")
    ap.add_argument("--audio", default="work/L5_erquan_16000/L5_erquan_16000_16000.wav")
    ap.add_argument("--ref", default="annot/L5_erquan/ref_aligned.json")
    ap.add_argument("--out", default="reports/recluster_sweep.md")
    args = ap.parse_args()

    run_dir = ROOT / args.run
    audio, sr = load_audio(ROOT / args.audio)
    rows = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    base = to_utts(rows)
    cfg = load_config(overrides=["speaker.backend=campplus"])
    embedder = get_embedder(cfg, sr)

    grid = {
        "margin": [0.05, 0.08, 0.12],
        "switch_margin": [0.05, 0.08, 0.10, 0.14],
    }
    results = []
    for margin, switch in itertools.product(grid["margin"], grid["switch_margin"]):
        utts = to_utts(rows)     # 每组从原始标签重来
        res = relabel_by_centroid(
            audio, sr, utts, embedder,
            margin=margin, sim_floor=0.45, switch_margin=switch,
            min_seg_s=1.5, centroid_min_seg_s=3.0, min_cluster_s=10.0,
        )
        ev = evaluate(run_dir, ROOT / args.ref, utts)
        results.append({
            "margin": margin,
            "switch_margin": switch,
            "changed": res.n_changed,
            "role_part_acc": ev.get("role_part_acc"),
            "conf": (ev.get("der") or {}).get("conf"),
            "der": (ev.get("der") or {}).get("der"),
            "switches": (ev.get("turns") or {}).get("hyp"),
            "cross_role": (ev.get("segmentation") or {}).get("cross_role"),
            "cer": ev.get("cer_all"),
        })
        print(f"margin={margin:.2f} switch={switch:.2f} -> acc {ev.get('role_part_acc'):.3f} "
              f"conf {(ev.get('der') or {}).get('conf'):.3f} changed {res.n_changed}")

    best = max(results, key=lambda r: (r["role_part_acc"] or 0, -(r["conf"] or 1)))
    payload = {"run": args.run, "best": best, "grid": results}
    (ROOT / args.out.replace(".md", ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = ["# 句级重聚阈值扫描", "",
             f"运行：`{args.run}`　真源：`{args.ref}`　（数值由 `scripts/sweep_recluster.py` 生成）", "",
             "| margin | switch_margin | 改动句数 | 分段级角色正确率 | CONF | 话轮 | 跨角色句 | CER |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['margin']:.2f} | {r['switch_margin']:.2f} | {r['changed']} | "
            f"{r['role_part_acc']:.1%} | {r['conf']:.2%} | {r['switches']} | "
            f"{r['cross_role']} | {r['cer']:.2%} |"
        )
    lines += ["", f"**最优**：margin={best['margin']:.2f}、switch_margin={best['switch_margin']:.2f}"
                  f" -> 分段级角色正确率 {best['role_part_acc']:.1%}，CONF {best['conf']:.2%}。"]
    (ROOT / args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

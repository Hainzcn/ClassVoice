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


def evaluate(run_dir: Path, ref: Path, utts: list[Utterance], *,
             rebuild: bool = False) -> dict:
    """用同一把尺子评一次"假设的"标签。

    `rebuild=False`：只改说话人标签，句数与时间不动（重聚场景，句与行一一对应）。
    `rebuild=True`：按 utts 重建转写行（切句场景，句数会变）。
    """
    tmp = Path(tempfile.mkdtemp(prefix="recl_", dir=str(ROOT / "work")))
    try:
        for name in ("transcript.json", "metrics.json", "diarization.rttm"):
            src = run_dir / name
            if src.exists():
                shutil.copy2(src, tmp / name)
        data = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))
        if rebuild:
            ordered = sorted(utts, key=lambda u: u.start)
            data["utterances"] = [{
                "index": i,
                "start": round(float(u.start), 3),
                "end": round(float(u.end), 3),
                "duration": round(float(u.end) - float(u.start), 3),
                "speaker": u.speaker,
                "text": u.text,
                "n_chars": len(u.text or ""),
                "confidence": float(getattr(u, "confidence", 1.0)),
                "speaker_conf": float(getattr(u, "speaker_conf", 1.0)),
                "is_question": bool(getattr(u, "is_question", False)),
                "self_question": bool(getattr(u, "self_question", False)),
                "words": list(getattr(u, "words", []) or []),
            } for i, u in enumerate(ordered)]
        else:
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
    ap.add_argument("--mode", choices=["core", "guard"], default="core",
                    help="core=扫 margin/switch_margin；guard=扫邻域保护的两条阈值")
    args = ap.parse_args()

    run_dir = ROOT / args.run
    audio, sr = load_audio(ROOT / args.audio)
    rows = json.loads((run_dir / "transcript.json").read_text(encoding="utf-8"))["utterances"]
    base = to_utts(rows)
    cfg = load_config(overrides=["speaker.backend=campplus"])
    embedder = get_embedder(cfg, sr)

    if args.mode == "core":
        combos = [
            {"margin": m, "switch_margin": sw}
            for m, sw in itertools.product([0.05, 0.08, 0.12], [0.05, 0.08, 0.10, 0.14])
        ]
    else:
        combos = [
            {"margin": 0.05, "switch_margin": 0.08,
             "guard_isolated": True, "isolated_switch_margin": g, "isolated_sim_cur": c}
            for g, c in itertools.product([0.12, 0.18, 0.25], [0.50, 0.62, 0.72])
        ] + [{"margin": 0.05, "switch_margin": 0.08, "guard_isolated": False}]

    results = []
    for combo in combos:
        margin, switch = combo["margin"], combo["switch_margin"]
        utts = to_utts(rows)     # 每组从原始标签重来
        res = relabel_by_centroid(
            audio, sr, utts, embedder,
            margin=margin, sim_floor=0.45, switch_margin=switch,
            min_seg_s=1.5, centroid_min_seg_s=3.0, min_cluster_s=10.0,
            **{k: v for k, v in combo.items() if k not in ("margin", "switch_margin")},
        )
        ev = evaluate(run_dir, ROOT / args.ref, utts)
        results.append({
            "margin": margin,
            "switch_margin": switch,
            "guard": combo.get("guard_isolated", False),
            "iso_margin": combo.get("isolated_switch_margin"),
            "iso_sim_cur": combo.get("isolated_sim_cur"),
            "changed": res.n_changed,
            "guarded": res.n_guarded,
            "role_part_acc": ev.get("role_part_acc"),
            "conf": (ev.get("der") or {}).get("conf"),
            "der": (ev.get("der") or {}).get("der"),
            "switches": (ev.get("turns") or {}).get("hyp"),
            "cross_role": (ev.get("segmentation") or {}).get("cross_role"),
            "cer": ev.get("cer_all"),
        })
        print(f"margin={margin:.2f} switch={switch:.2f} guard={combo.get('guard_isolated', False)} "
              f"iso={combo.get('isolated_switch_margin')}/{combo.get('isolated_sim_cur')} -> "
              f"acc {ev.get('role_part_acc'):.3f} conf {(ev.get('der') or {}).get('conf'):.3f} "
              f"turns {(ev.get('turns') or {}).get('hyp')} changed {res.n_changed} guarded {res.n_guarded}")

    best = max(results, key=lambda r: (r["role_part_acc"] or 0, -(r["conf"] or 1)))
    payload = {"run": args.run, "best": best, "grid": results}
    (ROOT / args.out.replace(".md", ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = ["# 句级重聚阈值扫描", "",
             f"运行：`{args.run}`　真源：`{args.ref}`　（数值由 `scripts/sweep_recluster.py` 生成）", "",
             "| margin | switch | 邻域保护 | 改动 | 拦住 | 角色正确率 | CONF | 话轮 | CER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        guard = "关" if not r.get("guard") else f"{r['iso_margin']:.2f}/{r['iso_sim_cur']:.2f}"
        lines.append(
            f"| {r['margin']:.2f} | {r['switch_margin']:.2f} | {guard} | {r['changed']} | "
            f"{r.get('guarded', 0)} | {r['role_part_acc']:.1%} | {r['conf']:.2%} | "
            f"{r['switches']} | {r['cer']:.2%} |"
        )
    lines += ["", f"**最优**：margin={best['margin']:.2f}、switch_margin={best['switch_margin']:.2f}"
                  f" -> 分段级角色正确率 {best['role_part_acc']:.1%}，CONF {best['conf']:.2%}。"]
    (ROOT / args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

"""批量实验入口（E1–E6）。

用法
----
    # 在自采/合成数据上跑全部分块策略对比
    python scripts/run_experiments.py --exp E1 --data data/real

    # 只跑一组变体，允许 mock（仅用于验证实验脚本本身）
    python scripts/run_experiments.py --exp E3 --data data/synthetic --allow-mock

目录约定
--------
    exp/<E>/<变体>/<音频名>/metrics.json    单次运行产物（完整）
    exp/<E>/<变体>/runs.json               该变体的逐音频指标
    exp/<E>/summary.json                   该实验的聚合结果
    exp/<E>/table.md                       可直接粘入报告的表格

数据约定
--------
    <data>/x.wav        待处理音频
    <data>/x.rttm       参考说话人时间轴（计算 DER）
    <data>/x.script.json  参考台词（计算 cpCER）
    <data>/x.vad.json   {regions:[{start,end}]} 参考语音区间（计算边界 F1）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.evaluate.summary import aggregate, evaluate_result  # noqa: E402
from src.pipeline import load_script, run_pipeline  # noqa: E402
from src.segment.vad import SpeechRegion  # noqa: E402
from src.speaker.rttm import read_rttm  # noqa: E402
from src.utils import get_logger, read_json, write_json  # noqa: E402

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".mp4", ".aac"}

EXPERIMENTS: dict[str, dict] = {
    "E1": {
        "title": "分块策略对比（改进点 A）",
        "metrics": ["cpcer", "cer", "boundary_f1", "boundary_inside_ratio", "mean_chunk_s"],
        "variants": [
            ("fixed30", ["chunking.strategy=fixed", "chunking.fixed_window_s=30", "chunking.fixed_hop_s=30"]),
            ("fixed60", ["chunking.strategy=fixed", "chunking.fixed_window_s=60", "chunking.fixed_hop_s=60"]),
            ("adaptive", ["chunking.strategy=adaptive"]),
        ],
    },
    "E2": {
        "title": "聚类方式对比（改进点 B）",
        "metrics": ["der", "miss", "fa", "conf", "n_speakers_hyp"],
        "variants": [
            ("global", ["speaker.clustering.hierarchical=false"]),
            ("hierarchical", ["speaker.clustering.hierarchical=true"]),
        ],
    },
    "E3": {
        "title": "增强门控对比（改进点 C）",
        "metrics": ["cpcer", "cer", "mean_snr_db", "enhance_ratio", "rollback_ratio"],
        "variants": [
            ("none", ["enhance.mode=none"]),
            ("full", ["enhance.mode=full"]),
            ("gated", ["enhance.mode=gated", "enhance.snr_threshold_db=12"]),
        ],
    },
    "E4": {
        "title": "噪声鲁棒性（不同 SNR 下 gated 与 none 对比）",
        "metrics": ["cpcer", "der", "mean_snr_db"],
        "variants": [
            ("none", ["enhance.mode=none"]),
            ("gated", ["enhance.mode=gated"]),
        ],
        "group_by_snr": True,
    },
    "E5": {
        "title": "识别模型对比",
        "metrics": ["cpcer", "cer", "rtf", "gpu_peak_mb"],
        "variants": [
            ("paraformer", ["asr.backend=paraformer"]),
            ("whisper_small", ["asr.backend=whisper", "asr.whisper_model=small"]),
        ],
    },
    "E6": {
        "title": "端到端效率",
        "metrics": ["rtf", "gpu_peak_mb", "n_chunks", "mean_chunk_s"],
        "variants": [
            ("best", ["chunking.strategy=adaptive", "speaker.clustering.hierarchical=true",
                      "enhance.mode=gated"]),
        ],
    },
}


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def discover(data_dir: Path, snr_filter: str | None = None) -> list[dict]:
    """扫描数据目录，配对音频与参考文件。"""
    items = []
    for path in sorted(data_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        if snr_filter and snr_filter not in path.stem:
            continue
        items.append({
            "audio": path,
            "rttm": path.with_suffix(".rttm"),
            "script": path.with_suffix(".script.json"),
            "vad": path.with_suffix(".vad.json"),
        })
    return items


def load_refs(item: dict) -> dict:
    refs: dict = {"ref_turns": None, "script": None, "ref_vad": None}
    if item["rttm"].exists():
        refs["ref_turns"] = read_rttm(item["rttm"])
    if item["script"].exists():
        refs["script"] = load_script(item["script"])
    if item["vad"].exists():
        payload = read_json(item["vad"])
        refs["ref_vad"] = [
            SpeechRegion(float(r["start"]), float(r["end"]))
            for r in payload.get("regions", [])
        ]
    return refs


def snr_of(name: str) -> float | None:
    """从文件名解析 SNR，如 classroom_snr10.wav -> 10.0。"""
    import re

    match = re.search(r"snr(-?\d+(?:\.\d+)?)", name.lower())
    return float(match.group(1)) if match else None


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #
def run_variant(
    exp_id: str,
    variant: str,
    overrides: list[str],
    items: list[dict],
    base_cfg: str | None,
    out_root: Path,
    allow_mock: bool,
    log,
) -> list[dict]:
    rows: list[dict] = []
    for item in items:
        cfg = load_config(base_cfg, overrides)
        audio = item["audio"]
        refs = load_refs(item)
        out_dir = out_root / variant / audio.stem
        result = run_pipeline(
            audio, cfg, out_dir=out_dir,
            script=refs["script"], logger=log, save_intermediate=False,
        )
        if result.meta.get("simulated") and not allow_mock:
            raise SystemExit(
                f"{audio.name} 使用了 mock 识别后端。真实实验请先安装模型后端；"
                "若只想验证实验脚本，请加 --allow-mock。"
            )
        row = evaluate_result(
            result,
            ref_turns=refs["ref_turns"],
            script=refs["script"],
            ref_vad=refs["ref_vad"],
        )
        row["variant"] = variant
        row["snr_nominal"] = snr_of(audio.stem)
        rows.append(row)
        log.info("[%s/%s] %s -> cpCER=%s DER=%s boundaryF1=%s RTF=%.3f",
                 exp_id, variant, audio.name, row.get("cpcer"), row.get("der"),
                 row.get("boundary_f1"), row.get("rtf", 0.0))
    write_json(out_root / variant / "runs.json", rows)
    return rows


def format_table(exp: dict, summary: dict) -> str:
    """生成 Markdown 表格（不同变体 x 指标）。"""
    metrics = exp["metrics"]
    header = "| 变体 | " + " | ".join(metrics) + " |"
    sep = "| --- | " + " | ".join("---" for _ in metrics) + " |"
    lines = [header, sep]
    for variant, values in summary.items():
        cells = []
        for metric in metrics:
            entry = values.get(metric)
            if isinstance(entry, dict) and entry.get("mean") is not None:
                cells.append(f"{entry['mean']:.2f} ± {entry['std']:.2f}")
            else:
                cells.append("—")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="批量跑 E1–E6 实验")
    parser.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS), help="实验编号")
    parser.add_argument("--data", default="data/real", help="数据目录")
    parser.add_argument("--config", default=None, help="基线配置（缺省 base.yaml）")
    parser.add_argument("--out", default=None, help="实验输出根目录（缺省 exp/<E>）")
    parser.add_argument("--set", action="append", default=[], help="附加的全局覆盖项")
    parser.add_argument("--allow-mock", action="store_true", help="允许 mock 后端（仅验证脚本）")
    args = parser.parse_args()

    exp = EXPERIMENTS[args.exp]
    data_dir = Path(args.data)
    if not data_dir.exists():
        print(f"数据目录不存在: {data_dir}", file=sys.stderr)
        return 2

    out_root = Path(args.out or Path("exp") / args.exp)
    out_root.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"csr.exp.{args.exp}", out_root / "run.log")
    log.info("实验 %s: %s", args.exp, exp["title"])

    items = discover(data_dir)
    if not items:
        print(f"{data_dir} 下没有可用音频", file=sys.stderr)
        return 2
    log.info("数据: %d 个音频", len(items))

    if exp.get("group_by_snr"):
        nominal = sorted({snr_of(i["audio"].stem) for i in items if snr_of(i["audio"].stem) is not None})
        if not nominal:
            print("E4 需要文件名中带 snr 标记（如 x_snr10.wav）", file=sys.stderr)
            return 2

    summary: dict[str, dict] = {}
    all_rows: dict[str, list[dict]] = {}
    for variant, overrides in exp["variants"]:
        rows = run_variant(
            args.exp, variant, list(overrides) + list(args.set), items,
            args.config, out_root, args.allow_mock, log,
        )
        all_rows[variant] = rows
        summary[variant] = aggregate(rows)

    payload = {
        "experiment": args.exp,
        "title": exp["title"],
        "data_dir": str(data_dir),
        "n_audio": len(items),
        "metrics": exp["metrics"],
        "summary": summary,
        "rows": all_rows,
    }
    write_json(out_root / "summary.json", payload)
    table = format_table(exp, summary)
    (out_root / "table.md").write_text(
        f"# {args.exp} {exp['title']}\n\n数据：{data_dir}（{len(items)} 段）\n\n{table}\n",
        encoding="utf-8",
    )
    print("\n" + table + f"\n\n已写入 {out_root / 'summary.json'}")

    if any(r.get("simulated") for rows in all_rows.values() for r in rows):
        print("\n注意：本次包含 mock 后端运行，数值不得写入报告。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E7–E11 扩展实验入口（NEXT.md 第六项）。

用法
----
    # 时间对齐（L5 全课）
    python scripts/run_extended_experiments.py --exp E7 --lesson L5

    # 重叠语音（L5 全课）
    python scripts/run_extended_experiments.py --exp E8 --lesson L5

    # 后端替换（L5 前 10 分钟，省时间）
    python scripts/run_extended_experiments.py --exp E9 --lesson L5 --slice 0:600

    # 部署优化（同上）
    python scripts/run_extended_experiments.py --exp E10 --lesson L5 --slice 0:600

    # 跨课泛化：L6 用 L5 冻结的参数（只跑一次）
    python scripts/run_extended_experiments.py --exp E11 --lesson L6

产物
----
    exp_ext/<E>/<variant>.json     单次运行的完整指标行
    exp_ext/<E>/rows.json          该实验全部行
    exp_ext/<E>/table.md           可直接贴报告的表格
    reports/*.md                   由 scripts/make_extended_reports.py 汇总

硬约束
------
    * 检测到 mock 直接退出（--allow-mock 仅用于验证脚本本身）；
    * 后端不可用（缺依赖/权重）不算失败，记 status=unavailable + 原因；
    * 任何数字都来自本次运行，脚本不写死任何指标。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.evaluate.refset import evaluate_against_ref, load_ref  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.utils import ensure_dir, get_logger, write_json  # noqa: E402

LESSONS = {
    "L5": {"audio": "data/lecture/L5_erquan.mp3", "ref": "annot/L5_erquan/ref.json"},
    "L6": {"audio": "data/lecture/L6_congcong.mp3", "ref": "annot/L6_congcong/ref.json"},
}

REAL_BASE = [
    "vad.backend=fsmn",
    "speaker.backend=campplus",
    "asr.backend=paraformer",
    "asr.allow_mock=false",
    "asr.punc_model=iic/punc_ct-transformer_cn-en-common-vocab471067-large",
]

EXPERIMENTS: dict[str, dict] = {
    "E7": {
        "title": "时间对齐：Paraformer 原始时间戳 vs 强制对齐",
        "config": None,
        "variants": [
            {"name": "baseline", "series": "baseline",
             "overrides": REAL_BASE + ["alignment.enabled=false"],
             "note": "Paraformer 原始逐字时间戳"},
            {"name": "aligned", "series": "improved",
             "config": "configs/E7_alignment.yaml",
             "overrides": REAL_BASE,
             "note": "Paraformer + acoustic 强制对齐（回退开启）"},
        ],
    },
    "E8": {
        "title": "重叠语音：关 / 开 / 开 + 词级时间分配",
        "config": None,
        "variants": [
            {"name": "off", "series": "baseline",
             "overrides": REAL_BASE + ["overlap.name=disabled", "alignment.enabled=false"],
             "note": "不检测 overlap"},
            {"name": "heuristic", "series": "improved",
             "overrides": REAL_BASE + ["overlap.name=heuristic", "alignment.enabled=false"],
             "note": "重叠检测（启发式）"},
            {"name": "heuristic_word", "series": "improved+",
             "config": "configs/E8_overlap.yaml",
             "overrides": REAL_BASE,
             "note": "重叠检测 + 词级时间分配（区间可挂多个 speaker）"},
        ],
    },
    "E9": {
        "title": "模型后端替换",
        "config": "configs/E9_backends.yaml",
        "variants": [
            {"name": "vad_fsmn", "series": "baseline",
             "overrides": REAL_BASE + ["alignment.enabled=true"], "note": "FSMN-VAD（基线）"},
            {"name": "vad_silero", "series": "alt",
             "overrides": REAL_BASE + ["vad.backend=silero", "alignment.enabled=true"],
             "note": "Silero VAD（ONNX/torch.hub）"},
            {"name": "spk_mfcc", "series": "alt",
             "overrides": REAL_BASE + ["speaker.backend=mfcc", "alignment.enabled=true"],
             "note": "MFCC 超矢量声纹"},
            {"name": "asr_whisper", "series": "alt",
             "overrides": REAL_BASE + ["asr.backend=whisper", "asr.whisper_model=small",
                                       "alignment.enabled=true"],
             "note": "faster-whisper small"},
            {"name": "punc_rule", "series": "alt",
             "overrides": REAL_BASE + ["punctuation.name=rule", "asr.punc_model=",
                                       "alignment.enabled=true"],
             "note": "规则化标点（无 CT-Punc）"},
        ],
    },
    "E10": {
        "title": "部署优化：batch / 精度 / 设备 / 缓存",
        "config": "configs/E10_runtime.yaml",
        "variants": [
            {"name": "b1_nocache", "series": "baseline",
             "overrides": REAL_BASE + ["alignment.enabled=true",
                                       "runtime.asr_batch.enabled=false",
                                       "runtime.cache.enabled=false"],
             "note": "逐块推理、无缓存"},
            {"name": "b4", "series": "batch",
             "overrides": REAL_BASE + ["alignment.enabled=true",
                                       "runtime.asr_batch.enabled=true",
                                       "runtime.asr_batch.size=4",
                                       "runtime.cache.enabled=false"],
             "note": "batch=4（FunASR 列表输入）"},
            {"name": "b8", "series": "batch",
             "overrides": REAL_BASE + ["alignment.enabled=true",
                                       "runtime.asr_batch.enabled=true",
                                       "runtime.asr_batch.size=8",
                                       "runtime.cache.enabled=false"],
             "note": "batch=8"},
            {"name": "b4_fp16", "series": "precision",
             "overrides": REAL_BASE + ["alignment.enabled=true", "asr.precision=fp16",
                                       "runtime.asr_batch.enabled=true",
                                       "runtime.asr_batch.size=4",
                                       "runtime.cache.enabled=false"],
             "note": "batch=4 + fp16（预期 unavailable：FunASR Paraformer 不支持半精度）"},
            {"name": "b4_int8", "series": "precision",
             "overrides": REAL_BASE + ["alignment.enabled=true", "asr.precision=int8",
                                       "runtime.cache.enabled=false"],
             "note": "int8（Paraformer 无量化权重，预期 unavailable）"},
            {"name": "b1_cached", "series": "cache",
             "overrides": REAL_BASE + ["alignment.enabled=true",
                                       "runtime.cache.enabled=true",
                                       "runtime.cache.dir=work/cache_ext"],
             "note": "b1 + 磁盘缓存（第二次运行）", "warm_cache": True},
        ],
    },
    "E11": {
        "title": "跨课泛化：L5 调参冻结 -> 另一节课验证",
        "config": "configs/E11_cross_lesson.yaml",
        "variants": [
            {"name": "frozen", "series": "heldout",
             "overrides": REAL_BASE, "note": "冻结参数直接应用，不按本课回调"},
        ],
    },
}


# --------------------------------------------------------------------------- #
# 表格
# --------------------------------------------------------------------------- #
TABLE_METRICS = [
    ("cer", "CER %", 100.0),
    ("cpcer", "cpCER %", 100.0),
    ("role_part_acc", "分段级角色正确率 %", 100.0),
    ("conf_including_overlap", "CONF %", 1.0),
    ("der_including_overlap", "DER %", 1.0),
    ("miss_including_overlap", "MISS %", 1.0),
    ("fa_including_overlap", "FA %", 1.0),
    ("turn_switches", "话轮切换", 1.0),
    ("cross_role_ratio", "跨角色句比例 %", 100.0),
    ("overlap_ratio", "overlap_ratio %", 100.0),
    ("overlap_det_f1", "overlap F1", 1.0),
    ("rtf", "RTF", 1.0),
    ("gpu_peak_mb", "峰值显存 MB", 1.0),
    ("n_failed", "失败样例", 1.0),
]


def format_table(rows: list[dict]) -> str:
    header = "| 变体 | 说明 | " + " | ".join(label for _, label, _ in TABLE_METRICS) + " |"
    sep = "| --- | --- | " + " | ".join("---" for _ in TABLE_METRICS) + " |"
    lines = [header, sep]
    for row in rows:
        if row.get("status") == "unavailable":
            lines.append(f"| {row['variant']} | {row.get('note', '')} | " +
                         " | ".join(["unavailable"] * len(TABLE_METRICS)) + " |")
            continue
        cells = []
        for key, _label, scale in TABLE_METRICS:
            value = row.get(key)
            if value is None:
                cells.append("null")
            elif isinstance(value, (int, float)):
                cells.append(f"{value * scale:.2f}")
            else:
                cells.append(str(value))
        lines.append(f"| {row['variant']} | {row.get('note', '')} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #
def parse_slice(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    lo, hi = text.split(":", 1)
    return float(lo), float(hi)


def slice_audio(path: Path, lo: float, hi: float) -> Path:
    """按区间切出真实音频（不是只裁评测范围），结果缓存在 work/slices。

    必须真的切音频：否则"10 分钟实验"仍会解码并推理整节课，
    E9/E10 的耗时读数会全部失真。
    """
    import subprocess

    out_dir = ROOT / "work" / "slices"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}_{int(lo)}_{int(hi)}.wav"
    if out.exists() and out.stat().st_size > 1000:
        return out
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(lo), "-t", str(hi - lo), "-i", str(path),
        "-ac", "1", "-ar", "16000", str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def shift_ref(ref: dict, offset: float) -> dict:
    """把真源时间平移到切片起点，使其与切出的音频同一坐标系。"""
    utts = [{**u, "start": float(u["start"]) - offset, "end": float(u["end"]) - offset}
            for u in ref["utterances"]]
    groups = [{**g, "start": float(g["start"]) - offset, "end": float(g["end"]) - offset}
              for g in ref.get("groups", [])]
    return {**ref, "utterances": utts, "groups": groups}


def run_variant(exp_id: str, variant: dict, lesson: str, cfg_path: str | None,
                slice_range: tuple[float, float] | None, out_root: Path,
                ref_cache: dict, allow_mock: bool, log,
                extra_overrides: list[str] | None = None) -> dict:
    audio = ROOT / LESSONS[lesson]["audio"]
    ref = ref_cache.setdefault(lesson, load_ref(ROOT / LESSONS[lesson]["ref"]))
    overrides = list(variant.get("overrides", [])) + list(extra_overrides or [])

    eval_ref = ref
    eval_scope = None
    if slice_range:
        lo, hi = slice_range
        audio = slice_audio(audio, lo, hi)
        eval_ref = shift_ref(ref, lo)
        eval_scope = (0.0, hi - lo)

    cfg = load_config(cfg_path, overrides)
    out_dir = out_root / exp_id / "runs" / variant["name"]
    started = time.perf_counter()
    result = run_pipeline(audio, cfg, out_dir=out_dir, logger=log, save_intermediate=False)
    wall = time.perf_counter() - started
    cold_wall = None

    if variant.get("warm_cache"):
        # 缓存收益只能靠"第二次运行"衡量：第一次写缓存（冷启动，与 b1 等速），
        # 第二次应全部命中。这里两次都跑，指标取暖启动那次，冷/暖耗时都记下来。
        cold_wall = wall
        warm_dir = out_root / exp_id / "runs" / f"{variant['name']}_warm"
        started = time.perf_counter()
        result = run_pipeline(audio, cfg, out_dir=warm_dir, logger=log,
                              save_intermediate=False)
        wall = time.perf_counter() - started
        out_dir = warm_dir
        cache = (result.meta.get("runtime") or {}).get("cache") or {}
        log.info("[%s/%s] 冷启动 %.1f s → 暖启动 %.1f s, 缓存命中率 %s",
                 exp_id, variant["name"], cold_wall, wall, cache.get("hit_rate"))

    if result.meta.get("simulated") and not allow_mock:
        raise SystemExit(
            f"[{exp_id}/{variant['name']}] 检测到 mock 后端，拒绝写入实验结果"
        )

    row = evaluate_against_ref(result, eval_ref, scope=eval_scope)
    row.update({
        "variant": variant["name"],
        "series": variant.get("series", ""),
        "note": variant.get("note", ""),
        "lesson": lesson,
        "slice": list(slice_range) if slice_range else None,
        "wall_s": round(wall, 2),
        "wall_cold_s": round(cold_wall, 2) if cold_wall is not None else None,
        "cache_hit_rate": (
            ((result.meta.get("runtime") or {}).get("cache") or {}).get("hit_rate")
        ),
        "status": "ok",
        "config_used": str(out_dir / "config_used.json"),
        "n_chunks": len(result.chunks),
    })
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="E7–E11 扩展实验")
    parser.add_argument("--exp", required=True,
                        choices=sorted(EXPERIMENTS) + ["ALL"])
    parser.add_argument("--lesson", default="L5", choices=sorted(LESSONS))
    parser.add_argument("--slice", default=None, help="只跑区间，如 0:600")
    parser.add_argument("--out", default="exp_ext")
    parser.add_argument("--set", action="append", default=[], help="附加覆盖项")
    parser.add_argument("--only", default="",
                        help="只跑指定变体（逗号分隔），其余沿用已有 rows.json")
    parser.add_argument("--allow-mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    exp_ids = sorted(EXPERIMENTS) if args.exp == "ALL" else [args.exp]
    slice_range = parse_slice(args.slice)
    out_root = Path(args.out)
    ensure_dir(out_root)
    log = get_logger("csr.ext", out_root / "ext.log")

    ref_cache: dict = {}
    for exp_id in exp_ids:
        exp = EXPERIMENTS[exp_id]
        log.info("=" * 70)
        log.info("%s %s（lesson=%s, slice=%s）", exp_id, exp["title"], args.lesson, args.slice)
        only = {n.strip() for n in (args.only or "").split(",") if n.strip()}
        previous: dict[str, dict] = {}
        rows_path = out_root / exp_id / "rows.json"
        if only and rows_path.exists():
            try:
                for old in json.loads(rows_path.read_text(encoding="utf-8")):
                    previous[old.get("variant")] = old
            except Exception:
                previous = {}
        rows: list[dict] = []
        for variant in exp["variants"]:
            if only and variant["name"] not in only:
                if variant["name"] in previous:
                    rows.append(previous[variant["name"]])
                continue
            if args.dry_run:
                print(f"[dry-run] {exp_id}/{variant['name']}: "
                      f"{variant.get('config') or '-'} {variant['overrides']}")
                continue
            t0 = time.perf_counter()
            try:
                row = run_variant(
                    exp_id, variant, args.lesson,
                    variant.get("config") or exp.get("config"),
                    slice_range, out_root, ref_cache, args.allow_mock, log,
                    extra_overrides=args.set,
                )
            except SystemExit:
                raise
            except Exception as exc:  # 后端不可用 / 依赖缺失：记录原因，不编造数字
                from src.backends.base import BackendUnavailable, CapabilityError

                is_unavailable = isinstance(exc, (BackendUnavailable, CapabilityError, ImportError))
                row = {
                    "variant": variant["name"], "series": variant.get("series", ""),
                    "note": variant.get("note", ""), "lesson": args.lesson,
                    "slice": list(slice_range) if slice_range else None,
                    "status": "unavailable" if is_unavailable else "error",
                    "reason": str(exc)[:500],
                    "traceback": "" if is_unavailable else traceback.format_exc()[-1500:],
                    "n_failed": 1,
                }
                log.warning("[%s/%s] %s: %s", exp_id, variant["name"], row["status"], row["reason"])
            rows.append(row)
            write_json(out_root / exp_id / "rows.json", rows)
            write_json(out_root / exp_id / f"{variant['name']}.json", row)
            log.info("[%s/%s] 完成，用时 %.0f s", exp_id, variant["name"],
                     time.perf_counter() - t0)

        if args.dry_run:
            continue
        table = format_table(rows)
        (out_root / exp_id).mkdir(parents=True, exist_ok=True)
        (out_root / exp_id / "table.md").write_text(
            f"# {exp_id} {exp['title']}\n\n"
            f"课堂：{args.lesson}；区间：{args.slice or '全课'}\n\n{table}\n",
            encoding="utf-8",
        )
        write_json(out_root / exp_id / "summary.json", {
            "experiment": exp_id, "title": exp["title"], "lesson": args.lesson,
            "slice": list(slice_range) if slice_range else None,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows,
        })
        print("\n" + table + f"\n\n-> {out_root / exp_id / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

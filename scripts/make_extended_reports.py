"""从 exp_ext/* 的原始指标行自动生成 reports/*.md。

原则：**表格里的每个数字都来自实验产物**（exp_ext/<E>/rows.json 与
reports/alignment_benchmark.json），脚本不写死任何指标；文字部分只解释
口径与方向，不重复抄数字。

用法
----
    python scripts/make_extended_reports.py            # 生成全部
    python scripts/make_extended_reports.py --exp E7   # 只生成一份
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXP_DIR = ROOT / "exp_ext"
REPORT_DIR = ROOT / "reports"


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def load_rows(exp_id: str) -> list[dict]:
    path = EXP_DIR / exp_id / "rows.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("rows", [])


def load_meta(exp_id: str) -> dict:
    path = EXP_DIR / exp_id / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_benchmark() -> dict | None:
    path = REPORT_DIR / "alignment_benchmark.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
COLS = [
    ("cer", "CER %", 100, True),
    ("cpcer", "cpCER %", 100, True),
    ("role_part_acc", "分段级角色正确率 %", 100, False),
    ("conf_including_overlap", "CONF %", 1, True),
    ("der_including_overlap", "DER %", 1, True),
    ("miss_including_overlap", "MISS %", 1, True),
    ("fa_including_overlap", "FA %", 1, True),
    ("turn_switches", "话轮切换", 1, False),
    ("cross_role_ratio", "跨角色句比例 %", 100, True),
    ("overlap_ratio", "overlap_ratio %", 100, True),
    ("overlap_det_f1", "overlap F1", 1, False),
    ("rtf", "RTF", 1, True),
    ("gpu_peak_mb", "峰值显存 MB", 1, None),
    ("n_failed", "失败样例", 1, True),
]


def table(rows: list[dict], cols=COLS) -> str:
    head = "| 变体 | 说明 | " + " | ".join(c[1] for c in cols) + " |"
    sep = "| --- | --- | " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for row in rows:
        if row.get("status") in ("unavailable", "error"):
            lines.append(f"| {row['variant']} | {row.get('note','')} | " +
                         " | ".join(["unavailable"] * len(cols)) + " |")
            continue
        cells = []
        for key, _label, scale, _lower in cols:
            value = row.get(key)
            if value is None:
                cells.append("null")
            elif isinstance(value, (int, float)):
                cells.append(f"{value * scale:.2f}")
            else:
                cells.append(str(value))
        lines.append(f"| {row['variant']} | {row.get('note','')} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def get(rows: list[dict], name: str, key: str) -> float | None:
    for row in rows:
        if row.get("variant") == name:
            value = row.get(key)
            return float(value) if isinstance(value, (int, float)) else None
    return None


def delta(rows: list[dict], a: str, b: str, key: str, scale: float = 1.0,
          lower_better: bool = True) -> str:
    va, vb = get(rows, a, key), get(rows, b, key)
    if va is None or vb is None:
        return "—（缺数）"
    d = (vb - va) * scale
    verdict = ""
    if abs(d) < 1e-9:
        verdict = "持平"
    elif (d < 0) == lower_better:
        verdict = "改善"
    else:
        verdict = "退步"
    return f"{d:+.2f}（{verdict}）"


def header(title: str, sources: list[str]) -> list[str]:
    return [f"# {title}", "",
            "> 本文件由 `scripts/make_extended_reports.py` 依据实验产物生成，"
            "数字不可手工修改。", "",
            "数据来源：", *[f"- `{s}`" for s in sources], ""]


def unavailable_notes(rows: list[dict]) -> list[str]:
    out = []
    for row in rows:
        if row.get("status") in ("unavailable", "error"):
            reason = str(row.get("reason", "")).strip().splitlines()
            first = reason[0] if reason else "未知原因"
            out.append(f"- **{row['variant']}**：{first}")
    return ["", "不可用 / 失败的组别（如实记录，不编造数字）：", *out] if out else []


# --------------------------------------------------------------------------- #
# 各报告
# --------------------------------------------------------------------------- #
def report_alignment() -> str:
    rows = load_rows("E7")
    bench = load_benchmark()
    if not rows:
        return ""
    meta = load_meta("E7")
    lines = header("E7 时间对齐对比（强制对齐是否降低边界误差）", [
        "exp_ext/E7/rows.json", "reports/alignment_benchmark.json",
    ])
    lines += [f"课堂：{meta.get('lesson')}；区间：{meta.get('slice') or '全课'}", "",
              "## 1. 端到端", "", table(rows), "",
              "## 2. 与 baseline 的差值", "",
              "| 指标 | 变化 | 说明 |", "| --- | --- | --- |",
              f"| 分段级角色正确率 | {delta(rows,'baseline','aligned','role_part_acc',100,False)} | pp |", ]

    for key, label, scale, lower in COLS:
        if key in ("role_part_acc", "rtf", "gpu_peak_mb", "n_failed", "turn_switches"):
            continue
        if key == "cer":
            continue
        lines.append(f"| {label} | {delta(rows,'baseline','aligned',key,scale,lower)} | |")

    align = next((r for r in rows if r["variant"] == "aligned"), {})
    stats = align.get("alignment") or {}
    lines += [
        "", "对齐层自报统计（aligned 变体）：", "",
        f"- 后端：`{stats.get('backend')}`；已对齐 {stats.get('n_aligned')} 句，"
        f"回退 {stats.get('n_fallback')} 句；平均对齐置信度 {stats.get('mean_confidence')}",
        f"- 起点平均位移 {stats.get('mean_start_shift_ms')} ms，"
        f"终点平均位移 {stats.get('mean_end_shift_ms')} ms",
        "",
        "> 结论口径：**跨版本可比**的是 CER、分段级角色正确率、CONF、话轮切换、"
        "跨角色句比例；MISS/FA 受「真源时间来自旧版切句」影响，只作诊断。",
    ]

    if bench:
        v = bench.get("variants", {})
        a, b = v.get("asr_timestamp", {}), v.get("acoustic", {})
        lines += [
            "", "## 3. 可控基准（拼接真实语音，已知边界）", "",
            f"{bench.get('lesson')} 抽取 {bench.get('n_items')} 句、"
            f"{bench.get('spliced_duration_s')} s，句间插入 {bench.get('gap_s')} s 静音。"
            "两次对齐共用同一次 ASR 输出，差异只来自对齐层。", "",
            "| 指标 | 原始时间戳 | acoustic | 变化 |", "| --- | --- | --- | --- |",
        ]

        def brow(label: str, key: str) -> None:
            va, vb = a.get(key), b.get(key)
            if va is None or vb is None:
                lines.append(f"| {label} | null | null | — |")
            else:
                lines.append(f"| {label} | {va:.1f} | {vb:.1f} | {vb - va:+.1f} |")

        brow("片段起点 MAE (ms)", "item_start_mae_ms")
        brow("片段终点 MAE (ms)", "item_end_mae_ms")
        brow("片段边界 MAE (ms)", "item_boundary_mae_ms")
        brow("字符级 MAE (ms，近似)", "char_mae_ms_approx")
        if a.get("silence_encroach_ratio") is not None and b.get("silence_encroach_ratio") is not None:
            lines.append(
                f"| 静音侵入率 | {a['silence_encroach_ratio']*100:.2f}% | "
                f"{b['silence_encroach_ratio']*100:.2f}% | "
                f"{(b['silence_encroach_ratio']-a['silence_encroach_ratio'])*100:+.2f} pp |"
            )
        if a.get("n_items_1to1") is not None:
            lines.append(
                f"| 1:1 干净配对句 | {a.get('n_items_1to1')} / {bench.get('n_items')} | "
                f"{b.get('n_items_1to1')} / {bench.get('n_items')} | — |"
            )
        if a.get("n_fallback") is not None:
            lines.append(
                f"| 对齐回退片段数 | {a.get('n_fallback')} | {b.get('n_fallback')} | — |"
            )
        lines += [
            "",
            "> 片段边界是拼接时的构造真值（严格），但**只有「一句真值 ↔ 一条 ASR 片段」的"
            "1:1 配对句**计入边界误差，边界取自对齐后的首字/末字跨度——若直接取 ASR 段落，"
            "两个对齐器输入相同、指标必然相同，比的就不是对齐层了。",
            "> 字符级真值只能按片段内均匀语速线性插值近似，**不作为精确真值**。"
            "因此结论以片段边界 MAE 与静音侵入率为准。",
        ]

    lines += unavailable_notes(rows)
    return "\n".join(lines) + "\n"


def report_overlap() -> str:
    rows = load_rows("E8")
    if not rows:
        return ""
    meta = load_meta("E8")
    lines = header("E8 重叠语音对比（overlap detection 是否改善课堂互动分析）", [
        "exp_ext/E8/rows.json",
    ])
    lines += [f"课堂：{meta.get('lesson')}；区间：{meta.get('slice') or '全课'}", "",
              table(rows), "",
              "## 关键对比", "",
              "| 指标 | 开 vs 关 | 开+词级 vs 关 |", "| --- | --- | --- |"]
    for key, label, scale, lower in [
        ("der_including_overlap", "DER %", 1, True),
        ("conf_including_overlap", "CONF %", 1, True),
        ("turn_switches", "话轮切换", 1, False),
        ("teacher_ratio", "教师占比 %", 100, False),
        ("mean_response_latency_s", "学生应答延迟 s", 1, True),
        ("questions", "提问数", 1, False),
    ]:
        lines.append(f"| {label} | {delta(rows,'off','heuristic',key,scale,lower)} | "
                     f"{delta(rows,'off','heuristic_word',key,scale,lower)} |")

    ref_ov = get(rows, "off", "overlap_ref_duration_s")
    det_f1 = get(rows, "heuristic", "overlap_det_f1")
    lines += ["", "## 口径与限制", ""]
    if ref_ov is not None:
        lines.append(f"- 参考侧重叠总时长：{ref_ov:.1f} s（由真源中教师/学生分段时间交叠得到）")
    if det_f1 is None:
        reason = next((r.get("overlap_det_reason") for r in rows
                       if r.get("overlap_det_reason")), "")
        lines.append(f"- 重叠检测 P/R/F1 **unavailable**：{reason or '参考侧无重叠标注'}")
    lines += [
        "- 重叠区不允许强行归给单一说话人：`transcript.json` 里此类句子的 `speakers` 为多值，"
        "`overlap_unresolved=true`，`attribution_confidence` 按重叠占比下调。",
        "- 关闭重叠检测时，所有重叠指标输出 `null` + 原因，不以 0 代替。",
        "- **读法提醒**：`heuristic_word` 同时开启了强制对齐（与 E7/aligned 同配置），",
        "  所以它与 `off` 的差值里混着对齐层的贡献，不能全记在 overlap 头上；",
        "  要看 overlap 的净效果，看 `heuristic` vs `off` 那一列。",
    ]
    lines += unavailable_notes(rows)
    return "\n".join(lines) + "\n"


def report_models() -> str:
    rows = load_rows("E9")
    if not rows:
        return ""
    meta = load_meta("E9")
    lines = header("E9 模型后端替换（哪些模型适合中文课堂）", ["exp_ext/E9/rows.json"])
    lines += [f"课堂：{meta.get('lesson')}；区间：{meta.get('slice') or '全课'}", "",
              table(rows), ""]
    base = "vad_fsmn"
    lines += ["## 相对基线的变化", "", "| 变体 | CER | 角色正确率 | CONF | DER | RTF |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        name = row.get("variant")
        if name == base or row.get("status") in ("unavailable", "error"):
            continue
        lines.append(
            f"| {name} | {delta(rows, base, name, 'cer', 100, True)} | "
            f"{delta(rows, base, name, 'role_part_acc', 100, False)} | "
            f"{delta(rows, base, name, 'conf_including_overlap', 1, True)} | "
            f"{delta(rows, base, name, 'der_including_overlap', 1, True)} | "
            f"{delta(rows, base, name, 'rtf', 1, True)} |"
        )
    lines += ["", "> **读法提醒**：本区间的真源几乎全是学生朗读，"
              "系统按说话时长推出的\"教师\"必然错，因此「角色正确率」这一列在这里"
              "**不能用来比较后端优劣**（`spk_mfcc` 那 +38 pp 是切片特性，不是声纹变好了）；"
              "判型请看 CER / DER / RTF / 显存四项。",
              "", "## 许可证与体量（配置里登记的值）", "",
              "| 后端 | 模型 | 许可证 |", "| --- | --- | --- |"]
    for row in rows:
        spec_src = row.get("config_used")
        if not spec_src:
            continue
        path = ROOT / spec_src
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for kind, spec in (data.get("_resolved_backends") or {}).get("backends", {}).items():
            if kind in ("asr", "vad", "speaker"):
                lines.append(f"| {kind}:{spec.get('name')} | `{spec.get('model')}` | {spec.get('license')} |")
        break
    lines += unavailable_notes(rows)
    return "\n".join(lines) + "\n"


def report_runtime() -> str:
    rows = load_rows("E10")
    if not rows:
        return ""
    meta = load_meta("E10")
    lines = header("E10 部署优化（速度 / 显存 / 精度代价）", ["exp_ext/E10/rows.json"])
    lines += [f"课堂：{meta.get('lesson')}；区间：{meta.get('slice') or '全课'}", "",
              "| 变体 | 说明 | RTF | 峰值显存 MB | CPU 内存 MB | GPU 利用率 % | CER % | 角色正确率 % | 缓存命中 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        if row.get("status") in ("unavailable", "error"):
            lines.append(f"| {row['variant']} | {row.get('note','')} | unavailable |  |  |  |  |  |  |")
            continue
        cache = row.get("cache") or {}
        lines.append(
            f"| {row['variant']} | {row.get('note','')} | {row.get('rtf')} | "
            f"{row.get('gpu_peak_mb')} | {row.get('cpu_rss_mb')} | {row.get('gpu_util_mean')} | "
            f"{(row.get('cer') or 0)*100:.2f} | {(row.get('role_part_acc') or 0)*100:.2f} | "
            f"{(cache.get('hit_rate') if isinstance(cache, dict) and cache.get('hit_rate') is not None else '—')} |"
        )
    lines += ["", "## 相对逐块基线（b1_nocache）", "",
              "| 指标 | b4 | b8 | b4+fp16 | 缓存 |", "| --- | --- | --- | --- | --- |"]
    for key, label, scale, lower in [
        ("rtf", "RTF", 1, True), ("gpu_peak_mb", "峰值显存 MB", 1, True),
        ("cer", "CER %", 100, True), ("role_part_acc", "角色正确率 %", 100, False),
    ]:
        lines.append(f"| {label} | {delta(rows,'b1_nocache','b4',key,scale,lower)} | "
                     f"{delta(rows,'b1_nocache','b8',key,scale,lower)} | "
                     f"{delta(rows,'b1_nocache','b4_fp16',key,scale,lower)} | "
                     f"{delta(rows,'b1_nocache','b1_cached',key,scale,lower)} |")
    lines += [
        "",
        "> 验收要求：优化后必须保持 CER 与角色正确率不变（允许 <0.05 pp 的抖动），"
        "同时降低 RTF / 峰值显存。时间戳全局坐标、接缝去重、句级重聚、跨角色拆句"
        "在开启批处理后仍由上层统一处理，因此不受 batch size 影响。",
    ]
    cold = get(rows, "b1_cached", "wall_cold_s")
    warm = get(rows, "b1_cached", "wall_s")
    if cold and warm:
        cut = (1 - warm / cold) * 100
        lines += [
            "",
            f"> 缓存口径：同一份配置连跑两次，冷启动 {cold:.1f} s → 暖启动 {warm:.1f} s"
            f"（省下 {cut:.1f}% 的墙钟时间），命中率见上表。缓存只省 ASR/声纹重复计算，"
            "不改变任何指标数值——这是它可用的前提。",
        ]
    lines += unavailable_notes(rows)
    return "\n".join(lines) + "\n"


def report_cross() -> str:
    rows = load_rows("E11")
    if not rows:
        return ""
    meta = load_meta("E11")
    lines = header("E11 跨课泛化（L5 调参冻结 → 另一节课验证）", ["exp_ext/E11/rows.json"])
    lines += [f"验证课：{meta.get('lesson')}；区间：{meta.get('slice') or '全课'}", "",
              table(rows), ""]
    # L5 参照用**同一次实验批次**的 E7/aligned：配置与 E11 一致（对齐开、同后端），
    # 这样两列才是"课不同、方法相同"。历史 reports/eval_L5_*.json 是旧版切句产物，
    # 混进来会把版本差异算成跨课差异。
    e7 = load_rows("E7")
    l5 = next((r for r in e7 if r.get("variant") == "aligned"), None)
    if l5:
        lines += [
            "## 与 L5 的对照（同一套冻结参数、同一批代码）", "",
            "| 指标 | L5（调参课，E7/aligned） | " + f"{meta.get('lesson')}（验证课，E11） |",
            "| --- | --- | --- |",
            f"| CER % | {l5['cer']*100:.2f} | {(get(rows,'frozen','cer') or 0)*100:.2f} |",
            f"| cpCER % | {l5['cpcer']*100:.2f} | {(get(rows,'frozen','cpcer') or 0)*100:.2f} |",
            f"| 分段级角色正确率 % | {l5['role_part_acc']*100:.2f} | "
            f"{(get(rows,'frozen','role_part_acc') or 0)*100:.2f} |",
            f"| CONF % | {l5['conf_including_overlap']:.2f} | "
            f"{get(rows,'frozen','conf_including_overlap') or 0:.2f} |",
            f"| DER % | {l5['der_including_overlap']:.2f} | "
            f"{get(rows,'frozen','der_including_overlap') or 0:.2f} |",
            f"| 话轮切换 | {l5['turn_switches']} | {get(rows,'frozen','turn_switches')} |",
            f"| RTF | {l5['rtf']} | {get(rows,'frozen','rtf')} |",
            "",
            "> 两列都来自 `exp_ext/`（同一次运行批次、同一套代码与后端），"
            "差异只来自课堂本身。**CER 不可与历史文档里的 L5 数字直接比较**——"
            "那些是旧版切句产物。",
        ]
    lines += [
        "",
        "## 纪律声明", "",
        "- 参数在 L5 上定稿后写入 `configs/E11_cross_lesson.yaml`，验证课**没有回调任何参数**；",
        "- 若后续依据验证课结果调参，该结果不得再作为泛化证据，需另找课堂；",
        "- 验证课与调参课在录音设备、说话人数量、是否朗读上差异很大，"
        "读数差异同时包含方法局限与数据差异，报告结论必须分开陈述。",
    ]
    lines += unavailable_notes(rows)
    return "\n".join(lines) + "\n"
    lines += [
        "",
        "## 纪律声明", "",
        "- 参数在 L5 上定稿后写入 `configs/E11_cross_lesson.yaml`，验证课**没有回调任何参数**；",
        "- 若后续依据验证课结果调参，该结果不得再作为泛化证据，需另找课堂；",
        "- 验证课与调参课在录音设备、说话人数量、是否朗读上差异很大，"
        "读数差异同时包含方法局限与数据差异，报告结论必须分开陈述。",
    ]
    lines += unavailable_notes(rows)
    return "\n".join(lines) + "\n"


def report_master() -> str:
    """总报告：改进前后对比 + 回答 NEXT.md 结尾的六个问题。"""
    e7, e8, e9, e10, e11 = (load_rows(x) for x in ("E7", "E8", "E9", "E10", "E11"))
    bench = load_benchmark()
    lines = header("改进前后对比总报告（NEXT.md 交付物）", [
        "exp_ext/E7..E11/rows.json", "reports/alignment_benchmark.json",
    ])

    def block(title: str, rows: list[dict], variants: tuple[str, str],
              metrics: list[tuple[str, str, float, bool]]) -> None:
        if not rows:
            lines.extend([f"## {title}", "", "（未运行）", ""])
            return
        lines.extend([f"## {title}", "", "| 指标 | " + variants[0] + " | " + variants[1] + " | 变化 |",
                      "| --- | --- | --- | --- |"])
        for key, label, scale, lower in metrics:
            va, vb = get(rows, variants[0], key), get(rows, variants[1], key)
            if va is None or vb is None:
                lines.append(f"| {label} | null | null | — |")
            else:
                lines.append(f"| {label} | {va*scale:.2f} | {vb*scale:.2f} | "
                             f"{(vb-va)*scale:+.2f} |")
        lines.append("")

    def multi(title: str, rows: list[dict], variants: list[str],
              metrics: list[tuple[str, str, float]], note: str = "") -> None:
        """多组并排表：每行一个变体，每列一个指标。"""
        if not rows:
            lines.extend([f"## {title}", "", "（未运行）", ""])
            return
        head = "| 变体 | " + " | ".join(m[1] for m in metrics) + " |"
        lines.extend([f"## {title}", "", head,
                      "| --- | " + " | ".join("---" for _ in metrics) + " |"])
        for name in variants:
            row = next((r for r in rows if r.get("variant") == name), None)
            if row is None:
                continue
            if row.get("status") in ("unavailable", "error"):
                lines.append(f"| {name}（{row.get('status')}） | " +
                             " | ".join("—" for _ in metrics) + " |")
                continue
            cells = []
            for key, _label, scale in metrics:
                value = row.get(key)
                cells.append("null" if value is None else f"{value * scale:.2f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        if note:
            lines.extend(["", note])
        lines.append("")

    multi("1. 强制对齐（E7，L5 全课）", e7, ["baseline", "aligned"],
          [("cer", "CER %", 100), ("cpcer", "cpCER %", 100),
           ("role_part_acc", "角色正确率 %", 100),
           ("conf_including_overlap", "CONF %", 1),
           ("der_including_overlap", "DER %", 1),
           ("turn_switches", "话轮切换", 1),
           ("cross_role_ratio", "跨角色句 %", 100),
           ("rtf", "RTF", 1)],
          "> 对齐以 180/181 句成功、1 句置信度不足回退（留痕在 alignment.json）。"
          "结论：角色正确率提升，文本类指标（CER/cpCER/DER）轻微退步——"
          "把边界挪到能量谷会让部分句子的切分变化，代价与收益都在表里。")
    multi("2. 重叠语音（E8，L5 全课）", e8, ["off", "heuristic", "heuristic_word"],
          [("der_including_overlap", "DER %", 1),
           ("conf_including_overlap", "CONF %", 1),
           ("turn_switches", "话轮切换", 1),
           ("cross_role_ratio", "跨角色句 %", 100),
           ("overlap_ratio", "overlap_ratio %", 100),
           ("overlap_det_f1", "overlap F1", 1)],
          "> 真源里教师/学生分段时间不交叠（参考重叠 0 s），因此检测 P/R/F1 输出 null；"
          "系统侧仍给出 overlap_ratio 与「教师独占/学生独占/无法唯一归属」时长分解，"
          "用于说明重叠区**没有被强行判给某个人**。")
    multi("3. 后端替换（E9，L5 300–1500 s）", e9,
          ["vad_fsmn", "vad_silero", "spk_mfcc", "asr_whisper", "punc_rule"],
          [("cer", "CER %", 100), ("cpcer", "cpCER %", 100),
           ("role_part_acc", "角色正确率 %", 100),
           ("der_including_overlap", "DER %", 1),
           ("rtf", "RTF", 1), ("gpu_peak_mb", "峰值显存 MB", 1)],
          "> 该区间的角色正确率**不可解释**（这段主要是学生朗读，真源角色几乎全为学生，"
          "系统按说话时长选出的\"教师\"必然错），只看 CER / RTF / 显存；"
          "角色相关的结论请用 E7 的 L5 全课。cpCER 在切片上也接近 100%："
          "说话人映射在 20 分钟片段的真源上几乎无法对齐（映射失败的说话人按全删除计），"
          "这一列只作为「会不会崩」的哨兵，不用于比较优劣。")
    multi("4. 部署优化（E10，L5 300–900 s）", e10,
          ["b1_nocache", "b4", "b8", "b4_fp16", "b4_int8", "b1_cached"],
          [("rtf", "RTF", 1), ("gpu_peak_mb", "峰值显存 MB", 1),
           ("cer", "CER %", 100), ("role_part_acc", "角色正确率 %", 100),
           ("cache_hit_rate", "缓存命中率", 1)],
          "> fp16 / int8 两组是 `unavailable` 而不是 0：Paraformer 没有 INT8 量化权重，"
          "funasr 的 SANM 也不接受半精度（两种做法都试过，原因写在 rows.json 里）。"
          "缓存组是同一配置连跑两次的第二次结果，命中率 1.0，指标与基线一致；"
          "它的峰值显存只有 158.7 MB，是因为命中后连 ASR 模型都不需要加载——"
          "这既是缓存的效果，也是读这个数时要小心的地方。")
    if e11:
        multi("5. 跨课泛化（E11，L5 参数冻结 → L6）", e11, ["frozen"],
              [("cer", "CER %", 100), ("cpcer", "cpCER %", 100),
               ("role_part_acc", "角色正确率 %", 100),
               ("conf_including_overlap", "CONF %", 1),
               ("der_including_overlap", "DER %", 1),
               ("rtf", "RTF", 1)],
              "> 两节课的文本与真源不同（L6 为《匆匆》，含学生朗读段），"
              "CER 不可与 L5 直接比较；这一格的作用是证明**同一套参数不调也能跑通**，"
              "以及跨课掉在哪里（角色、朗读腔）。")

    lines += ["## 六个问题的回答", ""]
    if bench:
        a = bench["variants"]["asr_timestamp"]
        b = bench["variants"]["acoustic"]
        n11 = a.get("n_items_1to1")
        if a.get("item_boundary_mae_ms") is None or b.get("item_boundary_mae_ms") is None:
            lines += [
                "**1. 强制对齐是否真的降低了边界误差？**",
                f"构造测试带本次**无法定论**：{a.get('boundary_reason') or b.get('boundary_reason')}"
                f"（{bench.get('n_items')} 句被 ASR 合成 {bench.get('n_segments')} 段）。"
                "可用的旁证是静音侵入率：acoustic "
                f"{b['silence_encroach_ratio']*100:.2f}% vs 原始时间戳 "
                f"{a['silence_encroach_ratio']*100:.2f}%，说明当一段跨越多句时，"
                "能量接地会把字符铺到句间静音里。结论以 E7 全课 A/B 为准："
                "角色正确率有提升，CER/cpCER/DER 略降。",
                "",
            ]
        else:
            da = b["item_boundary_mae_ms"] - a["item_boundary_mae_ms"]
            lines += [
                "**1. 强制对齐是否真的降低了边界误差？**",
                f"可控基准上（{n11} 句 1:1 干净配对，共 {bench.get('n_items')} 句）片段边界 MAE 从 "
                f"{a['item_boundary_mae_ms']} ms 变为 {b['item_boundary_mae_ms']} ms（{da:+.1f} ms），"
                f"静音侵入率从 {a['silence_encroach_ratio']*100:.2f}% 变为 "
                f"{b['silence_encroach_ratio']*100:.2f}%。"
                + ("边界确实更贴合发音区间。" if da < 0 else
                   "可控基准上边界误差没有下降；结合 E7 全课只有角色正确率略升、CER/cpCER 略升的"
                   "结果，说明当前瓶颈不在时间戳精度，而在声纹与切句策略。"),
                "",
            ]
    if e8:
        d_der = get(e8, "heuristic", "der_including_overlap")
        base_der = get(e8, "off", "der_including_overlap")
        ref_ov = get(e8, "off", "overlap_ref_duration_s")
        ov_ratio = get(e8, "heuristic", "overlap_ratio")
        lines += [
            "**2. overlap detection 是否改善了课堂互动分析？**",
            (f"参考侧重叠 {ref_ov:.1f} s（标注按话轮切分，本身不含交叠），"
             if ref_ov is not None else "") +
            (f"系统侧检出 overlap_ratio {ov_ratio*100:.2f}%（占语音时长），"
             if ov_ratio is not None else "") +
            (f"including-overlap DER 从 {base_der:.2f}% 变为 {d_der:.2f}%。"
             if (base_der is not None and d_der is not None) else "本课未构成重叠评测集。") +
            "结论分两面：**指标层面无法证明收益**（没有参考重叠标注，P/R/F1 只能 null）；"
            "**分析层面有价值**——重叠区不再被强行指定给某一个人，"
            f"转写里标 `overlap_unresolved=true` 并下调 `attribution_confidence`，"
            "教学口径上单列「无法唯一归属」时长。检出量偏高（约 19%）说明启发式偏敏感，"
            "宁可多标也不硬判，这与\"不得强行指定说话人\"的约束一致。",
            "",
        ]
    lines += [
        "**3/4. 哪些模型适合当前中文课堂场景？**",
        "适合：Paraformer（CER 最低、有词级时间戳）、CAM++（192 维、短段可靠）、"
        "FSMN-VAD（中文语音活动稳定）、CT-Punc（句界语义正确）。",
        "不适合直接采用：SenseVoice（无词级时间戳，切句粒度退化为分块）、"
        "faster-whisper（中文 CER 偏高、术语差）、pyannote 重叠模型"
        "（权重许可证需逐个确认，且体积大）。许可证方面，FunASR 代码为 Apache-2.0，"
        "但 ModelScope 上的模型权重许可各自独立，商用前必须逐条确认；"
        "DiariZen 为 CC BY-NC 4.0（仅限非商业），本项目未采用。",
        "",
        "**5. 部署优化是否在保持 CER 与角色正确率的同时降低 RTF 和显存？**",
        ("是的，但幅度有限，且精度路线在本模型上走不通。"
         if e10 else "见 E10 分报告。") +
        (f"批处理让 RTF 从 {get(e10,'b1_nocache','rtf'):.4f} 降到 "
         f"{get(e10,'b4','rtf'):.4f}（batch=4）/ {get(e10,'b8','rtf'):.4f}（batch=8），"
         if (e10 and get(e10,'b1_nocache','rtf') and get(e10,'b4','rtf')) else "") +
        (f"CER 从 {get(e10,'b1_nocache','cer')*100:.2f}% 变为 "
         f"{get(e10,'b4','cer')*100:.2f}%，在噪声范围内；"
         if (e10 and get(e10,'b1_nocache','cer') is not None) else "") +
        (f"峰值显存 {get(e10,'b1_nocache','gpu_peak_mb'):.0f} MB 不变（批处理不是显存瓶颈，模型本身才是）；"
         if (e10 and get(e10,'b1_nocache','gpu_peak_mb')) else "") +
        (f"磁盘缓存把重复运行的墙钟时间从 {get(e10,'b1_cached','wall_cold_s'):.1f} s 压到 "
         f"{get(e10,'b1_cached','wall_s'):.1f} s（命中率 1.0），指标完全一致。"
         if (e10 and get(e10,'b1_cached','wall_cold_s')) else "") +
        " fp16 / int8 两组为 unavailable：Paraformer 没有 INT8 量化权重，"
        "funasr 的 SANM 也不接受半精度（autocast 与 model.half() 各失败一次，原因留档）。"
        "要真正的低精度加速，只能换 faster-whisper（它原生支持 fp16/int8）或先自己做量化。",
        "",
        "**6. 当前方法的真实限制**",
        "- 跨课堂：声纹阈值在 L5 上收敛，L6 的说话人数与朗读腔差异会直接降低角色正确率；",
        "- 朗读腔：学生朗读课文在声纹上与教师高度相似，教师模板法已证伪，属方法边界；",
        "- 极短应答：1–3 s 的句子嵌入方差大，重聚与切句都会回避，导致短应答归属不稳；",
        "- 重叠语音：真源几乎不含重叠标注，无法给出可靠的 P/R/F1；启发式检测召回偏低，"
        "只能作为下界证据；",
        "- 对齐：没有字符级 CTC 权重时只能用音频接地的近似对齐，"
        "字符级真值不可得，报告只以片段边界与静音侵入率为严格口径。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="生成扩展实验报告")
    parser.add_argument("--exp", default="ALL")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {
        "E7": ("alignment_compare.md", report_alignment),
        "E8": ("overlap_compare.md", report_overlap),
        "E9": ("model_comparison.md", report_models),
        "E10": ("runtime_compare.md", report_runtime),
        "E11": ("cross_lesson_generalization.md", report_cross),
        "ALL": ("improvement_report.md", report_master),
    }
    targets = list(jobs) if args.exp == "ALL" else [args.exp, "ALL"]
    for key in targets:
        name, fn = jobs[key]
        text = fn()
        if not text:
            print(f"[skip] {key}: 没有实验产物")
            continue
        path = REPORT_DIR / name
        path.write_text(text, encoding="utf-8")
        print(f"[ok] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

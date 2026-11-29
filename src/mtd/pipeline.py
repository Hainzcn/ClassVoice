"""MTD 轨道编排：与主流水线同口径的产物，便于直接对评测。

和 ``src/pipeline.py`` 的区别只有一句：**不再有 VAD→分块→聚类→ASR→对齐这五层**，
一次解码同时给出时间、说话人、文本。因此这里不需要 SpeechRegion / Turn 的中间
结构，直接构造 ``Utterance`` —— 但产物（transcript.json / utterances.csv /
metrics.json / RTTM）保持与主链完全一致，``eval_plain_ref.py``、``eval_cpcer.py``、
网页端都不用改。

显存纪律：本模块在跑完 MTD 后可以 ``unload()``，因为 8 GB 卡上它和 CAM++
(仅推理时短暂占几百 MB) 尚可共存，但和 Qwen3-ASR 这类大模型不能同时驻留。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..backends.asr import build_asr
from ..backends.registry import _apply_backend_overrides
from ..backends.speaker import build_speaker
from ..config import Cfg
from ..metrics.export import export_all
from ..metrics.teaching import (
    Utterance,
    compute_metrics,
    is_question,
    timeline_matrix,
)
from ..preprocess import audio as audio_ops
from ..speaker.recluster import turns_from_utterances
from ..speaker.rttm import write_rttm
from ..utils import ensure_dir, fmt_dur, get_logger, set_seed, slugify, timer, write_json
from .backend import DEFAULT_MODEL, MTDTranscriber
from .merge import (
    absorb_punct_fragments,
    aggregate,
    embed_segments,
    merge_labeled,
    merge_speaker_labels,
    segment_margins,
    snap_label_boundaries,
    snap_label_boundaries_nemotron,
    repair_split_words,
    restore_cross_atom_utterances,
    tighten_to_words,
)
from .parse import MTDSegment, merge_adjacent, split_long_segments
from .resplit import resplit_on_pause, role_anchors


def _repair_atom_ends(segs: list[MTDSegment]) -> list[MTDSegment]:
    """把 raw 原子按时间排序，并修补缺失/倒挂的结束时间（用下一段起点，最多 2 s）。

    ``parse.parse_mtd_text`` 已经修过一次，但 ``--reuse`` 读进来的段可能来自旧目录，
    这里再兜一次，避免 0 时长的原子被 ``min_seg_s`` 整段丢掉。
    """
    ordered = sorted(segs, key=lambda s: (s.start, s.end))
    for i, s in enumerate(ordered):
        if s.end > s.start:
            continue
        nxt = ordered[i + 1].start if i + 1 < len(ordered) else None
        s.end = min(nxt, s.start + 2.0) if nxt is not None and nxt > s.start else s.start + 1.0
    return [s for s in ordered if s.end > s.start]


def _frame_energy_db(audio, sr: int, hop_s: float = 0.1) -> tuple["np.ndarray", float]:
    """整课 100 ms 帧的 RMS 能量（dB）与噪声下限（10 分位）。

    ⑥ 层用它判"字铺进了静音"（物证）与"原子有没有真语音"（幻觉守卫）。
    """
    import numpy as np

    hop = max(1, int(hop_s * sr))
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32), -120.0
    trimmed = np.asarray(audio[: n * hop], dtype=np.float64).reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt((trimmed ** 2).mean(axis=1)) + 1e-10)
    return db.astype(np.float32), float(np.percentile(db, 10))


def _words_by_span(segs: list[MTDSegment], seg_words: list[list[dict]]) -> list[list[dict]]:
    """并句/回收碎片后，按"字中点落在哪一段"重新分发字表。

    与 ``align`` 同一套规则（中点 + 游标推进），因此对单调时间轴是幂等的；
    分发丢了字也不会丢文本——文本是独立字段，字表只服务时间戳与下游帧级投票。
    """
    flat = [w for ws in seg_words for w in ws]
    out: list[list[dict]] = [[] for _ in segs]
    if not flat or not segs:
        return out
    cursor = 0
    for w in sorted(flat, key=lambda x: float(x.get("start", 0.0))):
        mid = 0.5 * (float(w.get("start", 0.0)) + float(w.get("end", 0.0)))
        while cursor + 1 < len(segs) and mid > segs[cursor].end:
            cursor += 1
        out[cursor].append(w)
    return out


def run_mtd_pipeline(
    audio_path: str | Path,
    cfg: Cfg,
    out_dir: str | Path | None = None,
    *,
    logger=None,
    limit_s: float | None = None,
    hotwords: str | None = None,
    progress=None,
    keep_raw: bool = True,
    raw_segments: list | None = None,
    event_sink=None,
):
    """跑一次 MTD 轨道。``limit_s`` 只截前 N 秒（调试/冒烟），时间轴仍是原坐标。"""
    from ..pipeline import PipelineResult  # 延迟导入，避免循环依赖

    set_seed(int(cfg.get_path("project.seed", 0)))
    audio_path = Path(audio_path)
    out_dir = Path(out_dir or Path(cfg.get_path("io.out_dir", "outputs")) / slugify(audio_path.name))
    ensure_dir(out_dir)
    log = logger or get_logger("csr.mtd", out_dir / "run.log")
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def emit(kind, message, value):
        if event_sink is not None:
            event_sink.raise_if_cancelled()
            event_sink.emit(kind, stage="diarization", message=message, progress=value)

    # 面向任意输入的两遍法：字源必须由当前音频生成；历史实验可显式指定冻结字源。
    if str(cfg.get_path("mtd.text_backend", "mtd")) == "align" and not cfg.get_path("mtd.align_run"):
        from ..config import Cfg
        from ..pipeline import run_pipeline
        source_cfg = Cfg(cfg.to_dict())
        source_cfg["mtd"]["enabled"] = False
        source_cfg["semantic"]["enabled"] = False
        source_cfg["runtime"]["offload_after_use"] = True
        source_cfg["preprocess"]["trim_silence"] = False
        emit("asr_source_started", "精细分析第一步：生成本次音频的文字与时间戳", 0.04)
        source_dir = out_dir / "asr_source"
        class SourceEvents:
            def raise_if_cancelled(self):
                if event_sink is not None:
                    event_sink.raise_if_cancelled()
            def emit(self, kind, **kw):
                self.raise_if_cancelled()
                if event_sink is not None:
                    if kw.get("progress") is not None:
                        kw["progress"] = .04 + .38 * kw["progress"]
                    event_sink.emit(f"source_{kind}", **kw)
        run_pipeline(audio_path, source_cfg, source_dir, logger=log, event_sink=SourceEvents() if event_sink else None)
        cfg = Cfg(cfg.to_dict())
        cfg["mtd"]["align_run"] = str(source_dir)
        # 两遍使用同一原始时间轴，避免静音裁剪造成字源和说话人时间漂移。
        cfg["preprocess"]["trim_silence"] = False
        timings["asr_source_s"] = round(time.perf_counter() - started, 3)
        emit("asr_source_completed", "文字已生成，开始定位说话人边界", 0.48)

    sr = int(cfg.get_path("io.sample_rate", 16000))
    with timer() as t:
        prep = audio_ops.preprocess(
            audio_path,
            sr,
            target_loudness_db=float(cfg.get_path("preprocess.target_loudness_db", -23.0)),
            peak_limit_db=float(cfg.get_path("preprocess.peak_limit_db", -1.0)),
            trim=bool(cfg.get_path("preprocess.trim_silence", True)),
            trim_threshold_db=float(cfg.get_path("preprocess.trim_threshold_db", -45.0)),
            trim_tail_s=float(cfg.get_path("preprocess.trim_tail_s", 0.3)),
            cache_dir=None,
        )
    audio = prep["audio"]
    duration = audio_ops.duration_s(audio, sr)
    if limit_s is not None:
        duration = min(duration, float(limit_s))   # 调试时只按跑过的部分算占比/RTF
    timings["preprocess_s"] = round(t["elapsed"], 3)
    log.info("M1 预处理完成: %.1f s (%s)", duration, fmt_dur(duration))

    # ---------------- MTD 推理 ---------------- #
    model = str(cfg.get_path("mtd.model", DEFAULT_MODEL))
    if not (Path(model).exists() or "/" in model):
        raise FileNotFoundError(f"MTD 权重不存在：{model}")
    transcriber = MTDTranscriber.load(
        model,
        device=str(cfg.get_path("mtd.device", cfg.get_path("project.device", "auto"))),
        dtype=str(cfg.get_path("mtd.dtype", "auto")),
        window_s=float(cfg.get_path("mtd.window_s", 300.0)),
        overlap_s=float(cfg.get_path("mtd.overlap_s", 30.0)),
        max_new_tokens=int(cfg.get_path("mtd.max_new_tokens", 4096)),
        hotwords=(hotwords if hotwords is not None else str(cfg.get_path("mtd.hotwords", "") or "")),
    )

    def _cb(done: int, total: int, n_seg: int) -> None:
        emit("mtd_window_completed", f"说话人分析 {done}/{total} 窗，累计 {n_seg} 段", 0.48 + 0.4 * done / max(1, total))
        log.info("MTD 窗口 %d/%d，累计 %d 段", done, total, n_seg)
        if progress is not None:
            progress(0.48 + 0.4 * done / max(1, total), f"说话人分析 {done}/{total} 窗")

    if raw_segments is not None:
        raw = list(raw_segments)
        if limit_s is not None:
            raw = [x for x in raw if x.start < limit_s]
        timings["mtd_s"] = 0.0
        log.info("复用已有解析结果: %d 段（跳过推理）", len(raw))
    else:
        with timer() as t:
            raw = transcriber.transcribe(audio, sr, duration=limit_s, progress=_cb)
        timings["mtd_s"] = round(t["elapsed"], 3)
    log.info(
        "MTD 完成: %d 段，%.1f s（RTF %.3f），峰值显存 %.0f MB，%d 窗",
        len(raw), t["elapsed"], t["elapsed"] / max(1e-6, (limit_s or duration)),
        transcriber.peak_vram_mb, transcriber.n_windows,
    )

    # ---------------- 段落合并 + 标签归并 ---------------- #
    # 两种粒度（``mtd.label_atoms``）：
    #   merged（旧行为）：先按 gap 合并、再打标签。问题见 merge.merge_labeled 的注释——
    #                    合并发生在标签之前，跨说话人的接缝也被并掉（实测 111 处）。
    #   raw（P1c）：先给 raw 段打标签，再按"同角色"合并。人边界由 MTD 自己的
    #               local_label 变化保住，不靠声纹去猜。
    atoms_mode = str(cfg.get_path("mtd.label_atoms", "merged") or "merged")
    if atoms_mode == "raw":
        segs = [MTDSegment(
            start=s.start, end=s.end, text=s.text, label=s.label,
            local_label=s.local_label, window=s.window, confidence=s.confidence,
            split_depth=s.split_depth,
        ) for s in raw]
        segs = _repair_atom_ends(segs)
    else:
        segs = merge_adjacent(raw, gap_s=float(cfg.get_path("mtd.merge_gap_s", 0.35)))
        segs = split_long_segments(
            segs, max_chars=int(cfg.get_path("mtd.max_sentence_chars", 40))
        )
    method = str(cfg.get_path("mtd.label_merge", "embed"))
    embs = None
    report = None
    speaker_backend = None
    if method == "embed" and len(segs) >= 2:
        with timer() as t:
            # 归并用独立开关 ``mtd.embed_backend``：base.yaml 的旧键是 mfcc，
            # 而 ``backends.*`` 段在"配置文件本身写了旧键"时不会覆盖它
            # （registry 的 allowed 规则）。不显式指定就会用 38 维 MFCC 去聚类，
            # 实测角色准确率从 96.7% 掉到 57%（簇心余弦 0.96，等于没分开）。
            _apply_backend_overrides(cfg)
            embed_backend = str(cfg.get_path("mtd.embed_backend", "campplus"))
            if embed_backend:
                cfg.setdefault("speaker", {})["backend"] = embed_backend
            speaker_backend = build_speaker(cfg, sr)
            embs = embed_segments(speaker_backend, audio, sr, segs)
        timings["embed_s"] = round(t["elapsed"], 3)
        report = merge_speaker_labels(
            segs, embs,
            unknown_max_cos=float(cfg.get_path("mtd.unknown_max_cos", 0.0)),
        )
    else:
        report = merge_speaker_labels(segs, None)
    if report is not None:
        log.info(
            "标签归并: %s，%d 个局部标签 → 2 人，段级一致 %.1f%%，簇心余弦 %.3f",
            report.method, report.n_local_labels, report.agreement * 100, report.centroid_cos,
        )

    margins = segment_margins(embs, segs) if embs is not None and report.method == "embed" else None

    # ---------------- 可选：用主链 ASR 重出文本（混合轨道） ---------------- #
    text_backend = str(cfg.get_path("mtd.text_backend", "mtd") or "mtd")
    text_stats = {"backend": "mtd", "replaced": 0, "kept": 0, "empty": 0}
    seg_words: list[list[dict]] = [[] for _ in segs]   # 段内字级时间戳，供 P1b 切分
    if text_backend == "align" and segs:
        # 两遍法：主链已把每个字对齐到时间轴上，这里只做"按时间把字分给谁"。
        # 文字质量等于主链（CER 4.1%），说话人来自 MTD，两边各取所长。
        align_dir = Path(str(cfg.get_path("mtd.align_run", "")))
        words: list[dict] = []
        word_utt: list[int] = []   # 与 words 平行：每个字来自主链第几句（⑥ 层判跨原子用）
        # 优先用 transcript.json 的句子（已过 gap 补偿、接缝去重），
        # asr_segments.json 里可能留着"空档复跑"的重复字，直接用会把文本复制两遍。
        src = align_dir / "transcript.json"
        if src.exists():
            for ui, item in enumerate(json.loads(src.read_text(encoding="utf-8")).get("utterances", [])):
                for w in item.get("words") or []:
                    words.append(w)
                    word_utt.append(ui)
        if not words:
            src = align_dir / "asr_segments.json"
            if src.exists():
                for ui, item in enumerate(json.loads(src.read_text(encoding="utf-8")).get("segments", [])):
                    for w in item.get("words") or []:
                        words.append(w)
                        word_utt.append(ui)
        if not words:
            log.warning("align 模式找不到字级时间戳：%s", src)
            text_stats["backend"] = "align(跳过)"
        else:
            with timer() as t:
                cursor = 0
                tol = float(cfg.get_path("mtd.align_tolerance_s", 2.5))
                texts = ["" for _ in segs]
                orig_texts = [s.text for s in segs]   # MTD 原子自带文本（⑥ 层回退用）
                pairs = sorted(zip(words, word_utt), key=lambda p: float(p[0]["start"]))
                word_atom = [-1] * len(pairs)          # 每个字分发进了哪个原子
                for i, (w, _ui) in enumerate(pairs):
                    mid = 0.5 * (w["start"] + w["end"])
                    while cursor + 1 < len(segs) and mid > segs[cursor].end:
                        cursor += 1
                    seg = segs[cursor]
                    if seg.start - tol <= mid <= seg.end + tol:
                        texts[cursor] += w.get("text", "")
                        seg_words[cursor].append(w)
                        word_atom[i] = cursor
                    else:
                        text_stats["dropped"] = text_stats.get("dropped", 0) + 1
                for seg, text in zip(segs, texts):
                    # align 模式下文本以主链为准：没有字落进来的段直接清空，
                    # 不能退回 MTD 自己的文本——实测那段正是幻觉（305 s 处凭空
                    # 冒出「天黑时我躺在床上」）。
                    if text.strip():
                        seg.text = text.strip()
                        text_stats["replaced"] += 1
                    else:
                        seg.text = ""
                        text_stats["kept"] += 1
                # 跨原子句回退（P2 切分修正⑥）：主链把快速师生交替碾成一条长句、
                # 能量铺字铺进静音区时（实测「读一读」铺在 122.4–124.5 纯静音），
                # 按字中点分发会把整句文本分错原子（「读一读」进了学生「匆匆」原子、
                # 「你」进了学生「感觉…」原子）。此时 MTD 原子的时间/标签/自带文本
                # 全是对的——检测到跨标签主链句 + 少数派组有字铺进静音，就把被污染
                # 的原子区间恢复为 MTD 原子文本。能量守卫挡住 MTD 在静音原子上的
                # 幻觉（305 s「天黑时我躺在床上」）。
                if bool(cfg.get_path("mtd.restore_cross_atom", False)):
                    frame_db, floor_db = _frame_energy_db(audio, sr)
                    st6 = restore_cross_atom_utterances(
                        segs, seg_words, orig_texts, word_atom,
                        [u for _w, u in pairs],
                        frame_db=frame_db, floor_db=floor_db,
                        min_group_words=int(cfg.get_path("mtd.restore_min_group_words", 2)),
                        silence_margin_db=float(cfg.get_path("mtd.restore_silence_margin_db", 8.0)),
                        silent_frac=float(cfg.get_path("mtd.restore_silent_frac", 0.5)),
                        min_speech_db=float(cfg.get_path("mtd.restore_min_speech_db", 10.0)),
                    )
                    text_stats["restore"] = st6.to_dict()
                    log.info(
                        "跨原子句回退: 跨标签主链句 %d 条，恢复 %d 个原子为 MTD 原子文本"
                        "（能量不足清空 %d），区域 %d",
                        st6.utts_cross, st6.atoms_restored, st6.atoms_cleared, st6.regions,
                    )
                # 段边界按字时间收紧（P2 切分修正）。MTD 吐的段边界与主链字级
                # 时间戳常差 0.3–2 s：段说 108.4 才开始，字却在 107.0 就发了。
                # 不改的话，并句用的 gap 是"MTD 边界之间的距离"，同一个人一句
                # 话被拆成两句（实测「孩子」+「们，葱什么意思？」隔 1.5 s，
                # 真停顿是 0）；收紧后 gap 才是真停顿，句界也不会落在词中间。
                if bool(cfg.get_path("mtd.align_tighten_to_words", False)):
                    moved = tighten_to_words(segs, seg_words)
                    text_stats["tightened"] = moved
                    log.info("段边界按字时间收紧: %d / %d 段改动", moved, len(segs))
                # 换人边界按停顿重对齐（P2 切分修正③）。MTD 的换人边界有 ±0.1–0.5 s
                # 误差，落在连续语音里时边界处的 1–2 个字漏给对面（「男同|学」
                # 「非|常棒」）。在字级停顿证据下把边界滑到最近的 ≥0.15 s 停顿上
                # 并重新分发两侧的字；找不到停顿就弃权保持原状。只动边界不改
                # 标签判定，CER 逐字不变。
                if bool(cfg.get_path("mtd.align_snap_boundary", False)):
                    snap = snap_label_boundaries(
                        segs, seg_words,
                        window_s=float(cfg.get_path("mtd.snap_window_s", 0.8)),
                        min_gap_s=float(cfg.get_path("mtd.snap_min_gap_s", 0.15)),
                        boundary_gap_s=float(cfg.get_path("mtd.snap_boundary_gap_s", 0.05)),
                        max_move_words=int(cfg.get_path("mtd.snap_max_move_words", 4)),
                    )
                    text_stats["snap"] = snap.to_dict()
                    log.info(
                        "换人边界按停顿重对齐: 检查 %d 处，滑动 %d 处（移动 %d 字），"
                        "已在停顿 %d，无合规停顿 %d，字序交错 %d",
                        snap.boundaries, snap.moved, snap.words_moved,
                        snap.at_gap, snap.no_gap, snap.interleaved,
                    )
                # 帧级复核（P2 切分修正④）：停顿证据不够（接读字级时间首尾相接）时，
                # 用 Nemotron 的 8 路帧级概率逐字投票裁决边界字归属。需要
                # overlap.backend=nemotron（概率缓存在 diarizer 里，后面重叠统计
                # 复用同一次推理，不多花 24 s）。失败/证据不足一律保持原状。
                if bool(cfg.get_path("mtd.snap_nemotron", False)) and seg_words:
                    try:
                        from ..speaker.overlap import build_overlap

                        det = build_overlap(cfg)
                        if getattr(det, "name", "") != "nemotron":
                            log.warning(
                                "snap_nemotron 需要 overlap.backend=nemotron，当前 %s，跳过",
                                getattr(det, "name", "?"),
                            )
                        else:
                            diar = det._ensure()
                            with timer() as t_n:
                                probs8, _ = diar.frame_probs(audio, sr)
                            snap2 = snap_label_boundaries_nemotron(
                                segs, seg_words, probs8,
                                frame_step=0.01,
                                window_s=float(cfg.get_path("mtd.snap_nemotron_window_s", 1.0)),
                                ref_s=float(cfg.get_path("mtd.snap_nemotron_ref_s", 1.5)),
                                guard_s=float(cfg.get_path("mtd.snap_nemotron_guard_s", 0.15)),
                                min_conf=float(cfg.get_path("mtd.snap_nemotron_min_conf", 0.10)),
                                max_move_words=int(cfg.get_path("mtd.snap_max_move_words", 4)),
                                ref_ext_s=float(cfg.get_path("mtd.snap_nemotron_ref_ext_s", 1.5)),
                                active_thresh=float(cfg.get_path("mtd.snap_nemotron_active_thresh", 0.5)),
                                prox_s=float(cfg.get_path("mtd.snap_nemotron_prox_s", 0.5)),
                                max_absorb=int(cfg.get_path("mtd.snap_nemotron_max_absorb", 2)),
                            )
                            text_stats["snap_nemotron"] = snap2.to_dict()
                            log.info(
                                "换人边界帧级复核(Nemotron): 检查 %d 处，移动 %d 处（移动 %d 字），"
                                "投票一致 %d，证据不足 %d，字序交错 %d（%.1f s）",
                                snap2.boundaries, snap2.moved, snap2.words_moved,
                                snap2.agree, snap2.no_evidence, snap2.interleaved,
                                t_n["elapsed"],
                            )
                    except Exception as exc:  # 边界复核是锦上添花，失败不拖垮整课
                        log.warning("Nemotron 边界复核不可用，保持原状: %s", exc)
                # 词完整性修复（P2 切分修正⑤）：边界把一个词切成两半（「非|常棒」
                # 「老|师好」）——这类边界本来就落在停顿上（③ 不动）、帧级证据又被
                # 轻声拖尾带偏（④ 判不了）。jieba 找到被切断的词，把 ≤2 字的左尾
                # 碎片并给后一人；前一人句子必须以标点收尾才动手（挡真换人同形字）。
                if bool(cfg.get_path("mtd.repair_split_words", False)) and seg_words:
                    rep = repair_split_words(
                        segs, seg_words,
                        max_move_chars=int(cfg.get_path("mtd.repair_max_move_chars", 2)),
                    )
                    text_stats["repair_words"] = rep.to_dict()
                    log.info(
                        "换人边界词完整性修复: 检查 %d 处，修复 %d 处（移动 %d 字），"
                        "未切词 %d，守卫弃权 %d",
                        rep.boundaries, rep.repaired, rep.chars_moved,
                        rep.no_split, rep.skipped,
                    )
            timings["text_align_s"] = round(t["elapsed"], 3)
            text_stats["backend"] = "align"
            log.info("文本按字级时间戳重分配: 替换 %d 段、空段 %d、丢弃 %d 字（%.1f s）",
                     text_stats["replaced"], text_stats["kept"],
                     text_stats.get("dropped", 0), t["elapsed"])
    elif text_backend != "mtd" and segs:
        with timer() as t:
            if transcriber is not None:
                transcriber.unload()   # 8 GB 卡上先放掉 4.7 GB 再挂 ASR
            cfg.setdefault("asr", {})["backend"] = text_backend
            asr = build_asr(cfg)
            for seg in segs:
                lo = max(0, int(round(seg.start * sr)))
                hi = min(len(audio), int(round(seg.end * sr)))
                if hi - lo < int(0.12 * sr):
                    text_stats["empty"] += 1
                    continue
                try:
                    pieces = asr.transcribe(audio[lo:hi], sr, offset=0.0)
                except Exception as exc:  # 单段失败不拖垮整课
                    log.warning("ASR 重识别失败 %.2f–%.2f: %s", seg.start, seg.end, exc)
                    text_stats["kept"] += 1
                    continue
                new = "".join(p.text for p in pieces).strip()
                if new:
                    seg.text = new
                    text_stats["replaced"] += 1
                else:
                    text_stats["kept"] += 1
        timings["text_asr_s"] = round(t["elapsed"], 3)
        text_stats["backend"] = text_backend
        log.info("文本重识别(%s): 替换 %d 段、保留 %d 段（%.1f s）",
                 text_backend, text_stats["replaced"], text_stats["kept"], t["elapsed"])

    # ---------------- raw 原子：按"同角色"并回成句（P1c 第一层） ---------------- #
    if atoms_mode == "raw" and segs:
        n_atoms = len(segs)
        atoms = segs
        merged, groups = merge_labeled(
            atoms,
            gap_s=float(cfg.get_path("mtd.merge_gap_s", 0.35)),
            max_utterance_s=float(cfg.get_path("mtd.max_utterance_s", 25.0)),
            embs=embs,
            same_voice_cos=float(cfg.get_path("mtd.merge_same_voice_cos", 0.0)),
            same_voice_min_s=float(cfg.get_path("mtd.merge_same_voice_min_s", 0.6)),
        )
        if embs is not None:
            embs, margins = aggregate(atoms, embs, margins, groups)
        if seg_words:
            merged_words = []
            for idxs in groups:
                ws = [w for j in idxs if j < len(seg_words) for w in seg_words[j]]
                merged_words.append(sorted(ws, key=lambda x: float(x.get("start", 0.0))))
            seg_words = merged_words
        segs = split_long_segments(
            merged, max_chars=int(cfg.get_path("mtd.max_sentence_chars", 40))
        )
        if bool(cfg.get_path("mtd.absorb_punct", True)):
            before = len(segs)
            segs = absorb_punct_fragments(segs)
            seg_words = _words_by_span(segs, seg_words)
            if len(segs) != before:
                log.info("标点碎片回收: %d → %d 句", before, len(segs))
        log.info("raw 原子并句: %d → %d 句（同角色且 gap≤%.2f s）",
                 n_atoms, len(segs), float(cfg.get_path("mtd.merge_gap_s", 0.35)))
    # 只对"段内有 ≥0.4 s 停顿、且两半声纹分属不同角色"的段下手。文本按字边界
    # 分开，不重新识别，所以 CER 不变；改的只是行边界与角色。
    # raw 原子模式下这层已被"人边界来自 local_label"取代，不再叠加（避免两套逻辑打架）。
    resplit_stats = None
    if (
        segs
        and atoms_mode == "merged"
        and embs is not None
        and speaker_backend is not None
        and text_stats.get("backend") == "align"
        and bool(cfg.get_path("mtd.resplit", False))
    ):
        anchors = role_anchors(segs, embs)
        if len(anchors) < 2:
            log.warning("段内切分跳过：只找到 %d 个角色锚点", len(anchors))
        else:
            with timer() as t:
                rr = resplit_on_pause(
                    segs, seg_words, audio, sr, speaker_backend,
                    anchors=anchors, embs=embs, margins=margins,
                    min_pause_s=float(cfg.get_path("mtd.resplit_min_pause_s", 0.4)),
                    max_pause_s=float(cfg.get_path("mtd.resplit_max_pause_s", 4.0)),
                    min_half_s=float(cfg.get_path("mtd.resplit_min_half_s", 0.5)),
                    min_half_chars=int(cfg.get_path("mtd.resplit_min_half_chars", 3)),
                    min_cos=float(cfg.get_path("mtd.resplit_min_cos", 0.30)),
                    min_margin=float(cfg.get_path("mtd.resplit_min_margin", 0.08)),
                    max_depth=int(cfg.get_path("mtd.resplit_max_depth", 2)),
                )
            segs, embs, margins = rr.segs, rr.embs, rr.margins
            resplit_stats = rr.stats
            timings["resplit_s"] = round(t["elapsed"], 3)
            log.info(
                "段内二次切分: 候选 %d 段，切开 %d（%s），跳过 无停顿 %d / 同人 %d / 低置信 %d / 整段属另一人 %d（%.1f s）",
                resplit_stats.candidates, resplit_stats.split,
                resplit_stats.pairs or "-", resplit_stats.no_pause,
                resplit_stats.same_speaker, resplit_stats.low_conf,
                resplit_stats.both_other, t["elapsed"],
            )

    # ---------------- 构造 Utterance / Turn ---------------- #
    min_dur = float(cfg.get_path("mtd.min_seg_s", 0.25))
    particles = cfg.get_path("metrics.question_particles", None)
    prefixes = cfg.get_path("metrics.question_prefixes", None)
    utterances: list[Utterance] = []
    for k, s in enumerate(segs):
        if s.duration < min_dur or not s.text.strip():
            continue
        conf = float(margins[k]) if margins is not None and k < len(margins) else 1.0
        ws = seg_words[k] if k < len(seg_words) else []
        # 只在"字拼起来正好是本句文本"时才带上：split_long 之后的碎片时间按比例
        # 分配，与原始字表不再一一对应，宁可不写也不要写错的字级时间戳。
        if ws and "".join(str(w.get("text", "")) for w in ws).strip() != s.text.strip():
            ws = []
        utterances.append(
            Utterance(
                index=len(utterances),
                start=float(s.start),
                end=float(s.end),
                text=s.text.strip(),
                speaker=s.label or "spk1",
                confidence=1.0,
                is_question=is_question(s.text, particles, prefixes),
                speaker_conf=float(min(1.0, max(0.0, conf))) if margins is not None else 1.0,
                timestamp_source="mtd",
                words=list(ws),
            )
        )
    turns = turns_from_utterances(
        utterances, max_gap_s=float(cfg.get_path("mtd.turn_gap_s", 0.35))
    )
    metrics = compute_metrics(utterances, turns, duration, cfg)

    # ---------------- 重叠 / 抢话统计（可选，默认关） ---------------- #
    # 一直为 null 的抢话率在这里补上：用 Nemotron 帧级分人，**先分人再判重叠**
    # （两路同时过阈值），不是"任意两路同时激活"——空闲 slot 常驻 0.4，后者虚高 100 倍。
    # 只改统计，不动 utterances / turns，所以转录与 CER 不受影响。
    if bool(cfg.get_path("mtd.overlap_stats", False)):
        if sr != 16000:
            log.warning("重叠统计需要 16 kHz，当前 %d Hz，跳过", sr)
        else:
            from ..evaluate.overlap import overlap_stats as ov_stats
            from ..speaker.overlap import build_overlap, exclusive_durations

            with timer() as t_ov:
                detector = build_overlap(cfg)
                ov_regions = detector.detect(
                    audio, sr, turns=turns,
                    teacher=(metrics.get("summary") or {}).get("teacher"),
                )
            timings["overlap_s"] = round(t_ov["elapsed"], 3)
            summary = metrics.get("summary") or {}
            ex = exclusive_durations(turns, ov_regions, duration)
            per = ex.get("per_speaker_exclusive_s", {})
            teacher_id = summary.get("teacher")
            metrics["overlap"] = {
                "enabled": True,
                "backend": detector.spec.name,
                "stats": ov_stats(ov_regions, duration,
                                  float(summary.get("speech_duration_s") or 0.0)),
                "teaching": {
                    "speech_s": ex["speech_s"],
                    "overlap_s": ex["overlap_s"],
                    "overlap_ratio_of_speech": ex["overlap_ratio_of_speech"],
                    "teacher_exclusive_s": per.get(teacher_id, 0.0) if teacher_id else None,
                    "student_exclusive_s": round(
                        sum(v for k, v in per.items() if k != teacher_id), 2
                    ) if teacher_id else None,
                    "unattributable_s": ex["unattributable_s"],
                },
                "regions": [r.to_dict() for r in ov_regions],
                # "0 段" 不等于 "没有同时发声"：这里给未经最小时长过滤的帧级原始数。
                # 本课 2333 s 里两路同时 ≥0.5 的有 6 帧（0.06 s），达不到 0.1 s 的最小区间。
                "frames": getattr(detector, "last_frame_stats", None),
            }
            log.info("重叠统计: %d 段 / %.2f s（占语音 %.3f%%），抢话检测 %.1f s",
                     len(ov_regions), sum(r.duration for r in ov_regions),
                     float(metrics["overlap"]["teaching"]["overlap_ratio_of_speech"] or 0) * 100,
                     timings["overlap_s"])

    # ---------------- 产物 ---------------- #
    meta = {
        "audio": str(audio_path.resolve()),
        "pipeline": "mtd",
        "model": {
            "name": "MOSS-Transcribe-Diarize",
            "path": model,
            "window_s": transcriber.window_s,
            "overlap_s": transcriber.overlap_s,
            "n_windows": transcriber.n_windows,
            "n_splits": transcriber.n_splits,
            "hotwords": transcriber.hotwords,
        },
        "speaker_merge": report.to_dict() if report else {},
        "atoms": atoms_mode,
        "resplit": resplit_stats.to_dict() if resplit_stats else {},
        "speaker_backend": speaker_backend.spec.name if speaker_backend is not None else "none",
        "text_backend": text_stats,
        "n_raw_segments": len(raw),
        "n_utterances": len(utterances),
        "duration_s": duration,
        "peak_vram_mb": round(float(transcriber.peak_vram_mb), 1),
    }

    timeline = timeline_matrix(turns, duration, float(cfg.get_path("metrics.timeline_bins_s", 30.0)))
    paths = export_all(
        out_dir, utterances, metrics, meta, timeline=timeline,
        max_chars=int(cfg.get_path("asr.max_chars_per_cue", 32)),
    )
    if keep_raw:
        # 真原始段（合并前）单独落盘：--reuse 必须从这里复跑，不能拿合并后的段——
        # 合并段的 local_label 只保留了首片，再按"标签级多数"归并会把两个角色
        # 塌成一个（实测 274 段里只剩 13 段学生）。
        paths["mtd_raw"] = str(write_json(out_dir / "mtd_raw.json", {
            "segments": [s.to_dict() for s in raw],
        }))
        paths["mtd_segments"] = str(write_json(out_dir / "mtd_segments.json", {
            "segments": [s.to_dict() for s in segs],
            "merge": report.to_dict() if report else {},
        }))
    paths["diarization"] = str(write_rttm(out_dir / "diarization.rttm", turns))
    paths["config"] = str(write_json(out_dir / "config_used.json", cfg.to_dict()))
    paths["timeline"] = paths.get("timeline") or str(write_json(out_dir / "timeline.json", timeline))

    total = time.perf_counter() - started
    timings["total_s"] = round(total, 3)
    meta["timings"] = timings
    meta["rtf"] = round(total / duration, 4) if duration > 0 else 0.0
    write_json(out_dir / "metrics.json", {**metrics, "meta": meta})
    log.info("完成: %.1f s，RTF %.3f，%d 句 → %s", total, meta["rtf"], len(utterances), out_dir)

    return PipelineResult(
        audio_path=str(audio_path),
        duration_s=duration,
        turns=turns,
        utterances=utterances,
        metrics=metrics,
        quality={"speaker_merge": meta["speaker_merge"]},
        timings=timings,
        meta=meta,
        paths=paths,
        out_dir=str(out_dir),
        segments=[],
        original_utterances=utterances,
        original_turns=turns,
        optimized_utterances=utterances,
        optimized_turns=turns,
    )


__all__ = ["run_mtd_pipeline"]

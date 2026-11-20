"""后端注册表：把"用哪个模型"从代码分支变成配置项。

解析顺序：

    1. 读 ``backends:`` 段（NEXT.md 三.9 的配置形态）；
    2. 与旧键（``vad.backend`` / ``asr.backend`` / ``speaker.backend`` …）合并，
       旧键作为默认值，``backends.*.name`` 优先；
    3. 归一化写回配置，再构造各后端——这样所有旧脚本和旧配置不改也能跑；
    4. 汇总能力，交给 pipeline 做显式下传（没有词级时间戳就关掉精细切句）。

一次运行的所有后端都在 :class:`BackendBundle` 里，便于写进
``config_used.json`` 与 ``metrics.json``（含许可证、是否 mock、是否 fallback）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..alignment import build_aligner
from ..runtime.cache import ResultCache, hash_config
from ..speaker.overlap import DisabledOverlapDetector, build_overlap
from .asr import build_asr
from .base import BackendRecord, BackendSpec, BackendUnavailable
from .punctuation import build_punctuation
from .speaker import build_clustering, build_speaker
from .vad import build_vad


@dataclass
class BackendBundle:
    vad: Any
    asr: Any
    speaker: Any
    clustering: Any
    punctuation: Any
    alignment: Any
    overlap: Any
    cache: ResultCache
    config_hash: str
    fallbacks: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- 描述 ------------------------------------------------------------- #
    def records(self) -> list[BackendRecord]:
        items = [
            ("vad", self.vad), ("asr", self.asr), ("speaker", self.speaker),
            ("clustering", self.clustering), ("punctuation", self.punctuation),
            ("overlap", self.overlap),
        ]
        if self.alignment is not None:
            items.append(("alignment", self.alignment))
        out = []
        for kind, instance in items:
            spec = getattr(instance, "spec", None)
            if spec is None:
                continue
            out.append(BackendRecord(kind=kind, name=spec.name, spec=spec, instance=instance))
        return out

    def describe(self) -> dict:
        return {
            "backends": {r.kind: r.spec.to_dict() for r in self.records()},
            "config_hash": self.config_hash,
            "fallbacks": list(self.fallbacks),
            "notes": list(self.notes),
            "simulated": any(r.spec.simulated for r in self.records()),
            "capabilities": self.capabilities(),
        }

    def capabilities(self) -> dict:
        asr_spec: BackendSpec = self.asr.spec
        word_ts = bool(asr_spec.supports_word_timestamps)
        overlap_on = not isinstance(self.overlap, DisabledOverlapDetector)
        caps = {
            "word_timestamps": word_ts,
            "alignment": getattr(self.alignment, "name", "disabled") if self.alignment else "disabled",
            "alignment_word_timestamps": bool(
                self.alignment is not None
                and getattr(getattr(self.alignment, "spec", None), "supports_word_timestamps", False)
            ),
            "streaming": bool(asr_spec.supports_streaming and getattr(self.vad.spec, "supports_streaming", False)),
            "batching": bool(asr_spec.supports_batching),
            "overlap_metrics": overlap_on,
            "punctuation": self.punctuation.spec.name,
        }
        caps["fine_split_at_turn"] = word_ts
        caps["reasons"] = {}
        if not word_ts:
            caps["reasons"]["fine_split_at_turn"] = (
                f"ASR 后端 {asr_spec.name} 不提供词级时间戳，跨角色精细切句已禁用"
            )
        if not overlap_on:
            caps["reasons"]["overlap_metrics"] = "重叠检测未启用，相关指标输出 null"
        if not caps["streaming"]:
            caps["reasons"]["streaming"] = (
                "ASR 或 VAD 无流式能力，不得声明支持实时处理"
            )
        return caps


def _norm_name(value: Any) -> str:
    return str(value or "").strip().lower()


def _apply_backend_overrides(cfg) -> None:
    """把 ``backends:`` 段归一化写回旧键，构造器只认一套键。

    命令行 ``--set`` 覆盖过的键优先：否则 ``--set asr.backend=whisper``
    会被 ``backends.asr.name=paraformer`` 悄悄改回去，实验组别静默失效。
    """
    section = cfg.get_path("backends", {}) or {}
    if not isinstance(section, dict):
        return
    overridden = set(cfg.get("_overrides") or [])
    explicit = set(cfg.get("_file_keys") or [])

    def allowed(*keys: str) -> bool:
        """该键是否允许被 ``backends.*`` 段改写。

        不允许的两种情况：

        1. 命令行 ``--set`` 过 —— 覆盖优先级最高；
        2. 实验配置文件里显式写过**旧键**（如 ``overlap.name``）却没写
           ``backends.*`` —— 文件里的具体设置比 base.yaml 的后端别名更可信。
           若文件本身只写了 ``backends.*``，则照常生效（它才是这一层的入口）。
        """
        if any(k in overridden for k in keys):
            return False
        legacy = [k for k in keys if not k.startswith("backends.")]
        return not any(k in explicit for k in legacy)

    def block(kind: str) -> dict:
        raw = section.get(kind) or {}
        return raw if isinstance(raw, dict) else {}

    # VAD
    vad_block = block("vad")
    if _norm_name(vad_block.get("name")) and allowed("vad.backend", "backends.vad.name"):
        cfg.setdefault("vad", {})["backend"] = _norm_name(vad_block["name"])
    if vad_block.get("model") and allowed("vad.fsmn_model"):
        cfg.setdefault("vad", {})["fsmn_model"] = str(vad_block["model"])

    # ASR
    asr_block = block("asr")
    asr_name = _norm_name(asr_block.get("name"))
    if asr_name and allowed("asr.backend", "backends.asr.name"):
        cfg.setdefault("asr", {})["backend"] = asr_name
    if asr_block.get("model") and allowed("asr.paraformer_model", "asr.whisper_model"):
        if asr_name == "whisper":
            cfg.setdefault("asr", {})["whisper_model"] = str(asr_block["model"])
        elif asr_name == "sensevoice":
            cfg.setdefault("asr", {})["sensevoice_model"] = str(asr_block["model"])
        else:
            cfg.setdefault("asr", {})["paraformer_model"] = str(asr_block["model"])

    # 声纹
    spk_block = block("speaker")
    if _norm_name(spk_block.get("name")) and allowed("speaker.backend", "backends.speaker.name"):
        cfg.setdefault("speaker", {})["backend"] = _norm_name(spk_block["name"])
    if spk_block.get("model") and allowed("speaker.campplus_model"):
        cfg.setdefault("speaker", {})["campplus_model"] = str(spk_block["model"])

    # 标点
    punc_block = block("punctuation")
    if punc_block.get("name") and allowed("punctuation.name", "backends.punctuation.name"):
        cfg.setdefault("punctuation", {})["name"] = _norm_name(punc_block["name"])
    if punc_block.get("model") and allowed("punctuation.model", "asr.punc_model"):
        cfg.setdefault("punctuation", {})["model"] = str(punc_block["model"])
        cfg.setdefault("asr", {})["punc_model"] = str(punc_block["model"])

    # 对齐
    align_block = block("alignment")
    if _norm_name(align_block.get("name")) and allowed("alignment.backend", "backends.alignment.name"):
        cfg.setdefault("alignment", {})["backend"] = _norm_name(align_block["name"])
    if align_block.get("model") and allowed("alignment.model"):
        cfg.setdefault("alignment", {})["model"] = str(align_block["model"])

    # 重叠
    ov_block = block("overlap")
    if _norm_name(ov_block.get("name")) and allowed("overlap.name", "backends.overlap.name"):
        cfg.setdefault("overlap", {})["name"] = _norm_name(ov_block["name"])
    if ov_block.get("model") and allowed("overlap.model"):
        cfg.setdefault("overlap", {})["model"] = str(ov_block["model"])


def resolve_backends(cfg, *, script: Sequence[dict] | None = None,
                     sample_rate: int | None = None) -> BackendBundle:
    """构造本次运行的全部后端。"""
    _apply_backend_overrides(cfg)
    sr = int(sample_rate or cfg.get_path("io.sample_rate", 16000))

    vad = build_vad(_norm_name(cfg.get_path("vad.backend", "energy")), cfg)
    asr = build_asr(cfg, script=script)
    speaker = build_speaker(cfg, sr)
    clustering = build_clustering(cfg)
    punctuation = build_punctuation(cfg, asr.spec)
    alignment = build_aligner(cfg)
    overlap = build_overlap(cfg)

    cache_cfg = cfg.get_path("runtime.cache", {}) or {}
    cache = ResultCache(
        cache_cfg.get("dir") if isinstance(cache_cfg, dict) else None,
        enabled=bool(cache_cfg.get("enabled", False)) if isinstance(cache_cfg, dict) else False,
    )

    bundle = BackendBundle(
        vad=vad, asr=asr, speaker=speaker, clustering=clustering,
        punctuation=punctuation, alignment=alignment, overlap=overlap,
        cache=cache,
        config_hash=hash_config(cfg.to_dict()),
    )

    if asr.spec.simulated and not bool(cfg.get_path("asr.allow_mock", False)):
        raise BackendUnavailable(
            "asr", "mock", "模拟后端不得进入正式运行（asr.allow_mock=false）",
            "改用真实后端，或仅在联调时显式设 asr.allow_mock=true",
        )

    bundle.notes.extend(_capability_notes(bundle, cfg))
    return bundle


def _capability_notes(bundle: BackendBundle, cfg) -> list[str]:
    """把"因为能力不足而被自动关掉的功能"写成可审计的说明。"""
    notes: list[str] = []
    caps = bundle.capabilities()
    if not caps["word_timestamps"]:
        if bool(cfg.get_path("metrics.split_at_turn", True)):
            notes.append("metrics.split_at_turn 因 ASR 无词级时间戳被强制关闭")
        if bool(cfg.get_path("speaker.resegment.enabled", True)):
            notes.append("speaker.resegment 因 ASR 无词级时间戳被强制关闭")
        if bundle.alignment is not None:
            notes.append(
                "ASR 无原生词级时间戳；对齐层可补词级边界，但精细切句仍按保守策略关闭"
            )
    if bundle.alignment is None and bool(cfg.get_path("alignment.enabled", False)):
        notes.append("alignment.enabled=true 但后端为 none/disabled，本次未对齐")
    return notes

"""配置加载与校验。

设计约束（PLAN 第 10 章第 2 条）：所有可调参数集中在 configs/*.yaml，
代码内不出现硬编码阈值。配置以 base.yaml 为默认值，实验配置只需写出差异项。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
BASE_CONFIG = CONFIG_DIR / "base.yaml"


class Cfg(dict):
    """支持属性访问与深合并的配置字典。"""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(f"配置项不存在: {item}") from exc
        return Cfg(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """按 "a.b.c" 取值。"""
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def to_dict(self) -> dict:
        return copy.deepcopy(dict(self))


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并：override 覆盖 base，dict 逐层合并，list 整体替换。"""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射: {path}")
    return data


def _flatten_keys(data: dict, prefix: str = "") -> set[str]:
    """把嵌套配置展开成 ``a.b.c`` 形式的叶子键集合。"""
    out: set[str] = set()
    for key, value in (data or {}).items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out |= _flatten_keys(value, f"{dotted}.")
        else:
            out.add(dotted)
    return out


def load_config(path: str | Path | None = None, overrides: Iterable[str] | None = None) -> Cfg:
    """加载配置。

    Args:
        path: 实验配置文件；缺省时仅使用 base.yaml。
        overrides: 形如 ``["chunking.strategy=fixed", "asr.backend=mock"]`` 的覆盖项，
            便于命令行临时改变单个参数而不新增配置文件。

    Returns:
        Cfg：与 base.yaml 深合并后的最终配置。
    """
    base = _load_yaml(BASE_CONFIG)
    file_keys: set[str] = set()
    if path is not None:
        experiment = _load_yaml(Path(path))
        base = deep_merge(base, experiment)
        # 实验配置里**显式写出**的叶子键要做记录：它们比 base.yaml 的
        # backends.* 段更具体，不能被归一化悄悄改回去（E8 的
        # overlap.name=heuristic 就曾被 backends.overlap.name=disabled 吞掉）。
        file_keys = _flatten_keys(experiment)
    overridden: list[str] = []
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key=value: {item}")
        key, raw = item.split("=", 1)
        key = key.strip()
        _set_dotted(base, key, _parse_scalar(raw.strip()))
        overridden.append(key)
    # 命令行覆盖必须压过 backends.* 段，否则 --set asr.backend=whisper 会被
    # backends.asr.name 悄悄改回去（这类"静默不听配置"的坑排查代价极高）。
    base["_overrides"] = overridden
    base["_file_keys"] = sorted(file_keys)
    cfg = Cfg(base)
    _restore_yaml_bool_words(cfg)
    validate(cfg)
    return cfg


#: YAML 1.1 把 on/off/yes/no 当布尔，`reasoning_effort=off` 会被读成 False。
#: 对枚举里本来就有这些词的键，把布尔值还原回字面量，避免"写 off 反而不合法"。
_BOOL_WORDS = {True: ("on", "yes", "true"), False: ("off", "no", "false")}


def _restore_yaml_bool_words(cfg: Cfg) -> None:
    for key, allowed in _ENUMS.items():
        value = cfg.get_path(key)
        if isinstance(value, bool):
            for word in _BOOL_WORDS[value]:
                if word in allowed:
                    _set_dotted(cfg, key, word)
                    break


def _parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
_ENUMS = {
    "vad.backend": {"energy", "fsmn", "silero"},
    "chunking.strategy": {"adaptive", "fixed"},
    "speaker.backend": {"mfcc", "campplus"},
    "speaker.clustering.method": {"ahc"},
    "enhance.mode": {"none", "full", "gated"},
    "asr.backend": {"mock", "paraformer", "qwen3_asr", "whisper", "sensevoice"},
    "asr.precision": {"fp32", "fp16", "int8", "int8_float16"},
    "metrics.teacher_role": {"auto", "spk1", "none"},
    "alignment.backend": {"asr_timestamp", "acoustic", "ctc_wav2vec2", "none", "disabled"},
    "overlap.name": {"disabled", "none", "heuristic", "nemotron", "pyannote"},
    "punctuation.name": {"rule", "ct_punc", "none", None},
    # 语义校正：provider 只允许显式列出的几种，未知值直接报错而不是静默变 mock
    "semantic.provider": {"mock", "openai", "openai_compatible", "none"},
    "semantic.text_mode": {"cleaned", "original"},
    # 思考强度：取值显式枚举，避免把 "middle"/"max" 这类手误静默当成 off
    "semantic.reasoning_effort": {"off", "low", "medium", "high"},
    "semantic.reasoning_style": {"auto", "openai", "deepseek", "qwen", "vllm", "none"},
    "semantic.response_format": {"json_object", "none"},
    "semantic.correction_strength": {"conservative", "balanced", "aggressive", "maximal"},
}


def validate(cfg: Cfg) -> None:
    """在跑长任务之前尽早暴露配置错误。"""
    problems: list[str] = []
    for key, allowed in _ENUMS.items():
        value = cfg.get_path(key)
        if value not in allowed:
            problems.append(f"{key}={value!r} 不在允许集合 {sorted(allowed)} 内")

    lo = float(cfg.get_path("chunking.min_chunk_s", 0))
    hi = float(cfg.get_path("chunking.max_chunk_s", 0))
    if not 0 < lo < hi:
        problems.append(f"分块时长约束非法: min_chunk_s={lo}, max_chunk_s={hi}")
    if float(cfg.get_path("chunking.fixed_window_s", 1)) <= 0:
        problems.append("chunking.fixed_window_s 必须为正")
    if not 0 < float(cfg.get_path("speaker.clustering.distance_threshold", 0.5)) <= 2:
        problems.append("speaker.clustering.distance_threshold 应在 (0, 2] 内（余弦距离）")
    if int(cfg.get_path("speaker.n_mels", 40)) < int(cfg.get_path("speaker.n_mfcc", 20)):
        problems.append("n_mels 必须不小于 n_mfcc")
    if int(cfg.get_path("io.sample_rate", 16000)) <= 0:
        problems.append("io.sample_rate 必须为正")
    if not 0.0 <= float(cfg.get_path("alignment.min_confidence", 0.25)) <= 1.0:
        problems.append("alignment.min_confidence 应在 [0,1] 内")
    if float(cfg.get_path("alignment.max_shift_s", 0.8)) <= 0:
        problems.append("alignment.max_shift_s 必须为正（限幅半径）")
    if int(cfg.get_path("runtime.asr_batch.size", 4)) <= 0:
        problems.append("runtime.asr_batch.size 必须为正")
    # 语义校正：阈值越界会让"是否自动应用"失去意义，提前拦下
    for key in ("semantic.min_confidence", "semantic.auto_apply_threshold",
                "semantic.max_clean_delete_ratio"):
        value = float(cfg.get_path(key, 0.0))
        if not 0.0 <= value <= 1.0:
            problems.append(f"{key}={value} 应在 [0,1] 内")
    if int(cfg.get_path("semantic.max_context_segments", 60)) <= 0:
        problems.append("semantic.max_context_segments 必须为正")
    if float(cfg.get_path("semantic.split_min_part_s", 0.4)) <= 0:
        problems.append("semantic.split_min_part_s 必须为正")
    if int(cfg.get_path("semantic.reasoning_budget_tokens", 0)) < 0:
        problems.append("semantic.reasoning_budget_tokens 不能为负（0 表示用档位预设）")
    if float(cfg.get_path("semantic.temperature", 0.0)) < 0:
        problems.append("semantic.temperature 不能为负")
    if problems:
        raise ValueError("配置校验失败:\n  - " + "\n  - ".join(problems))


def describe(cfg: Cfg) -> dict:
    """抽取与实验结论相关的关键配置，写入 metrics.json 便于追溯。"""
    keys = [
        "vad.backend",
        "chunking.strategy",
        "chunking.min_chunk_s",
        "chunking.max_chunk_s",
        "chunking.fixed_window_s",
        "chunking.fixed_hop_s",
        "speaker.backend",
        "speaker.clustering.hierarchical",
        "speaker.clustering.distance_threshold",
        "speaker.clustering.short_assign_threshold",
        "speaker.recluster.enabled",
        "speaker.recluster.switch_margin",
        "speaker.resegment.enabled",
        "speaker.resegment.switch_margin",
        "enhance.mode",
        "enhance.snr_threshold_db",
        "asr.backend",
        "asr.sentence_pause_s",
        "asr.punct_pause_s",
        "metrics.teacher_role",
        "metrics.split_at_turn",
        "metrics.self_question_filter",
        "metrics.min_sentence_chars",
        "metrics.self_question_gap_s",
        # 新增：对齐 / 重叠 / 后端 / 运行时
        "backends.vad.name",
        "backends.speaker.name",
        "backends.asr.name",
        "backends.punctuation.name",
        "backends.alignment.name",
        "backends.overlap.name",
        "alignment.enabled",
        "alignment.backend",
        "alignment.min_confidence",
        "alignment.fallback_to_asr_timestamp",
        "overlap.name",
        "punctuation.name",
        "asr.precision",
        "asr.allow_mock",
        "runtime.cache.enabled",
        "runtime.asr_batch.enabled",
        "runtime.asr_batch.size",
        # 语义校正（两轮 LLM）
        "semantic.enabled",
        "semantic.provider",
        "semantic.model",
        "semantic.first_pass_enabled",
        "semantic.second_pass_enabled",
        "semantic.min_confidence",
        "semantic.max_context_segments",
        "semantic.auto_apply_threshold",
        "semantic.text_mode",
        "semantic.correction_strength",
        # 思考强度只记档位与风格；base_url / api_key_env 是端点与变量名，不入摘要
        "semantic.reasoning_effort",
        "semantic.reasoning_style",
        "semantic.response_format",
        "semantic.prompt_dump_dir",
    ]
    return {k: cfg.get_path(k) for k in keys}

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
    if path is not None:
        base = deep_merge(base, _load_yaml(Path(path)))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key=value: {item}")
        key, raw = item.split("=", 1)
        _set_dotted(base, key.strip(), _parse_scalar(raw.strip()))
    cfg = Cfg(base)
    validate(cfg)
    return cfg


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
    "vad.backend": {"energy", "fsmn"},
    "chunking.strategy": {"adaptive", "fixed"},
    "speaker.backend": {"mfcc", "campplus"},
    "speaker.clustering.method": {"ahc"},
    "enhance.mode": {"none", "full", "gated"},
    "asr.backend": {"mock", "paraformer", "whisper", "sensevoice"},
    "metrics.teacher_role": {"auto", "spk1", "none"},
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
    ]
    return {k: cfg.get_path(k) for k in keys}

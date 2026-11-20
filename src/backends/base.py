"""统一模型后端的公共契约。

设计目标（NEXT.md 第三项改进）：

1. VAD / ASR / 标点 / 强制对齐 / 声纹嵌入 / 聚类 / 重叠检测各有一套接口，
   但都用同一份 :class:`BackendSpec` 描述能力与许可证；
2. ``pipeline.py`` 里不允许出现"哪个模型走哪条分支"的硬编码，全部由配置解析；
3. 能力不足必须显式下传（没有词级时间戳就不能开跨角色精细切句），
   而不是让下游拿到一个看起来正常的空结果；
4. 请求真实模型但依赖/权重缺失时直接报错并给出安装或下载提示，
   **禁止静默回退到 mock**（NEXT.md 六.7 / 七.7）。

``simulated`` 字段是 mock 的唯一标识：任何进入报告的数值都要先检查它。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable


class BackendUnavailable(RuntimeError):
    """请求了真实后端，但依赖或权重不可用。

    Args:
        kind: 后端类型（vad / asr / speaker / alignment / overlap / punctuation）。
        name: 配置里指定的后端名。
        reason: 缺什么（依赖、权重、设备）。
        hint: 给出可执行的补救命令，报告里会原样展示。
    """

    def __init__(self, kind: str, name: str, reason: str, hint: str = "") -> None:
        self.kind = kind
        self.name = name
        self.reason = reason
        self.hint = hint
        message = f"[{kind}:{name}] {reason}"
        if hint:
            message += f"\n  补救办法: {hint}"
        super().__init__(message)


class CapabilityError(RuntimeError):
    """下游请求了后端不具备的能力。"""


@dataclass(frozen=True)
class BackendSpec:
    """后端能力与来源描述，写入 config_used.json / metrics.json。"""

    kind: str
    name: str
    version: str
    device: str
    supported_sample_rates: tuple[int, ...]
    supports_word_timestamps: bool
    supports_streaming: bool
    supports_batching: bool
    license: str
    model: str = ""
    simulated: bool = False
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def supports(self, sample_rate: int) -> bool:
        return int(sample_rate) in {int(s) for s in self.supported_sample_rates}

    def require_sample_rate(self, sample_rate: int) -> None:
        if not self.supports(sample_rate):
            raise CapabilityError(
                f"{self.kind}:{self.name} 不支持 {sample_rate} Hz，"
                f"可选 {list(self.supported_sample_rates)}"
            )

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "name": self.name,
            "version": self.version,
            "device": self.device,
            "supported_sample_rates": list(self.supported_sample_rates),
            "supports_word_timestamps": self.supports_word_timestamps,
            "supports_streaming": self.supports_streaming,
            "supports_batching": self.supports_batching,
            "license": self.license,
            "model": self.model,
            "simulated": self.simulated,
            "notes": self.notes,
            **({"extra": self.extra} if self.extra else {}),
        }


@runtime_checkable
class ModelBackend(Protocol):
    """所有后端的公共最小接口：必须自报能力。"""

    spec: BackendSpec


@dataclass
class BackendRecord:
    """解析结果里的一条记录，便于统一落盘。"""

    kind: str
    name: str
    spec: BackendSpec
    instance: Any = None


def describe_specs(records: Sequence[BackendRecord]) -> dict[str, dict]:
    return {r.kind: r.spec.to_dict() for r in records}

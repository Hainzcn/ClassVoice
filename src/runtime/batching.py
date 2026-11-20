"""批处理工具与显存/资源追踪。

批处理只做一件事：把"逐块调用"改成"分组调用"，同时保证

    * 输出顺序与输入顺序严格一致；
    * 某批失败时自动退回逐块，不让整节课失败（但会在 meta 里记一次 fallback）；
    * 不做任何跨块的状态共享——接缝去重、全局时间轴仍由上层负责。
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


def chunk_batches(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    size = max(1, int(size))
    return [items[i:i + size] for i in range(0, len(items), size)]


def run_batched(
    batched_call: Callable[[Sequence[Any]], list[Any]] | None,
    single_call: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    batch_size: int = 1,
) -> tuple[list[Any], dict]:
    """优先批量，失败退回逐条。返回 (结果列表, 统计)。"""
    stats = {"enabled": bool(batched_call is not None and int(batch_size) > 1),
             "batch_size": int(batch_size), "n_items": len(items),
             "n_batches": 0, "n_single": 0, "fallbacks": 0}
    if not items:
        return [], stats
    if batched_call is None or batch_size <= 1:
        stats["n_single"] = len(items)
        return [single_call(x) for x in items], stats

    out: list[Any] = []
    for batch in chunk_batches(items, batch_size):
        try:
            result = batched_call(batch)
            if len(result) != len(batch):
                raise RuntimeError(f"批量返回长度 {len(result)} != 输入 {len(batch)}")
            out.extend(result)
            stats["n_batches"] += 1
        except Exception:
            out.extend(single_call(x) for x in batch)
            stats["n_single"] += len(batch)
            stats["fallbacks"] += 1
    return out, stats


# --------------------------------------------------------------------------- #
# 资源与显存
# --------------------------------------------------------------------------- #
@dataclass
class MemoryTracker:
    """采样峰值显存、GPU 利用率与 CPU 常驻内存。

    显存在推理前后各读一次 ``max_memory_allocated``；GPU 利用率用一个轻量
    后台线程按 ``interval_s`` 采样（torch>=2.0 自带 ``torch.cuda.utilization``，
    没有 nvidia-smi 也能用）。
    """

    interval_s: float = 0.5
    peak_gpu_mb: float | None = None
    gpu_util_mean: float | None = None
    cpu_rss_mb: float | None = None
    _samples: list[float] = field(default_factory=list)
    _start: float = 0.0
    _active: bool = False

    def start(self) -> None:
        self._start = time.perf_counter()
        self._samples = []
        self._active = True
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                self._thread_start()
        except Exception:
            pass

    def _thread_start(self) -> None:
        import threading

        def loop() -> None:
            while self._active:
                util = _gpu_utilization()
                if util is not None:
                    self._samples.append(util)
                time.sleep(self.interval_s)

        threading.Thread(target=loop, daemon=True).start()

    def stop(self) -> dict:
        self._active = False
        try:
            import torch

            if torch.cuda.is_available():
                self.peak_gpu_mb = round(
                    torch.cuda.max_memory_allocated() / 1024 / 1024, 1
                )
        except Exception:
            self.peak_gpu_mb = None
        self.cpu_rss_mb = _cpu_rss_mb()
        self.gpu_util_mean = (
            round(float(np.mean(self._samples)), 2) if self._samples else None
        )
        return self.report()

    def report(self) -> dict:
        return {
            "peak_gpu_mb": self.peak_gpu_mb,
            "gpu_util_mean": self.gpu_util_mean,
            "gpu_util_samples": len(self._samples),
            "cpu_rss_mb": self.cpu_rss_mb,
            "wall_s": round(time.perf_counter() - self._start, 3) if self._start else None,
        }


def _gpu_utilization() -> float | None:
    try:
        import torch

        if hasattr(torch.cuda, "utilization") and torch.cuda.is_available():
            return float(torch.cuda.utilization())
    except Exception:
        pass
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    except Exception:
        return None


def _cpu_rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024, 1)
    except Exception:
        pass
    try:  # Windows 无 psutil 时用 ctypes 读 PeakWorkingSetSize
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return round(counters.WorkingSetSize / 1024 / 1024, 1)
    except Exception:
        return None


def release_models(*holders: Any) -> int:
    """释放后端持有的模型（按需加载的反向操作），返回释放的个数。"""
    n = 0
    for holder in holders:
        if holder is None:
            continue
        for attr in ("_model", "_bundle", "_onnx", "_pipeline"):
            if getattr(holder, attr, None) is not None:
                try:
                    setattr(holder, attr, None)
                    n += 1
                except Exception:
                    pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return n


def offload_to_cpu(holder: Any, attr: str = "_model") -> bool:
    """把 torch 模块移到 CPU（大模型的可选 offload）。"""
    module = getattr(holder, attr, None)
    if module is None or not hasattr(module, "to"):
        return False
    try:
        module.to("cpu")
        return True
    except Exception:
        return False

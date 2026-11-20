"""设备与版本探测工具：所有后端共用，避免各处重复 try/except。"""

from __future__ import annotations


def resolve_device(prefer: str = "auto") -> str:
    """把 ``auto`` 解析为具体设备；显式指定则原样返回。"""
    if prefer and prefer != "auto":
        return prefer
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def is_cuda(device: str) -> bool:
    return str(device).startswith("cuda")


def pkg_version(name: str, default: str = "unknown") -> str:
    """读取包版本，缺失时返回 default（不抛异常）。"""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return default


def torch_version() -> str:
    try:
        import torch

        return str(torch.__version__)
    except Exception:
        return "unavailable"


def cuda_version() -> str:
    try:
        import torch

        return str(torch.version.cuda) if torch.cuda.is_available() else "unavailable"
    except Exception:
        return "unavailable"

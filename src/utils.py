"""通用工具：日志、随机种子、计时、JSON/路径读写。"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
_LOG_FORMAT = "[%(asctime)s] %(levelname)-7s %(name)-18s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_CONFIGURED = False


def get_logger(name: str = "csr", log_file: str | Path | None = None) -> logging.Logger:
    """返回带统一格式的 logger；可选同时写入文件。"""
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
            stream = logging.StreamHandler(sys.stdout)
            stream.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
            root.addHandler(stream)
        _CONFIGURED = True

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        target = str(log_file.resolve())
        has_file = any(
            isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == target
            for h in logger.handlers
        )
        if not has_file:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
            logger.addHandler(fh)
    return logger


# --------------------------------------------------------------------------- #
# 随机性控制（PLAN 第 10 章第 3 条）
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """固定全局随机种子。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# 计时
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def timer() -> Iterator[dict]:
    """with timer() as t: ...  -> t["elapsed"] 秒。"""
    box: dict[str, float] = {"t0": time.perf_counter(), "elapsed": 0.0}
    try:
        yield box
    finally:
        box["elapsed"] = time.perf_counter() - box["t0"]


# --------------------------------------------------------------------------- #
# JSON / 路径
# --------------------------------------------------------------------------- #
def write_json(path: str | Path, obj: Any, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, default=_json_default)
    return path


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    """numpy 标量/数组的 JSON 回退。"""
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(name: str) -> str:
    """把文件名压成可用作目录名的短标识。"""
    stem = Path(name).stem
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in stem]
    return "".join(keep)[:60] or "audio"


def fmt_dur(seconds: float) -> str:
    """秒 -> HH:MM:SS.mmm"""
    if seconds < 0:
        seconds = 0.0
    hh = int(seconds // 3600)
    mm = int((seconds % 3600) // 60)
    ss = seconds % 60
    return f"{hh:02d}:{mm:02d}:{ss:06.3f}"


def fmt_srt_time(seconds: float) -> str:
    """秒 -> SRT 时间戳 HH:MM:SS,mmm"""
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    hh, ms = divmod(ms, 3_600_000)
    mm, ms = divmod(ms, 60_000)
    ss, ms = divmod(ms, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

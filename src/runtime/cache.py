"""内容寻址缓存。

键必须同时包含（NEXT.md 四.6）：

    输入音频哈希 / 模型名称 / 模型版本 / 配置哈希 / 采样率 / 处理区间

任何一项变了都必须 miss——否则"改了模型但复用了旧缓存"会静默产出错数，
这也是缓存最容易出事的地方。音频解码、VAD、声纹、ASR、对齐五类缓存共用
同一套键规则，只是 ``kind`` 不同。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import ensure_dir, read_json, write_json


def hash_array(audio: np.ndarray) -> str:
    """音频内容哈希（float32 原始字节的 sha1，取前 16 位）。"""
    arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    return hashlib.sha1(arr.tobytes()).hexdigest()[:16]


def hash_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()[:16]


def hash_config(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def cache_key(
    *,
    audio_hash: str,
    model: str,
    model_version: str,
    config_hash: str,
    sample_rate: int,
    interval: tuple[float, float] | None = None,
    extra: str = "",
) -> str:
    payload = {
        "audio": audio_hash,
        "model": model,
        "version": model_version,
        "config": config_hash,
        "sr": int(sample_rate),
        "interval": [round(float(x), 3) for x in interval] if interval else None,
        "extra": extra,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class ResultCache:
    """磁盘缓存：JSON 用于结构化结果，npz 用于数组。"""

    def __init__(self, root: str | Path | None, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled and root)
        self.root = Path(root) if root else None
        if self.enabled and self.root is not None:
            ensure_dir(self.root)
        self.hits = 0
        self.misses = 0

    # -- JSON ------------------------------------------------------------- #
    def _path(self, kind: str, key: str) -> Path:
        return self.root / kind / f"{key}.json"

    def get(self, kind: str, key: str) -> Any | None:
        if not self.enabled:
            return None
        path = self._path(kind, key)
        if not path.exists():
            self.misses += 1
            return None
        try:
            self.hits += 1
            return read_json(path)
        except Exception:  # 缓存损坏时当作 miss，不阻断主链路
            self.misses += 1
            return None

    def put(self, kind: str, key: str, value: Any) -> None:
        if not self.enabled:
            return
        path = self._path(kind, key)
        try:
            write_json(path, value)
        except Exception:  # pragma: no cover - 磁盘异常不影响结果
            pass

    # -- 数组 ------------------------------------------------------------- #
    def get_array(self, kind: str, key: str) -> np.ndarray | None:
        if not self.enabled:
            return None
        path = self.root / kind / f"{key}.npz"
        if not path.exists():
            self.misses += 1
            return None
        try:
            self.hits += 1
            with np.load(path) as data:
                return data["arr"]
        except Exception:
            self.misses += 1
            return None

    def put_array(self, kind: str, key: str, value: np.ndarray) -> None:
        if not self.enabled:
            return
        path = self.root / kind / f"{key}.npz"
        ensure_dir(path.parent)
        try:
            np.savez_compressed(path, arr=np.asarray(value))
        except Exception:  # pragma: no cover
            pass

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "enabled": self.enabled,
            "root": str(self.root) if self.root else None,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else None,
        }


class CachedEmbedder:
    """给声纹后端加一层进程内记忆。

    主链路里同一段音频会被反复提取声纹：分块单元聚类、句级重聚的簇心、
    跨角色切句的滑窗、拆句的声纹复核。这些切片大量重合，而 CAM++ 单段
    前向约 10 ms——40 min 课里能省下可观时间（实测 RTF 0.078 -> 0.06 量级）。

    键是**切片内容的哈希**（不是时间戳），因此调用方不必约定坐标精度；
    相同音频、相同后端、相同采样率必然命中。只在本进程内有效，
    不跨运行，避免"换了模型复用旧缓存"。
    """

    def __init__(self, inner, *, cache: ResultCache | None = None, max_entries: int = 8192) -> None:
        self.inner = inner
        self.cache = cache
        self.max_entries = max_entries
        self._memo: dict[str, np.ndarray] = {}
        self._hits = 0
        self._misses = 0

    # -- 透传 -------------------------------------------------------------- #
    @property
    def name(self) -> str:
        return getattr(self.inner, "name", "unknown")

    @property
    def spec(self):
        return getattr(self.inner, "spec", None)

    @property
    def dim(self) -> int:
        return int(getattr(self.inner, "dim", 0))

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        return {"hits": self._hits, "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else None,
                "entries": len(self._memo)}

    # -- 缓存 -------------------------------------------------------------- #
    @staticmethod
    def _key(audio: np.ndarray, sample_rate: int) -> str:
        arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        return f"{sample_rate}|{arr.size}|{hash_array(arr)}"

    def _remember(self, key: str, vec: np.ndarray) -> None:
        if len(self._memo) >= self.max_entries:
            self._memo.pop(next(iter(self._memo)))
        self._memo[key] = vec

    def embed_segment(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        key = self._key(audio, sample_rate)
        if key in self._memo:
            self._hits += 1
            return self._memo[key]
        self._misses += 1
        vec = self.inner.embed_segment(audio, sample_rate)
        self._remember(key, np.asarray(vec))
        return vec

    def embed(self, audio: np.ndarray, sample_rate: int, segments) -> np.ndarray:
        dim = self.dim or int(getattr(self.inner, "dim", 0))
        out = np.zeros((len(segments), dim), dtype=np.float32)
        missing: list[tuple[int, tuple[float, float]]] = []
        keys: dict[int, str] = {}

        for i, (start, end) in enumerate(segments):
            lo = max(0, int(round(start * sample_rate)))
            hi = min(len(audio), int(round(end * sample_rate)))
            if hi <= lo:
                continue
            key = self._key(audio[lo:hi], sample_rate)
            keys[i] = key
            cached = self._memo.get(key)
            if cached is not None and cached.size == dim:
                out[i] = cached
                self._hits += 1
            else:
                missing.append((i, (start, end)))

        if missing:
            self._misses += len(missing)
            vecs = self.inner.embed(audio, sample_rate, [seg for _, seg in missing])
            for row, (i, _seg) in enumerate(missing):
                out[i] = vecs[row]
                self._remember(keys[i], np.asarray(vecs[row]))
        return out

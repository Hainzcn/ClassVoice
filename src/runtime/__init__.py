"""运行时层：缓存、批处理、显存/资源管理。"""

from __future__ import annotations

from .batching import (
    MemoryTracker,
    chunk_batches,
    offload_to_cpu,
    release_models,
    run_batched,
)
from .cache import CachedEmbedder, ResultCache, cache_key, hash_array, hash_config, hash_file

__all__ = [
    "ResultCache", "CachedEmbedder", "cache_key", "hash_array", "hash_config", "hash_file",
    "MemoryTracker", "run_batched", "chunk_batches", "release_models", "offload_to_cpu",
]

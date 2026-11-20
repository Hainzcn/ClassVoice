"""声纹嵌入与聚类后端。

嵌入后端：mfcc（零依赖基线） / campplus（中文说话人验证，192 维）。
聚类后端：ahc（当前唯一实现，接口留好以便后续加谱聚类/K-Means）。

CAM++ 的批量路径用 FunASR 的列表输入，一次前向算多段——这是 NEXT.md
第四项"声纹嵌入可批量计算 / 句内滑窗改为批量提取"的落点。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..speaker.cluster import ClusterResult, cluster_speakers
from ..speaker.embed import CAMPPEmbedder, Embedder, MFCCEmbedder, l2_normalize
from .base import BackendSpec, BackendUnavailable, CapabilityError
from .device import pkg_version, resolve_device


class SpeakerBackendAdapter:
    """给嵌入器加上 ``spec`` 与批量接口。"""

    def __init__(self, inner: Embedder, spec: BackendSpec, *, batch_size: int = 8) -> None:
        self.inner = inner
        self.spec = spec
        self.batch_size = max(1, int(batch_size))

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def dim(self) -> int:
        return int(getattr(self.inner, "dim", 0))

    def embed_segment(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        return self.inner.embed_segment(audio, sample_rate)

    def embed(self, audio: np.ndarray, sample_rate: int,
              segments: Sequence[tuple[float, float]]) -> np.ndarray:
        self.spec.require_sample_rate(sample_rate)
        if isinstance(self.inner, CAMPPEmbedder) and len(segments) > 1:
            return self._embed_campp_batch(audio, sample_rate, segments)
        return self.inner.embed(audio, sample_rate, segments)

    # -- CAM++ 真批量 ------------------------------------------------------ #
    def _embed_campp_batch(self, audio: np.ndarray, sample_rate: int,
                           segments: Sequence[tuple[float, float]]) -> np.ndarray:
        from ..preprocess.audio import write_wav

        model = self.inner._ensure_model()
        out = np.zeros((len(segments), self.inner.dim), dtype=np.float32)
        min_len = int(self.inner.min_seg_s * sample_rate)

        valid: list[int] = []
        tmps: list[str] = []
        try:
            for i, (start, end) in enumerate(segments):
                lo = max(0, int(round(start * sample_rate)))
                hi = min(len(audio), int(round(end * sample_rate)))
                if hi - lo < min_len:
                    continue
                fd, path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                write_wav(path, audio[lo:hi], sample_rate)
                tmps.append(path)
                valid.append(i)
            if not tmps:
                return out
            # 按 batch_size 分桶，避免显存抖动
            for lo in range(0, len(tmps), self.batch_size):
                chunk_paths = tmps[lo:lo + self.batch_size]
                chunk_idx = valid[lo:lo + self.batch_size]
                result = model.generate(input=chunk_paths, output_emb=True)
                if isinstance(result, dict):
                    result = [result]
                for idx, item in zip(chunk_idx, result):
                    emb = item.get("spk_embedding") if isinstance(item, dict) else None
                    if emb is None:
                        continue
                    vec = np.asarray(
                        emb.detach().cpu().numpy() if hasattr(emb, "detach") else emb
                    ).reshape(-1)
                    out[idx] = l2_normalize(vec.astype(np.float64)).astype(np.float32)
            return out
        finally:
            for path in tmps:
                Path(path).unlink(missing_ok=True)


class ClusteringBackend:
    """聚类后端：当前只有 AHC，接口与能力描述已就位。"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.spec = BackendSpec(
            kind="clustering", name="ahc", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=True, license="MIT (scipy / 本项目实现)",
            model="agglomerative-average-cosine",
            notes="长段主聚类 + 短段二次分配 + 碎簇吸收",
        )

    def cluster(self, emb: np.ndarray, durations: np.ndarray) -> ClusterResult:
        cfg = self.cfg
        return cluster_speakers(
            emb,
            durations,
            distance_threshold=float(cfg.get_path("speaker.clustering.distance_threshold", 0.45)),
            max_speakers=int(cfg.get_path("speaker.clustering.max_speakers", 6)),
            linkage_method=cfg.get_path("speaker.clustering.linkage", "average"),
            hierarchical=bool(cfg.get_path("speaker.clustering.hierarchical", True)),
            long_seg_s=float(cfg.get_path("speaker.clustering.long_seg_s", 3.0)),
            short_assign_threshold=float(cfg.get_path("speaker.clustering.short_assign_threshold", 0.45)),
            merge_threshold=float(cfg.get_path("speaker.clustering.merge_threshold", 0.30)),
            min_speaker_ratio=float(cfg.get_path("speaker.clustering.min_speaker_ratio", 0.03)),
            min_speaker_s=float(cfg.get_path("speaker.clustering.min_speaker_s", 15.0)),
            absorb_sim=float(cfg.get_path("speaker.clustering.absorb_sim", 0.60)),
            tiny_cluster_s=float(cfg.get_path("speaker.clustering.tiny_cluster_s", 8.0)),
        )


def build_speaker(cfg, sample_rate: int) -> SpeakerBackendAdapter:
    name = cfg.get_path("speaker.backend", "mfcc")
    device = resolve_device(cfg.get_path("speaker.device", cfg.get_path("project.device", "auto")))
    batch_size = int(cfg.get_path("runtime.speaker_batch.size", 8))

    if name == "campplus":
        inner = CAMPPEmbedder(
            cfg.get_path("speaker.campplus_model"),
            sample_rate=int(sample_rate),
            min_seg_s=float(cfg.get_path("speaker.min_seg_s", 0.25)),
        )
        spec = BackendSpec(
            kind="speaker", name="campplus",
            version=f"funasr-{pkg_version('funasr')}", device=device,
            supported_sample_rates=(16000,),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=True,
            license="Apache-2.0 (FunASR)；CAM++ 权重为 ModelScope 模型许可，商用需确认",
            model=str(cfg.get_path("speaker.campplus_model")),
            notes="192 维；短段(<1.5 s)嵌入方差大，聚类侧有短段二次分配兜底",
        )
        return SpeakerBackendAdapter(inner, spec, batch_size=batch_size)

    if name == "mfcc":
        inner = MFCCEmbedder(
            n_mels=int(cfg.get_path("speaker.n_mels", 40)),
            n_mfcc=int(cfg.get_path("speaker.n_mfcc", 20)),
            sample_rate=int(sample_rate),
            n_fft=int(cfg.get_path("speaker.n_fft", 512)),
            win_ms=float(cfg.get_path("speaker.win_ms", 25.0)),
            hop_ms=float(cfg.get_path("speaker.hop_ms", 10.0)),
            min_seg_s=float(cfg.get_path("speaker.min_seg_s", 0.25)),
            use_cmn=bool(cfg.get_path("speaker.use_cmn", False)),
            use_delta=bool(cfg.get_path("speaker.use_delta", False)),
        )
        spec = BackendSpec(
            kind="speaker", name="mfcc", version="1.0.0", device="cpu",
            supported_sample_rates=(8000, 16000, 22050, 32000, 44100, 48000),
            supports_word_timestamps=False, supports_streaming=False,
            supports_batching=True, license="MIT (本项目自实现)",
            model=f"mfcc-supervector-{inner.dim}d",
            notes="MFCC 均值+标准差超矢量，L2 归一化；刻意不做 CMN（见 ARCHITECTURE 5.2）",
        )
        return SpeakerBackendAdapter(inner, spec, batch_size=batch_size)

    raise BackendUnavailable(
        "speaker", name, "未注册的声纹后端",
        "可选: mfcc / campplus（ECAPA 需自行提供 checkpoint 并注册）",
    )


def build_clustering(cfg) -> ClusteringBackend:
    method = cfg.get_path("speaker.clustering.method", "ahc")
    if method != "ahc":
        raise CapabilityError(f"聚类方法 {method} 尚未实现，当前仅支持 ahc")
    return ClusteringBackend(cfg)

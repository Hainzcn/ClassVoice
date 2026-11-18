"""M3 声纹嵌入。

两种后端：
    mfcc      MFCC 统计量超矢量（均值 + 标准差，L2 归一化），零额外依赖，
              作为说话人日志的离线基线；
    campplus  ModelScope CAM++ 中文说话人验证模型，用于正式实验。

两者对外接口一致，`get_embedder` 按配置返回，便于在 E2 中替换对照。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .features import logmel, mfcc, cmn

EPS = 1e-10


class Embedder:
    """声纹嵌入后端基类。"""

    name: str = "base"
    dim: int = 0
    min_seg_s: float = 0.25

    def embed_segment(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        raise NotImplementedError

    def embed(
        self,
        audio: np.ndarray,
        sample_rate: int,
        segments: Sequence[tuple[float, float]],
    ) -> np.ndarray:
        """对多个时间段批量求嵌入，返回 (n_segments, dim)。

        音频切片越界时按边界截断；有效时长不足 min_seg_s 的段返回零向量，
        由聚类阶段标记为无效（避免用不可靠嵌入污染簇心）。
        """
        out = np.zeros((len(segments), self.dim), dtype=np.float32)
        for i, (start, end) in enumerate(segments):
            lo = max(0, int(round(start * sample_rate)))
            hi = min(len(audio), int(round(end * sample_rate)))
            if hi - lo < int(self.min_seg_s * sample_rate):
                continue
            vec = self.embed_segment(audio[lo:hi], sample_rate)
            if vec is None:
                continue
            out[i] = vec.astype(np.float32)
        return out


def l2_normalize(mat: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=axis, keepdims=True)
    norm = np.maximum(norm, EPS)
    return mat / norm


class MFCCEmbedder(Embedder):
    """MFCC 统计量超矢量嵌入。

    取 MFCC 的 1~n 阶系数（丢弃 c0 能量项）在时间上的均值与标准差，
    拼接后 L2 归一化。刻意**不做**倒谱均值归一化（CMN）：CMN 会把
    时间均值清零，而均值正是声道谱包络的主要载体，实验证明开启 CMN 后
    同人/异人余弦相似度差距从 0.72 塌缩到 0.02，聚类完全失效。
    """

    name = "mfcc"

    def __init__(
        self,
        n_mels: int = 40,
        n_mfcc: int = 20,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_ms: float = 25.0,
        hop_ms: float = 10.0,
        min_seg_s: float = 0.25,
        use_cmn: bool = False,
        use_delta: bool = False,
    ) -> None:
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_ms = win_ms
        self.hop_ms = hop_ms
        self.min_seg_s = min_seg_s
        self.use_cmn = use_cmn
        self.use_delta = use_delta
        base = (n_mfcc - 1) * (2 if use_delta else 1)
        self.dim = 2 * base

    def embed_segment(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        lm = logmel(
            audio,
            sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            win_ms=self.win_ms,
            hop_ms=self.hop_ms,
        )
        if lm.shape[0] == 0:
            return np.zeros(self.dim, dtype=np.float32)
        feats = mfcc(lm, n_mfcc=self.n_mfcc)[:, 1:]          # 丢弃 c0
        if self.use_delta:
            from .features import delta as delta_fn

            feats = np.concatenate([feats, delta_fn(feats)], axis=1)
        if self.use_cmn:
            feats = cmn(feats)
        stats = np.concatenate([feats.mean(axis=0), feats.std(axis=0)])
        return l2_normalize(stats.astype(np.float64)).astype(np.float32)


class CAMPPEmbedder(Embedder):
    """CAM++ 声纹嵌入（FunASR 加载 ModelScope 权重）。

    实测 funasr 1.4.27：`AutoModel(model=...).generate(input=wav, output_emb=True)`
    返回 [{'spk_embedding': Tensor(1,192)}]，L2 归一化后可直接用于余弦聚类。
    注意不要用 modelscope 的 speaker_verification pipeline——那是"两段是否同人"
    的判决接口，输入单段会返回 'No similarity score output'。
    """

    name = "campplus"
    dim = 192

    def __init__(self, model_id: str, sample_rate: int = 16000, min_seg_s: float = 0.25) -> None:
        self.model_id = model_id
        self.sample_rate = sample_rate
        self.min_seg_s = min_seg_s
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from funasr import AutoModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    f"campplus 后端初始化失败（需要 funasr/torch）：{exc}"
                ) from exc
            device = "cpu"
            try:
                import torch

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                pass
            self._model = AutoModel(
                model=self.model_id, device=device,
                disable_update=True, disable_pbar=True, disable_log=True,
            )
        return self._model

    def embed_segment(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate != self.sample_rate:
            raise RuntimeError(f"CAM++ 需要 {self.sample_rate} Hz 输入，收到 {sample_rate}")
        from ..preprocess.audio import temp_wav

        model = self._ensure_model()
        with temp_wav(audio, sample_rate) as path:
            result = model.generate(input=path, output_emb=True)
        if not result:
            return np.zeros(self.dim, dtype=np.float32)
        item = result[0] if isinstance(result, (list, tuple)) else result
        emb = item.get("spk_embedding")
        if emb is None:
            return np.zeros(self.dim, dtype=np.float32)
        vec = np.asarray(emb.detach().cpu().numpy() if hasattr(emb, "detach") else emb).reshape(-1)
        return l2_normalize(vec.astype(np.float64)).astype(np.float32)


def get_embedder(cfg, sample_rate: int | None = None) -> Embedder:
    """按配置构造嵌入器。"""
    backend = cfg.get_path("speaker.backend", "mfcc")
    sr = int(sample_rate or cfg.get_path("io.sample_rate", 16000))
    if backend == "campplus":
        return CAMPPEmbedder(
            cfg.get_path("speaker.campplus_model"),
            sample_rate=sr,
            min_seg_s=float(cfg.get_path("speaker.min_seg_s", 0.25)),
        )
    return MFCCEmbedder(
        n_mels=int(cfg.get_path("speaker.n_mels", 40)),
        n_mfcc=int(cfg.get_path("speaker.n_mfcc", 20)),
        sample_rate=sr,
        n_fft=int(cfg.get_path("speaker.n_fft", 512)),
        win_ms=float(cfg.get_path("speaker.win_ms", 25.0)),
        hop_ms=float(cfg.get_path("speaker.hop_ms", 10.0)),
        min_seg_s=float(cfg.get_path("speaker.min_seg_s", 0.25)),
        use_cmn=bool(cfg.get_path("speaker.use_cmn", False)),
        use_delta=bool(cfg.get_path("speaker.use_delta", False)),
    )


# --------------------------------------------------------------------------- #
# 相似度工具
# --------------------------------------------------------------------------- #
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < EPS:
        return 0.0
    return float(np.dot(a, b) / denom)


def similarity_matrix(emb: np.ndarray) -> np.ndarray:
    normed = l2_normalize(emb.astype(np.float64))
    return normed @ normed.T


def mean_embedding(emb: np.ndarray, indices: Iterable[int]) -> np.ndarray:
    idx = list(indices)
    if not idx:
        return np.zeros(emb.shape[1], dtype=np.float32)
    return l2_normalize(emb[idx].mean(axis=0).astype(np.float64)).astype(np.float32)

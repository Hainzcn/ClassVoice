"""按需拉取课声工作台的模型权重，目录结构与 configs/base.yaml 保持一致。

模型不进 Git、不进镜像，换电脑时用本脚本重建 models/。

    python scripts/fetch_models.py --group fast       # 快速模式（约 2.1 GiB）
    python scripts/fetch_models.py --group fine       # 精细模式（约 3.9 GiB）
    python scripts/fetch_models.py --group enhanced   # 增强模式（约 7.5 GiB）
    python scripts/fetch_models.py --group all        # 全部（约 8.4 GiB）
    python scripts/fetch_models.py --check            # 只校验已有文件

国内网络可先设 HF_ENDPOINT=https://hf-mirror.com 再跑，Nemotron 走 HuggingFace。
下载到的版本可能晚于实测版本，结果不保证与 reports/ 中的数值完全一致；
需要严格复现时请使用 docs/模型文件_SHA256.json 登记的原始权重。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS_ROOT = ROOT / "models" / "modelscope" / "models"
HF_ROOT = ROOT / "models" / "hf"
SHA_FILE = ROOT / "docs" / "模型文件_SHA256.json"

# (来源, 本地目录名, 模型 ID, 用途, 最小模式, 大约体积)
MODELS = [
    ("ms", "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch",
     "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", "FSMN-VAD 语音端点检测", "fast", "4 MB"),
    ("ms", "iic--speech_campplus_sv_zh-cn_16k-common",
     "iic/speech_campplus_sv_zh-cn_16k-common", "CAM++ 说话人嵌入", "fast", "28 MB"),
    ("ms", "iic--speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
     "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
     "Paraformer 中文识别（字源）", "fast", "848 MB"),
    ("ms", "iic--punc_ct-transformer_cn-en-common-vocab471067-large",
     "iic/punc_ct-transformer_cn-en-common-vocab471067-large", "CT-Punc 标点恢复", "fast", "1.2 GB"),
    ("ms", "OpenMOSS--MOSS-Transcribe-Diarize",
     "OpenMOSS/MOSS-Transcribe-Diarize", "MTD 原子人边界", "fine", "1.8 GB"),
    ("ms", "Qwen--Qwen3-ASR-0.6B-hf",
     "Qwen/Qwen3-ASR-0.6B-hf", "Qwen3 字源（增强模式）", "enhanced", "1.5 GB"),
    ("ms", "Qwen--Qwen3-ForcedAligner-0.6B-hf",
     "Qwen/Qwen3-ForcedAligner-0.6B-hf", "Qwen3 强制对齐", "enhanced", "1.8 GB"),
    ("hf", "Nemotron-3-Diarization",
     "nvidia/Nemotron-3-Diarization", "重叠语音检测", "enhanced", "379 MB"),
    ("ms", "iic--SenseVoiceSmall",
     "iic/SenseVoiceSmall", "SenseVoice 历史对照（E5，可不装）", "legacy", "897 MB"),
]
GROUP_ORDER = ["fast", "fine", "enhanced", "legacy"]


def target_dir(kind: str, name: str) -> Path:
    return (MS_ROOT if kind == "ms" else HF_ROOT) / name


def wanted(group: str) -> set[str]:
    if group == "all":
        return set(GROUP_ORDER)
    return set(GROUP_ORDER[: GROUP_ORDER.index(group) + 1])


def has_weight(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(any(path.rglob(f"*{ext}")) for ext in (".safetensors", ".pt", ".bin"))


def download(kind: str, model_id: str, dest: Path) -> None:
    print(f"  下载 {model_id} -> {dest.relative_to(ROOT)}", flush=True)
    if kind == "ms":
        from modelscope import snapshot_download

        dest.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(model_id, local_dir=str(dest))
    else:
        from huggingface_hub import snapshot_download

        dest.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=model_id, local_dir=str(dest))


def verify_hashes() -> int:
    """用交付包里登记的 SHA256 校验已复制到本机的权重。"""
    if not SHA_FILE.is_file():
        print(f"缺少校验清单 {SHA_FILE}")
        return 2
    manifest = json.loads(SHA_FILE.read_text(encoding="utf-8"))
    items = manifest.get("files") or []
    if not items:
        # 清单存在但条目为空时，下面的循环会一条都不查就返回成功，等于假通过
        print(f"{SHA_FILE.name} 里没有可校验的条目，清单可能已损坏，请重新生成")
        return 2
    missing, bad, ok = [], [], 0
    for item in items:
        path = ROOT / "models" / item["path"]
        if not path.is_file():
            missing.append(item["path"])
            continue
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() == item["sha256"]:
            ok += 1
        else:
            bad.append(item["path"])
    print(f"校验完成：一致 {ok}，缺失 {len(missing)}，不一致 {len(bad)}")
    for name in (missing + bad)[:10]:
        print(f"  - {name}")
    return 0 if not (missing or bad) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="fast", choices=["fast", "fine", "enhanced", "legacy", "all"])
    ap.add_argument("--check", action="store_true", help="只校验哈希，不下载")
    ap.add_argument("--force", action="store_true", help="目录已有权重也重新下载")
    args = ap.parse_args()

    if args.check:
        return verify_hashes()

    groups = wanted(args.group)
    todo = [m for m in MODELS if m[4] in groups]
    print(f"目标模式：{args.group}；检查 {len(todo)} 个模型")
    errors = []
    for kind, name, model_id, usage, _group, size in todo:
        dest = target_dir(kind, name)
        if has_weight(dest) and not args.force:
            print(f"  已存在，跳过 {name}")
            continue
        print(f"  {name}（{usage}，约 {size}）")
        try:
            download(kind, model_id, dest)
        except Exception as exc:  # 单个模型失败不影响其余
            errors.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  失败 {name}: {exc}")

    if errors:
        print("\n以下模型未完成，可重试或按 docs/模型权重说明.txt 手动下载：")
        for name, err in errors:
            print(f"  - {name}: {err}")
        return 1
    print("\n全部完成。可用 --check 按 docs/模型文件_SHA256.json 核对哈希。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
